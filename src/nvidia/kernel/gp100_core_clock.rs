//! The opt-in direct GP100 core clock: apply `gp100_clock_direct` when the GPU is up, keep the
//! saved registers per device for the length of one runtime start, and put them back after it.
//!
//! Module parameter (one, `0400`, default off — a plain load keeps the boot clocks):
//! `gp100_core_clock` (bool) runs the move. There is deliberately no target parameter: the
//! target is this board's own PROM P0 maximum (`read_prom_gp100_gpc_max_khz`) and nothing else,
//! so no load can ask for a clock the board's own VBIOS does not name.
//!
//! Four gates, all decided here or in `gp100_clock_direct`, so the move cannot happen on the
//! wrong card or from a number that is not the card's own:
//!
//! - opt-in: with `gp100_core_clock=0` [`apply`] returns on its first line and nothing in the
//!   clock area is read or written, at probe, at devinit and on a plain load alike;
//! - identity: the card's PCI device id (`device()`) and PCI revision (BAR0 mirror of
//!   configuration word 8, `direct::PCI_REVISION_REGISTER`) must be the pair the captured
//!   numbers came from — `10de:15f8`, rev `0xa1`; anything else is refused with the identity
//!   it read, before a single register of the clock area is touched;
//! - target: the PROM must answer. [`target_khz`] returns `None` when
//!   `read_prom_gp100_gpc_max_khz` finds no BIT `'P'` v2 P0 record, and the move is refused
//!   with `direct::Refusal::BadTarget`; the hard-coded `GPC_TOP_KHZ` is never used as a
//!   fallback target;
//! - rollback: `gp100_clock_direct::restore` is the only writer on the way out, and the word
//!   it put back plus the NDIV the loop is at are read afterwards into the
//!   `RESTORE_EXPECTED`/`RESTORE_ACTUAL`/`RESTORE_DEBUG2` notes.
//!
//! Where it runs: next to `adapter_start::tune_gp100_hbm`, on the GP100 paths that own the
//! register lock after Devinit and before the ACR/FECS bring-up, and back next to
//! `restore_gp100_hbm_after_runtime` when that runtime ends.
//!
//! One record per device. [`save`] updates the record a token already holds instead of opening a
//! second one, because one teardown consumes one record: a second record under the same token
//! would outlive the teardown that took the first and put a stale baseline back later. Before a
//! new tune, [`apply`] drains the record a failed teardown left behind, since tuning on top of
//! one would take a second baseline and leave the first with no owner.
//!
//! The token is the PCI pointer, which a later card can take over, so the record also carries the
//! identity the gate reads (`device | revision << 16`, [`note::REFUSAL_WORD`]'s packing): a
//! record that does not name the card answering at the token is never written back. The identity
//! is the device id and revision, not a serial: a same-model card that takes the token over is
//! not distinguishable here, and `direct::apply`'s own rail gate is what then decides that card
//! on its own rails.
//!
//! Nothing here is invented: the target is BIT `'P'` v2 P0 of this board's PROM, the NDIV step
//! and the rail pairs are the stock driver's own registers on this board, and the loop is
//! confirmed against DEBUG2 (which the firmware updates) rather than against the word just
//! written. Three things are *not* verified, which is why the gate stays off by default: the
//! meaning of the request-word bits outside NDIV, the rail voltage at the very top point, and
//! the thermal/energy licence of the clock under long load (report `publish-gp100-clock-*`).

use crate::gpu::{GpuLease, LockedGpuRegisters};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use nv_rs_core::gpu::gp100_clock_direct as direct;

/// One saved state: three request words, the PWM period and duty, the seven GPIO lines.
const SAVED_WORDS: usize = 3 + 2 + direct::VID_LINES.len();
/// Devices whose clock this module may hold raised at once.
const SLOTS: usize = 8;

/// Bring-up notes `0x4c47_0430..0x4c47_043a`. (`0x4c47_03e0..0x4c47_03f0` belongs to
/// `gp100_nonstall` and `0x4c47_03e8..0x4c47_03ea` to `gp104_sec2`; this block was moved after
/// the first run showed the collision.)
mod note {
    /// 0 refused, 1 applied (and saved), 2 restored (rollback *confirmed*), 3 the save table was
    /// full, 4 the clock was moved and its rollback is unconfirmed, 5 the same with no room to
    /// keep the state for a later attempt, 6 a record could not be retired before a new tune,
    /// which was therefore not attempted and the record is still held, 7 the record at this
    /// token names another card (see [`note::REFUSAL_WORD`]) and nothing was written, 8 as 6 with
    /// no room left to keep the record.
    pub const PHASE: u32 = 0x4c47_0430;
    /// `gp100_clock_direct::Refusal::code`.
    pub const REFUSAL: u32 = 0x4c47_0431;
    /// The register the refusal names.
    pub const REFUSAL_REGISTER: u32 = 0x4c47_0432;
    /// The word the refusal read, or the NDIV the loop stuck at (for `LoopIgnored`); for
    /// `NotThisBoard` the identity that was read instead (device | revision << 16).
    pub const REFUSAL_WORD: u32 = 0x4c47_0433;
    /// The target clock in kHz, from the board's PROM (never a fallback constant).
    pub const TARGET_KHZ: u32 = 0x4c47_0434;
    /// `from_ndiv << 16 | to_ndiv`.
    pub const NDIV: u32 = 0x4c47_0435;
    /// `duty << 16 | vid_code`.
    pub const RAILS: u32 = 0x4c47_0436;
    /// 0 the target came from the PROM; bit 8 the word lacked the invariant the capture found.
    pub const SOURCE: u32 = 0x4c47_0437;
    /// The saved GPC request word the restore put back.
    pub const RESTORE_EXPECTED: u32 = 0x4c47_0438;
    /// What the request word reads after that restore (equal to the above, or the write has not
    /// landed).
    pub const RESTORE_ACTUAL: u32 = 0x4c47_0439;
    /// The NDIV DEBUG2 reads after the restore (the saved word's NDIV when the loop followed).
    pub const RESTORE_DEBUG2: u32 = 0x4c47_043a;
}

unsafe extern "C" {
    fn nv_rs_gp100_core_clock() -> bool;
    fn nv_rs_bringup_note(pci: *mut core::ffi::c_void, code: u32, value: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
}

struct Slot {
    /// The device this slot belongs to; 0 is free. The raw token is what the bring-up and the
    /// teardown of one start both hold.
    cookie: AtomicU64,
    /// The identity of the card the words were read from ([`identity_word`]): the token can be
    /// reused by a later card, and these words are not its boot state.
    identity: AtomicU32,
    words: [AtomicU32; SAVED_WORDS],
}

static SAVED: [Slot; SLOTS] = [const {
    Slot {
        cookie: AtomicU64::new(0),
        identity: AtomicU32::new(0),
        words: [const { AtomicU32::new(0) }; SAVED_WORDS],
    }
}; SLOTS];

fn pack(saved: &direct::Saved) -> [u32; SAVED_WORDS] {
    let mut words = [0u32; SAVED_WORDS];
    words[..3].copy_from_slice(&saved.sw_req);
    words[3] = saved.pwm_period;
    words[4] = saved.pwm_duty;
    words[5..].copy_from_slice(&saved.vid_lines);
    words
}

fn unpack(words: &[u32; SAVED_WORDS]) -> direct::Saved {
    let mut saved = direct::Saved {
        sw_req: [0; 3],
        pwm_period: words[3],
        pwm_duty: words[4],
        vid_lines: [0; direct::VID_LINES.len()],
    };
    saved.sw_req.copy_from_slice(&words[..3]);
    saved.vid_lines.copy_from_slice(&words[5..]);
    saved
}

/// `device | revision << 16`: the packing the `NotThisBoard` note carries an identity in, so one
/// word is the whole of what a record is checked against.
fn identity_word(board: direct::Board) -> u32 {
    u32::from(board.device) | u32::from(board.revision) << 16
}

/// The slot holding `pci`'s record, if any. The token is the pointer, so a caller that already
/// holds the register lock asks this without touching the card.
fn slot_of(pci: *mut core::ffi::c_void) -> Option<&'static Slot> {
    let cookie = pci as u64;
    if cookie == 0 {
        return None;
    }
    SAVED
        .iter()
        .find(|slot| slot.cookie.load(Ordering::Acquire) == cookie)
}

/// Keeps `saved` for `pci`, which was read from `board`. False when every slot is taken (the
/// caller must undo the move).
///
/// A token that already holds a record is updated in place and never given a second slot: one
/// teardown consumes one record, so a second record under the same token would outlive the
/// teardown that took the first and put a stale baseline back later. Callers only reach this with
/// words read from a card that is not holding an undrained baseline ([`apply`] drains first), so
/// the update cannot overwrite a baseline still owed to a card.
fn save(pci: *mut core::ffi::c_void, board: direct::Board, saved: &direct::Saved) -> bool {
    let cookie = pci as u64;
    if cookie == 0 {
        return false;
    }
    let words = pack(saved);
    let identity = identity_word(board);
    if let Some(slot) = slot_of(pci) {
        slot.identity.store(identity, Ordering::Release);
        for (word, value) in slot.words.iter().zip(words.iter().copied()) {
            word.store(value, Ordering::Release);
        }
        return true;
    }
    for slot in &SAVED {
        if slot
            .cookie
            .compare_exchange(0, cookie, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            continue;
        }
        slot.identity.store(identity, Ordering::Release);
        for (word, value) in slot.words.iter().zip(words.iter().copied()) {
            word.store(value, Ordering::Release);
        }
        return true;
    }
    false
}

/// Takes the saved state of `pci`, freeing the slot.
fn take(pci: *mut core::ffi::c_void) -> Option<direct::Saved> {
    let cookie = pci as u64;
    for slot in &SAVED {
        if slot.cookie.load(Ordering::Acquire) != cookie {
            continue;
        }
        let mut words = [0u32; SAVED_WORDS];
        for (word, value) in slot.words.iter().zip(words.iter_mut()) {
            *value = word.load(Ordering::Acquire);
        }
        slot.cookie.store(0, Ordering::Release);
        return Some(unpack(&words));
    }
    None
}

/// What a token holds, as a restore has to decide it: the words are only this card's own if the
/// identity the record carries is the identity the card answers with now.
enum Retained {
    /// Nothing is held for this token.
    None,
    /// The record belongs to the card answering here.
    Ours(direct::Saved),
    /// The record names another card. The pointer was reused, so those words are not the boot
    /// state of anything that still exists, and no register is written from them.
    Foreign,
}

fn take_retained(pci: *mut core::ffi::c_void, identity: u32) -> Retained {
    let Some(slot) = slot_of(pci) else {
        return Retained::None;
    };
    if slot.identity.load(Ordering::Acquire) != identity {
        return Retained::Foreign;
    }
    match take(pci) {
        Some(saved) => Retained::Ours(saved),
        None => Retained::None,
    }
}

/// The identity of the card behind `pci`, as the gate needs it: the full 16-bit PCI device id
/// and the PCI revision from BAR0 `0x8_8008` (low byte; the same mirror `adapter_start`'s
/// `PCI_CLASS_REGISTER` reads). A word that cannot be read, or reads as a bus error, is not a
/// revision and the identity is refused.
fn board_of(pci: *mut core::ffi::c_void, guard: &mut LockedGpuRegisters) -> direct::Board {
    let device = unsafe { nv_rs_pci_gpu_id(pci) };
    let revision_word = guard.read(direct::PCI_REVISION_REGISTER).unwrap_or(u32::MAX);
    direct::Board {
        device: (device & 0xffff) as u16,
        revision: (revision_word & direct::BOARD_REVISION_WORD_MASK) as u8,
    }
}

/// The target for this board in kHz: its own PROM P0 maximum, or None when the PROM does not
/// answer (then no clock is touched and the refusal is noted). Nothing is clamped here: the
/// value is what the VBIOS says, and  maps and bounds it itself.
fn target_khz(guard: &mut LockedGpuRegisters) -> Option<u32> {
    nv_rs_core::rmapi::nvml_ctrl::read_prom_gp100_gpc_max_khz(|offset| {
        guard.read(offset as u32).unwrap_or(u32::MAX)
    })
}

/// The reference parameters of the board this module's numbers were captured on: `10de:15f8`
/// rev `a1`, the P100 at `0000:02:00.0` of the stand.
pub const BOARD: direct::Board = direct::Board::P100;

/// Applies the opt-in move for `pci` under the caller's register lock. Never fails a start: a
/// refusal is noted and the boot clocks stay.
///
/// A record this device still holds is drained first (note 6/8 when that cannot be done, and the
/// tune is not attempted): it is a baseline an earlier teardown could not retire, and tuning on
/// top of it would leave two records for one card with the first one owed to nobody.
///
/// # Safety
/// The caller holds the RM API lock and the device's register lock, as `tune_gp100_hbm` does.
pub(crate) unsafe fn apply(pci: *mut core::ffi::c_void, guard: &mut LockedGpuRegisters) {
    if !unsafe { nv_rs_gp100_core_clock() } {
        return;
    }
    if occupied(pci) && !unsafe { restore_locked(pci, guard) } {
        // The record is still (6) or no longer (8) held; either way the card may still be on the
        // move that record described, and this start does not put a second one on top of it.
        let kept = occupied(pci);
        unsafe { nv_rs_bringup_note(pci, note::PHASE, if kept { 6 } else { 8 }) };
        return;
    }
    let board = board_of(pci, guard);
    let boot0 = guard
        .read(direct::PMC_BOOT_0)
        .unwrap_or(direct::BOOT0_GP100_SATELLITE);
    let target = target_khz(guard).unwrap_or(0);
    unsafe { nv_rs_bringup_note(pci, note::TARGET_KHZ, target) };
    if target == 0 {
        // The board's PROM named no P0 maximum: refuse rather than fall back to a constant.
        unsafe {
            nv_rs_bringup_note(pci, note::REFUSAL, direct::Refusal::BadTarget.code());
            nv_rs_bringup_note(pci, note::REFUSAL_REGISTER, 0);
            nv_rs_bringup_note(pci, note::REFUSAL_WORD, 0);
            nv_rs_bringup_note(pci, note::PHASE, 0);
        }
        return;
    }
    let outcome = direct::apply(guard, board, boot0, target, |us| unsafe {
        nv_rs_os_busy_us(us)
    });
    match outcome {
        direct::Outcome::Applied { saved, applied } => {
            if !save(pci, board, &saved) {
                // No room to remember the move: undo it rather than raise a clock nothing will
                // put back. 4 when even that undo is unconfirmed: the card may still be tuned
                // and no later teardown has the state to prove otherwise.
                let undone =
                    direct::restore(guard, &saved, |us| unsafe { nv_rs_os_busy_us(us) });
                unsafe { nv_rs_bringup_note(pci, note::PHASE, if undone { 3 } else { 4 }) };
                return;
            }
            unsafe {
                nv_rs_bringup_note(
                    pci,
                    note::NDIV,
                    u32::from(applied.from_ndiv) << 16 | u32::from(applied.to_ndiv),
                );
                nv_rs_bringup_note(
                    pci,
                    note::RAILS,
                    u32::from(applied.duty) << 16 | u32::from(applied.vid_code),
                );
                // Source 0: always the PROM. Bit 8: the request word differed from the
                // captured invariant outside NDIV (reported, never forced).
                nv_rs_bringup_note(
                    pci,
                    note::SOURCE,
                    u32::from(applied.word_untouched) << 8,
                );
                nv_rs_bringup_note(pci, note::PHASE, 1);
            }
        }
        direct::Outcome::Refused(refusal) => unsafe {
            nv_rs_bringup_note(pci, note::REFUSAL, refusal.code());
            nv_rs_bringup_note(pci, note::REFUSAL_REGISTER, refusal.register());
            nv_rs_bringup_note(pci, note::REFUSAL_WORD, refusal.word());
            nv_rs_bringup_note(pci, note::PHASE, 0);
        },
        direct::Outcome::RefusedAfterWrite { refusal, saved } => unsafe {
            // The move wrote before it refused and its rollback is unconfirmed, so the state is
            // kept for the teardown restore instead of being dropped with the refusal: whatever
            // failed the rollback now, a later `restore_after_runtime` (or the next start) has
            // what it needs to try again. 4 says that; 5 adds that there was no room to keep it.
            let kept = save(pci, board, &saved);
            nv_rs_bringup_note(pci, note::REFUSAL, refusal.code());
            nv_rs_bringup_note(pci, note::REFUSAL_REGISTER, refusal.register());
            nv_rs_bringup_note(pci, note::REFUSAL_WORD, refusal.word());
            nv_rs_bringup_note(pci, note::PHASE, if kept { 4 } else { 5 });
        },
    }
}

/// Puts the saved registers of `pci` back under a register lock the caller already holds.
/// Returns whether the rollback is **confirmed**: false when a slot held state and the restore
/// could not prove the card is back at its saved NDIV with both rails at their saved pair. A
/// slot that holds nothing — or one whose words name another card, which is left in place
/// untouched — is not a failure: nothing of this card was moved.
///
/// # Safety
/// As [`apply`].
pub(crate) unsafe fn restore_locked(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
) -> bool {
    if slot_of(pci).is_none() {
        return true;
    }
    let board = board_of(pci, guard);
    let saved = match take_retained(pci, identity_word(board)) {
        Retained::None => return true,
        Retained::Foreign => {
            // The token names another card now, so these words are not its boot state and
            // writing them would be a change with no measurement behind it. The record stays
            // (it is the only copy of those words) and this card is left exactly as it is; the
            // identity read in its place is the same packing `NotThisBoard` reports.
            unsafe { nv_rs_bringup_note(pci, note::REFUSAL_WORD, identity_word(board)) };
            unsafe { nv_rs_bringup_note(pci, note::PHASE, 7) };
            return true;
        }
        Retained::Ours(saved) => saved,
    };
    let expected = saved.sw_req[0];
    let confirmed = direct::restore(guard, &saved, |us| unsafe { nv_rs_os_busy_us(us) });
    // Read the loop back: the saved word is what the restore wrote, and DEBUG2 is what the loop
    // is at, so the pair is the rollback evidence rather than the intent.
    let actual = guard
        .read(direct::DOMAINS[0].block + direct::NAFLL_OFF_SW_FREQ_REQ)
        .unwrap_or(u32::MAX);
    let debug2 = direct::debug2_ndiv(
        guard
            .read(direct::DOMAINS[0].block + direct::NAFLL_OFF_DEBUG2)
            .unwrap_or(u32::MAX),
    );
    // A state that could not be retired is put back rather than dropped: the card may still be
    // tuned, and only another attempt (a later teardown, or the next start) can retire it.
    let kept = if confirmed {
        false
    } else {
        save(pci, board, &saved)
    };
    unsafe {
        nv_rs_bringup_note(pci, note::RESTORE_EXPECTED, expected);
        nv_rs_bringup_note(pci, note::RESTORE_ACTUAL, actual);
        nv_rs_bringup_note(pci, note::RESTORE_DEBUG2, u32::from(debug2));
        nv_rs_bringup_note(
            pci,
            note::PHASE,
            if confirmed {
                2
            } else if kept {
                4
            } else {
                5
            },
        );
    }
    confirmed
}

/// Whether `pci` has a saved state waiting.
fn occupied(pci: *mut core::ffi::c_void) -> bool {
    let cookie = pci as u64;
    cookie != 0 && SAVED.iter().any(|slot| slot.cookie.load(Ordering::Acquire) == cookie)
}

/// Teardown counterpart: restore under a fresh register lock, as
/// `adapter_start::restore_gp100_hbm_after_runtime` does.
///
/// # Safety
/// Called on the runtime teardown path with no register lock held.
pub(crate) unsafe fn restore_after_runtime(lease: &GpuLease, pci: *mut core::ffi::c_void) -> bool {
    if !occupied(pci) {
        return true;
    }
    let mut guard = match unsafe { lease.lock_register_io() } {
        Ok(guard) => guard,
        Err(_) => return false,
    };
    unsafe { restore_locked(pci, &mut guard) }
}
