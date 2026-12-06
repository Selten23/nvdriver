//! The opt-in direct GP100 core clock: apply `gp100_clock_direct` when the GPU is up, keep the
//! saved registers per device for the length of one runtime start, and put them back after it.
//!
//! Module parameters (both `0400`, both default off — a plain load keeps the boot clocks):
//! - `gp100_core_clock` (bool): run the move;
//! - `gp100_core_clock_mhz` (uint, `0` = the board's own PROM P0 maximum): only ever *lowers*
//!   the target below that maximum, never raises it above.
//!
//! Where it runs: next to `adapter_start::tune_gp100_hbm`, on the GP100 paths that own the
//! register lock after Devinit and before the ACR/FECS bring-up, and back next to
//! `restore_gp100_hbm_after_runtime` when that runtime ends. `gp100_clock_direct::restore` is
//! the only writer on the way out, so a refused move and a teardown restore are the same code.
//!
//! Nothing here is invented: the target is BIT `'P'` v2 P0 of this board's PROM, the NDIV step
//! and the rail pairs are the stock driver's own registers on this board, and the loop is
//! confirmed against DEBUG2 (which the firmware updates) rather than against the word just
//! written.

use crate::gpu::{GpuLease, LockedGpuRegisters};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use nv_rs_core::gpu::gp100_clock_direct as direct;

/// One saved state: three request words, the PWM period and duty, the seven GPIO lines.
const SAVED_WORDS: usize = 3 + 2 + direct::VID_LINES.len();
/// Devices whose clock this module may hold raised at once.
const SLOTS: usize = 8;

/// Bring-up notes `0x4c47_03f0..0x4c47_03f7`.
mod note {
    /// 0 refused, 1 applied (and saved), 2 restored, 3 the save table was full.
    pub const PHASE: u32 = 0x4c47_03f0;
    /// `gp100_clock_direct::Refusal::code`.
    pub const REFUSAL: u32 = 0x4c47_03f1;
    /// The register the refusal names.
    pub const REFUSAL_REGISTER: u32 = 0x4c47_03f2;
    /// The word the refusal read, or the NDIV the loop stuck at (for `LoopIgnored`).
    pub const REFUSAL_WORD: u32 = 0x4c47_03f3;
    /// The target clock in kHz.
    pub const TARGET_KHZ: u32 = 0x4c47_03f4;
    /// `from_ndiv << 16 | to_ndiv`.
    pub const NDIV: u32 = 0x4c47_03f5;
    /// `duty << 16 | vid_code`.
    pub const RAILS: u32 = 0x4c47_03f6;
    /// 0 the target came from the PROM, 1 from the parameter; bit 8 the word lacked the
    /// invariant the capture found.
    pub const SOURCE: u32 = 0x4c47_03f7;
}

unsafe extern "C" {
    fn nv_rs_gp100_core_clock() -> bool;
    fn nv_rs_gp100_core_clock_mhz() -> u32;
    fn nv_rs_bringup_note(pci: *mut core::ffi::c_void, code: u32, value: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
}

struct Slot {
    /// The device this slot belongs to; 0 is free. The raw token is what the bring-up and the
    /// teardown of one start both hold.
    cookie: AtomicU64,
    words: [AtomicU32; SAVED_WORDS],
}

static SAVED: [Slot; SLOTS] = [const {
    Slot {
        cookie: AtomicU64::new(0),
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

/// Keeps `saved` for `pci`. False when every slot is taken (the caller must undo the move).
fn save(pci: *mut core::ffi::c_void, saved: &direct::Saved) -> bool {
    let cookie = pci as u64;
    if cookie == 0 {
        return false;
    }
    let words = pack(saved);
    for slot in &SAVED {
        if slot
            .cookie
            .compare_exchange(0, cookie, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            continue;
        }
        for (word, value) in slot.words.iter().zip(words) {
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

/// The target for this device: the parameter in kHz when given, otherwise the board's own PROM
/// P0 maximum, never above that maximum when the PROM answered.
fn target_khz(guard: &mut LockedGpuRegisters) -> (u32, u32) {
    let prom = nv_rs_core::rmapi::nvml_ctrl::read_prom_gp100_gpc_max_khz(|offset| {
        guard.read(offset as u32).unwrap_or(u32::MAX)
    });
    let parameter = unsafe { nv_rs_gp100_core_clock_mhz() };
    let (mut target, source) = if parameter != 0 {
        (parameter.saturating_mul(1_000), 1)
    } else {
        (direct::GPC_TOP_KHZ, 0)
    };
    if let Some(max) = prom {
        if target > max {
            target = max;
        }
    }
    (target, source)
}

/// Applies the opt-in move for `pci` under the caller's register lock. Never fails a start: a
/// refusal is noted and the boot clocks stay.
///
/// # Safety
/// The caller holds the RM API lock and the device's register lock, as `tune_gp100_hbm` does.
pub(crate) unsafe fn apply(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
) {
    if !unsafe { nv_rs_gp100_core_clock() } {
        return;
    }
    let (target, source) = target_khz(guard);
    unsafe { nv_rs_bringup_note(pci, note::TARGET_KHZ, target) };
    let boot0 = guard.read(direct::PMC_BOOT_0).unwrap_or(u32::MAX);
    let outcome = direct::apply(guard, boot0, target, |us| unsafe { nv_rs_os_busy_us(us) });
    match outcome {
        direct::Outcome::Applied { saved, applied } => {
            if !save(pci, &saved) {
                // No room to remember the move: undo it rather than raise a clock nothing will
                // put back.
                direct::restore(guard, &saved);
                unsafe { nv_rs_bringup_note(pci, note::PHASE, 3) };
                return;
            }
            unsafe {
                nv_rs_bringup_note(pci, note::NDIV, u32::from(applied.from_ndiv) << 16
                    | u32::from(applied.to_ndiv));
                nv_rs_bringup_note(
                    pci,
                    note::RAILS,
                    u32::from(applied.duty) << 16 | u32::from(applied.vid_code),
                );
                nv_rs_bringup_note(
                    pci,
                    note::SOURCE,
                    source | (u32::from(applied.word_untouched) << 8),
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
    }
}

/// Puts the saved registers of `pci` back under a register lock the caller already holds.
/// Returns false when a slot exists but the write could not run.
///
/// # Safety
/// As [`apply`].
pub(crate) unsafe fn restore_locked(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
) -> bool {
    let Some(saved) = take(pci) else {
        return true;
    };
    direct::restore(guard, &saved);
    unsafe { nv_rs_bringup_note(pci, note::PHASE, 2) };
    true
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
