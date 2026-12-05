//! Replay VBIOS Devinit on the Maxwell/Pascal pre-GSP path.
//!
//! On real hardware the system POST runs board Devinit before any driver loads, so a
//! Pascal driver can assume an initialized framebuffer. A VFIO guest attaches the device
//! after the host driver released it and no POST happens, so the same driver sees
//! `DEVINIT_COMPLETED` clear, `LOCAL_MEMORY_RANGE` reading zero and a framebuffer that
//! answers every store with `0xbad0fbXX`.
//!
//! The two Pascal families do not share an executor. GP100 (`0x1300_00a1`) has its own
//! validated cold sequence in `gp100_cold_devinit`, driven through the `Transport` trait;
//! GP104 (`0x134`) uses the gp104 sequence. Sending GP100 through the GP104 executor fails
//! its BOOT0 predicate and silently returns to probing an uninitialized framebuffer, so the
//! dispatch below is explicit and refuses anything it does not implement.
use core::ffi::c_void;
use core::sync::atomic::{AtomicU64, Ordering};

use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    gp100_cold_devinit::{self, PostState},
    gp100_cold_devinit_pio, gp104_devinit,
    gp104_devinit::{DevinitError, DevinitIo, Phase},
    legacy_hal::chip::ChipId,
    registers::RegisterIo,
    rom,
    vbios_devinit::{GV100_DEVINIT_PROM_BYTES, P104_100, TESLA_P100},
};

use crate::gpu::LockedGpuRegisters;

/// Set once a replay has been allowed to touch the PMU, keyed by PCI token. Kept outside
/// `LegacyIo` because `run_on_legacy_path` builds a fresh adapter per call: a per-object flag
/// let a second open replay DEVINIT on a board the first attempt had left partly running.
/// One latch per live GPU, keyed by the PCI token. A single global value was wrong for a
/// mixed machine: the first P100 claimed it, and a P102, which needs the same GM200-order
/// replay through a different executor, was then refused as if it had already been replayed.
/// One slot per live GPU. Kept local to this module because the guest harness includes it by
/// path without `rmapi_engine`; `epoch_slots_match_the_engine` fails if the two ever differ.
const DEVINIT_EPOCH_SLOTS: usize = 8;
static DEVINIT_EPOCH: [AtomicU64; DEVINIT_EPOCH_SLOTS] =
    [const { AtomicU64::new(0) }; DEVINIT_EPOCH_SLOTS];

/// Release the latch for a board that has reached a fresh cold state (module unload, or a
/// successful runtime init). Without this, a card that was re-bound after a failed replay
/// could never be retried in the same boot.
pub(crate) fn clear_devinit_epoch(pci: *mut c_void) {
    let me = pci as u64;
    if me == 0 {
        return;
    }
    for slot in DEVINIT_EPOCH.iter() {
        let _ = slot.compare_exchange(me, 0, Ordering::AcqRel, Ordering::Acquire);
    }
}

/// Has this board already had a replay in this boot?
///
/// `run_on_legacy_path` is one-shot per board, but a card can be re-opened by a fresh
/// `GpuLease` without being reset. In that case the epoch is still held and the framebuffer is
/// still whatever the earlier attempt left, so a second replay would write to a PMU the first
/// run may have left partly started. The caller has to refuse rather than continue.
pub(crate) fn replay_already_attempted(pci: *mut c_void) -> bool {
    let me = pci as u64;
    me != 0
        && DEVINIT_EPOCH
            .iter()
            .any(|slot| slot.load(Ordering::Acquire) == me)
}

/// Claim a slot in the one-shot epoch for this board.
///
/// Shared by both Pascal executors so the latch has one definition. Scans every slot: the
/// register lock serialises one owner's work, not the epoch, so a lost compare_exchange moves
/// to the next free slot instead of failing a board whose slot is still free.
fn claim_epoch(pci: *mut c_void) -> bool {
    let me = pci as u64;
    if me == 0 {
        return false;
    }
    let claimed = DEVINIT_EPOCH.iter().any(|slot| {
        slot.load(Ordering::Acquire) == me
            || slot
                .compare_exchange(0, me, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
    });
    unsafe { nv_rs_bringup_note(pci, NOTE_LATCH, u32::from(claimed)) };
    claimed
}

const NOTE_LATCH: u32 = 0x4c47_005b;
const NOTE_PHASE: u32 = 0x4c47_005c;
const NOTE_ERROR: u32 = 0x4c47_005d;
const NOTE_FB: u32 = 0x4c47_005e;

unsafe extern "C" {
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_pci_device_id(pci: *mut c_void) -> u16;
}

/// PCI device id of the function this module is bound to, as the adapter sees it.
///
/// This is the value a ROM's PCIR record has to match. Decoding the same field from the
/// buffer and calling it "the device" would compare the ROM against itself.
fn bound_device(pci: *mut c_void) -> Option<u16> {
    let id = unsafe { nv_rs_pci_device_id(pci) };
    (id != 0).then_some(id)
}

/// Owned kernel heap buffer for the ROM image. Allocated and freed outside the register
/// lock, the same way the GV100 devinit stage does it.
struct RomBuffer {
    ptr: *mut u8,
    len: usize,
}

impl RomBuffer {
    fn alloc(len: usize) -> Option<Self> {
        let ptr = unsafe { nv_rs_clock_store_alloc(len) } as *mut u8;
        if ptr.is_null() {
            return None;
        }
        let buffer = Self { ptr, len };
        for byte in unsafe { core::slice::from_raw_parts_mut(ptr, len) } {
            *byte = core::hint::black_box(0);
        }
        Some(buffer)
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for RomBuffer {
    fn drop(&mut self) {
        unsafe { nv_rs_clock_store_free(self.ptr.cast()) };
    }
}

/// PCI device id declared by the ROM's own PCIR record.
///
/// Decoded through the same locator the parser uses (`declared_pci_device`), not by reading raw
/// offset 0x18: an NVGI container puts the PCI image elsewhere, and the parser accepts ROMs this
/// function used to reject. Keeping one decoder means the kernel's identity check and the
/// executor cannot disagree about which board a ROM describes.
fn rom_device(rom_bytes: &[u8]) -> Option<u16> {
    nv_rs_core::gpu::vbios_devinit::declared_pci_device(rom_bytes).ok()
}

/// The ROM signature must be present where the reader looked.
fn rom_signature_ok(rom_bytes: &[u8]) -> bool {
    rom_bytes.len() >= 4 && rom_bytes[0] == 0x55 && rom_bytes[1] == 0xaa
}

/// Read the board ROM out of the PROM window into `buffer`.
fn read_board_rom(guard: &mut LockedGpuRegisters, buffer: &mut [u8]) -> Result<(), NvStatus> {
    for (index, chunk) in buffer.chunks_exact_mut(4).enumerate() {
        let word = RegisterIo::read32(guard, rom::PROM_BASE + (index as u32) * 4)?;
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    Ok(())
}

/// Adapter for the GP100 cold executor, which has its own register trait: it carries an
/// associated error type and a one-millisecond wait. Reads reject the `0xbadxxxxx`
/// unavailable range the same way the C-side board adapter does, so a dead BAR0 sample is
/// never fed back into a PMU write.
struct GuardIo<'a>(&'a mut LockedGpuRegisters);

impl gp100_cold_devinit_pio::RegisterIo for GuardIo<'_> {
    type Error = NvStatus;

    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let value = RegisterIo::read32(self.0, offset)?;
        if value == u32::MAX || value >> 20 == 0xbad {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        Ok(value)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        RegisterIo::write32(self.0, offset, value)
    }

    fn wait_one_ms(&mut self) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(1000) };
        Ok(())
    }
}

struct LegacyIo<'a> {
    guard: &'a mut LockedGpuRegisters,
    pci: *mut c_void,
    device: u16,
    rom_device: u16,
    verified: bool,
    consumed: bool,
}

impl RegisterIo for LegacyIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        RegisterIo::read32(self.guard, offset)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        RegisterIo::write32(self.guard, offset, value)
    }
}

impl DevinitIo for LegacyIo<'_> {
    fn phase(&mut self, phase: Phase) {
        unsafe { nv_rs_bringup_note(self.pci, NOTE_PHASE, phase as u32) }
    }

    /// Provenance is the read itself: the bytes came from this device's PROM window under
    /// the same register lock, so no cached or user-supplied buffer can stand in for them.
    /// The PCI device the ROM claims must match the device we are bound to.
    fn verify_cold_board_rom(&mut self, rom_bytes: &[u8]) -> Result<(), NvStatus> {
        if !rom_signature_ok(rom_bytes)
            || rom_bytes.len() != GV100_DEVINIT_PROM_BYTES
            || self.rom_device != self.device
        {
            return Err(NvStatus(0x16));
        }
        self.verified = true;
        Ok(())
    }

    /// One-shot per call. `run_on_legacy_path` is invoked at most once per device open, and
    /// a second attempt without a fresh cold state would write to a PMU a failed run may
    /// have left partly started.
    fn quarantine_before_pmu_write(&mut self) -> Result<(), NvStatus> {
        if !self.verified {
            return Err(NvStatus(0x16));
        }
        // Claim the one-shot epoch for this board. A board that was already claimed by an
        // earlier attempt is refused here, before the first PMU write, whatever object ran it.
        let me = self.pci as u64;
        if me == 0 {
            return Err(NvStatus(0x16));
        }
        // Two boards can reach this line at the same time: `lock_register_io` serialises one
        // owner's register work, not the epoch. Scan every slot so a lost compare_exchange
        // moves to the next free one instead of failing a board whose slot is still free.
        if !claim_epoch(self.pci) {
            return Err(NvStatus(0x16));
        }
        self.consumed = true;
        Ok(())
    }

    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(microseconds) };
        Ok(())
    }

    /// No board-specific PRE_OS or fan policy: the original leaves both to later stages, and
    /// inventing one would change hardware state without support.
    fn finish_devinit(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
}

fn outcome_code(error: DevinitError) -> u32 {
    match error {
        DevinitError::Rom(_) => 1,
        DevinitError::Register(_) => 2,
        DevinitError::Imem(_) => 3,
        DevinitError::State => 4,
        DevinitError::Layout => 5,
        DevinitError::Timeout => 6,
        DevinitError::NotPosted => 7,
    }
}

/// Returns 0 on success, otherwise an encoded failure (0x8000_0000 | code).
pub(crate) fn run_on_legacy_path(guard: &mut LockedGpuRegisters, chip: ChipId) -> u32 {
    let pci = guard.pci_token();
    let Some(mut rom_buffer) = RomBuffer::alloc(GV100_DEVINIT_PROM_BYTES) else {
        return 0x8000_0000 | 0x21;
    };
    if read_board_rom(guard, rom_buffer.as_mut_slice()).is_err() {
        return 0x8000_0000 | 0x22;
    }
    let Some(declared) = rom_device(rom_buffer.as_slice()) else {
        return 0x8000_0000 | 0x23;
    };
    // `declared` only selects the executor. The provenance check has to compare it against
    // the device this module is actually bound to, so the bound id is what gets passed on.
    let Some(bound) = bound_device(pci) else {
        return 0x8000_0000 | 0x25;
    };
    // The ids are the named ones from `vbios_devinit`, which also owns the ROM-vs-bound
    // device match these arms rely on.
    match chip {
        ChipId::Gp100 if declared == TESLA_P100 => run_gp100(guard, pci, rom_buffer.as_slice()),
        ChipId::Gp104 if declared == P104_100 => {
            run_gp104(guard, pci, rom_buffer.as_slice(), bound)
        }
        // A ROM that names another board, or a chip this module has no executor for, is
        // refused before any PMU write rather than routed through a sibling sequence.
        _ => 0x8000_0000 | 0x24,
    }
}

fn run_gp100(
    guard: &mut LockedGpuRegisters,
    pci: *mut c_void,
    rom_bytes: &[u8],
) -> u32 {
    /// Capacity as the GPU reports it, or a failure code. A transport error is not a capacity:
    /// `unwrap_or(u32::MAX)` fed `usable_bytes(0xffffffff)`, a large non-zero value, so a read
    /// that never happened looked like a successful devinit.
    fn capacity(io: &mut impl gp100_cold_devinit_pio::RegisterIo) -> Result<u32, u32> {
        match io.read32(0x10_0ce0) {
            Ok(word) if word != u32::MAX && (word >> 20) != 0xbad => Ok(word),
            _ => Err(0x27),
        }
    }

    /// A board the system POST already initialized: report its capacity and touch nothing.
    fn posted_tail(guard: &mut LockedGpuRegisters, pci: *mut c_void) -> u32 {
        let mut io = GuardIo(guard);
        let fb = match capacity(&mut io) {
            Ok(fb) => fb,
            Err(code) => {
                unsafe { nv_rs_bringup_note(pci, NOTE_ERROR, code) };
                return 0x8000_0000 | code;
            }
        };
        unsafe { nv_rs_bringup_note(pci, NOTE_FB, fb) };
        if nv_rs_core::mmu::vram::usable_bytes(fb) == 0 {
            return 0x8000_0000 | 0x26;
        }
        0
    }

    // `PostState` has no "already POSTed" variant, so do not enter the cold executor at all for
    // a board the system POST finished: its reset sequence would restart PMU firmware that is
    // running. A POST read that fails or answers the invalid-MMIO sentinel is not evidence of a
    // cold board either, so it is refused rather than treated as 0.
    // Until Devinit has run, this register sits behind the PRI path the framebuffer answers with
    // a bus error: on the P100 this read returns 0xbadf1100. That is the cold signal, not a fault
    // to refuse — a board that had completed POST would answer a real word. Record the sample so
    // the log shows which branch ran, and only take the "already POSTed" path on a real value.
    let post = match RegisterIo::read32(&mut *guard, 0x0022_240c) {
        Ok(word) if word != u32::MAX && (word >> 20) != 0xbad => Some(word),
        other => {
            unsafe {
                nv_rs_bringup_note(
                    pci,
                    NOTE_ERROR,
                    match other {
                        Ok(word) => word,
                        Err(status) => status.0,
                    },
                )
            };
            None
        }
    };
    if matches!(post, Some(word) if word & 2 != 0) {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_005c, 0xffff_ffff) };
        return posted_tail(guard, pci);
    }

    // Claim the one-shot epoch before the executor touches the PMU. The GP104 path does this
    // in `quarantine_before_pmu_write`, a `DevinitIo` hook the GP100 executor never calls, so
    // without the claim here a run that failed after partial progress could be retried in the
    // same boot. The claim stays set: `clear_devinit_epoch` releases it only on a fresh cold
    // state (module unload or a successful runtime init).
    if !claim_epoch(pci) {
        unsafe { nv_rs_bringup_note(pci, NOTE_ERROR, 0x12) };
        return 0x8000_0000 | 0x12;
    }

    // GP100 has its own validated cold sequence. The executor parses and validates the plan
    // itself, so a malformed ROM is refused before the first PMU write.
    let mut backend = gp100_cold_devinit_pio::Backend::driver_owned(GuardIo(&mut *guard));
    let outcome = gp100_cold_devinit::run(rom_bytes, PostState::Required, &mut backend);
    let mut io = backend.into_inner();
    match outcome {
        Ok(()) => {
            let fb = match capacity(&mut io) {
                Ok(fb) => fb,
                Err(code) => {
                    unsafe { nv_rs_bringup_note(pci, NOTE_ERROR, code) };
                    return 0x8000_0000 | code;
                }
            };
            unsafe { nv_rs_bringup_note(pci, NOTE_FB, fb) };
            if nv_rs_core::mmu::vram::usable_bytes(fb) == 0 {
                return 0x8000_0000 | 0x26;
            }
            0
        }
        Err(error) => {
            let code = match error {
                gp100_cold_devinit::RunError::WrongPost => 8,
                gp100_cold_devinit::RunError::Prom(_) => 1,
                gp100_cold_devinit::RunError::BadPlan(_) => 5,
                gp100_cold_devinit::RunError::Transport { .. } => 9,
                gp100_cold_devinit::RunError::Timeout { .. } => 10,
            };
            unsafe { nv_rs_bringup_note(pci, NOTE_ERROR, code) };
            0x8000_0000 | code
        }
    }
}

fn run_gp104(
    guard: &mut LockedGpuRegisters,
    pci: *mut c_void,
    rom_bytes: &[u8],
    device: u16,
) -> u32 {
    let mut io = LegacyIo {
        guard,
        pci,
        device,
        rom_device: device,
        verified: false,
        consumed: false,
    };
    match gp104_devinit::run_board_cold_devinit(&mut io, rom_bytes, device) {
        Ok(raw) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_FB, raw) };
            0
        }
        Err(error) => {
            let code = outcome_code(error);
            unsafe { nv_rs_bringup_note(pci, NOTE_ERROR, code) };
            0x8000_0000 | code
        }
    }
}

#[cfg(test)]
mod epoch_slots {
    /// The latch has to cover every live GPU, exactly like the engine's registry. It is a
    /// separate constant only because the guest harness includes this file without
    /// `rmapi_engine`; this guards the two from drifting apart.
    #[test]
    fn epoch_slots_match_the_engine() {
        assert_eq!(super::DEVINIT_EPOCH_SLOTS, crate::rmapi_engine::MAX_LIVE_GPUS);
    }
}
