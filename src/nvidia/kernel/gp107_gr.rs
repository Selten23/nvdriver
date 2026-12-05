//! GP107 graphics engine setup before starting the context controllers.
//! Register sequence and firmware layout references: Linux v6.8 Nouveau
//! nvkm/engine/gr/{gf100,gf117,gk104,gk20a,gm107,gm200,gp100,gp102,gp107}.c.
use core::ffi::c_void;
use nv_rs_core::{gp10x_firmware_file, gpu::legacy_hal::chip::ChipId};
use gp10x_gr_buffers::{chip_gr, ChipGr, GP102_GR, GP104_GR, GP107_GR};

use crate::{clock::LinuxClock, firmware_pack::FirmwareBytes, gpu::LockedGpuRegisters};
use nv_rs_core::rmapi::gpu::GrFloorsweeping;
use nv_rs_core::gpu::gp10x_gr_buffers;
pub(crate) use gp10x_gr_buffers::{BUNDLE_BYTES, PAGEPOOL_BYTES};

const FIFO_ACCESS: u32 = 0x400500;
const FIFO_ACCESS_ENABLE: u32 = 0x0001_0001;
const GR_STATUS: u32 = 0x40060c;
const GR_ACTIVITY: u32 = 0x400700;
const HUB_MMU_CONTROL: u32 = 0x100c80;
const GPC_MMU_CONTROL: u32 = 0x418880;
/// FECS host-interrupt pending word (FECS + 0xc18). The signed GP104 path samples
/// it once, in `gp107_firmware::verify_context_sizes`; nvdriver#554 says the board
/// raises the interrupt later, so the graphics wait loops sample it as well.
const FECS_HOST_PENDING: u32 = 0x40_9c18;

/// Idle-wait sites. Every stall note carries the site, so one flat `code value`
/// serial line names the boundary of `GoldenInit::program`/`program_bundles`
/// that stopped draining.
const WAIT_SITE_NONCTX: u32 = 0; // NonContextInit::program idle loop
const WAIT_SITE_CONTEXT: u32 = 1; // GoldenInit::program, after the sw_ctx writes
const WAIT_SITE_BUFFERS: u32 = 2; // GoldenInit::program, after the golden buffers
const WAIT_SITE_METHODS: u32 = 3; // GoldenInit::program, after sw_method_init
const WAIT_SITE_BUNDLE_HEAD: u32 = 4; // program_bundles, at the 0xe100 header record
const WAIT_SITE_BUNDLE_RECORD: u32 = 5; // program_bundles, after every record

/// The notes of one graphics wait that could not drain: `0x4c47_0610 + i` is
/// the i-th word of [`GR_STALL_DUMP`], then the wait itself and a mask of the
/// slots whose MMIO read did not return a usable word. The first two words are
/// the ones the legacy pre-GO_IDLE record in
/// `docs/pascal-validation-2026-12-03/p104-pre-go-idle.md` sampled, so a
/// signed-runtime stall can be compared with it number by number.
const NOTE_GR_WAIT_SITE: u32 = 0x4c47_0600;
const NOTE_GR_WAIT_REGISTER: u32 = 0x4c47_0601;
const NOTE_GR_WAIT_BUSY: u32 = 0x4c47_0602;
const NOTE_GR_WAIT_LAST: u32 = 0x4c47_0603;
const NOTE_GR_WAIT_ELAPSED_MS: u32 = 0x4c47_0604;
const NOTE_GR_WAIT_REJECTED: u32 = 0x4c47_0605;
const NOTE_GR_WAIT_ACTIVITY: u32 = 0x4c47_0606;
const NOTE_GR_WAIT_STATE_UNUSABLE: u32 = 0x4c47_0607;
const NOTE_GR_BUNDLE_COUNT: u32 = 0x4c47_0618;
const NOTE_GR_BUNDLE_HEAD_INDEX: u32 = 0x4c47_0619;
const NOTE_GR_BUNDLE_HEAD_ADDRESS: u32 = 0x4c47_061a;
const NOTE_GR_BUNDLE_HEAD_STATUS: u32 = 0x4c47_061b;
const NOTE_GR_BUNDLE_HEAD_ACTIVITY: u32 = 0x4c47_061c;
const NOTE_GR_STALL_DUMP: u32 = 0x4c47_0610;
/// P104 golden-init stall (nvdriver#554): the FECS host-interrupt pending word and
/// the PGRAPH FIFO-access word, sampled while a graphics wait spins. The tree reads
/// the pending word once, before golden init, and has no GR interrupt handler, so an
/// interrupt raised later would leave FIFO access cleared and the wait stuck.
const NOTE_FECS_PENDING_FIRST: u32 = 0x4c47_0228;
const NOTE_FIFO_ACCESS_LOST: u32 = 0x4c47_0229;
const NOTE_FECS_SERVICE_COUNT: u32 = 0x4c47_022a;
const NOTE_FECS_PENDING_AT_TIMEOUT: u32 = 0x4c47_022b;
const NOTE_FIFO_ACCESS_AT_TIMEOUT: u32 = 0x4c47_022c;
/// GPC_STATUS (0x400604) and ROP_STATUS (0x400608): a validity mask, then the two
/// words at `base + 1` and `base + 2`, sampled before the first GO_IDLE and again
/// when its wait gives up. Spec: the never-run diagnostic `fd34204a` of 20261203.
const NOTE_GR_UNITS_BEFORE_GO_IDLE: u32 = 0x4c47_0233;
const NOTE_GR_UNITS_AT_TIMEOUT: u32 = 0x4c47_0236;
const GR_STALL_DUMP: [u32; 8] = [
    0x40060c, // GR_STATUS
    0x400700, // GR_ACTIVITY
    0x400120, // the FIFO engine-status word the pre-GO_IDLE record sampled
    0x400100, // PGRAPH_INTR
    0x409100, // FECS_CPUCTL
    0x41a100, // GPCCS_CPUCTL
    0x409104, // FECS_BOOTVEC
    0x409b00, // FECS+0xb00, the golden-context word cleared after GOLDEN_SAVE
];

unsafe extern "C" {
    fn nv_rs_os_schedule_tick();
    fn nv_rs_bringup_note(pci: *mut c_void, stage: u32, value: u32);
}

pub(crate) struct NonContextInit {
    chip: ChipId,
    registers: FirmwareBytes,
    golden: Option<GoldenInit>,
}

impl NonContextInit {
    pub(crate) unsafe fn request(pci: *mut c_void, chip: ChipId, with_golden: bool) -> Result<Self, i32> {
        unsafe {
            let data = FirmwareBytes::request(pci, gp10x_firmware_file!(chip, "gr/sw_nonctx"))?;
            let (rows, remainder) = data.bytes().as_chunks::<8>();
            if rows.is_empty() || rows.len() > 4096 || !remainder.is_empty() {
                return Err(-22);
            }
            for row in rows {
                let address = u32::from_le_bytes([row[0], row[1], row[2], row[3]]);
                if !(0x400000..0x420000).contains(&address) || address & 3 != 0 {
                    return Err(-22);
                }
            }
            let golden = with_golden.then(|| GoldenInit::request(pci, chip)).transpose()?;
            Ok(Self {
                chip,
                registers: data,
                golden,
            })
        }
    }

    pub(crate) fn initialize_context(
        &self,
        guard: &mut LockedGpuRegisters,
        buffer_base: u64,
    ) -> Result<(), i32> {
        self.golden.as_ref().ok_or(-22)?.program(guard, buffer_base)
    }

    /// Run under the GPU register lock immediately after resetting GR. The
    /// caller owns cleanup and ensures no FIFO channels can address GR.
    #[inline(never)]
    pub(crate) fn initialize(
        &self,
        guard: &mut LockedGpuRegisters,
    ) -> Result<(GrFloorsweeping, usize), i32> {
        let fifo_access = guard.read(FIFO_ACCESS)?;
        guard.write(FIFO_ACCESS, fifo_access & !FIFO_ACCESS_ENABLE)?;
        let result = self.program(guard);
        if result.is_err() {
            guard.write(FIFO_ACCESS, fifo_access)?;
        }
        result
    }

    fn program(&self, guard: &mut LockedGpuRegisters) -> Result<(GrFloorsweeping, usize), i32> {
        let fb_mmu = guard.read(HUB_MMU_CONTROL)?;
        guard.write(GPC_MMU_CONTROL, fb_mmu & 0xf000_1fff)?;
        guard.write(0x418890, 0)?;
        guard.write(0x418894, 0)?;
        for (hub, gpc) in [
            (0x100cc8, 0x4188b4),
            (0x100ccc, 0x4188b8),
            (0x100cc4, 0x4188b0),
        ] {
            let value = guard.read(hub)?;
            guard.write(gpc, value)?;
        }

        let (rows, _) = self.registers.bytes().as_chunks::<8>();
        for row in rows {
            let address = u32::from_le_bytes([row[0], row[1], row[2], row[3]]);
            let value = u32::from_le_bytes([row[4], row[5], row[6], row[7]]);
            guard.write(address, value)?;
        }

        let mut clock = LinuxClock;
        let start = clock.monotonic_ns();
        loop {
            let activity = guard.read(GR_ACTIVITY)?;
            let status = super::gp107_firmware::read_pri_status(guard, GR_STATUS)?;
            if status & 1 == 0 {
                break;
            }
            let elapsed = clock.monotonic_ns().wrapping_sub(start);
            if elapsed >= 2_000_000_000 {
                unsafe { nv_rs_bringup_note(guard.pci_token(), NOTE_GR_WAIT_ACTIVITY, activity) };
                note_graphics_stall(
                    guard,
                    WAIT_SITE_NONCTX,
                    GR_STATUS,
                    1,
                    status,
                    (elapsed / 1_000_000) as u32,
                );
                return Err(-110);
            }
            unsafe { nv_rs_os_schedule_tick() };
        }
        let topology = Topology::read(guard, self.chip)?;
        topology.program_raster(guard)?;
        guard.write(FIFO_ACCESS, FIFO_ACCESS_ENABLE)?;
        topology.initialize_exceptions(guard)?;
        unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_004d, rows.len() as u32) };
        Ok((topology.floorsweeping(), gp10x_gr_buffers::golden_bytes(topology.attr_bytes())))
    }
}

const MAX_GPCS: usize = 6;
const MAX_PPCS: usize = 3;
const MAX_TPCS_PER_GPC: u32 = 5;
const MAX_TPCS: usize = MAX_GPCS * MAX_TPCS_PER_GPC as usize;
// Reserve before GR initialization using the largest topology the reader accepts.
const fn maximum_golden_bytes(chip: ChipGr) -> usize {
    gp10x_gr_buffers::golden_bytes(gp10x_gr_buffers::attribute_bytes(
        chip.alpha_max, chip.gfxp, chip.gpc_nr, chip.ppc_nr as u32,
        chip.gpc_nr * chip.tpc_nr, chip.tpc_nr,
    ))
}
pub(crate) const GOLDEN_BUFFER_BYTES: usize = maximum_golden_bytes(GP102_GR);
const _: () = assert!(maximum_golden_bytes(GP107_GR) <= GOLDEN_BUFFER_BYTES);
const _: () = assert!(maximum_golden_bytes(GP104_GR) <= GOLDEN_BUFFER_BYTES);
const IDLE_TIMEOUT: u32 = 0x404154;

struct GoldenInit {
    chip: ChipId,
    context: FirmwareBytes,
    bundles: FirmwareBytes,
    methods: FirmwareBytes,
}

impl GoldenInit {
    unsafe fn request(pci: *mut c_void, chip: ChipId) -> Result<Self, i32> {
        unsafe {
            let context = FirmwareBytes::request(pci, gp10x_firmware_file!(chip, "gr/sw_ctx"))?;
            let bundles = FirmwareBytes::request(pci, gp10x_firmware_file!(chip, "gr/sw_bundle_init"))?;
            let methods = FirmwareBytes::request(pci, gp10x_firmware_file!(chip, "gr/sw_method_init"))?;
            let (registers, remainder) = context.bytes().as_chunks::<12>();
            if registers.is_empty() || registers.len() > 4096 || !remainder.is_empty() {
                return Err(-22);
            }
            for record in registers {
                let address = word(&record[..4]);
                if !(0x400000..0x420000).contains(&address)
                    || address & 3 != 0
                    || word(&record[4..8]) != 0
                {
                    return Err(-22);
                }
            }
            let (bundles_rows, remainder) = bundles.bytes().as_chunks::<8>();
            if bundles_rows.is_empty()
                || bundles_rows.len() > 4096
                || !remainder.is_empty()
                || bundles_rows
                    .iter()
                    .any(|record| word(&record[..4]) >= 0x20000)
            {
                return Err(-22);
            }
            let (method_rows, remainder) = methods.bytes().as_chunks::<8>();
            if method_rows.is_empty()
                || method_rows.len() > 4096
                || !remainder.is_empty()
                || method_rows.iter().any(|record| {
                    let address = word(&record[..4]);
                    address & 0xf000_0000 != 0
                        || !matches!(address as u16, 0x902d | 0xc197 | 0xc1c0)
                })
            {
                return Err(-22);
            }
            Ok(Self {
                chip,
                context,
                bundles,
                methods,
            })
        }
    }

    #[inline(never)]
    fn program(&self, guard: &mut LockedGpuRegisters, buffer_base: u64) -> Result<(), i32> {
        let topology = Topology::read(guard, self.chip)?;
        let (records, _) = self.context.bytes().as_chunks::<12>();
        for record in records {
            guard.write(word(&record[..4]), word(&record[8..]))?;
        }
        wait_graphics(guard, GR_STATUS, 1, WAIT_SITE_CONTEXT)?;
        let saved_timeout = guard.read(IDLE_TIMEOUT)?;
        guard.write(IDLE_TIMEOUT, 0)?;
        let setup = topology
            .program_context_buffers(guard, buffer_base)
            .and_then(|()| topology.program_context_topology(guard))
            .and_then(|()| wait_graphics(guard, GR_STATUS, 1, WAIT_SITE_BUFFERS))
            .and_then(|()| self.program_bundles(guard));
        let timeout_restore = guard.write(IDLE_TIMEOUT, saved_timeout);
        timeout_restore.and(setup)?;

        let (records, _) = self.methods.bytes().as_chunks::<8>();
        let mut previous = None;
        for record in records {
            let data = word(&record[4..]);
            if previous != Some(data) {
                guard.write(0x40448c, data)?;
                previous = Some(data);
            }
            guard.write(0x404488, 0x8000_0000 | word(&record[..4]))?;
        }
        let value = guard.read(0x419a3c)?;
        guard.write(0x419a3c, value & !0x14)?;
        if chip_gr(self.chip).r408840 {
            let value = guard.read(0x408840)?;
            guard.write(0x408840, value & !3)?;
        }
        wait_graphics(guard, GR_STATUS, 1, WAIT_SITE_METHODS)?;

        let pipe_count = topology.num_tpc_per_gpc()[0];
        if guard.read(0x406028)? != pipe_count
            || guard.read(0x408004)? != (buffer_base >> 8) as u32
            || guard.read(0x408008)? != 0x8000_0030
        {
            return Err(-5);
        }
        unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_00bd, records.len() as u32) };
        Ok(())
    }

    #[inline(never)]
    fn program_bundles(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        guard.write(0x400208, 0x8000_0000)?;
        let pci = guard.pci_token();
        let result = (|| {
            let (records, _) = self.bundles.bytes().as_chunks::<8>();
            unsafe { nv_rs_bringup_note(pci, NOTE_GR_BUNDLE_COUNT, records.len() as u32) };
            let mut previous = None;
            for (index, record) in records.iter().enumerate() {
                let address = word(&record[..4]);
                let data = word(&record[4..]);
                if previous != Some(data) {
                    guard.write(0x400204, data)?;
                    previous = Some(data);
                }
                if address as u16 == 0xe100 {
                    // Name the record whose idle wait stalls a signed-runtime
                    // bring-up (index and full address, not just the low half
                    // the gate matches on) and sample the two words before it is
                    // queued. The legacy pre-GO_IDLE record waits at this same
                    // record and finds GR already busy, so the signed-runtime
                    // state has to be read at the same point to be comparable.
                    let status = guard.read(GR_STATUS).unwrap_or(u32::MAX);
                    let activity = guard.read(GR_ACTIVITY).unwrap_or(u32::MAX);
                    unsafe {
                        nv_rs_bringup_note(pci, NOTE_GR_BUNDLE_HEAD_INDEX, index as u32);
                        nv_rs_bringup_note(pci, NOTE_GR_BUNDLE_HEAD_ADDRESS, address);
                        nv_rs_bringup_note(pci, NOTE_GR_BUNDLE_HEAD_STATUS, status);
                        nv_rs_bringup_note(pci, NOTE_GR_BUNDLE_HEAD_ACTIVITY, activity);
                    }
                    if index == 0x11 && address == 0x1e100 && data == 1 {
                        note_gr_unit_status(guard, NOTE_GR_UNITS_BEFORE_GO_IDLE);
                    }
                }
                guard.write(0x400200, address)?;
                if address as u16 == 0xe100 {
                    wait_graphics(guard, GR_STATUS, 1, WAIT_SITE_BUNDLE_HEAD)?;
                }
                wait_graphics(guard, GR_ACTIVITY, 4, WAIT_SITE_BUNDLE_RECORD)?;
            }
            Ok(())
        })();
        guard.write(0x400208, 0).and(result)
    }
}

fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Records the words that decide whether the front end can drain, at the moment
/// a graphics idle wait gives up. It is best effort: an unreadable word is
/// logged as `0xffffffff` and marked in the unusable mask, and the value the
/// caller returns never changes.
#[inline(never)]
fn note_graphics_stall(
    guard: &mut LockedGpuRegisters,
    site: u32,
    waited: u32,
    busy: u32,
    last: u32,
    elapsed_ms: u32,
) {
    let pci = guard.pci_token();
    let mut unusable = 0u32;
    for (index, address) in GR_STALL_DUMP.iter().enumerate() {
        let value = guard.read(*address).unwrap_or(u32::MAX);
        // The reject rule `read_pri_status` applies to a waited word.
        if value == u32::MAX || value & 0xfff0_0000 == 0xbad0_0000 {
            unusable |= 1 << index;
        }
        unsafe { nv_rs_bringup_note(pci, NOTE_GR_STALL_DUMP + index as u32, value) };
    }
    unsafe {
        nv_rs_bringup_note(pci, NOTE_GR_WAIT_SITE, site);
        nv_rs_bringup_note(pci, NOTE_GR_WAIT_REGISTER, waited);
        nv_rs_bringup_note(pci, NOTE_GR_WAIT_BUSY, busy);
        nv_rs_bringup_note(pci, NOTE_GR_WAIT_LAST, last);
        nv_rs_bringup_note(pci, NOTE_GR_WAIT_ELAPSED_MS, elapsed_ms);
        nv_rs_bringup_note(pci, NOTE_GR_WAIT_STATE_UNUSABLE, unusable);
    }
}

/// Watches the two words that decide whether a GR wait can ever drain on the signed
/// GP104 path: the FECS host-interrupt pending word and the PGRAPH FIFO access word.
/// The tree samples the pending word only once, before golden init, and has no GR
/// interrupt handler, so an interrupt raised later would go unserviced and leave FIFO
/// access cleared (nvdriver#554). Servicing is rate limited to 1 ms so a 2 s wait
/// cannot flood the log.
struct FecsWatch {
    pending_first: u32,
    fifo_lost: u32,
    services: u32,
    last_pending: u32,
    last_fifo: u32,
    next_service_ns: u64,
}

impl FecsWatch {
    fn new(now_ns: u64) -> Self {
        Self {
            pending_first: 0,
            fifo_lost: 0,
            services: 0,
            last_pending: 0,
            last_fifo: u32::MAX,
            next_service_ns: now_ns,
        }
    }

    fn poll(&mut self, guard: &mut LockedGpuRegisters, now_ns: u64) {
        self.last_pending = guard.read(FECS_HOST_PENDING).unwrap_or(u32::MAX);
        self.last_fifo = guard.read(FIFO_ACCESS).unwrap_or(u32::MAX);
        if self.last_pending != 0 && self.pending_first == 0 {
            self.pending_first = self.last_pending;
            unsafe {
                nv_rs_bringup_note(guard.pci_token(), NOTE_FECS_PENDING_FIRST, self.pending_first)
            };
        }
        if self.last_fifo & FIFO_ACCESS_ENABLE != FIFO_ACCESS_ENABLE && self.fifo_lost == 0 {
            self.fifo_lost = 1;
            unsafe { nv_rs_bringup_note(guard.pci_token(), NOTE_FIFO_ACCESS_LOST, self.last_fifo) };
        }
        if now_ns >= self.next_service_ns {
            self.next_service_ns = now_ns.saturating_add(1_000_000);
            if let Ok(Some((pending, code))) =
                super::gp107_firmware::service_fecs_host_interrupt(guard)
            {
                self.services = self.services.saturating_add(1);
                if self.services == 1 {
                    unsafe {
                        nv_rs_bringup_note(guard.pci_token(), 0x4c47_0224, code);
                        nv_rs_bringup_note(guard.pci_token(), 0x4c47_0225, pending);
                    }
                }
            }
        }
    }

    fn report(&self, guard: &mut LockedGpuRegisters) {
        let pci = guard.pci_token();
        unsafe {
            nv_rs_bringup_note(pci, NOTE_FECS_PENDING_FIRST, self.pending_first);
            nv_rs_bringup_note(pci, NOTE_FIFO_ACCESS_LOST, self.fifo_lost);
            nv_rs_bringup_note(pci, NOTE_FECS_SERVICE_COUNT, self.services);
            nv_rs_bringup_note(pci, NOTE_FECS_PENDING_AT_TIMEOUT, self.last_pending);
            nv_rs_bringup_note(pci, NOTE_FIFO_ACCESS_AT_TIMEOUT, self.last_fifo);
        }
    }
}

/// Read-only GPC_STATUS and ROP_STATUS. An unreadable word is logged as
/// `0xffffffff` and left out of the validity mask.
fn note_gr_unit_status(guard: &mut LockedGpuRegisters, base: u32) {
    let pci = guard.pci_token();
    let mut valid = 0u32;
    for (index, address) in [0x400604u32, 0x400608].into_iter().enumerate() {
        match guard.read(address) {
            Ok(word) => {
                valid |= 1 << index;
                unsafe { nv_rs_bringup_note(pci, base + 1 + index as u32, word) };
            }
            Err(_) => unsafe { nv_rs_bringup_note(pci, base + 1 + index as u32, u32::MAX) },
        }
    }
    unsafe { nv_rs_bringup_note(pci, base, valid) };
}

/// Waits for `busy` bits of `status` to clear. A timeout is reported twice: the
/// note names the site, the waited register and mask, the last word read and the
/// elapsed time, and [`note_graphics_stall`] adds the engine state. A word the
/// MMIO path rejects is noted as well, so a dead read is not mistaken for a slow
/// engine.
#[inline(never)]
fn wait_graphics(
    guard: &mut LockedGpuRegisters,
    status: u32,
    busy: u32,
    site: u32,
) -> Result<(), i32> {
    let mut clock = LinuxClock;
    let start = clock.monotonic_ns();
    let mut last = u32::MAX;
    let mut watch = FecsWatch::new(start);
    loop {
        match super::gp107_firmware::read_pri_status(guard, status) {
            Ok(value) => {
                if value & busy == 0 {
                    return Ok(());
                }
                last = value;
            }
            Err(error) => {
                unsafe {
                    nv_rs_bringup_note(
                        guard.pci_token(),
                        NOTE_GR_WAIT_REJECTED,
                        error.unsigned_abs(),
                    )
                };
                return Err(error);
            }
        }
        let elapsed = clock.monotonic_ns().wrapping_sub(start);
        watch.poll(guard, elapsed);
        if elapsed >= 2_000_000_000 {
            watch.report(guard);
            note_gr_unit_status(guard, NOTE_GR_UNITS_AT_TIMEOUT);
            note_graphics_stall(guard, site, status, busy, last, (elapsed / 1_000_000) as u32);
            return Err(-110);
        }
        unsafe { nv_rs_os_schedule_tick() };
    }
}

fn gpc_register(gpc: usize, offset: u32) -> u32 {
    0x500000 + gpc as u32 * 0x8000 + offset
}

fn set_bits(guard: &mut LockedGpuRegisters, register: u32, bits: u32) -> Result<(), i32> {
    let value = super::gp107_firmware::read_pri_status(guard, register)?;
    guard.write(register, value | bits)
}

/// Compact (~30 bytes) so it moves in registers: the kernel build forbids GOT-called memcpy/memset.
#[derive(Clone, Copy)]
struct Topology {
    chip: ChipId,
    gpcs: u8,
    tpcs: [u8; MAX_GPCS],
    ppc_masks: [[u8; MAX_PPCS]; MAX_GPCS],
    rops: u8, // gm200_gr_rops: 0x12006c (Nouveau rop_nr for GP10x)
    tpc_total: u8,
    tpc_max: u8,
    ppc_tpc_min: u8,
    ppc_tpc_max: u8,
    row_offset: u8,
}

impl Topology {
    /// gf100_gr_oneinit: GPC/TPC/PPC discovery from hardware, then the screen tile map.
    fn read(guard: &mut LockedGpuRegisters, id: ChipId) -> Result<Self, i32> {
        let chip = chip_gr(id);
        let gpc_config = guard.read(0x409604)?;
        let rop_config = guard.read(0x12006c)?;
        let gpcs = (gpc_config & 0x1f) as usize;
        let rops = rop_config & 0xff;
        let pci = guard.pci_token();
        unsafe {
            nv_rs_bringup_note(pci, 0x4c47_00b0, gpc_config);
            nv_rs_bringup_note(pci, 0x4c47_00b1, rop_config);
        }
        if !(1..=(chip.gpc_nr as usize).min(MAX_GPCS)).contains(&gpcs) || !(1..=15).contains(&rops) {
            return Err(-19);
        }
        let mut t = Self {
            chip: id,
            gpcs: gpcs as u8, tpcs: [0; MAX_GPCS], ppc_masks: [[0; MAX_PPCS]; MAX_GPCS], rops: rops as u8,
            tpc_total: 0, tpc_max: 0, ppc_tpc_min: 0, ppc_tpc_max: 0, row_offset: 1,
        };
        for gpc in 0..gpcs {
            let tpc_config = guard.read(gpc_register(gpc, 0x2608))?;
            unsafe { nv_rs_bringup_note(pci, 0x4c47_00f0 + gpc as u32, tpc_config) };
            let tpcs = tpc_config & 0xff;
            if !(1..=chip.tpc_nr.min(MAX_TPCS_PER_GPC)).contains(&tpcs) {
                return Err(-19);
            }
            t.tpcs[gpc] = tpcs as u8;
            t.tpc_total += tpcs as u8;
            t.tpc_max = t.tpc_max.max(tpcs as u8);
            for ppc in 0..chip.ppc_nr {
                let mask = guard.read(gpc_register(gpc, 0x0c30 + ppc as u32 * 4))? & 0xff;
                if mask == 0 {
                    continue;
                }
                let n = mask.count_ones() as u8;
                t.ppc_masks[gpc][ppc] = mask as u8;
                if t.ppc_tpc_min == 0 || t.ppc_tpc_min > n {
                    t.ppc_tpc_min = n;
                }
                t.ppc_tpc_max = t.ppc_tpc_max.max(n);
            }
            if t.tpc_mask(gpc).count_ones() != tpcs {
                return Err(-19);
            }
        }
        if t.tpc_total as usize > MAX_TPCS || t.tpc_total > 30 {
            return Err(-19);
        }
        t.row_offset = match t.tpc_total {
            15 => 6, 14 => 5, 13 => 2, 11 => 7, 10 => 6, 7 | 5 => 1, 3 => 2, 2 | 1 => 1,
            n => [3u8, 5, 7, 11, 13, 17, 19, 23, 29].iter().copied().find(|p| n % p != 0).unwrap_or(3),
        };
        t.tiles()?; // validate once
        Ok(t)
    }

    fn tpc_mask(&self, gpc: usize) -> u32 {
        self.ppc_masks[gpc].iter().fold(0u32, |a, &m| a | u32::from(m))
    }

    fn ppc_tpcs(&self, gpc: usize, ppc: usize) -> u32 {
        u32::from(self.ppc_masks[gpc][ppc]).count_ones()
    }

    /// gf100_gr_oneinit_tiles (the gm200 hard-coded maps cover 2/8, 4/16, 6/24 only, not our boards).
    #[inline(never)]
    fn tiles(&self) -> Result<[u8; 32], i32> {
        let gpcs = self.gpcs as usize;
        let total = self.tpc_total as usize;
        let mut tile = [0xffu8; 32];
        let mut map = [0usize; MAX_GPCS];
        for (i, m) in map.iter_mut().enumerate().take(gpcs) {
            *m = i;
        }
        let mut sorted = false;
        while !sorted {
            sorted = true;
            for i in 0..gpcs.saturating_sub(1) {
                if self.tpcs[map[i + 1]] > self.tpcs[map[i]] {
                    map.swap(i, i + 1);
                    sorted = false;
                }
            }
        }
        let gpc_nr = gpcs as i32;
        let tpc_max = i32::from(self.tpc_max);
        let mul = if (gpc_nr * tpc_max) & 1 != 0 { 2 } else { 1 };
        let denom = gpc_nr * tpc_max * mul;
        let mut frac = [0i32; MAX_GPCS];
        let mut run = [0i32; MAX_GPCS];
        for i in 0..gpcs {
            frac[i] = i32::from(self.tpcs[map[i]]) * gpc_nr * mul;
            run[i] = frac[i] + i as i32 * tpc_max * mul - denom / 2;
        }
        let mut i = 0usize;
        let mut rounds = 0u32;
        while i < total {
            rounds += 1;
            if rounds > 4096 {
                return Err(-22); // never spin in the kernel
            }
            for j in 0..gpcs {
                if run[j] * 2 >= denom && i < total {
                    tile[i] = map[j] as u8;
                    i += 1;
                    run[j] += frac[j] - denom;
                } else {
                    run[j] += frac[j];
                }
            }
        }
        Ok(tile)
    }

    fn num_tpc_per_gpc(&self) -> [u32; 4] {
        let mut out = [0u32; 4];
        for gpc in 0..self.gpcs as usize {
            out[gpc / 8] |= u32::from(self.tpcs[gpc]) << ((gpc % 8) * 4);
        }
        out
    }

    fn floorsweeping(&self) -> GrFloorsweeping {
        let mut tpc_masks = [0; 8];
        for (gpc, dst) in tpc_masks.iter_mut().enumerate().take(self.gpcs as usize) {
            *dst = core::hint::black_box(self.tpc_mask(gpc));
        }
        GrFloorsweeping { gpc_mask: (1 << self.gpcs) - 1, tpc_masks }
    }

    /// gf100_gr_init: vsc stream master, zcull (gf100_gr_init_zcull), active LTCs, ROP FBPs, SWDX PES mask.
    #[inline(never)]
    fn program_raster(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        guard.write(gpc_register(0, 0x3018), 1)?;
        let total = u32::from(self.tpc_total);
        let tile = self.tiles()?;
        let zcull_limit = 0x0080_0000u32.div_ceil(total);
        let mut bank = [0u32; MAX_GPCS];
        for reg in 0..8u32 { // gf117_gr_init_zcull: ALIGN(tpc_total, 64) / 8 registers
            let mut data = 0;
            for j in 0..8u32 {
                let i = (reg * 8 + j) as usize;
                if i >= total as usize {
                    break;
                }
                let gpc = tile[i] as usize;
                data |= bank[gpc] << (j * 4);
                bank[gpc] += 1;
            }
            guard.write(0x418980 + reg * 4, data)?;
        }
        let mut pes = 0;
        for gpc in 0..self.gpcs as usize {
            guard.write(gpc_register(gpc, 0x914), (u32::from(self.row_offset) << 8) | u32::from(self.tpcs[gpc]))?;
            guard.write(gpc_register(gpc, 0x910), 0x0004_0000 | total)?;
            guard.write(gpc_register(gpc, 0x918), zcull_limit)?;
            pes |= (guard.read(gpc_register(gpc, 0xc50))? & 0xf) << (4 * gpc);
        }
        guard.write(0x41bfd4, zcull_limit)?;
        for (source, target) in [(0x100800, 0x4188ac), (0x100804, 0x41833c)] {
            let value = guard.read(source)?;
            guard.write(target, value)?;
        }
        for register in [0x408850, 0x408958] {
            let value = guard.read(register)?;
            guard.write(register, (value & !0xf) | u32::from(self.rops & 0xf))?;
        }
        guard.write(0x4181d0, pes)?;
        unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_006d, u32::from(self.gpcs) | total << 8) };
        Ok(())
    }

    /// gp102_grctx_generate_attrib_cb_size
    fn attr_bytes(&self) -> u32 {
        let c = chip_gr(self.chip);
        gp10x_gr_buffers::attribute_bytes(
            c.alpha_max, c.gfxp, u32::from(self.gpcs), c.ppc_nr as u32,
            u32::from(self.tpc_total), u32::from(self.ppc_tpc_max),
        )
    }

    /// pagepool + bundle (gm107) + attrib_cb (gp100) + attrib (gp102) + unkn (gk104).
    #[inline(never)]
    fn program_context_buffers(&self, guard: &mut LockedGpuRegisters, base: u64) -> Result<(), i32> {
        let c = chip_gr(self.chip);
        let attr_bytes = self.attr_bytes();
        let attr_offset = BUNDLE_BYTES + PAGEPOOL_BYTES;
        if base & 0xfff != 0 || (attr_offset + attr_bytes) as usize > GOLDEN_BUFFER_BYTES {
            return Err(-22);
        }
        let bundle = (base >> 8) as u32;
        let pagepool = ((base + u64::from(BUNDLE_BYTES)) >> 8) as u32;
        let attr = ((base + u64::from(attr_offset)) >> 12) as u32;
        let state_limit = 0x180u32.min(BUNDLE_BYTES / 0x20);
        for (register, value) in [
            (0x40800c, pagepool), (0x408010, 0x8007_d800),
            (0x419004, pagepool), (0x419008, 0),
            (0x408004, bundle), (0x408008, 0x8000_0000 | BUNDLE_BYTES >> 8),
            (0x418e24, bundle), (0x418e28, 0x8000_0000 | BUNDLE_BYTES >> 8),
            (0x4064c8, state_limit << 16 | c.token_limit), (0x418810, 0x8000_0000 | attr),
            (0x419848, 0x1000_0000 | attr), (0x419c2c, 0x1000_0000 | attr),
            (0x419b00, attr), (0x419b04, 0x8000_0000 | attr_bytes >> 7),
            (0x405830, c.beta), (0x40585c, c.alpha),
            (0x4064c4, (c.alpha / 4) << 16 | 0xffff),
        ] {
            guard.write(register, value)?;
        }
        let bs = c.beta * u32::from(self.ppc_tpc_max);
        let gs = c.gfxp * u32::from(self.ppc_tpc_max);
        let mut ao = 0u32;
        let mut bo = c.alpha_max * u32::from(self.tpc_total);
        let mut n = 0u32;
        for gpc in 0..self.gpcs as usize {
            for ppc in 0..c.ppc_nr {
                let slot = n;
                n += 1;
                if self.ppc_masks[gpc][ppc] == 0 {
                    continue;
                }
                let o = gpc_register(gpc, 0x3000 + ppc as u32 * 0x200);
                let p = gpc_register(gpc, 0xc44 + ppc as u32 * 4);
                guard.write(o + 0xc0, gs)?;
                guard.write(p, bs)?;
                guard.write(o + 0xf4, bo)?;
                guard.write(o + 0xf0, bs)?;
                bo += gs;
                guard.write(o + 0xe4, c.alpha * self.ppc_tpcs(gpc, ppc))?;
                guard.write(o + 0xf8, ao)?;
                ao += c.alpha_max * self.ppc_tpcs(gpc, ppc);
                guard.write(0x418ea0 + slot * 4, bs)?;
            }
        }
        guard.write(0x4181e4, 0x100)?;
        guard.write(0x41befc, 0x100)?;
        for (register, bits) in [
            (0x418c6c, 1),
            (0x41980c, 0x10),
            (0x41be08, 4),
            (0x4064c0, 0x8000_0000),
            (0x405800, 0x0800_0000),
            (0x419c00, 8),
        ] {
            set_bits(guard, register, bits)?;
        }
        Ok(())
    }

    /// gf100_grctx_generate_floorsweep with gm107 sm_id, gf117 rop_mapping, gm200 dist_skip_table / r406500 /
    /// tpc_mask, gk104 gpc_tpc_nr, gp100 smid_config.
    #[inline(never)]
    fn program_context_topology(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        let c = chip_gr(self.chip);
        let mut dist = [0u32; MAX_TPCS / 4 + 1];
        let mut gpc_ids = [0u32; 16];
        let mut sm = 0u32;
        for tpc in 0..u32::from(self.tpc_max) {
            for gpc in 0..self.gpcs as usize {
                if tpc >= u32::from(self.tpcs[gpc]) {
                    continue;
                }
                let tpc_base = gpc_register(gpc, 0x4000 + tpc * 0x800);
                guard.write(tpc_base + 0x698, sm)?;
                guard.write(gpc_register(gpc, 0xc10 + tpc * 4), sm)?;
                guard.write(tpc_base + 0x088, sm)?;
                dist[(sm / 4) as usize] |= ((gpc as u32) << 4 | tpc) << (8 * (sm % 4));
                let slot = gpc + (c.gpc_nr * (tpc / 4)) as usize;
                if slot >= gpc_ids.len() {
                    return Err(-19);
                }
                gpc_ids[slot] |= sm << (8 * (tpc % 4));
                sm += 1;
            }
        }
        let counts = self.num_tpc_per_gpc();
        for index in 0..4u32 {
            guard.write(0x405870 + index * 4, counts[index as usize])?;
            guard.write(0x406028 + index * 4, counts[index as usize])?;
        }
        self.program_tile_mapping(guard)?;
        // gm200_grctx_generate_dist_skip_table
        let mut skip = [0u8; 32];
        for gpc in 0..self.gpcs as usize {
            for ppc in 0..c.ppc_nr {
                let mask = u32::from(self.ppc_masks[gpc][ppc]);
                let mut kept = mask;
                let mut n = self.ppc_tpcs(gpc, ppc);
                while n > u32::from(self.ppc_tpc_min) {
                    kept &= kept.wrapping_sub(1);
                    n -= 1;
                }
                skip[gpc] |= ((kept ^ mask) & 0xff) as u8;
            }
        }
        for index in 0..8usize {
            let word = u32::from_le_bytes([skip[index * 4], skip[index * 4 + 1], skip[index * 4 + 2], skip[index * 4 + 3]]);
            guard.write(0x4064d0 + index as u32 * 4, word)?;
        }
        guard.write(0x406500, 0)?;
        guard.write(0x405b00, u32::from(self.tpc_total) << 8 | u32::from(self.gpcs))?;
        let mut tpc_mask = 0u32;
        for gpc in 0..self.gpcs as usize {
            tpc_mask |= ((1u32 << self.tpcs[gpc]) - 1) << (gpc as u32 * c.tpc_nr);
        }
        guard.write(0x4041c4, tpc_mask)?;
        for index in 0..u32::from(self.tpc_total).div_ceil(4) {
            guard.write(0x405b60 + index * 4, dist[index as usize])?;
        }
        for (index, &value) in gpc_ids.iter().enumerate() {
            guard.write(0x405ba0 + index as u32 * 4, value)?;
        }
        Ok(())
    }

    /// gf117_grctx_generate_rop_mapping
    #[inline(never)]
    fn program_tile_mapping(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        let tpcs = u32::from(self.tpc_total);
        let tile = self.tiles()?;
        let mut packed = [0u32; 6];
        for (index, &gpc) in tile.iter().enumerate() {
            packed[index / 6] |= u32::from(gpc & 7) << ((index % 6) * 5);
        }
        let shift = tpcs.leading_zeros() - (u32::BITS - 5);
        let normalized = tpcs << shift;
        let mod_first = (32 % normalized) << 24;
        let mut mod_other = 0;
        for index in 0..6 {
            mod_other |= ((1 << (index + 6)) % normalized) << (index * 5);
        }
        let tile_config = tpcs << 8 | u32::from(self.row_offset);
        guard.write(0x418bb8, tile_config)?;
        guard.write(
            0x41bfd0,
            tile_config | normalized << 16 | shift << 21 | mod_first,
        )?;
        guard.write(0x41bfe4, mod_other)?;
        guard.write(0x4078bc, tile_config)?;
        for (index, value) in packed.into_iter().enumerate() {
            for register in [0x418b08, 0x41bf00, 0x40780c] {
                guard.write(register + index as u32 * 4, value)?;
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn initialize_exceptions(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        for (register, value) in [
            (0x400100, u32::MAX),
            (0x40013c, u32::MAX),
            (0x400124, 2),
            (0x409c24, 0x000e_0002),
            (0x405848, 0xc000_0000),
        ] {
            guard.write(register, value)?;
        }
        set_bits(guard, 0x40584c, 1)?;

        for register in [0x404000, 0x404600, 0x408030, 0x406018, 0x404490] {
            guard.write(register, 0xc000_0000)?;
        }
        guard.write(0x407020, 0x4000_0000)?;
        guard.write(0x405840, 0xc000_0000)?;
        guard.write(0x405844, 0x00ff_ffff)?;
        set_bits(guard, 0x419cc0, 8)?;
        for gpc in 0..self.gpcs as usize {
            for tpc in 0..u32::from(self.tpcs[gpc]) {
                guard.write(gpc_register(gpc, 0x448c + tpc * 0x800), 0xc000_0000)?;
            }
        }
        // gk104 init_ppc_exceptions: every present PPC
        for gpc in 0..self.gpcs as usize {
            for ppc in 0..chip_gr(self.chip).ppc_nr {
                if self.ppc_masks[gpc][ppc] != 0 {
                    guard.write(gpc_register(gpc, 0x3038 + ppc as u32 * 0x200), 0xc000_0000)?;
                }
            }
        }
        for gpc in 0..self.gpcs as usize {
            for offset in [0x420, 0x900, 0x1028, 0x824] {
                guard.write(gpc_register(gpc, offset), 0xc000_0000)?;
            }
            for tpc in 0..u32::from(self.tpcs[gpc]) {
                let base = gpc_register(gpc, 0x4000 + tpc * 0x800);
                for (offset, value) in [
                    (0x508, u32::MAX),
                    (0x50c, u32::MAX),
                    (0x224, 0xc000_0000),
                    (0x084, 0xc000_0000),
                    (0x430, 0xc000_0000),
                    (0x644, 0x00df_fffe),
                    (0x64c, 0x105),
                ] {
                    guard.write(base + offset, value)?;
                }
            }
            guard.write(gpc_register(gpc, 0x2c90), u32::MAX)?;
            guard.write(gpc_register(gpc, 0x2c94), u32::MAX)?;
        }
        for rop in 0..u32::from(self.rops) {
            let base = 0x410000 + rop * 0x400;
            guard.write(base + 0x144, 0x4000_0000)?;
            guard.write(base + 0x070, 0x4000_0000)?;
            guard.write(base + 0x204, u32::MAX)?;
            guard.write(base + 0x208, u32::MAX)?;
        }
        for register in [0x400108, 0x400138, 0x400118, 0x400130, 0x40011c, 0x400134] {
            guard.write(register, u32::MAX)?;
        }
        Ok(())
    }
}
