//! GV100 Cold-POST / VBIOS Devinit on PMU (`_nv031121rm`, `_nv037435rm`,
//! `_nv000287rm`, `_nv000288rm`, `_nv000286rm`).
//!
//! When a Tesla V100 is cold-reset (for example via PCIe FLR on VFIO attach),
//! bit 1 of `NV_PGC6_SCI_SW_INTR0_STATUS_CURR` (`0x2240c`) is clear and
//! HBM2/LTC/CE are un-posted (`0x100ce0 == 0`, `0x104028 == 0xbadf3000`).
//! Stock 580.178.04 parses the VBIOS BIT Falcon Data Table (`app_id = 4`,
//! `target_id = 1`, PMU), packs the signed Devinit HS IMEM + DMEM/tables/scripts
//! into two <64 KiB DMA buffers, and runs them on the PMU Falcon via
//! `_nv052043rm` (`acr_unload::launch_hs`, `image_type = 0xb`).
use super::{acr_load::PMU_BASE, bus_stage, nvdec_hs_run as flcn, registers::RegisterIo};
use nv_rs_abi::NvStatus;

/// Register polled by GP104 `_nv031120rm(gpu, 2)` and GV100 `_nv031121rm(gpu, 2)`.
pub const REG_DEVINIT_COMPLETED: u32 = 0x2_240c;
pub const DEVINIT_COMPLETED_BIT: u32 = 1 << 1;
/// Image type passed to `_nv052043rm` by `_nv000286rm`.
pub const PMU_IMAGE_TYPE_DEVINIT: u32 = 0xb;
/// Maximum DMA buffer size checked by `_nv000288rm` (`< 0x10000`).
pub const MAX_DEVINIT_DMA_BYTES: usize = 0x10000;
/// Minimum PROM prefix covering image 0 + UEFI image 1 + image 2 Devinit ucode.
pub const GV100_DEVINIT_PROM_BYTES: usize = 0x4_0000;

/// PCI device ids of the Pascal boards this crate has a board-Devinit consumer for.
///
/// The same numbers sit on both sides of the ROM-identity check in
/// [`parse_board_devinit`] (the PCIR device word must equal the device the caller is bound
/// to), so they are named once here instead of being repeated as literals in the kernel.
///
/// * `TESLA_P100` (`0x15f8`) - GP100. Its own validated cold sequence
///   (`kernel::pascal_devinit::run_on_legacy_path`) and the opt-in `gp100_cold_post` path.
/// * `TESLA_P4` (`0x1bb3`) - GP104. The board the discrete first-open Devinit path was
///   verified on (`kernel::devinit_bringup::gp104_runtime_vram`).
/// * `P104_100` (`0x1b87`) - GP104, the same die sold headless. A cold sequence and a
///   device-checking ROM parser already existed for it (`pascal_devinit`,
///   `gp104_devinit::run_board_cold_devinit`, `parse_board_devinit`), but the first-open gate
///   did not admit it, so the driver-side Devinit never ran and `LOCAL_MEMORY_RANGE` stayed at
///   the zero a guest reads before POST (guest note `4c470026`).
/// * `GTX_1070` (`0x1b81`) - GP104. The only board allowed to trust an already-populated
///   `LOCAL_MEMORY_RANGE` before Devinit has run.
pub const TESLA_P100: u16 = 0x15f8;
pub const TESLA_P4: u16 = 0x1bb3;
pub const P104_100: u16 = 0x1b87;
pub const GTX_1070: u16 = 0x1b81;

/// Whether the GP104 first-open Devinit path may run for this PCI device.
///
/// Everything else is refused here, before any PMU write, rather than being routed through
/// a sibling sequence. Keep the set equal to the boards the executors understand: this gate
/// admits the cold post in `kernel::devinit_bringup` (driven by the card's own PROM), and
/// `kernel::pascal_devinit::run_on_legacy_path` re-derives the board from the ROM PCIR word
/// before its replay, so a ROM that names another device is still refused there.
pub fn gp104_devinit_admitted(device: u16) -> bool {
    matches!(device, TESLA_P4 | P104_100 | GTX_1070)
}

/// Whether a firmware-initialized `LOCAL_MEMORY_RANGE` may be trusted before Devinit.
///
/// Only the GTX 1070 has been observed to report usable memory from a guest with no driver
/// Devinit behind it. A P104-100 does not: the register reads zero until Devinit has run,
/// and treating that sample as a capacity is what made `read_usable_bytes` return 0 and left
/// CUDA with no ordinal. An unknown board is not posted until proven otherwise.
pub fn gp104_trusts_preset_local_memory_range(device: u16) -> bool {
    device == GTX_1070
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Truncated,
    NoBitHeader,
    NoFalconDataToken,
    NoPmuLookupTable,
    NoDevinitEntry,
    BadUcodeDesc,
    NoAppInterface,
    NoDevinitInterface,
    BufferTooSmall,
    OversizedImage,
    BadRomHeader,
    UnsupportedIfrVersion,
    WrongPciDevice,
}

/// Parsed GV100 VBIOS Devinit HS ucode + tables + scripts (`_nv000287rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevinitImage {
    /// Physical offset in the raw PROM image where `FALCON_UCODE_DESC_V1` payload begins.
    pub ucode_rom_offset: usize,
    pub imem_phys_base: u32,
    pub imem_load_size: u32,
    pub imem_virt_base: u32,
    pub imem_sec_base: u32,
    pub imem_sec_size: u32,
    pub dmem_offset: u32,
    pub dmem_phys_base: u32,
    pub dmem_load_size: u32,
    /// Optional DMEM offset of `DEVINIT_ENGINE_BOOT_STATUS` (`app_id == 3`).
    pub boot_status_dmem_off: Option<u32>,
    /// DMEM destination and physical ROM offset/size of Devinit tables.
    pub tables_dmem_off: u32,
    pub tables_rom_off: usize,
    pub tables_size: u32,
    /// DMEM destination and physical ROM offset/size of Devinit scripts.
    pub scripts_dmem_off: u32,
    pub scripts_rom_off: usize,
    pub scripts_size: u32,
}

/// Sizes and descriptor metadata produced by `_nv000288rm` for `_nv000286rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedDevinit {
    pub code_buf_size: u32,
    pub data_buf_size: u32,
    pub non_sec_code_off: u32,
    pub non_sec_code_size: u32,
    pub sec_code_off: u32,
    pub sec_code_size: u32,
}

/// `_nv031121rm(gpu, 2)`: returns `true` if Devinit POST has already completed.
pub fn is_gpu_posted<I: RegisterIo>(io: &mut I) -> Result<bool, NvStatus> {
    Ok(io.read32(REG_DEVINIT_COMPLETED)? & DEVINIT_COMPLETED_BIT != 0)
}

/// A failed BAR0 read can look like a completed POST if only bit 1 is checked.
pub fn gp104_posted<I: RegisterIo>(io: &mut I) -> Option<bool> {
    let word = io.read32(REG_DEVINIT_COMPLETED).ok()?;
    (word != u32::MAX && word >> 20 != 0xbad).then_some(word & DEVINIT_COMPLETED_BIT != 0)
}

/// GP104 first-open admission. Read the framebuffer geometry only after Devinit
/// has completed, under the same register lock used to start the adapter.
pub fn gp104_posted_vram_bytes<I: RegisterIo>(io: &mut I) -> Option<u64> {
    if !gp104_posted(io)? {
        return None;
    }
    crate::mmu::vram::read_vram_bytes_for_family(super::chip_arch::ArchFamily::Pascal, |reg| {
        io.read32(reg).ok()
    })
}

/// Single-GPU cold path in _nv000283rm before _nv000286rm. The clock
/// constructor has run, and ClockManager+8a0 is still null at this stage.
pub fn gp104_prepare_devinit<I: RegisterIo>(io: &mut I, gpu_4de4: bool) -> Result<(), NvStatus> {
    // GPU+780 (_nv031068rm), then GPU+610 (_nv031273rm) for selector 2.
    io.write32(bus_stage::BUS_INTR_0, 0xe)?;
    io.write32(bus_stage::TIMEOUT_ADDRESS, 0)?;
    let posted = io.read32(REG_DEVINIT_COMPLETED)?;
    io.write32(REG_DEVINIT_COMPLETED, posted & !DEVINIT_COMPLETED_BIT)?;

    // _nv031059rm selects the empty GP104 MC+1b0 and ClockManager+378
    // (_nv020721rm), which invokes ClockManager+380 (_nv020717rm).
    io.write32(0x13_73f0, 1)?;
    io.write32(0x13_7380, 0)?;
    io.write32(0x13_7360, 3)?;
    let divider = io.read32(0x13_7310)?;
    let value = divider & 0xffff_c0c0 | 0x606;
    io.write32(0x13_7310, value)?;
    if divider & (1 << 27) != 0 {
        io.write32(0x13_7310, value & !(1 << 27))?;
    }
    if io.read32(0x2_05e4)? & 1 == 0 || gpu_4de4 {
        io.write32(0xe9f8, 3)?;
    }
    Ok(())
}

/// PMU+310 (`_nv051954rm`) with the GP104 bus, VBIOS and PMU callbacks.
pub fn gp104_preos<I: flcn::Io>(io: &mut I) -> Result<NvStatus, NvStatus> {
    if io.read32(0x1728)? & 1 != 0 || io.read32(0x1724)? & (1 << 30) == 0 {
        return Ok(NvStatus::OK);
    }
    let mut timeout = io.timeout_start(150_000, 0)?;
    let mut status = NvStatus::OK;
    while !matches!((io.read32(0x1594)? >> 12) & 0xf, 5 | 8) {
        if status == flcn::TIMEOUT {
            return Ok(status);
        }
        status = io.timeout_check(&mut timeout, 0x4d)?;
    }
    while status == NvStatus::OK {
        match (io.read32(0x1598)? >> 12) & 0xf {
            0 => status = io.timeout_check(&mut timeout, 0x62)?,
            1 => {
                // _nv028552rm reads CPUCTL. The GP104 callback selected for
                // a running Falcon (_nv052401rm) returns immediately.
                io.read32(PMU_BASE + flcn::CPUCTL)?;
                break;
            }
            _ => break,
        }
    }
    Ok(status)
}

fn rd16(b: &[u8], off: usize) -> Result<u16, Error> {
    let end = off.checked_add(2).ok_or(Error::Truncated)?;
    let s = b.get(off..end).ok_or(Error::Truncated)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn rd32(b: &[u8], off: usize) -> Result<u32, Error> {
    let end = off.checked_add(4).ok_or(Error::Truncated)?;
    let s = b.get(off..end).ok_or(Error::Truncated)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn checked_span(b: &[u8], off: usize, len: usize) -> Result<&[u8], Error> {
    b.get(off..off.checked_add(len).ok_or(Error::Truncated)?)
        .ok_or(Error::Truncated)
}

/// Locate the PCI ROM using IFR metadata, not a signature scan or a fixed
/// board-specific offset. IFR v1/v2 use the extended-section ROM pointer;
/// v3 uses the RFRD directory following the redundant-flash status block.
/// See Linux nova-core VbiosIterator::rom_offset and Nouveau shadowrom.c.
/// The returned view is relative to image zero, not the original EEPROM.
fn pci_rom_view(raw: &[u8]) -> Result<(usize, &[u8]), Error> {
    if !raw.starts_with(b"NVGI") {
        return Ok((0, raw));
    }
    let fixed1 = rd32(raw, 4)?;
    let fixed = ((fixed1 >> 16) & 0x7fff) as usize;
    let version = (fixed1 >> 8) & 0xff;
    let total = (rd32(raw, 8)? & 0xfffff) as usize;
    if fixed < 12 || total < fixed {
        return Err(Error::BadRomHeader);
    }
    let (base, metadata_end) = match version {
        1 | 2 => {
            let end = fixed.checked_add(8).ok_or(Error::Truncated)?;
            if total < end {
                return Err(Error::BadRomHeader);
            }
            (rd32(raw, fixed + 4)? as usize, total)
        }
        3 => {
            let status = rd32(raw, total)? as usize;
            if status < total.checked_add(4).ok_or(Error::Truncated)? {
                return Err(Error::BadRomHeader);
            }
            let dir = status.checked_add(0x1000).ok_or(Error::Truncated)?;
            let header = checked_span(raw, dir, 12)?;
            if &header[..4] != b"RFRD" {
                return Err(Error::BadRomHeader);
            }
            (rd32(header, 8)? as usize, dir + 12)
        }
        _ => return Err(Error::UnsupportedIfrVersion),
    };
    if base < metadata_end || !base.is_multiple_of(512) {
        return Err(Error::BadRomHeader);
    }
    let rom = raw.get(base..).ok_or(Error::Truncated)?;
    if !rom.starts_with(b"\x55\xaa") {
        return Err(Error::BadRomHeader);
    }
    Ok((base, rom))
}

/// A PCI or NVIDIA extension image, with the NPDE length and last bit
/// taking precedence over PCIR/NPDS. PCI's last bit alone does not mark
/// the end of the NVIDIA chain (observed on all three P102 ROMs).
#[derive(Clone, Copy)]
struct RomImage {
    len: usize,
    kind: u8,
    last: bool,
}

fn rom_image(rom: &[u8], at: usize) -> Result<RomImage, Error> {
    let rest = rom.get(at..).ok_or(Error::Truncated)?;
    let sig = checked_span(rest, 0, 2)?;
    if sig != b"\x55\xaa" && sig != b"VN" {
        return Err(Error::BadRomHeader);
    }
    let pcir = usize::from(rd16(rest, 0x18)?);
    if pcir < 0x1a {
        return Err(Error::BadRomHeader);
    }
    let h = checked_span(rest, pcir, 0x16)?;
    if (sig == b"\x55\xaa" && &h[..4] != b"PCIR")
        || (sig == b"VN" && &h[..4] != b"NPDS")
        || rd16(h, 4)? != 0x10de
    {
        return Err(Error::BadRomHeader);
    }
    let hs = usize::from(rd16(h, 0x0a)?);
    let mut len = usize::from(rd16(h, 0x10)?) * 512;
    if hs < 0x16 || len == 0 || pcir + hs > len {
        return Err(Error::BadRomHeader);
    }
    let mut last = h[0x15] & 0x80 != 0;
    // NPDE follows the aligned PCI data structure when present.
    let ext = (pcir + hs + 15) & !15;
    let mut header_end = pcir + hs;
    if ext + 4 <= len && rest.get(ext..ext + 4).is_some_and(|sig| sig == b"NPDE") {
        let e = checked_span(rest, ext, 12)?;
        let es = usize::from(rd16(e, 6)?);
        let n = usize::from(rd16(e, 8)?) * 512;
        if es < 12 || n == 0 || ext + es > n {
            return Err(Error::BadRomHeader);
        }
        header_end = ext + es;
        len = n;
        last = e[0x0a] & 0x80 != 0;
    }
    if header_end > len {
        return Err(Error::BadRomHeader);
    }
    checked_span(rest, 0, len)?;
    Ok(RomImage {
        len,
        kind: h[0x14],
        last,
    })
}

/// The logical NVIDIA address space excludes intervening EFI images.
/// Each span must fit in one non-EFI image, even when two such images
/// are logically adjacent. No pointer may enter IFR, EFI or padding
/// following the last declared image.
struct PascalRom<'a> {
    rom: &'a [u8],
    image0: usize,
}

impl<'a> PascalRom<'a> {
    fn new(raw: &'a [u8]) -> Result<Self, Error> {
        let (_, rom) = pci_rom_view(raw)?;
        // A standalone BIT signature does not establish a valid ROM image.
        // Reject malformed and headerless input rather than guessing bounds.
        let first = rom_image(rom, 0)?;
        if first.kind != 0 || !rom.starts_with(b"\x55\xaa") {
            return Err(Error::BadRomHeader);
        }
        let mut at = 0;
        loop {
            let image = rom_image(rom, at)?;
            at = at.checked_add(image.len).ok_or(Error::Truncated)?;
            if image.last {
                break;
            }
        }
        Ok(Self {
            rom,
            image0: first.len,
        })
    }

    fn legacy(&self) -> &'a [u8] {
        &self.rom[..self.image0]
    }

    fn span(&self, logical: usize, bytes: usize) -> Result<&'a [u8], Error> {
        let mut physical = 0usize;
        let mut start = 0usize;
        loop {
            let image = rom_image(self.rom, physical)?;
            if image.kind != 3 {
                let end = start.checked_add(image.len).ok_or(Error::Truncated)?;
                if logical >= start && logical < end {
                    let delta = logical - start;
                    if bytes > image.len - delta {
                        return Err(Error::Truncated);
                    }
                    return checked_span(self.rom, physical + delta, bytes);
                }
                start = end;
            }
            if image.last {
                return Err(Error::Truncated);
            }
            physical = physical.checked_add(image.len).ok_or(Error::Truncated)?;
        }
    }
}

/// Computes `(image0_len, uefi_skip)` from PCI expansion ROM headers (`_nv059989rm`).
/// Logical offsets `< image0_len` live in image 0; logical offsets `>= image0_len`
/// live in the NVIDIA firmware image after any UEFI (`code_type == 3`) image.
fn expansion_rom_map(rom: &[u8]) -> (usize, usize) {
    let mut off = 0usize;
    let mut img0_len = 0usize;
    let mut uefi_skip = 0usize;
    let mut idx = 0usize;
    while off.checked_add(0x1a).is_some_and(|e| e <= rom.len())
        && rom[off] == 0x55
        && rom[off + 1] == 0xaa
    {
        let pcir_rel = match rd16(rom, off + 0x18) {
            Ok(v) => v as usize,
            Err(_) => break,
        };
        let Some(pcir) = off.checked_add(pcir_rel) else {
            break;
        };
        if pcir.checked_add(0x16).is_none_or(|e| e > rom.len()) || &rom[pcir..pcir + 4] != b"PCIR" {
            break;
        }
        let img_len = match rd16(rom, pcir + 0x10) {
            Ok(v) => (v as usize) * 512,
            Err(_) => break,
        };
        let ctype = rom[pcir + 0x14];
        let ind = rom[pcir + 0x15];
        if idx == 0 {
            img0_len = img_len;
        } else if ctype == 3 {
            uefi_skip = uefi_skip.saturating_add(img_len);
        }
        if img_len == 0 || (ind & 0x80) != 0 {
            break;
        }
        off = off.saturating_add(img_len);
        idx += 1;
    }
    (img0_len, uefi_skip)
}

fn logical_to_rom(logical: usize, img0_len: usize, uefi_skip: usize) -> usize {
    if img0_len != 0 && logical >= img0_len {
        logical.saturating_add(uefi_skip)
    } else {
        logical
    }
}

/// Parses the GV100 PMU Devinit HS ucode, tables, and scripts from raw PROM bytes
/// (`_nv037435rm` + `_nv000287rm`).
pub fn parse_devinit_from_rom(rom: &[u8]) -> Result<DevinitImage, Error> {
    let bit_pos = rom
        .windows(6)
        .position(|w| w == b"\xff\xb8BIT\x00")
        .ok_or(Error::NoBitHeader)?;
    let hdr_sz = *rom.get(bit_pos + 8).ok_or(Error::Truncated)? as usize;
    let tok_sz = *rom.get(bit_pos + 9).ok_or(Error::Truncated)? as usize;
    let tok_cnt = *rom.get(bit_pos + 10).ok_or(Error::Truncated)? as usize;
    if tok_sz < 6 {
        return Err(Error::NoBitHeader);
    }
    let mut ucode_tbl_logical = None;
    for i in 0..tok_cnt {
        let toff = i
            .checked_mul(tok_sz)
            .and_then(|d| bit_pos.checked_add(hdr_sz)?.checked_add(d))
            .ok_or(Error::Truncated)?;
        let tid = *rom.get(toff).ok_or(Error::Truncated)?;
        let dver = *rom
            .get(toff.checked_add(1).ok_or(Error::Truncated)?)
            .ok_or(Error::Truncated)?;
        let dsz = rd16(rom, toff.checked_add(2).ok_or(Error::Truncated)?)?;
        let dptr = rd16(rom, toff.checked_add(4).ok_or(Error::Truncated)?)? as usize;
        if tid == 0x70 && dver == 2 && dsz >= 4 {
            ucode_tbl_logical = Some(rd32(rom, dptr)? as usize);
            break;
        }
    }
    let ucode_tbl_logical = ucode_tbl_logical.ok_or(Error::NoFalconDataToken)?;
    let (img0_len, uefi_skip) = expansion_rom_map(rom);
    let tbl_off = logical_to_rom(ucode_tbl_logical, img0_len, uefi_skip);
    if tbl_off.checked_add(6).is_none_or(|e| e > rom.len()) {
        return Err(Error::NoPmuLookupTable);
    }
    let tbl_ver = rom[tbl_off];
    let tbl_hs = rom[tbl_off + 1] as usize;
    let tbl_es = rom[tbl_off + 2] as usize;
    let tbl_ec = rom[tbl_off + 3] as usize;
    if tbl_ver != 1 || tbl_hs < 6 || tbl_es < 6 || tbl_ec == 0 {
        return Err(Error::NoPmuLookupTable);
    }
    let mut devinit_desc_off = None;
    for i in 0..tbl_ec {
        let eoff = i
            .checked_mul(tbl_es)
            .and_then(|d| tbl_off.checked_add(tbl_hs)?.checked_add(d))
            .ok_or(Error::Truncated)?;
        let app_id = *rom.get(eoff).ok_or(Error::Truncated)?;
        let tgt_id = *rom
            .get(eoff.checked_add(1).ok_or(Error::Truncated)?)
            .ok_or(Error::Truncated)?;
        let data_off = rd32(rom, eoff.checked_add(2).ok_or(Error::Truncated)?)? as usize;
        if app_id == 4 && tgt_id == 1 {
            devinit_desc_off = Some(logical_to_rom(data_off, img0_len, uefi_skip));
            break;
        }
    }
    let desc_off = devinit_desc_off.ok_or(Error::NoDevinitEntry)?;
    let stored_sz = rd32(rom, desc_off)?;
    if stored_sz == 0 || (stored_sz & 1) != 0 {
        return Err(Error::BadUcodeDesc);
    }
    let interface_off = rd32(rom, desc_off.checked_add(0x0c).ok_or(Error::Truncated)?)?;
    let imem_phys_base = rd32(rom, desc_off.checked_add(0x10).ok_or(Error::Truncated)?)?;
    let imem_load_size = rd32(rom, desc_off.checked_add(0x14).ok_or(Error::Truncated)?)?;
    let imem_virt_base = rd32(rom, desc_off.checked_add(0x18).ok_or(Error::Truncated)?)?;
    let imem_sec_base = rd32(rom, desc_off.checked_add(0x1c).ok_or(Error::Truncated)?)?;
    let imem_sec_size = rd32(rom, desc_off.checked_add(0x20).ok_or(Error::Truncated)?)?;
    let dmem_offset = rd32(rom, desc_off.checked_add(0x24).ok_or(Error::Truncated)?)?;
    let dmem_phys_base = rd32(rom, desc_off.checked_add(0x28).ok_or(Error::Truncated)?)?;
    let dmem_load_size = rd32(rom, desc_off.checked_add(0x2c).ok_or(Error::Truncated)?)?;
    let ucode_rom_offset = desc_off.checked_add(0x30).ok_or(Error::Truncated)?;
    let ucode_end = ucode_rom_offset
        .checked_add(stored_sz as usize)
        .ok_or(Error::Truncated)?;
    let imem_rom_end = ucode_rom_offset
        .checked_add(imem_load_size as usize)
        .ok_or(Error::Truncated)?;
    let dmem_rom_end = ucode_rom_offset
        .checked_add(dmem_offset as usize)
        .and_then(|base| base.checked_add(dmem_load_size as usize))
        .ok_or(Error::Truncated)?;
    if ucode_end > rom.len() || imem_rom_end > rom.len() || dmem_rom_end > rom.len() {
        return Err(Error::Truncated);
    }
    let iface_delta = interface_off
        .checked_sub(dmem_phys_base)
        .ok_or(Error::NoAppInterface)?;
    let iface_rom = ucode_rom_offset
        .checked_add(dmem_offset as usize)
        .and_then(|v| v.checked_add(iface_delta as usize))
        .ok_or(Error::NoAppInterface)?;
    let iface_ver = *rom.get(iface_rom).ok_or(Error::NoAppInterface)?;
    let iface_hdr_sz = *rom
        .get(iface_rom.checked_add(1).ok_or(Error::NoAppInterface)?)
        .ok_or(Error::NoAppInterface)? as usize;
    let iface_ent_sz = *rom
        .get(iface_rom.checked_add(2).ok_or(Error::NoAppInterface)?)
        .ok_or(Error::NoAppInterface)? as usize;
    let iface_cnt = *rom
        .get(iface_rom.checked_add(3).ok_or(Error::NoAppInterface)?)
        .ok_or(Error::NoAppInterface)? as usize;
    if iface_ver != 1 || iface_hdr_sz < 4 || iface_ent_sz < 8 || iface_cnt == 0 {
        return Err(Error::NoAppInterface);
    }

    let mut devinit_iface_rom = None;
    let mut boot_status_dmem_off = None;
    for i in 0..iface_cnt {
        let eoff = i
            .checked_mul(iface_ent_sz)
            .and_then(|d| iface_rom.checked_add(iface_hdr_sz)?.checked_add(d))
            .ok_or(Error::Truncated)?;
        let aid = rd32(rom, eoff)?;
        let aoff = rd32(rom, eoff.checked_add(4).ok_or(Error::Truncated)?)?;
        if aid == 1 && devinit_iface_rom.is_none() {
            let delta = aoff
                .checked_sub(dmem_phys_base)
                .ok_or(Error::NoDevinitInterface)?;
            let abs = ucode_rom_offset
                .checked_add(dmem_offset as usize)
                .and_then(|v| v.checked_add(delta as usize))
                .ok_or(Error::NoDevinitInterface)?;
            if rd16(rom, abs)? == 1 {
                devinit_iface_rom = Some(abs);
            }
        } else if aid == 3 {
            boot_status_dmem_off = Some(aoff);
        }
    }
    let di_rom = devinit_iface_rom.ok_or(Error::NoDevinitInterface)?;
    let tables_dmem_off = rd32(rom, di_rom.checked_add(0x08).ok_or(Error::Truncated)?)?;
    let tables_rom_logical = rd32(rom, di_rom.checked_add(0x0c).ok_or(Error::Truncated)?)? as usize;
    let scripts_dmem_off = rd32(rom, di_rom.checked_add(0x10).ok_or(Error::Truncated)?)?;
    let scripts_rom_logical =
        rd32(rom, di_rom.checked_add(0x14).ok_or(Error::Truncated)?)? as usize;
    let scripts_size = u32::from(rd16(
        rom,
        di_rom.checked_add(0x1c).ok_or(Error::Truncated)?,
    )?);
    let tables_size = scripts_dmem_off
        .checked_sub(tables_dmem_off)
        .ok_or(Error::NoDevinitInterface)?;
    let tables_rom_off = logical_to_rom(tables_rom_logical, img0_len, uefi_skip);
    let scripts_rom_off = logical_to_rom(scripts_rom_logical, img0_len, uefi_skip);
    if tables_rom_off
        .checked_add(tables_size as usize)
        .is_none_or(|e| e > rom.len())
        || scripts_rom_off
            .checked_add(scripts_size as usize)
            .is_none_or(|e| e > rom.len())
    {
        return Err(Error::Truncated);
    }
    Ok(DevinitImage {
        ucode_rom_offset,
        imem_phys_base,
        imem_load_size,
        imem_virt_base,
        imem_sec_base,
        imem_sec_size,
        dmem_offset,
        dmem_phys_base,
        dmem_load_size,
        boot_status_dmem_off,
        tables_dmem_off,
        tables_rom_off,
        tables_size,
        scripts_dmem_off,
        scripts_rom_off,
        scripts_size,
    })
}

/// GP104 selects gm200_devinit_post in Nouveau's nv134 chipset table.
/// This is the PMU PIO layout from bios/pmu.c and BIT I, not GV100's
/// host-DMA application-interface layout. Keep the two ABIs separate.
#[derive(Clone, Copy, Debug)]
pub struct PascalDevinit<'a> {
    pub boot: &'a [u8],
    pub boot_dest: u32,
    pub code: &'a [u8],
    pub code_dest: u32,
    pub data: &'a [u8],
    pub data_dest: u32,
    pub entry: u32,
    pub args: u32,
    pub tables: &'a [u8],
    pub scripts: &'a [u8],
    // Nouveau pmu_data reads full little-endian words, including the
    // trailing bytes in ROM when the declared length is not word aligned.
    pub(crate) tables_pio: &'a [u8],
    pub(crate) scripts_pio: &'a [u8],
}

/// Parse the signed DEVINIT application (type 4, PMU target 1) from a
/// trusted complete board ROM supplied by the caller. Parsing is not
/// authenticity or proof that this is the ROM of the bound GPU. Unknown
/// descriptor/token variants are deliberately refused.
pub fn parse_pascal_devinit(raw: &[u8]) -> Result<PascalDevinit<'_>, Error> {
    parse_pascal_devinit_map(PascalRom::new(raw)?)
}

/// PCI device id declared by the ROM's own PCIR record, located the same way the parser locates
/// it.
///
/// The kernel's cold-devinit path has to check that a board ROM belongs to the device it is
/// bound to, before any PMU write. It cannot re-implement the lookup: the PCIR pointer lives at
/// offset 0x18 of the *located PCI image*, not of the raw buffer, and an NVGI container can put
/// that image at 0xa00. This returns the declared id from the same view `parse_board_devinit`
/// reads, and applies no minimum offset of its own.
pub fn declared_pci_device(raw: &[u8]) -> Result<u16, Error> {
    // Prefer the parser's own view: a container can place the PCI image somewhere other than the
    // start of the buffer.
    if let Ok(map) = PascalRom::new(raw) {
        if let Some(id) = pcir_device(map.legacy()) {
            return Ok(id);
        }
    }
    // The cold path reads a fixed 0x1fc00 window from PROM_BASE, which can end before a GP100
    // board ROM's image chain does; `PascalRom::new` then refuses the whole buffer even though the
    // PCI image it needs is present. Fall back to the raw PCIR pointer at 0x18.
    pcir_device(raw).ok_or(Error::BadRomHeader)
}

/// Device id from the PCIR record the ROM's own offset 0x18 points at.
fn pcir_device(rom: &[u8]) -> Option<u16> {
    let pcir = usize::from(rd16(rom, 0x18).ok()?);
    // PCIR is 4-byte aligned; `+ 4` is the revision/subclass word, `+ 6` the device id.
    if pcir < 0x40 {
        return None;
    }
    let _ = rd16(rom, pcir.checked_add(4)?).ok()?;
    rd16(rom, pcir.checked_add(6)?).ok()
}

/// Test-only: the GP104 cold-devinit suite parses a captured board ROM with the P104 device
/// id. The production build reaches the same parser through `parse_board_devinit` and the
/// device id decoded from the ROM, so this entry point is not linked into the module.
#[cfg(test)]
pub(crate) fn parse_gp104_board_devinit(raw: &[u8]) -> Result<PascalDevinit<'_>, Error> {
    parse_board_devinit(raw, P104_100)
}

/// Parse the signed DEVINIT application from a board ROM after checking that the ROM
/// claims the expected PCI device. The caller supplies the device it is bound to, so the
/// same parser serves GP100 (0x15f8), GP104 (0x1b87) and the rest of the family instead of
/// trusting a ROM that belongs to some other board.
pub fn parse_board_devinit(raw: &[u8], device: u16) -> Result<PascalDevinit<'_>, Error> {
    let map = PascalRom::new(raw)?;
    let legacy = map.legacy();
    let pcir = usize::from(rd16(legacy, 0x18)?);
    if rd16(legacy, pcir + 6)? != device {
        return Err(Error::WrongPciDevice);
    }
    let _ = rd16(legacy, pcir + 4)?;
    parse_pascal_devinit_map(map)
}

fn parse_pascal_devinit_map(map: PascalRom<'_>) -> Result<PascalDevinit<'_>, Error> {
    let rom = map.legacy();
    let bit = rom
        .windows(6)
        .position(|w| w == b"\xff\xb8BIT\x00")
        .ok_or(Error::NoBitHeader)?;
    let hdr = *rom.get(bit + 8).ok_or(Error::Truncated)? as usize;
    let stride = *rom.get(bit + 9).ok_or(Error::Truncated)? as usize;
    let count = *rom.get(bit + 10).ok_or(Error::Truncated)? as usize;
    if hdr < 12 || stride < 6 || count == 0 {
        return Err(Error::NoBitHeader);
    }
    checked_span(rom, bit, hdr + stride * count)?;
    let mut p = None;
    let mut init = None;
    for i in 0..count {
        let off = bit + hdr + i * stride;
        let e = rom.get(off..off + 6).ok_or(Error::Truncated)?;
        let size = usize::from(rd16(e, 2)?);
        let ptr = usize::from(rd16(e, 4)?);
        let target = match (e[0], e[1]) {
            (b'p', 2) if size >= 4 => &mut p,
            (b'I', 1) if size >= 0x1c => &mut init,
            _ => continue,
        };
        if target.replace(map.span(ptr, size)?).is_some() {
            return Err(Error::BadUcodeDesc);
        }
    }
    let p = p.ok_or(Error::NoFalconDataToken)?;
    let init = init.ok_or(Error::NoDevinitInterface)?;
    let tbl = rd32(p, 0)? as usize;
    if tbl == 0 {
        return Err(Error::NoPmuLookupTable);
    }
    let h = map.span(tbl, 4)?;
    let (header, stride, count) = (h[1] as usize, h[2] as usize, h[3] as usize);
    if h[0] != 1 || header < 4 || stride < 6 || count == 0 {
        return Err(Error::NoPmuLookupTable);
    }
    let table = map.span(tbl, header + count * stride)?;
    let mut desc = None;
    for i in 0..count {
        let e = checked_span(table, header + i * stride, 6)?;
        if e[0] == 4 && e[1] == 1 {
            let at = rd32(e, 2)? as usize;
            if at == 0 || desc.replace(at).is_some() {
                return Err(Error::BadUcodeDesc);
            }
        }
    }
    let at = desc.ok_or(Error::NoDevinitEntry)?;
    let d = map.span(at, 0x30)?;
    let stored = rd32(d, 0)?;
    if stored == 0 || stored & 1 != 0 {
        return Err(Error::BadUcodeDesc);
    }
    let total = 0x30usize
        .checked_add(stored as usize)
        .ok_or(Error::Truncated)?;
    let payload = &map.span(at, total)?[0x30..];
    let boot_offset = rd32(d, 0x18)?;
    let boot_end = rd32(d, 0x1c)?;
    let boot_size = boot_end
        .checked_sub(boot_offset)
        .ok_or(Error::BadUcodeDesc)?;
    let code_size = rd32(d, 0x20)?;
    let boot_dest = rd32(d, 0x10)?
        .checked_add(boot_offset)
        .ok_or(Error::BadUcodeDesc)?;
    let code_dest = boot_dest
        .checked_add(boot_size)
        .ok_or(Error::BadUcodeDesc)?;
    let boot = payload.get(..boot_size as usize).ok_or(Error::Truncated)?;
    let code_end = boot_size
        .checked_add(code_size)
        .ok_or(Error::BadUcodeDesc)?;
    let code = payload
        .get(boot_size as usize..code_end as usize)
        .ok_or(Error::Truncated)?;
    let data_offset = rd32(d, 0x24)?;
    let data_size = rd32(d, 0x2c)?;
    let data_end = data_offset
        .checked_add(data_size)
        .ok_or(Error::BadUcodeDesc)?;
    if code_end > data_offset || boot.is_empty() || code.is_empty() || data_size == 0 {
        return Err(Error::BadUcodeDesc);
    }
    let data = payload
        .get(data_offset as usize..data_end as usize)
        .ok_or(Error::Truncated)?;
    let tables_len = usize::from(rd16(init, 0x16)?);
    let scripts_len = usize::from(rd16(init, 0x1a)?);
    if tables_len == 0 || scripts_len == 0 {
        return Err(Error::NoDevinitInterface);
    }
    // The entire final word must be present in the same declared image.
    // Do not synthesize zero padding or read into EFI/another image.
    let tables_pio = map.span(usize::from(rd16(init, 0x14)?), tables_len.div_ceil(4) * 4)?;
    let scripts_pio = map.span(usize::from(rd16(init, 0x18)?), scripts_len.div_ceil(4) * 4)?;
    let tables = &tables_pio[..tables_len];
    let scripts = &scripts_pio[..scripts_len];
    Ok(PascalDevinit {
        boot,
        boot_dest,
        code,
        code_dest,
        data,
        data_dest: rd32(d, 0x28)?,
        entry: rd32(d, 8)?,
        args: rd32(d, 0xc)?,
        tables,
        scripts,
        tables_pio,
        scripts_pio,
    })
}

#[cfg(test)]
pub(super) mod pascal_devinit_tests {
    use super::*;
    fn put16(rom: &mut [u8], at: usize, word: u16) {
        rom[at..at + 2].copy_from_slice(&word.to_le_bytes());
    }
    fn put32(rom: &mut [u8], at: usize, word: u32) {
        rom[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    pub(crate) fn pascal_fixture() -> [u8; 0x800] {
        let mut rom = [0u8; 0x800];
        rom[0x40..0x46].copy_from_slice(b"\xff\xb8BIT\x00");
        rom[0x48..0x4b].copy_from_slice(&[12, 6, 2]);
        rom[0x4c..0x4e].copy_from_slice(&[b'p', 2]);
        put16(&mut rom, 0x4e, 4);
        put16(&mut rom, 0x50, 0x100);
        rom[0x52..0x54].copy_from_slice(&[b'I', 1]);
        put16(&mut rom, 0x54, 0x1c);
        put16(&mut rom, 0x56, 0x120);
        put32(&mut rom, 0x100, 0x180);
        put16(&mut rom, 0x134, 0x600);
        put16(&mut rom, 0x136, 0x10);
        put16(&mut rom, 0x138, 0x620);
        put16(&mut rom, 0x13a, 0x20);
        rom[0x180..0x184].copy_from_slice(&[1, 6, 6, 1]);
        rom[0x186..0x188].copy_from_slice(&[4, 1]);
        put32(&mut rom, 0x188, 0x200);
        for (at, value) in [
            (0x200, 0x300),
            (0x208, 0),
            (0x20c, 0x20),
            (0x210, 0),
            (0x218, 0),
            (0x21c, 0x100),
            (0x220, 0x100),
            (0x224, 0x200),
            (0x228, 0),
            (0x22c, 0x100),
        ] {
            put32(&mut rom, at, value);
        }
        rom[0x230..0x330].fill(0x11);
        rom[0x330..0x430].fill(0x22);
        rom[0x430..0x530].fill(0x33);
        rom[0x600..0x610].fill(0x44);
        rom[0x620..0x640].fill(0x55);
        image_header(&mut rom, false, 0, true, None);
        rom
    }

    #[test]
    fn pascal_bit_p_and_i_have_distinct_layout_from_gv100() {
        let mut rom = pascal_fixture();
        let p = parse_pascal_devinit(&rom).unwrap();
        assert_eq!(p.boot, &[0x11; 256]);
        assert_eq!(p.code, &[0x22; 256]);
        assert_eq!(p.data, &[0x33; 256]);
        assert_eq!(p.tables, &[0x44; 16]);
        assert_eq!(p.scripts, &[0x55; 32]);
        assert_eq!(
            (p.boot_dest, p.code_dest, p.entry, p.args),
            (0, 0x100, 0, 0x20)
        );
        assert!(parse_pascal_devinit(&rom[..0x500]).is_err());
        put32(&mut rom, 0x224, 0x100);
        assert!(parse_pascal_devinit(&rom).is_err());
        put32(&mut rom, 0x224, 0x200);
        rom[0x187] = 2;
        assert!(parse_pascal_devinit(&rom).is_err());
    }

    #[test]
    fn pascal_non_word_lengths_keep_real_rom_tail_bytes() {
        let mut rom = pascal_fixture();
        put16(&mut rom, 0x136, 3);
        put16(&mut rom, 0x13a, 5);
        rom[0x603] = 0xa7;
        rom[0x625..0x628].copy_from_slice(&[0xb1, 0xb2, 0xb3]);
        let p = parse_pascal_devinit(&rom).unwrap();
        assert_eq!(p.tables, &[0x44; 3]);
        assert_eq!(p.tables_pio, &[0x44, 0x44, 0x44, 0xa7]);
        assert_eq!(p.scripts, &[0x55; 5]);
        assert_eq!(
            p.scripts_pio,
            &[0x55, 0x55, 0x55, 0x55, 0x55, 0xb1, 0xb2, 0xb3]
        );
        // Declared logical bytes fit, but the PIO read would cross the
        // PCI image boundary. Refuse it even if the dump has more data.
        put16(&mut rom, 0x134, 0x7fd);
        assert!(parse_pascal_devinit(&rom).is_err());
    }

    // An image with a PCI data structure at +0x80, optionally an NPDE
    // overriding the PCI last bit. No proprietary firmware is embedded.
    fn image_header(
        rom: &mut [u8],
        vendor_image: bool,
        kind: u8,
        pci_last: bool,
        npde_last: Option<bool>,
    ) {
        let units = (rom.len() / 512) as u16;
        let (sig, data_sig): (&[u8], &[u8]) = if vendor_image {
            (b"VN", b"NPDS")
        } else {
            (b"\x55\xaa", b"PCIR")
        };
        rom[..2].copy_from_slice(sig);
        put16(rom, 0x18, 0x80);
        rom[0x80..0x84].copy_from_slice(data_sig);
        put16(rom, 0x84, 0x10de);
        put16(rom, 0x86, 0x1b07);
        put16(rom, 0x8a, 0x18);
        put16(rom, 0x90, units);
        rom[0x94] = kind;
        rom[0x95] = if pci_last { 0x80 } else { 0 };
        if let Some(last) = npde_last {
            rom[0xa0..0xa4].copy_from_slice(b"NPDE");
            put16(rom, 0xa4, 0x101);
            put16(rom, 0xa6, 0x14);
            put16(rom, 0xa8, units);
            rom[0xaa] = if last { 0x80 } else { 0 };
        }
    }

    fn expansion_fixture() -> [u8; 0xc00] {
        let mut rom = [0u8; 0xc00];
        let fixture = pascal_fixture();
        rom[..0x200].copy_from_slice(&fixture[..0x200]);
        // Leave room for NPDS/NPDE in the extension. Logical descriptor
        // 0x300 is physical 0x500 because image 1 is skipped.
        rom[0x500..0xb00].copy_from_slice(&fixture[0x200..]);
        put32(&mut rom, 0x188, 0x300);
        put16(&mut rom, 0x134, 0x700);
        put16(&mut rom, 0x138, 0x720);
        image_header(&mut rom[..0x200], false, 0, false, Some(false));
        image_header(&mut rom[0x200..0x400], false, 3, true, Some(false));
        image_header(&mut rom[0x400..], true, 0xe0, true, Some(true));
        rom
    }

    fn ifr_fixture(base: usize, version: u8, raw: &mut [u8]) {
        raw[..4].copy_from_slice(b"NVGI");
        put32(raw, 4, 0x0010_0000 | (u32::from(version) << 8));
        put32(raw, 8, 0x18);
        put32(raw, 0x14, base as u32);
        // A false BIT marker in the IFR must never be searched.
        raw[0x30..0x36].copy_from_slice(b"\xff\xb8BIT\x00");
        raw[base..].copy_from_slice(&expansion_fixture());
    }

    #[test]
    fn ifr_v1_v2_rebase_and_skip_efi_with_npde_override() {
        let mut raw = [0u8; 0x1600];
        for version in [1, 2] {
            ifr_fixture(0xa00, version, &mut raw);
            let (base, view) = pci_rom_view(&raw).unwrap();
            assert_eq!(base, 0xa00);
            let wrapped = parse_pascal_devinit(&raw).unwrap();
            let plain = parse_pascal_devinit(view).unwrap();
            assert_eq!(wrapped.boot, &[0x11; 256]);
            assert_eq!(wrapped.code, &[0x22; 256]);
            assert_eq!(wrapped.data, &[0x33; 256]);
            assert_eq!(wrapped.tables, &[0x44; 16]);
            assert_eq!(wrapped.scripts, &[0x55; 32]);
            assert_eq!(wrapped.boot, plain.boot);
            assert_eq!(wrapped.code, plain.code);
            assert_eq!(wrapped.data, plain.data);
            assert_eq!(wrapped.tables, plain.tables);
            assert_eq!(wrapped.scripts, plain.scripts);
            assert_eq!(wrapped.args, plain.args);
        }
        // A different declared prefix works too.
        let mut shorter = [0u8; 0xe00];
        ifr_fixture(0x200, 2, &mut shorter);
        assert_eq!(parse_pascal_devinit(&shorter).unwrap().boot, &[0x11; 256]);
    }

    #[test]
    fn ifr_v3_uses_rfrd_directory() {
        let mut raw = [0u8; 0x2000];
        ifr_fixture(0x1400, 3, &mut raw);
        put32(&mut raw, 0x18, 0x200);
        raw[0x1200..0x1204].copy_from_slice(b"RFRD");
        put32(&mut raw, 0x1208, 0x1400);
        assert_eq!(parse_pascal_devinit(&raw).unwrap().data, &[0x33; 256]);
        raw[0x1200] = 0;
        assert_eq!(pci_rom_view(&raw), Err(Error::BadRomHeader));
    }

    #[test]
    fn ifr_and_image_boundaries_fail_closed() {
        let mut raw = [0u8; 0x1600];
        ifr_fixture(0xa00, 2, &mut raw);
        assert!(parse_pascal_devinit(&raw[..raw.len() - 1]).is_err());
        let mut invalid = expansion_fixture();
        invalid[0] = 0;
        assert!(parse_pascal_devinit(&invalid).is_err());
        put32(&mut raw, 0x14, 0xffff_fe00);
        assert!(parse_pascal_devinit(&raw).is_err());
        put32(&mut raw, 0x14, 0x10);
        assert!(parse_pascal_devinit(&raw).is_err());
        put32(&mut raw, 0x14, 0xa00);
        raw[5] = 9;
        assert_eq!(pci_rom_view(&raw), Err(Error::UnsupportedIfrVersion));
        raw[5] = 2;
        let rom = &mut raw[0xa00..];
        let map = PascalRom::new(rom).unwrap();
        assert!(map.span(0x1ff, 2).is_err());
        assert!(map.span(0x9ff, 2).is_err());
        assert!(map.span(0xa00, 1).is_err());
        assert!(map.span(usize::MAX, 2).is_err());
        assert_eq!(map.span(0x300 + 0x30, 1).unwrap(), &[0x11]);
        // Descriptor header fits but header+payload crosses the image end.
        put32(rom, 0x500, 0x800);
        assert!(parse_pascal_devinit(rom).is_err());
        put32(rom, 0x500, 0x300);
        // Zero image length and invalid NPDE length are fatal.
        put16(rom, 0x490, 0);
        assert!(parse_pascal_devinit(rom).is_err());
        put16(rom, 0x490, 4);
        put16(rom, 0x4a8, 0);
        assert!(parse_pascal_devinit(rom).is_err());
    }
}

fn zero_bytes(dst: &mut [u8]) {
    for b in dst.iter_mut() {
        *b = core::hint::black_box(0);
    }
}

fn copy_bytes(dst: &mut [u8], src: &[u8]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = core::hint::black_box(s);
    }
}

/// Exact `_nv000288rm` DMA buffer packer for `buf_code` (`vbios+0x1670`) and
/// `buf_data` (`vbios+0x1678`).
pub fn pack_devinit_buffers(
    rom: &[u8],
    img: &DevinitImage,
    code_buf: &mut [u8],
    data_buf: &mut [u8],
) -> Result<PackedDevinit, Error> {
    let code_sz = ((img.imem_load_size as usize).wrapping_add(0xff)) & !0xff;
    let data_raw = (img.dmem_load_size as usize)
        .saturating_add(img.tables_size as usize)
        .saturating_add(img.scripts_size as usize);
    let data_sz = data_raw.wrapping_add(0xff) & !0xff;
    if code_sz >= MAX_DEVINIT_DMA_BYTES || data_sz >= MAX_DEVINIT_DMA_BYTES {
        return Err(Error::OversizedImage);
    }
    let code_dst_start = img.imem_phys_base as usize;
    let code_dst_end = code_dst_start
        .checked_add(img.imem_load_size as usize)
        .ok_or(Error::BufferTooSmall)?;
    if code_buf.len() < code_sz || code_dst_end > code_buf.len() {
        return Err(Error::BufferTooSmall);
    }
    let dmem_end = (img.dmem_phys_base as usize)
        .checked_add(img.dmem_load_size as usize)
        .ok_or(Error::BufferTooSmall)?;
    let tbl_end = (img.tables_dmem_off as usize)
        .checked_add(img.tables_size as usize)
        .ok_or(Error::BufferTooSmall)?;
    let scr_end = (img.scripts_dmem_off as usize)
        .checked_add(img.scripts_size as usize)
        .ok_or(Error::BufferTooSmall)?;
    if data_buf.len() < data_sz
        || dmem_end > data_buf.len()
        || tbl_end > data_buf.len()
        || scr_end > data_buf.len()
    {
        return Err(Error::BufferTooSmall);
    }

    let imem_src = img
        .ucode_rom_offset
        .checked_add(img.imem_load_size as usize)
        .and_then(|end| rom.get(img.ucode_rom_offset..end))
        .ok_or(Error::Truncated)?;
    let dmem_rom = img
        .ucode_rom_offset
        .checked_add(img.dmem_offset as usize)
        .ok_or(Error::Truncated)?;
    let dmem_src = dmem_rom
        .checked_add(img.dmem_load_size as usize)
        .and_then(|end| rom.get(dmem_rom..end))
        .ok_or(Error::Truncated)?;
    let tables_src = img
        .tables_rom_off
        .checked_add(img.tables_size as usize)
        .and_then(|end| rom.get(img.tables_rom_off..end))
        .ok_or(Error::Truncated)?;
    let scripts_src = img
        .scripts_rom_off
        .checked_add(img.scripts_size as usize)
        .and_then(|end| rom.get(img.scripts_rom_off..end))
        .ok_or(Error::Truncated)?;

    zero_bytes(&mut code_buf[..code_sz]);
    copy_bytes(&mut code_buf[code_dst_start..code_dst_end], imem_src);

    zero_bytes(&mut data_buf[..data_sz]);
    copy_bytes(
        &mut data_buf[img.dmem_phys_base as usize..dmem_end],
        dmem_src,
    );
    if let Some(bs_off) = img.boot_status_dmem_off {
        if let Some(z) = (bs_off as usize).checked_add(8) {
            if z.checked_add(4).is_some_and(|e| e <= data_buf.len()) {
                copy_bytes(&mut data_buf[z..z + 4], &0u32.to_le_bytes());
            }
        }
    }
    copy_bytes(
        &mut data_buf[img.tables_dmem_off as usize..tbl_end],
        tables_src,
    );
    copy_bytes(
        &mut data_buf[img.scripts_dmem_off as usize..scr_end],
        scripts_src,
    );

    Ok(PackedDevinit {
        code_buf_size: code_sz as u32,
        data_buf_size: data_sz as u32,
        non_sec_code_off: img.imem_phys_base,
        non_sec_code_size: img.imem_load_size.wrapping_sub(img.imem_sec_size),
        sec_code_off: img
            .imem_phys_base
            .wrapping_add(img.imem_sec_base)
            .wrapping_sub(img.imem_virt_base),
        sec_code_size: img.imem_sec_size.wrapping_add(0xff) & !0xff,
    })
}

/// Exact `_nv000286rm` 0x54-byte `RM_FLCN_BL_DMEM_DESC` for PMU HS Devinit.
pub fn build_pmu_bl_desc(packed: &PackedDevinit, code_dma: u64, data_dma: u64) -> [u8; 0x54] {
    super::falcon_bl_dmem::Descriptor {
        reserved: [0; 4],
        signature: [0; 4],
        context_dma: 4,
        code_dma_base: code_dma,
        layout: super::falcon_bl_dmem::ImageLayout {
            non_secure_code_offset: packed.non_sec_code_off,
            non_secure_code_size: packed.non_sec_code_size,
            secure_code_offset: packed.sec_code_off,
            secure_code_size: packed.sec_code_size,
            code_entry_point: 0,
            data_size: packed.data_buf_size,
        },
        data_dma_base: data_dma,
        argc: 0,
        argv: 0,
    }
    .serialize()
}

// ---------------------------------------------------------------------------
// InfoROM Parser Suite (`_nv036917rm`, `_nv037381rm`, `_nv013828rm`,
// `_nv013819rm`, `_nv013760rm`, `_nv037086rm`, `_nv037346rm`, `_nv037098rm`,
// `_nv037182rm`, `_nv037183rm`, `_nv037249rm`)
// ---------------------------------------------------------------------------

/// InfoROM object header (`"3s2bwb"`, 8 bytes) parsed by `_nv037095rm` / `_nv013828rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomObjectHeader {
    pub object_type: [u8; 3],
    pub version: u8,
    pub subversion: u8,
    pub size: u16,
    pub checksum: u8,
}

/// InfoROM `ROM` / `RFR` / `ROX` directory entry (`_nv013760rm`: 5 bytes each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomDirEntry {
    pub object_type: [u8; 3],
    pub offset: u16,
}

/// Decoded InfoROM `ROM` root filesystem directory (`_nv013760rm`: max 19 entries).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomDirectory {
    pub header: InfoRomObjectHeader,
    pub count: u8,
    pub entries: [InfoRomDirEntry; 19],
}

/// Decoded InfoROM `IMG` object (`"3s2bwb16b4w32b"`, 64 bytes, `_nv037086rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomImg {
    pub header: InfoRomObjectHeader,
    pub version_str: [u8; 16],
    pub flags: [u16; 4],
}

/// Decoded InfoROM `OBD` board info object (`"3s2bwbd116b"` 128B / `"3s2bwbd111b3d89b"` 224B, `_nv037346rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomObd {
    pub header: InfoRomObjectHeader,
    pub build_date: u32,
    pub marketing_name: [u8; 24],
    pub serial_number: [u8; 16],
    pub part_number: [u8; 20],
}

/// Decoded InfoROM `OEM` object (`"3s2bwb504b"`, 512 bytes, `_nv037346rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomOem {
    pub header: InfoRomObjectHeader,
    /// First 64 bytes of OEM info payload (full 504B stays in caller buffer to keep stack small).
    pub oem_info_prefix: [u8; 64],
    pub payload_len: u16,
}

/// Decoded InfoROM `ECC` object (v3 / v5 / v6 aggregate SBE/DBE counts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomEcc {
    pub header: InfoRomObjectHeader,
    pub sbe_total: u64,
    pub dbe_total: u64,
}

/// Decoded InfoROM `RRL` row-remapper log summary (`_nv037182rm` / `_nv037183rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomRrl {
    pub header: InfoRomObjectHeader,
    pub flags: u32,
    /// Clamped to `0x200` when `(raw_max - 1) > 0x1ff` per `_nv037182rm` / `_nv037183rm`.
    pub max_entry_count: u32,
    pub valid_entries: u32,
}

/// Decoded InfoROM `PBL` page-blacklist summary (v2.00 / v2.01 / v3.00).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomPbl {
    pub header: InfoRomObjectHeader,
    pub page_size_log2: u8,
    pub retired_count: u8,
    pub max_entries: u16,
    /// Up to 8 first retired page addresses for quick inspection.
    pub sample_pages: [u64; 8],
}

/// Decoded InfoROM `PWR` power/TGP limits object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomPwr {
    pub header: InfoRomObjectHeader,
    pub rated_tgp_mw: u32,
    pub max_tgp_mw: u32,
    pub min_tgp_mw: u32,
}

/// Decoded InfoROM `SEN` / `EEN` / `DEN` thermal/enablement sensor object (`"3s2bwb26d"`, 112B, `_nv037353rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomSen {
    pub header: InfoRomObjectHeader,
    /// Odd-parity bit computed by `_nv037098rm` over the 26-dword array.
    pub parity_enabled: bool,
    pub first_nonzero_word: u32,
}

/// Decoded InfoROM `GXI` GSP/InfoROM metadata object (`_nv037249rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomGxi {
    pub header: InfoRomObjectHeader,
    pub activation_state: u8,
    pub metadata_len: u16,
}

/// Exact `inforomCalculateChecksum` (`_nv037353rm` / `_nv013819rm`): two's-complement 8-bit byte sum.
pub fn inforom_calculate_checksum(bytes: &[u8]) -> u8 {
    let sum = bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    0u8.wrapping_sub(sum)
}

/// Verifies an InfoROM object's byte-sum checksum (8-bit sum of all bytes == 0).
pub fn inforom_verify_checksum(bytes: &[u8]) -> bool {
    bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b)) == 0
}

/// Exact `_nv013819rm` (`0x68de8b0`): validates a 128-byte InfoROM RFR/ROX filesystem block
/// (16-byte block header + 112-byte payload). If bit 3 of `header[0]` is set, checksum is skipped.
/// Otherwise sums all 127 bytes excluding `header[8]` and checks `header[8] == 0u8.wrapping_sub(sum)`.
pub fn inforom_validate_rfr_block(header: &[u8; 16], payload: &[u8; 0x70]) -> NvStatus {
    if ((header[0] >> 3) & 1) != 0 {
        return NvStatus::OK;
    }
    let mut sum = 0u8;
    for (i, &b) in header.iter().enumerate() {
        if i != 8 {
            sum = sum.wrapping_add(b);
        }
    }
    for &b in payload.iter() {
        sum = sum.wrapping_add(b);
    }
    if header[8] == 0u8.wrapping_sub(sum) {
        NvStatus::OK
    } else {
        NvStatus(0x25) // NV_ERR_INVALID_DATA
    }
}

/// Exact `_nv013828rm` (`0x68e20c0`): validates expected 3-byte object type and packed size
/// against the raw 8-byte InfoROM object header.
pub fn inforom_validate_object_header(
    expected_type: &[u8; 3],
    expected_size: u16,
    packed: &[u8],
) -> NvStatus {
    if packed.len() < 8 {
        return NvStatus(0x25);
    }
    let actual_size = u16::from_le_bytes([packed[5], packed[6]]);
    if actual_size != expected_size {
        return NvStatus(0x25);
    }
    if packed[0] != expected_type[0]
        || packed[1] != expected_type[1]
        || packed[2] != expected_type[2]
    {
        return NvStatus(0x25);
    }
    NvStatus::OK
}

/// Exact `_nv036917rm` (`0x68e1890`): `inforomCalcPackedObjectSize(fmt)`.
/// Returns `0` on invalid format character or odd `'n'` nibble count.
pub fn inforom_packed_object_size(fmt: &[u8]) -> u32 {
    let mut i = 0usize;
    let mut total = 0u32;
    while i < fmt.len() && fmt[i] != 0 {
        let has_digits = fmt[i].is_ascii_digit();
        let mut count = 0u32;
        if has_digits {
            while i < fmt.len() && fmt[i].is_ascii_digit() {
                count = count
                    .wrapping_mul(10)
                    .wrapping_add(u32::from(fmt[i] - b'0'));
                i += 1;
            }
            if (count as u16) == 0 {
                count = 1;
            }
        } else {
            count = 1;
        }
        if i >= fmt.len() || fmt[i] == 0 {
            return 0;
        }
        let ch = fmt[i];
        i += 1;
        match ch {
            b's' | b'b' | b'x' => total = total.wrapping_add(count),
            b'w' => total = total.wrapping_add(count.wrapping_mul(2)),
            b't' => total = total.wrapping_add(count.wrapping_mul(3)),
            b'd' => total = total.wrapping_add(count.wrapping_mul(4)),
            b'q' => total = total.wrapping_add(count.wrapping_mul(8)),
            b'n' => {
                if !has_digits || (count & 1) != 0 {
                    return 0;
                }
                total = total.wrapping_add(u32::from((count as u16) >> 1));
            }
            _ => return 0,
        }
    }
    total
}

/// Exact `_nv037381rm` (`0x68e1af0`): `inforomUnpackObject(fmt, packed, unpacked)`.
/// Returns `Ok(bytes_written)` on success or `Err(NvStatus(0x44))` on format/bounds error.
pub fn inforom_unpack_object(fmt: &[u8], packed: &[u8], out: &mut [u8]) -> Result<usize, NvStatus> {
    let mut fi = 0usize;
    let mut pi = 0usize;
    let mut oi = 0usize;
    while fi < fmt.len() && fmt[fi] != 0 {
        let mut count = 1u16;
        if fmt[fi].is_ascii_digit() {
            let mut acc = 0u16;
            while fi < fmt.len() && fmt[fi].is_ascii_digit() {
                acc = acc.wrapping_mul(10).wrapping_add(u16::from(fmt[fi] - b'0'));
                fi += 1;
            }
            count = if acc == 0 { 1 } else { acc };
        }
        if fi >= fmt.len() || fmt[fi] == 0 {
            return Err(NvStatus(0x44));
        }
        let ch = fmt[fi];
        fi += 1;
        match ch {
            b'x' => {
                let n = count as usize;
                let src = packed.get(pi..pi + n).ok_or(NvStatus(0x44))?;
                let adv = (n + 3) & !3;
                if oi + adv > out.len() {
                    return Err(NvStatus(0x44));
                }
                copy_bytes(&mut out[oi..oi + n], src);
                pi += n;
                oi += adv;
            }
            b'n' => {
                if (count & 1) != 0 {
                    return Err(NvStatus(0x44));
                }
                let mut rem = count;
                while rem > 0 {
                    let b = *packed.get(pi).ok_or(NvStatus(0x44))?;
                    pi += 1;
                    if oi + 8 > out.len() {
                        return Err(NvStatus(0x44));
                    }
                    out[oi..oi + 4].copy_from_slice(&u32::from(b & 0xf).to_le_bytes());
                    out[oi + 4..oi + 8].copy_from_slice(&u32::from(b >> 4).to_le_bytes());
                    oi += 8;
                    rem -= 2;
                }
            }
            b's' | b'b' | b'w' | b't' | b'd' | b'q' => {
                for _ in 0..count {
                    match ch {
                        b's' => {
                            let b = *packed.get(pi).ok_or(NvStatus(0x44))?;
                            pi += 1;
                            if oi + 4 > out.len() {
                                return Err(NvStatus(0x44));
                            }
                            let v = (b as i8) as i32 as u32;
                            out[oi..oi + 4].copy_from_slice(&v.to_le_bytes());
                            oi += 4;
                        }
                        b'b' => {
                            let b = *packed.get(pi).ok_or(NvStatus(0x44))?;
                            pi += 1;
                            if oi + 4 > out.len() {
                                return Err(NvStatus(0x44));
                            }
                            out[oi..oi + 4].copy_from_slice(&u32::from(b).to_le_bytes());
                            oi += 4;
                        }
                        b'w' => {
                            let s = packed.get(pi..pi + 2).ok_or(NvStatus(0x44))?;
                            pi += 2;
                            if oi + 4 > out.len() {
                                return Err(NvStatus(0x44));
                            }
                            let v = u32::from(u16::from_le_bytes([s[0], s[1]]));
                            out[oi..oi + 4].copy_from_slice(&v.to_le_bytes());
                            oi += 4;
                        }
                        b't' => {
                            let s = packed.get(pi..pi + 3).ok_or(NvStatus(0x44))?;
                            pi += 3;
                            if oi + 4 > out.len() {
                                return Err(NvStatus(0x44));
                            }
                            let v =
                                u32::from(s[0]) | (u32::from(s[1]) << 8) | (u32::from(s[2]) << 16);
                            out[oi..oi + 4].copy_from_slice(&v.to_le_bytes());
                            oi += 4;
                        }
                        b'd' => {
                            let s = packed.get(pi..pi + 4).ok_or(NvStatus(0x44))?;
                            pi += 4;
                            if oi + 4 > out.len() {
                                return Err(NvStatus(0x44));
                            }
                            out[oi..oi + 4].copy_from_slice(s);
                            oi += 4;
                        }
                        b'q' => {
                            let s = packed.get(pi..pi + 8).ok_or(NvStatus(0x44))?;
                            pi += 8;
                            if oi + 8 > out.len() {
                                return Err(NvStatus(0x44));
                            }
                            out[oi..oi + 8].copy_from_slice(s);
                            oi += 8;
                        }
                        _ => unreachable!(),
                    }
                }
            }
            _ => return Err(NvStatus(0x44)),
        }
    }
    Ok(oi)
}

/// Exact `_nv037098rm` (`0x68e10f0`): scans `words` for the first non-zero 32-bit word and
/// returns `popcount(word) & 1 != 0` (used for `SEN`/`EEN`/`DEN` InfoROM objects).
pub fn inforom_first_nonzero_parity(words: &[u32]) -> bool {
    for &w in words {
        if w != 0 {
            return (w.count_ones() & 1) != 0;
        }
    }
    false
}

/// Parses and checksum-validates an 8-byte InfoROM object header.
pub fn parse_inforom_header(raw: &[u8]) -> Result<InfoRomObjectHeader, NvStatus> {
    if raw.len() < 8 {
        return Err(NvStatus(0x25));
    }
    let size = u16::from_le_bytes([raw[5], raw[6]]);
    if (size as usize) < 8 || (size as usize) > raw.len() {
        return Err(NvStatus(0x25));
    }
    if !inforom_verify_checksum(&raw[..size as usize]) {
        return Err(NvStatus(0x25));
    }
    Ok(InfoRomObjectHeader {
        object_type: [raw[0], raw[1], raw[2]],
        version: raw[3],
        subversion: raw[4],
        size,
        checksum: raw[7],
    })
}

/// Parses an InfoROM `ROM` / `RFR` / `ROX` root directory object (`_nv013760rm`).
pub fn parse_inforom_directory(raw: &[u8]) -> Result<InfoRomDirectory, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if &header.object_type != b"ROM"
        && &header.object_type != b"RFR"
        && &header.object_type != b"ROX"
    {
        return Err(NvStatus(0x25));
    }
    let max_slots = match header.size {
        0x40 => 10usize,
        0x70 => 19usize,
        _ => return Err(NvStatus(0x25)),
    };
    let mut entries = [InfoRomDirEntry {
        object_type: [0; 3],
        offset: 0,
    }; 19];
    let mut count = 0usize;
    for slot in 0..max_slots {
        let off = 0xe + slot * 5;
        let b0 = raw[off];
        let b1 = raw[off + 1];
        let b2 = raw[off + 2];
        let is_zero = b0 == 0 && b1 == 0 && b2 == 0;
        let is_erased = (b0 & b1 & b2) == 0xff;
        if !is_zero && !is_erased {
            entries[count] = InfoRomDirEntry {
                object_type: [b0, b1, b2],
                offset: u16::from_le_bytes([raw[off + 3], raw[off + 4]]),
            };
            count += 1;
        }
    }
    Ok(InfoRomDirectory {
        header,
        count: count as u8,
        entries,
    })
}

/// Parses an InfoROM `IMG` object (`"3s2bwb16b4w32b"`, 64 bytes, `_nv037086rm`).
pub fn parse_inforom_img(raw: &[u8]) -> Result<InfoRomImg, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if inforom_validate_object_header(b"IMG", 64, raw) != NvStatus::OK {
        return Err(NvStatus(0x25));
    }
    let mut version_str = [0u8; 16];
    copy_bytes(&mut version_str, &raw[8..24]);
    let flags = [
        u16::from_le_bytes([raw[24], raw[25]]),
        u16::from_le_bytes([raw[26], raw[27]]),
        u16::from_le_bytes([raw[28], raw[29]]),
        u16::from_le_bytes([raw[30], raw[31]]),
    ];
    Ok(InfoRomImg {
        header,
        version_str,
        flags,
    })
}

/// Parses an InfoROM `OBD` board info object (`"3s2bwbd116b"` 128B or `"3s2bwbd111b3d89b"` 224B).
pub fn parse_inforom_obd(raw: &[u8]) -> Result<InfoRomObd, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if &header.object_type != b"OBD" || header.size < 128 {
        return Err(NvStatus(0x25));
    }
    let build_date = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let mut marketing_name = [0u8; 24];
    let mut serial_number = [0u8; 16];
    let mut part_number = [0u8; 20];
    copy_bytes(&mut marketing_name, &raw[12..36]);
    copy_bytes(&mut serial_number, &raw[36..52]);
    copy_bytes(&mut part_number, &raw[52..72]);
    Ok(InfoRomObd {
        header,
        build_date,
        marketing_name,
        serial_number,
        part_number,
    })
}

/// Parses an InfoROM `OEM` object (`"3s2bwb504b"`, 512 bytes, `_nv037346rm`).
pub fn parse_inforom_oem(raw: &[u8]) -> Result<InfoRomOem, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if inforom_validate_object_header(b"OEM", 512, raw) != NvStatus::OK {
        return Err(NvStatus(0x25));
    }
    let mut oem_info_prefix = [0u8; 64];
    copy_bytes(&mut oem_info_prefix, &raw[8..72]);
    Ok(InfoRomOem {
        header,
        oem_info_prefix,
        payload_len: 504,
    })
}

/// Parses an InfoROM `ECC` object (v3 / v5 / v6 aggregate SBE/DBE counts).
pub fn parse_inforom_ecc(raw: &[u8]) -> Result<InfoRomEcc, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if &header.object_type != b"ECC" || header.size < 24 {
        return Err(NvStatus(0x25));
    }
    let (sbe_total, dbe_total) = match header.version {
        3 => {
            let sbe = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as u64;
            let dbe = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as u64;
            (sbe, dbe)
        }
        5 | 6 => {
            let sbe = u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]);
            let dbe = u64::from_le_bytes([
                raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
            ]);
            (sbe, dbe)
        }
        _ => return Err(NvStatus(0x56)), // NV_ERR_NOT_SUPPORTED
    };
    Ok(InfoRomEcc {
        header,
        sbe_total,
        dbe_total,
    })
}

/// Parses an InfoROM `RRL` row-remapper log object (`_nv037182rm` / `_nv037183rm`).
pub fn parse_inforom_rrl(raw: &[u8]) -> Result<InfoRomRrl, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if &header.object_type != b"RRL" || header.size < 20 {
        return Err(NvStatus(0x25));
    }
    let flags = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let raw_max = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
    let max_entry_count = if raw_max.wrapping_sub(1) > 0x1ff {
        0x200
    } else {
        raw_max
    };
    let valid_entries = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
    Ok(InfoRomRrl {
        header,
        flags,
        max_entry_count,
        valid_entries,
    })
}

/// Parses an InfoROM `PBL` page-blacklist object (v2.00 `"3s2bwb3b128q5b"`,
/// v2.01 `"3s2bwb3b40q5b"`, v3.00 `"3s2bwb3b128q64d1b"`).
pub fn parse_inforom_pbl(raw: &[u8]) -> Result<InfoRomPbl, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if &header.object_type != b"PBL" || header.size < 16 {
        return Err(NvStatus(0x25));
    }
    let max_entries = match (header.version, header.subversion) {
        (2, 0) => 128u16,
        (2, 1) => 40u16,
        (3, 0) => 128u16,
        _ => return Err(NvStatus(0x56)),
    };
    let page_size_log2 = raw[8];
    let retired_count = raw[9];
    let mut sample_pages = [0u64; 8];
    let avail = ((header.size as usize).saturating_sub(11)) / 8;
    let take = (retired_count as usize).min(avail).min(8);
    for (idx, dst) in sample_pages.iter_mut().enumerate().take(take) {
        let off = 11 + idx * 8;
        *dst = u64::from_le_bytes([
            raw[off],
            raw[off + 1],
            raw[off + 2],
            raw[off + 3],
            raw[off + 4],
            raw[off + 5],
            raw[off + 6],
            raw[off + 7],
        ]);
    }
    Ok(InfoRomPbl {
        header,
        page_size_log2,
        retired_count,
        max_entries,
        sample_pages,
    })
}

/// Parses an InfoROM `PWR` power/TGP limits object.
pub fn parse_inforom_pwr(raw: &[u8]) -> Result<InfoRomPwr, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if &header.object_type != b"PWR" || header.size < 20 {
        return Err(NvStatus(0x25));
    }
    Ok(InfoRomPwr {
        header,
        rated_tgp_mw: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
        max_tgp_mw: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        min_tgp_mw: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
    })
}

/// Parses an InfoROM `SEN` / `EEN` / `DEN` object (`"3s2bwb26d"`, 112 bytes, `_nv037353rm`).
pub fn parse_inforom_sen(raw: &[u8]) -> Result<InfoRomSen, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if (&header.object_type != b"SEN"
        && &header.object_type != b"EEN"
        && &header.object_type != b"DEN")
        || header.size != 112
    {
        return Err(NvStatus(0x25));
    }
    let mut words = [0u32; 26];
    let mut first_nonzero_word = 0u32;
    for (idx, dst) in words.iter_mut().enumerate() {
        let off = 8 + idx * 4;
        let w = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        *dst = w;
        if first_nonzero_word == 0 && w != 0 {
            first_nonzero_word = w;
        }
    }
    Ok(InfoRomSen {
        header,
        parity_enabled: inforom_first_nonzero_parity(&words),
        first_nonzero_word,
    })
}

/// Parses an InfoROM `GXI` GSP/InfoROM metadata object (`_nv037249rm`).
pub fn parse_inforom_gxi(raw: &[u8]) -> Result<InfoRomGxi, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if &header.object_type != b"GXI" || header.size < 16 {
        return Err(NvStatus(0x25));
    }
    let activation_state = raw[8];
    Ok(InfoRomGxi {
        header,
        activation_state,
        metadata_len: header.size.saturating_sub(8),
    })
}

// ---------------------------------------------------------------------------
// Board-SKU Quirk Flags Across Maxwell–Blackwell
// ---------------------------------------------------------------------------

/// Board-SKU and architecture quirk flags across Maxwell–Blackwell (`0x11..=0x1b`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoardSkuQuirks {
    pub requires_pmu_devinit: bool,
    pub gsp_rm_default: bool,
    pub row_remapper_supported: bool,
    pub confidential_compute_capable: bool,
    pub headless_compute_sku: bool,
    pub power_capping_supported: bool,
    pub ecc_inforom_expected: bool,
}

impl BoardSkuQuirks {
    /// Derives board-SKU quirk flags from `(boot42_arch, boot42_impl, pci_device_id)`.
    pub const fn for_sku(boot42_arch: u32, boot42_impl: u32, pci_device_id: u16) -> Self {
        let is_pre_gsp = boot42_arch <= 0x14;
        let is_hopper_or_newer = boot42_arch >= 0x18 && boot42_arch != 0x19;
        let is_ampere_or_newer = boot42_arch >= 0x17;
        let is_gb20b = boot42_arch == 0x1b && boot42_impl == 0xb;
        let headless_compute_sku = matches!(
            pci_device_id,
            0x15f7
                | 0x15f8
                | 0x15f9
                | 0x1db1
                | 0x1db4
                | 0x1db5
                | 0x1db6
                | 0x1db8
                | 0x1e09
                | 0x1eb8
                | 0x1f0b
                | 0x1f0c
                | 0x20b0
                | 0x20b2
                | 0x20b5
                | 0x20b9
                | 0x220a
                | 0x220d
                | 0x2330
                | 0x2331
                | 0x2900
                | 0x2901
        );
        Self {
            requires_pmu_devinit: is_pre_gsp,
            gsp_rm_default: boot42_arch > 0x15 && !is_gb20b,
            row_remapper_supported: is_ampere_or_newer,
            confidential_compute_capable: is_hopper_or_newer,
            headless_compute_sku,
            power_capping_supported: boot42_arch >= 0x11,
            ecc_inforom_expected: headless_compute_sku,
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::path::Path;
    use std::vec;

    /// The P104-100 is admitted to Devinit but never to the shortcut, and an unknown
    /// neighbour stays refused: `0x1b82` is a GP104-class id this crate has no executor for,
    /// so admitting it would send it into the cold sequence without a board match.
    #[test]
    fn gp104_admission_names_the_p104_100_and_refuses_unknown_ids() {
        for device in [TESLA_P4, P104_100, GTX_1070] {
            assert!(gp104_devinit_admitted(device), "{device:#06x}");
        }
        for device in [TESLA_P100, 0x1b82, 0x0000, u16::MAX] {
            assert!(!gp104_devinit_admitted(device), "{device:#06x}");
        }

        assert!(gp104_trusts_preset_local_memory_range(GTX_1070));
        for device in [TESLA_P4, P104_100, TESLA_P100, 0x1b82] {
            assert!(
                !gp104_trusts_preset_local_memory_range(device),
                "{device:#06x}"
            );
        }
    }

    #[test]
    fn p4_vram_requires_completed_post_and_valid_geometry() {
        use crate::gpu::acr_load::tests::model;

        for post in [0, u32::MAX, 0xbad0_0002] {
            let mut io = model("fail=", &std::format!("2240c={post:x}"), "", &[]);
            assert_eq!(gp104_posted_vram_bytes(&mut io), None);
            assert_eq!(io.trace.len(), 1);
        }
        for (geometry, bytes) in [
            (0, None),
            (0xbad0_0208, None),
            (u32::MAX, None),
            (0x4000_0208, Some(7680_u64 << 20)),
            (0x0000_0208, Some(8192_u64 << 20)),
        ] {
            let mut io = model(
                "fail=",
                &std::format!("2240c=2 100ce0={geometry:x}"),
                "",
                &[],
            );
            assert_eq!(gp104_posted_vram_bytes(&mut io), bytes);
            assert_eq!(
                io.trace,
                ["r:2240c:2", &std::format!("r:100ce0:{geometry:x}")]
            );
        }
    }

    #[test]
    fn gp104_devinit_preparation_matches_original() {
        use crate::gpu::acr_load::tests::model;

        for row in include_str!("../../../../tests/oracles/gp104-devinit-prepare.txt").lines() {
            let mut fields = row.split('|');
            let gpu_4de4 = fields.next().unwrap() == "1";
            let mut io = model("fail=", fields.next().unwrap(), "", &[]);
            gp104_prepare_devinit(&mut io, gpu_4de4).unwrap();
            assert_eq!(io.trace.join(" "), fields.next().unwrap(), "{row}");
        }
    }

    #[test]
    fn gp104_preos_matches_original() {
        use crate::gpu::acr_load::tests::model;

        for row in include_str!("../../../../tests/oracles/gp104-preos.txt").lines() {
            let mut fields = row.split('|');
            let mut io = model("fail=", fields.next().unwrap(), fields.next().unwrap(), &[]);
            let status = u32::from_str_radix(fields.next().unwrap(), 16).unwrap();
            assert_eq!(gp104_preos(&mut io), Ok(NvStatus(status)), "{row}");
            assert_eq!(io.trace.join(" "), fields.next().unwrap(), "{row}");
        }
    }

    #[test]
    #[ignore = "requires the captured Tesla P4 board PROM"]
    fn packs_gp104_devinit_like_the_original() {
        use crate::gpu::wpr_blob::tests::sha256;

        let path = std::env::var_os("NV_RS_P4_PROM").expect("set the path to the P4 PROM");
        let rom = std::fs::read(path).unwrap();
        assert_eq!(
            sha256(&rom),
            "3b88ad0a6e69eb90898bd53f4fbca449ca1435f6ca13071a319c0392a14d3208"
        );
        let img = parse_devinit_from_rom(&rom).unwrap();
        let mut code = vec![0xa5; MAX_DEVINIT_DMA_BYTES];
        let mut data = vec![0xa5; MAX_DEVINIT_DMA_BYTES];
        let packed = pack_devinit_buffers(&rom, &img, &mut code, &mut data).unwrap();
        // Both digests include the padding written by 580.178.04 _nv000288rm.
        assert_eq!(
            (packed.code_buf_size, packed.data_buf_size),
            (0x3a00, 0x5900)
        );
        assert_eq!(
            sha256(&code[..packed.code_buf_size as usize]),
            "f74218b0e31a41b7da7570504e487ebdd77c7cd5dc9185a1115e1c7d7d79ae7a"
        );
        assert_eq!(
            sha256(&data[..packed.data_buf_size as usize]),
            "b0d09ee425ea0ef634ba41c7809911677b7332a8900cdcf07a13d7e0f0cab39c"
        );
    }

    #[test]
    fn parses_real_gv100_prom_and_packs_devinit_buffers() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/physical/prom-b3.bin");
        if !path.exists() {
            return;
        }
        let rom = std::fs::read(&path).unwrap();
        let img = parse_devinit_from_rom(&rom).expect("real GV100 PROM must parse");
        assert_eq!(img.ucode_rom_offset, 0x2ad98);
        assert_eq!(img.imem_load_size, 0x54a0);
        assert_eq!(img.imem_sec_base, 0x200);
        assert_eq!(img.imem_sec_size, 0x52a0);
        assert_eq!(img.dmem_load_size, 0x5f0);
        assert_eq!(img.tables_dmem_off, 0x5f0);
        assert_eq!(img.tables_size, 0x810);
        assert_eq!(img.scripts_dmem_off, 0xe00);
        assert_eq!(img.scripts_size, 0x46b4);
        assert_eq!(img.boot_status_dmem_off, Some(0x3a8));

        let mut code = vec![0u8; 0x8000];
        let mut data = vec![0u8; 0x8000];
        let packed = pack_devinit_buffers(&rom, &img, &mut code, &mut data).unwrap();
        assert_eq!(packed.code_buf_size, 0x5500);
        assert_eq!(packed.data_buf_size, 0x5500);
        assert_eq!(packed.non_sec_code_off, 0);
        assert_eq!(packed.non_sec_code_size, 0x200);
        assert_eq!(packed.sec_code_off, 0x200);
        assert_eq!(packed.sec_code_size, 0x5300);

        let desc = build_pmu_bl_desc(&packed, 0x1_2345_6000, 0x2_3456_7000);
        assert_eq!(u32::from_le_bytes(desc[0x20..0x24].try_into().unwrap()), 4);
        assert_eq!(
            u64::from_le_bytes(desc[0x24..0x2c].try_into().unwrap()),
            0x1_2345_6000
        );
        assert_eq!(u32::from_le_bytes(desc[0x2c..0x30].try_into().unwrap()), 0);
        assert_eq!(
            u32::from_le_bytes(desc[0x30..0x34].try_into().unwrap()),
            0x200
        );
        assert_eq!(
            u32::from_le_bytes(desc[0x34..0x38].try_into().unwrap()),
            0x200
        );
        assert_eq!(
            u32::from_le_bytes(desc[0x38..0x3c].try_into().unwrap()),
            0x5300
        );
        assert_eq!(
            u64::from_le_bytes(desc[0x40..0x48].try_into().unwrap()),
            0x2_3456_7000
        );
        assert_eq!(
            u32::from_le_bytes(desc[0x48..0x4c].try_into().unwrap()),
            0x5500
        );
    }

    fn finalize_inforom(buf: &mut [u8], tag: &[u8; 3], ver: u8, subver: u8) {
        let sz = buf.len() as u16;
        buf[0..3].copy_from_slice(tag);
        buf[3] = ver;
        buf[4] = subver;
        buf[5..7].copy_from_slice(&sz.to_le_bytes());
        buf[7] = 0;
        buf[7] = inforom_calculate_checksum(buf);
    }

    #[test]
    fn inforom_format_size_unpack_checksum_and_all_objects_parse() {
        // Exact _nv036917rm sizes
        assert_eq!(inforom_packed_object_size(b"3s2bwb"), 8);
        assert_eq!(inforom_packed_object_size(b"3s2bwb16b4w32b"), 64);
        assert_eq!(inforom_packed_object_size(b"3s2bwbd116b"), 128);
        assert_eq!(inforom_packed_object_size(b"3s2bwbd111b3d89b"), 224);
        assert_eq!(inforom_packed_object_size(b"3s2bwb504b"), 512);
        assert_eq!(inforom_packed_object_size(b"3s2bwb26d"), 112);
        assert_eq!(inforom_packed_object_size(b"3s2bwb3b128q5b"), 1040);
        assert_eq!(inforom_packed_object_size(b"3s2bwb3b40q5b"), 336);
        assert_eq!(inforom_packed_object_size(b"3s2bwb3b128q64d1b"), 1292);
        assert_eq!(inforom_packed_object_size(b"3n"), 0); // odd nibbles rejected

        // RFR 128B block validation (_nv013819rm)
        let mut rfr_hdr = [0u8; 16];
        let mut rfr_pay = [0x11u8; 0x70];
        rfr_hdr[0] = 0x01; // bit 3 clear -> checksum enforced
        rfr_hdr[1..4].copy_from_slice(b"OBD");
        let mut sum = 0u8;
        for (i, &b) in rfr_hdr.iter().enumerate() {
            if i != 8 {
                sum = sum.wrapping_add(b);
            }
        }
        for &b in &rfr_pay {
            sum = sum.wrapping_add(b);
        }
        rfr_hdr[8] = 0u8.wrapping_sub(sum);
        assert_eq!(inforom_validate_rfr_block(&rfr_hdr, &rfr_pay), NvStatus::OK);
        rfr_pay[0] ^= 1;
        assert_eq!(
            inforom_validate_rfr_block(&rfr_hdr, &rfr_pay),
            NvStatus(0x25)
        );
        rfr_hdr[0] |= 1 << 3; // skip bit
        assert_eq!(inforom_validate_rfr_block(&rfr_hdr, &rfr_pay), NvStatus::OK);

        // ROM directory (_nv013760rm)
        let mut rom_dir = [0u8; 0x40];
        rom_dir[0x0e..0x13].copy_from_slice(&[b'O', b'B', b'D', 0x00, 0x01]);
        rom_dir[0x13..0x18].copy_from_slice(&[0xff, 0xff, 0xff, 0x00, 0x00]);
        rom_dir[0x18..0x1d].copy_from_slice(&[b'I', b'M', b'G', 0x40, 0x02]);
        finalize_inforom(&mut rom_dir, b"ROM", 1, 0);
        let dir = parse_inforom_directory(&rom_dir).unwrap();
        assert_eq!(dir.count, 2);
        assert_eq!(&dir.entries[0].object_type, b"OBD");
        assert_eq!(dir.entries[0].offset, 0x0100);
        assert_eq!(&dir.entries[1].object_type, b"IMG");
        assert_eq!(dir.entries[1].offset, 0x0240);

        // IMG
        let mut img = [0u8; 64];
        img[8..24].copy_from_slice(b"G500.0200.00.02\0");
        finalize_inforom(&mut img, b"IMG", 1, 0);
        let parsed_img = parse_inforom_img(&img).unwrap();
        assert_eq!(&parsed_img.version_str[..15], b"G500.0200.00.02");

        // OBD
        let mut obd = [0u8; 128];
        obd[8..12].copy_from_slice(&0x5a00_1234u32.to_le_bytes());
        obd[12..22].copy_from_slice(b"Tesla V100");
        obd[36..44].copy_from_slice(b"03245180");
        obd[52..62].copy_from_slice(b"692-2G500-");
        finalize_inforom(&mut obd, b"OBD", 1, 0);
        let parsed_obd = parse_inforom_obd(&obd).unwrap();
        assert_eq!(parsed_obd.build_date, 0x5a00_1234);
        assert_eq!(&parsed_obd.marketing_name[..10], b"Tesla V100");

        // OEM
        let mut oem = [0u8; 512];
        oem[8..14].copy_from_slice(b"NVIDIA");
        finalize_inforom(&mut oem, b"OEM", 1, 0);
        assert_eq!(
            &parse_inforom_oem(&oem).unwrap().oem_info_prefix[..6],
            b"NVIDIA"
        );

        // ECC v5
        let mut ecc = [0u8; 32];
        ecc[8..16].copy_from_slice(&42u64.to_le_bytes());
        ecc[16..24].copy_from_slice(&3u64.to_le_bytes());
        finalize_inforom(&mut ecc, b"ECC", 5, 0);
        let parsed_ecc = parse_inforom_ecc(&ecc).unwrap();
        assert_eq!((parsed_ecc.sbe_total, parsed_ecc.dbe_total), (42, 3));

        // RRL clamping (_nv037182rm)
        let mut rrl = [0u8; 32];
        rrl[12..16].copy_from_slice(&0u32.to_le_bytes()); // 0 -> clamped to 0x200
        rrl[16..20].copy_from_slice(&7u32.to_le_bytes());
        finalize_inforom(&mut rrl, b"RRL", 1, 0);
        let parsed_rrl = parse_inforom_rrl(&rrl).unwrap();
        assert_eq!(parsed_rrl.max_entry_count, 0x200);
        assert_eq!(parsed_rrl.valid_entries, 7);

        // PBL v2.01
        let mut pbl = [0u8; 40];
        pbl[8] = 12;
        pbl[9] = 1;
        pbl[11..19].copy_from_slice(&0x1234_5000u64.to_le_bytes());
        finalize_inforom(&mut pbl, b"PBL", 2, 1);
        let parsed_pbl = parse_inforom_pbl(&pbl).unwrap();
        assert_eq!(parsed_pbl.max_entries, 40);
        assert_eq!(parsed_pbl.sample_pages[0], 0x1234_5000);

        // PWR
        let mut pwr = [0u8; 24];
        pwr[8..12].copy_from_slice(&300_000u32.to_le_bytes());
        pwr[12..16].copy_from_slice(&350_000u32.to_le_bytes());
        pwr[16..20].copy_from_slice(&150_000u32.to_le_bytes());
        finalize_inforom(&mut pwr, b"PWR", 1, 0);
        let parsed_pwr = parse_inforom_pwr(&pwr).unwrap();
        assert_eq!(parsed_pwr.rated_tgp_mw, 300_000);

        // SEN (_nv037098rm popcount parity)
        let mut sen = [0u8; 112];
        sen[12..16].copy_from_slice(&0b1011u32.to_le_bytes()); // popcount=3 -> odd -> true
        finalize_inforom(&mut sen, b"SEN", 1, 0);
        let parsed_sen = parse_inforom_sen(&sen).unwrap();
        assert!(parsed_sen.parity_enabled);
        assert_eq!(parsed_sen.first_nonzero_word, 0b1011);

        // GXI
        let mut gxi = [0u8; 24];
        gxi[8] = 1;
        finalize_inforom(&mut gxi, b"GXI", 1, 0);
        assert_eq!(parse_inforom_gxi(&gxi).unwrap().activation_state, 1);

        // Board SKU quirks
        let v100 = BoardSkuQuirks::for_sku(0x14, 0x0, 0x1db5);
        assert!(v100.requires_pmu_devinit && !v100.gsp_rm_default && v100.headless_compute_sku);
        let h100 = BoardSkuQuirks::for_sku(0x18, 0x0, 0x2330);
        assert!(
            h100.gsp_rm_default && h100.confidential_compute_capable && h100.row_remapper_supported
        );
    }

    #[test]
    fn pack_devinit_buffers_rejects_truncated_rom_slices_without_panicking() {
        let img = DevinitImage {
            ucode_rom_offset: 0x100,
            imem_phys_base: 0,
            imem_load_size: 0x200,
            imem_virt_base: 0,
            imem_sec_base: 0,
            imem_sec_size: 0,
            dmem_offset: 0x200,
            dmem_phys_base: 0,
            dmem_load_size: 0x100,
            boot_status_dmem_off: None,
            tables_dmem_off: 0x100,
            tables_rom_off: 0x400,
            tables_size: 0x40,
            scripts_dmem_off: 0x140,
            scripts_rom_off: 0x440,
            scripts_size: 0x40,
        };
        let short_rom = [0u8; 0x180]; // too short for imem_load_size
        let mut code_buf = [0u8; 0x400];
        let mut data_buf = [0u8; 0x400];
        assert_eq!(
            pack_devinit_buffers(&short_rom, &img, &mut code_buf, &mut data_buf),
            Err(Error::Truncated)
        );

        let mut bad_dst = img;
        bad_dst.imem_phys_base = u32::MAX;
        let full_rom = [0u8; 0x800];
        assert_eq!(
            pack_devinit_buffers(&full_rom, &bad_dst, &mut code_buf, &mut data_buf),
            Err(Error::BufferTooSmall)
        );
    }
}
