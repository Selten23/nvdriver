//! P104-100 cold POST experiment. PIO and bounds adapted from Andy-Mask's
//! GP102 implementation. Nouveau nv134 selects gm200_devinit and gp102_pmu.
//! The private P104 cold probe calls the inspect and run entry points through
//! `kernel/gp104_cold.rs`.

use super::{
    falcon_imem,
    registers::RegisterIo,
    vbios_devinit::{self, PascalDevinit},
};
use nv_rs_abi::NvStatus;

const PMU: u32 = 0x10a000;
const BOOT0: u32 = 0;
const POST: u32 = vbios_devinit::REG_DEVINIT_COMPLETED;
const POSTED: u32 = vbios_devinit::DEVINIT_COMPLETED_BIT;
const FB_RANGE: u32 = 0x100ce0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DevinitError {
    Rom(vbios_devinit::Error),
    Register(NvStatus),
    Imem(falcon_imem::Error),
    State,
    Layout,
    Timeout,
    NotPosted,
}

impl From<NvStatus> for DevinitError {
    fn from(value: NvStatus) -> Self {
        Self::Register(value)
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Preflight = 1,
    Consume,
    PmuReset,
    ValidateAfterReset,
    BootImem,
    SecureImem,
    DataDmem,
    ResolveDmem,
    TableDmem,
    ScriptDmem,
    Launch,
    WaitMailbox,
    WaitPost,
    FirstReadback,
    Finish,
    FinalReadback,
    Complete,
}

/// The provider holds the device and exclusive BAR0/PMU ownership across
/// the entire call, including an independently verified cold reset epoch.
pub trait DevinitIo: RegisterIo {
    fn phase(&mut self, _: Phase) {}
    /// Verify the actual PCI ID, memory decoding, clocks, reset epoch, and
    /// that these exact bytes came from this physical board. A matching ROM
    /// PCI ID alone cannot establish provenance. No device writes here.
    fn verify_cold_board_rom(&mut self, rom: &[u8]) -> Result<(), NvStatus>;
    /// Mark this reset epoch consumed before the first write. Keep it
    /// quarantined on error, including partial I/O. No device writes here.
    fn quarantine_before_pmu_write(&mut self) -> Result<(), NvStatus>;
    fn delay_us(&mut self, us: u32) -> Result<(), NvStatus>;
    /// Handle board-specific PRE_OS/fan policy under the same ownership.
    /// Keep the epoch quarantined until the outer owner handles the result.
    fn finish_devinit(&mut self) -> Result<(), NvStatus>;
}

fn checked_read(io: &mut impl RegisterIo, offset: u32) -> Result<u32, DevinitError> {
    let value = io.read32(offset)?;
    if value == u32::MAX || value >> 20 == 0xbad {
        return Err(DevinitError::State);
    }
    Ok(value)
}

fn require_cold(io: &mut impl RegisterIo) -> Result<u32, DevinitError> {
    let boot0 = checked_read(io, BOOT0)?;
    if (boot0 >> 20) & 0x1ff != 0x134
        || checked_read(io, POST)? & POSTED != 0
        || checked_read(io, FB_RANGE)? != 0
    {
        return Err(DevinitError::State);
    }
    Ok(boot0)
}

fn posted_fb(io: &mut impl RegisterIo, boot0: u32) -> Result<u32, DevinitError> {
    if checked_read(io, BOOT0)? != boot0 || checked_read(io, POST)? & POSTED == 0 {
        return Err(DevinitError::NotPosted);
    }
    let raw = checked_read(io, FB_RANGE)?;
    if crate::mmu::vram::usable_bytes(raw) <= 512 << 20 {
        return Err(DevinitError::NotPosted);
    }
    Ok(raw)
}

fn aligned_span(at: u32, bytes: usize, cap: u32, align: u32) -> bool {
    bytes != 0
        && bytes <= u32::MAX as usize
        && at.is_multiple_of(align)
        && bytes.is_multiple_of(align as usize)
        && at.checked_add(bytes as u32).is_some_and(|end| end <= cap)
}

fn padded_imem(bytes: usize) -> Option<u32> {
    u32::try_from(bytes)
        .ok()?
        .checked_add(255)
        .map(|n| n & !255)
}

fn imem_ok(at: u32, bytes: usize, cap: u32) -> bool {
    bytes != 0
        && bytes.is_multiple_of(4)
        && at.is_multiple_of(256)
        && padded_imem(bytes)
            .and_then(|n| at.checked_add(n))
            .is_some_and(|end| end <= cap)
}

fn validate(program: &PascalDevinit<'_>, cfg: u32) -> Result<u32, DevinitError> {
    // Falcon ports here use a 16-bit byte offset. Refuse larger geometry
    // rather than silently truncate the register address.
    let imem = (cfg & 0x1ff) * 256;
    let dmem = super::wpr_blob::dmem_bytes(cfg);
    if imem > 0x10000 || dmem > 0x10000 {
        return Err(DevinitError::Layout);
    }
    if !imem_ok(program.boot_dest, program.boot.len(), imem)
        || !imem_ok(program.code_dest, program.code.len(), imem)
        || program
            .boot_dest
            .checked_add(padded_imem(program.boot.len()).ok_or(DevinitError::Layout)?)
            != Some(program.code_dest)
        || program.entry < program.boot_dest
        || program.entry >= program.code_dest
        || program.entry & 3 != 0
        || !aligned_span(program.data_dest, program.data.len(), dmem, 4)
        || !aligned_span(
            program.args.checked_add(8).ok_or(DevinitError::Layout)?,
            4,
            dmem,
            4,
        )
        || program.tables.is_empty()
        || program.tables_pio.len() != program.tables.len().div_ceil(4) * 4
        || !core::ptr::eq(program.tables_pio.as_ptr(), program.tables.as_ptr())
        || program.scripts.is_empty()
        || program.scripts_pio.len() != program.scripts.len().div_ceil(4) * 4
        || !core::ptr::eq(program.scripts_pio.as_ptr(), program.scripts.as_ptr())
    {
        return Err(DevinitError::Layout);
    }
    Ok(dmem)
}

struct Relative<'a, I>(&'a mut I);
impl<I: RegisterIo> RegisterIo for Relative<'_, I> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.0.read32(PMU + offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.0.write32(PMU + offset, value)
    }
}

fn imem(io: &mut impl RegisterIo, at: u32, bytes: &[u8], secure: bool) -> Result<(), DevinitError> {
    // Reuse the shared loader for original words, then pad the last 256B
    // block exactly as the Linux PMU PIO loader does.
    falcon_imem::load(
        &mut Relative(io),
        bytes,
        falcon_imem::Transfer {
            destination: at,
            bytes: bytes.len() as u32,
            secure: u32::from(secure),
            tag: at,
            port: 0,
        },
        0x4000,
    )
    .map_err(DevinitError::Imem)?;
    let padded = padded_imem(bytes.len()).ok_or(DevinitError::Layout)?;
    for _ in bytes.len() as u32 / 4..padded / 4 {
        io.write32(PMU + 0x184, 0)?;
    }
    Ok(())
}

fn dmem(io: &mut impl RegisterIo, at: u32, bytes: &[u8]) -> Result<(), NvStatus> {
    io.write32(PMU + 0x1c0, 0x01000000 | at)?;
    for &word in bytes.as_chunks::<4>().0 {
        io.write32(PMU + 0x1c4, u32::from_le_bytes(word))?;
    }
    Ok(())
}
fn dmem_word(io: &mut impl RegisterIo, at: u32, cap: u32) -> Result<u32, DevinitError> {
    if !aligned_span(at, 4, cap, 4) {
        return Err(DevinitError::Layout);
    }
    io.write32(PMU + 0x1c0, at)?;
    // DMEM contents are firmware data, not PRI register status. The
    // subsequent pointer/span checks reject nonsensical addresses.
    Ok(io.read32(PMU + 0x1c4)?)
}

fn wait<I: DevinitIo>(
    io: &mut I,
    reg: u32,
    mask: u32,
    expected: u32,
    attempts: u32,
    delay: u32,
) -> Result<(), DevinitError> {
    for i in 0..attempts {
        if checked_read(io, reg)? & mask == expected {
            return Ok(());
        }
        if i + 1 < attempts {
            io.delay_us(delay)?;
        }
    }
    Err(DevinitError::Timeout)
}

/// GP104 PMU reset leaf, from Nouveau falcon/gm200.c and gp102.c:
/// disable interrupts/interface, reset engine, then enable/reset again.
/// The provider has already established actual clocks, exclusive PMU
/// ownership and a safe cold state. No PMC clock policy is invented here.
fn reset_pmu<I: DevinitIo>(io: &mut I, boot0: u32) -> Result<(), DevinitError> {
    let interface = checked_read(io, PMU + 0x048)?;
    io.write32(PMU + 0x048, interface & !3)?;
    io.write32(PMU + 0x014, u32::MAX)?;
    for _ in 0..2 {
        let reset = checked_read(io, PMU + 0x3c0)?;
        io.write32(PMU + 0x3c0, reset | 1)?;
        io.delay_us(10)?;
        let reset = checked_read(io, PMU + 0x3c0)?;
        io.write32(PMU + 0x3c0, reset & !1)?;
        let mailbox = checked_read(io, PMU + 0x040)?;
        io.write32(PMU + 0x040, mailbox)?;
        wait(io, PMU + 0x10c, 6, 0, 1001, 10)?;
    }
    io.write32(PMU + 0x084, boot0)?;
    Ok(())
}

fn prepare_p104<'a>(
    io: &mut impl DevinitIo,
    board_rom: &'a [u8],
) -> Result<(u32, PascalDevinit<'a>, u32), DevinitError> {
    prepare_board(io, board_rom, vbios_devinit::P104_100)
}

fn prepare_board<'a>(
    io: &mut impl DevinitIo,
    board_rom: &'a [u8],
    device: u16,
) -> Result<(u32, PascalDevinit<'a>, u32), DevinitError> {
    let boot0 = require_cold(io)?;
    io.verify_cold_board_rom(board_rom)?;
    let program =
        vbios_devinit::parse_board_devinit(board_rom, device).map_err(DevinitError::Rom)?;
    let cap = validate(&program, checked_read(io, PMU + 0x108)?)?;
    if require_cold(io)? != boot0 {
        return Err(DevinitError::State);
    }
    Ok((boot0, program, cap))
}

/// Validate the cold snapshot and ROM layout without a PMU write.
pub fn inspect_p104_cold_devinit(
    io: &mut impl DevinitIo,
    board_rom: &[u8],
) -> Result<(), DevinitError> {
    prepare_p104(io, board_rom).map(|_| ())
}

/// Explicit cold-test entry. A completed POST returns the unchanged raw
/// PFB register observed on this board. ACR and VRAM admission are outside
/// this function and require independent validation.
pub fn run_p104_cold_devinit(
    io: &mut impl DevinitIo,
    board_rom: &[u8],
) -> Result<u32, DevinitError> {
    run_board_cold_devinit(io, board_rom, vbios_devinit::P104_100)
}

/// The same cold sequence for any Pascal board, with the expected PCI device supplied by
/// the caller. GP100 (0x15f8) and GP104 (0x1b87) share the PMU Falcon devinit protocol;
/// only the board ROM and the FETCH geometry differ, and both come from the ROM itself.
pub fn run_board_cold_devinit(
    io: &mut impl DevinitIo,
    board_rom: &[u8],
    device: u16,
) -> Result<u32, DevinitError> {
    io.phase(Phase::Preflight);
    let (boot0, program, cap) = prepare_board(io, board_rom, device)?;
    io.phase(Phase::Consume);
    io.quarantine_before_pmu_write()?;
    io.phase(Phase::PmuReset);
    reset_pmu(io, boot0)?;
    io.phase(Phase::ValidateAfterReset);
    if validate(&program, checked_read(io, PMU + 0x108)?)? != cap {
        return Err(DevinitError::State);
    }
    io.phase(Phase::BootImem);
    imem(io, program.boot_dest, program.boot, false)?;
    io.phase(Phase::SecureImem);
    imem(io, program.code_dest, program.code, true)?;
    io.phase(Phase::DataDmem);
    dmem(io, program.data_dest, program.data)?;
    io.phase(Phase::ResolveDmem);
    let args = dmem_word(io, program.args + 8, cap)?;
    let tables = dmem_word(io, args.checked_add(8).ok_or(DevinitError::Layout)?, cap)?;
    let scripts = dmem_word(io, args.checked_add(16).ok_or(DevinitError::Layout)?, cap)?;
    if !aligned_span(tables, program.tables_pio.len(), cap, 4)
        || !aligned_span(scripts, program.scripts_pio.len(), cap, 4)
        || (tables < scripts + program.scripts_pio.len() as u32
            && scripts < tables + program.tables_pio.len() as u32)
    {
        return Err(DevinitError::Layout);
    }
    io.phase(Phase::TableDmem);
    dmem(io, tables, program.tables_pio)?;
    io.phase(Phase::ScriptDmem);
    dmem(io, scripts, program.scripts_pio)?;
    io.phase(Phase::Launch);
    io.write32(PMU + 0x040, 0x5000)?;
    io.write32(PMU + 0x104, program.entry)?;
    io.write32(PMU + 0x10c, 0)?;
    io.write32(PMU + 0x100, 2)?;
    io.phase(Phase::WaitMailbox);
    wait(io, PMU + 0x040, 0x2000, 0x2000, 20001, 100)?;
    io.phase(Phase::WaitPost);
    wait(io, POST, POSTED, POSTED, 1001, 10)?;
    io.phase(Phase::FirstReadback);
    let fb_raw = posted_fb(io, boot0)?;
    io.phase(Phase::Finish);
    io.finish_devinit()?;
    io.phase(Phase::FinalReadback);
    if posted_fb(io, boot0)? != fb_raw {
        return Err(DevinitError::NotPosted);
    }
    io.phase(Phase::Complete);
    Ok(fb_raw)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{vec, vec::Vec};

    struct Mock {
        boot0: u32,
        post: u32,
        fb: u32,
        hwcfg: u32,
        args: [u32; 3],
        trusted: bool,
        mailbox_complete: bool,
        post_result: Option<u32>,
        consumed: bool,
        started: bool,
        finished: bool,
        fail_write: Option<u32>,
        dmem_pointer: u32,
        phase: Option<Phase>,
        writes: Vec<(u32, u32)>,
    }

    impl Default for Mock {
        fn default() -> Self {
            Self {
                boot0: 0x1340_00a1,
                post: 0,
                fb: 0,
                hwcfg: (1 << 11) | 4,
                args: [0x80, 0x100, 0x200],
                trusted: true,
                mailbox_complete: true,
                post_result: Some(0x208),
                consumed: false,
                started: false,
                finished: false,
                fail_write: None,
                dmem_pointer: 0,
                phase: None,
                writes: vec![],
            }
        }
    }

    impl RegisterIo for Mock {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(match offset {
                BOOT0 => self.boot0,
                POST => self.post,
                FB_RANGE => self.fb,
                0x10a040 if self.started && self.mailbox_complete => 0x2000,
                0x10a040 | 0x10a048 | 0x10a3c0 | 0x10a10c => 0,
                0x10a108 => self.hwcfg,
                0x10a1c4 => match self.dmem_pointer {
                    0x28 => self.args[0],
                    0x88 => self.args[1],
                    0x90 => self.args[2],
                    other => panic!("unexpected DMEM pointer {other:#x}"),
                },
                other => panic!("unexpected register read {other:#x}"),
            })
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            assert!(self.consumed);
            if self.fail_write == Some(offset) {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            self.writes.push((offset, value));
            if offset == PMU + 0x1c0 {
                self.dmem_pointer = value;
            }
            if (offset, value) == (PMU + 0x100, 2) {
                self.started = true;
                if let Some(raw) = self.post_result {
                    self.post = POSTED;
                    self.fb = raw;
                }
            }
            Ok(())
        }
    }

    impl DevinitIo for Mock {
        fn phase(&mut self, phase: Phase) {
            self.phase = Some(phase);
        }

        fn verify_cold_board_rom(&mut self, _: &[u8]) -> Result<(), NvStatus> {
            if self.trusted && !self.consumed {
                Ok(())
            } else {
                Err(NvStatus::INVALID_ARGUMENT)
            }
        }
        fn quarantine_before_pmu_write(&mut self) -> Result<(), NvStatus> {
            self.consumed = true;
            Ok(())
        }
        fn delay_us(&mut self, _: u32) -> Result<(), NvStatus> {
            Ok(())
        }
        fn finish_devinit(&mut self) -> Result<(), NvStatus> {
            self.finished = true;
            Ok(())
        }
    }

    fn rom() -> [u8; 0x800] {
        let mut rom = super::super::vbios_devinit::pascal_devinit_tests::pascal_fixture();
        let pcir = u16::from_le_bytes([rom[0x18], rom[0x19]]) as usize;
        rom[pcir + 6..pcir + 8]
            .copy_from_slice(&super::super::vbios_devinit::P104_100.to_le_bytes());
        rom
    }

    #[test]
    fn p104_devinit_transfers_rom_words_and_returns_real_fb_readback() {
        let mut rom = rom();
        rom[0x136] = 3;
        rom[0x603] = 0xa7;
        let mut io = Mock::default();
        assert_eq!(run_p104_cold_devinit(&mut io, &rom), Ok(0x208));
        assert!(io.finished && io.consumed);
        assert!(io.writes.contains(&(PMU + 0x180, 0x01000000)));
        assert!(io.writes.contains(&(PMU + 0x180, 0x11000100)));
        assert!(io.writes.contains(&(PMU + 0x1c4, 0xa7444444)));
        assert_eq!(
            &io.writes[io.writes.len() - 4..],
            &[
                (PMU + 0x040, 0x5000),
                (PMU + 0x104, 0),
                (PMU + 0x10c, 0),
                (PMU + 0x100, 2)
            ]
        );
        assert!(io
            .writes
            .iter()
            .all(|(offset, _)| (PMU..PMU + 0x400).contains(offset)));
    }

    #[test]
    fn p104_devinit_rejects_bad_identity_state_rom_and_independent_provenance() {
        let rom = rom();
        for mut io in [
            Mock {
                boot0: 0x130000a1,
                ..Mock::default()
            },
            Mock {
                post: POSTED,
                ..Mock::default()
            },
            Mock {
                post: 0xbadf1201,
                ..Mock::default()
            },
            Mock {
                fb: 0x208,
                ..Mock::default()
            },
            Mock {
                fb: u32::MAX,
                ..Mock::default()
            },
            Mock {
                trusted: false,
                ..Mock::default()
            },
            Mock {
                hwcfg: 0,
                ..Mock::default()
            },
        ] {
            assert!(run_p104_cold_devinit(&mut io, &rom).is_err());
            assert!(io.writes.is_empty() && !io.consumed);
        }
        let mut io = Mock::default();
        let mut other_rom = rom;
        let pcir = u16::from_le_bytes([rom[0x18], rom[0x19]]) as usize;
        other_rom[pcir + 6..pcir + 8]
            .copy_from_slice(&super::super::vbios_devinit::GTX_1070.to_le_bytes());
        assert_eq!(
            run_p104_cold_devinit(&mut io, &other_rom),
            Err(DevinitError::Rom(vbios_devinit::Error::WrongPciDevice))
        );
        assert!(run_p104_cold_devinit(&mut io, &rom[..0x240]).is_err());
        assert!(io.writes.is_empty() && !io.consumed);
    }

    #[test]
    fn p104_devinit_checks_imem_and_padded_dmem_bounds() {
        let mut bad_rom = rom();
        bad_rom[0x210..0x214].copy_from_slice(&0xff00u32.to_le_bytes());
        let mut io = Mock::default();
        assert_eq!(
            run_p104_cold_devinit(&mut io, &bad_rom),
            Err(DevinitError::Layout)
        );
        assert!(!io.consumed && io.writes.is_empty());

        for args in [
            [0x80, 0x3fc, 0x200],
            [0x80, 0x200, 0x200],
            [0xffff_fffc, 0x100, 0x200],
        ] {
            let mut io = Mock {
                args,
                ..Mock::default()
            };
            // The bad pointer must be rejected before the launch.
            assert_eq!(
                run_p104_cold_devinit(&mut io, &rom()),
                Err(DevinitError::Layout)
            );
            assert!(io.consumed && !io.started && !io.finished);
        }
    }

    #[test]
    fn p104_devinit_keeps_failed_reset_epoch_consumed() {
        for (mut io, expected) in [
            (
                Mock {
                    fail_write: Some(PMU + 0x014),
                    ..Mock::default()
                },
                DevinitError::Register(NvStatus::INVALID_ARGUMENT),
            ),
            (
                Mock {
                    mailbox_complete: false,
                    post_result: None,
                    ..Mock::default()
                },
                DevinitError::Timeout,
            ),
            (
                Mock {
                    post_result: None,
                    ..Mock::default()
                },
                DevinitError::Timeout,
            ),
            (
                Mock {
                    post_result: Some(0),
                    ..Mock::default()
                },
                DevinitError::NotPosted,
            ),
        ] {
            assert_eq!(run_p104_cold_devinit(&mut io, &rom()), Err(expected));
            assert!(io.consumed && !io.finished);
            let writes = io.writes.len();
            assert!(run_p104_cold_devinit(&mut io, &rom()).is_err());
            assert_eq!(io.writes.len(), writes);
        }
    }

    #[test]
    fn p104_distinguishes_mailbox_post_and_readback_failures() {
        for (mut io, phase, error) in [
            (
                Mock {
                    mailbox_complete: false,
                    post_result: None,
                    ..Mock::default()
                },
                Phase::WaitMailbox,
                DevinitError::Timeout,
            ),
            (
                Mock {
                    post_result: None,
                    ..Mock::default()
                },
                Phase::WaitPost,
                DevinitError::Timeout,
            ),
            (
                Mock {
                    post_result: Some(0),
                    ..Mock::default()
                },
                Phase::FirstReadback,
                DevinitError::NotPosted,
            ),
        ] {
            assert_eq!(run_p104_cold_devinit(&mut io, &rom()), Err(error));
            assert_eq!(io.phase, Some(phase));
            assert!(io.consumed);
        }
    }

    #[test]
    fn p104_cold_inspection_does_not_consume_or_write() {
        let mut io = Mock::default();
        assert_eq!(inspect_p104_cold_devinit(&mut io, &rom()), Ok(()));
        assert!(io.writes.is_empty() && !io.consumed && !io.started);
    }

    #[test]
    #[ignore = "requires an existing dump of the physical P104-100 board"]
    fn p104_board_rom_offline() {
        let rom_path = std::env::var_os("NV_RS_P104_BOARD_ROM").expect("set the captured ROM path");
        let raw = std::fs::read(rom_path).expect("read the captured board ROM");
        let program = vbios_devinit::parse_gp104_board_devinit(&raw).expect("parse board DEVINIT");
        // Board ROM PIO and the early stock host-DMA bootstrap are different paths.
        assert_eq!(
            (program.boot_dest, program.code_dest, program.entry),
            (0, 0x100, 0)
        );
        assert_eq!((program.data_dest, program.args), (0, 0x58));
        assert_eq!(
            (program.boot.len(), program.code.len(), program.data.len()),
            (0x100, 0x3c30, 0x500),
        );
        let mut io = Mock {
            // Physical stock capture, BAR0 0x10a108 immediately before the early IMEM copy.
            hwcfg: 0x400e0100,
            ..Mock::default()
        };
        inspect_p104_cold_devinit(&mut io, &raw).expect("board layout fits the PIO ports");
        assert!(io.writes.is_empty() && !io.consumed);

        // The separate stock host-DMA format is a reference for offline
        // comparison. This fixture does not authorize either DMA or a launch.
        let image = vbios_devinit::parse_devinit_from_rom(&raw).expect("stock-format view");
        assert_eq!(
            (
                image.ucode_rom_offset,
                image.tables_rom_off,
                image.scripts_rom_off
            ),
            (0x29550, 0x4972, 0x8453),
        );
        let mut code = vec![0xa5; 0x3e00];
        let mut data = vec![0xa5; 0x5400];
        let packed = vbios_devinit::pack_devinit_buffers(&raw, &image, &mut code, &mut data)
            .expect("board ROM fits the stock host-DMA packing");
        assert_eq!(
            packed,
            vbios_devinit::PackedDevinit {
                code_buf_size: 0x3e00,
                data_buf_size: 0x5400,
                non_sec_code_off: 0,
                non_sec_code_size: 0x100,
                sec_code_off: 0x100,
                sec_code_size: 0x3d00,
            }
        );
        assert_eq!(&code[..0x3d30], &raw[0x29550..0x2d280]);
        assert_eq!(&code[0x3d30..], &[0; 0xd0]);
        assert_eq!(&data[..0x2f8], &raw[0x2d280..0x2d578]);
        assert_eq!(&data[0x2f8..0x2fc], &[0; 4]);
        assert_eq!(&data[0x2fc..0x500], &raw[0x2d57c..0x2d780]);
        assert_eq!(&data[0x500..0xb00], &raw[0x4972..0x4f72]);
        assert_eq!(&data[0xb00..0x53cd], &raw[0x8453..0xcd20]);
        assert_eq!(&data[0x53cd..], &[0; 0x33]);
    }
}
