//! Opt-in Pascal (`GP102` / `GP104`) GDDR5X runtime memory-timing controller.
//!
//! Tightens `NV_PFB_FBPA_CONFIG3` (`t0` in bits `[16:9]`) and `NV_PFB_FBPA_CONFIG4`
//! (`t1` in bits `[20:15]`) on Pascal GDDR5X GPUs (GTX 1080, GTX 1080 Ti, TITAN Xp,
//! P104-100, P102-100) without flashing VBIOS, while snapshotting factory timings at
//! first-open and restoring them cleanly on `Stock` or module teardown.
//!
//! # 580.178.04 REA & `open-gpu-doc` Register Verification
//! - Broadcast FBPA range (`nv-kernel.o_binary` `_nv045584rm` & `open-gpu-doc/pascal/gp100-fbpa.txt`):
//!   Pascal+ moved `NV_PFB_FBPA` broadcast from Maxwell's `0x10F000` to **`0x9A0000`**
//!   (stride `0x4000`; unicast partitions at `0x900000 + i * 0x4000`).
//! - DRAM type detection (`nv-kernel.o_binary` `_nv045286rm` -> `_nv045287rm` -> `_nv045288rm`):
//!   `NV_PFB_FBPA_FBIO_BROADCAST` at `FBPA + 0x590` (`0x9A0590`), `DDR_MODE` in bits `[3:0]`.
//!   `_nv045288rm` maps `DDR_MODE == 8` -> `NV2080_CTRL_FB_INFO_RAM_TYPE_GDDR5X` (`0x10`).
//! - Timing registers (`NV_PFB_FBPA` broadcast `0x9A0000`):
//!   - `+0x210` (`0x9A0210`): `NV_PFB_FBPA_TIMING1` / `REFRESH_AUTO` (`tREFI` refresh guard)
//!   - `+0x290` (`0x9A0290`): `NV_PFB_FBPA_CONFIG0` (`tRC`/`tRFC` guard; read in `_nv045929rm`)
//!   - `+0x294` (`0x9A0294`): `NV_PFB_FBPA_CONFIG1`
//!   - `+0x298` (`0x9A0298`): `NV_PFB_FBPA_CONFIG2`
//!   - `+0x29C` (`0x9A029C`): `NV_PFB_FBPA_CONFIG3` (`t0` in bits `[16:9]`)
//!   - `+0x2A0` (`0x9A02A0`): `NV_PFB_FBPA_CONFIG4` (`t1` in bits `[20:15]`)
//!
//! # Safety Invariants
//! 1. Strictly opt-in (`Gddr5xTimingProfile::Stock` / `0` default).
//! 2. Dual silicon guard: `PMC_BOOT_0` must decode to Pascal `GP102` (`0x132`) or `GP104`
//!    (`0x134`) **and** `NV_PFB_FBPA_FBIO_BROADCAST[3:0]` must read `8` (`GDDR5X`).
//!    Never touches GDDR5 (GTX 1070 / Tesla P40), HBM2 (GP100), Maxwell, Volta, or Turing+.
//! 3. Safe field bounds enforced (`t0` in `12..=64`, `t1` in `3..=24`); `CONFIG0` (`tRFC`)
//!    and `TIMING1` (`tREFI`) are verified non-zero before and after every write and are
//!    never modified.
//! 4. Full readback verification + automatic rollback to factory snapshot on any PRI fault
//!    or readback mismatch.

use crate::gpu::chip_arch::BootId;
use crate::gpu::hbm_clock::{is_bus_error, parse_bdf_clock_override_bytes};
use crate::gpu::registers::RegisterIo;
use nv_rs_abi::NvStatus;

/// `NV_PMC_BOOT_0` chip-ID canary (`0x000000`).
pub const PMC_BOOT_0: u32 = 0x0000_0000;

/// Pascal+ `NV_PFB_FBPA` broadcast BAR0 base (`_nv045584rm`, `gp100-fbpa.txt`).
pub const FBPA_BROADCAST_BASE: u32 = 0x009a_0000;

/// `NV_PFB_FBPA_TIMING1` / `REFRESH_AUTO` (`0x9A0210`) — refresh guard (`tREFI`).
pub const FBPA_TIMING1_REFRESH: u32 = FBPA_BROADCAST_BASE + 0x0210;
/// `NV_PFB_FBPA_CONFIG0` (`0x9A0290`) — `tRC`/`tRFC` guard (read in `_nv045929rm`).
pub const FBPA_CONFIG0: u32 = FBPA_BROADCAST_BASE + 0x0290;
/// `NV_PFB_FBPA_CONFIG1` (`0x9A0294`).
pub const FBPA_CONFIG1: u32 = FBPA_BROADCAST_BASE + 0x0294;
/// `NV_PFB_FBPA_CONFIG2` (`0x9A0298`).
pub const FBPA_CONFIG2: u32 = FBPA_BROADCAST_BASE + 0x0298;
/// `NV_PFB_FBPA_CONFIG3` (`0x9A029C`) — holds `t0` in bits `[16:9]`.
pub const FBPA_CONFIG3: u32 = FBPA_BROADCAST_BASE + 0x029c;
/// `NV_PFB_FBPA_CONFIG4` (`0x9A02A0`) — holds `t1` in bits `[20:15]`.
pub const FBPA_CONFIG4: u32 = FBPA_BROADCAST_BASE + 0x02a0;
/// `NV_PFB_FBPA_FBIO_BROADCAST` (`0x9A0590`) — `DDR_MODE` in bits `[3:0]` (`_nv045286rm`).
pub const FBPA_FBIO_BROADCAST: u32 = FBPA_BROADCAST_BASE + 0x0590;

/// `FBPA_CONFIG3` `t0` bitfield: bits `[16:9]` (8-bit).
pub const CONFIG3_T0_SHIFT: u32 = 9;
pub const CONFIG3_T0_FIELD_MASK: u32 = 0xff;
pub const CONFIG3_T0_REG_MASK: u32 = CONFIG3_T0_FIELD_MASK << CONFIG3_T0_SHIFT; // 0x0001_fe00

/// `FBPA_CONFIG4` `t1` bitfield: bits `[20:15]` (6-bit).
pub const CONFIG4_T1_SHIFT: u32 = 15;
pub const CONFIG4_T1_FIELD_MASK: u32 = 0x3f;
pub const CONFIG4_T1_REG_MASK: u32 = CONFIG4_T1_FIELD_MASK << CONFIG4_T1_SHIFT; // 0x001f_8000

/// `NV_PFB_FBPA_FBIO_BROADCAST_DDR_MODE` mask (bits `[3:0]`, `_nv045286rm`).
pub const FBIO_DDR_MODE_MASK: u32 = 0x0f;
/// `DDR_MODE` value for GDDR5X (`_nv045288rm`: table index `8` -> `RAM_TYPE_GDDR5X = 0x10`).
pub const FBIO_DDR_MODE_GDDR5X: u8 = 8;

/// Safe lower/upper bounds for `t0` (`CONFIG3[16:9]`) and `t1` (`CONFIG4[20:15]`).
pub const MIN_SAFE_T0: u8 = 12;
pub const MAX_SAFE_T0: u8 = 64;
pub const MIN_SAFE_T1: u8 = 3;
pub const MAX_SAFE_T1: u8 = 24;

/// Mild/safe GDDR5X profile (`meth-pills -s`).
pub const MILD_T0: u8 = 20;
pub const MILD_T1: u8 = 5;

/// Aggressive GDDR5X profile (`meth-pills` default).
pub const AGGRESSIVE_T0: u8 = 16;
pub const AGGRESSIVE_T1: u8 = 4;

/// Decoded DRAM type from `NV_PFB_FBPA_FBIO_BROADCAST[3:0]` (`_nv045286rm`..`_nv045283rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DramType {
    Unknown(u8),
    Sddr3,
    Gddr4,
    Gddr5,
    Sddr4,
    Lpddr4,
    Hbm1,
    Hbm2,
    Gddr5x,
    Gddr6,
    Gddr6x,
    Hbm3,
    Gddr7,
}

impl DramType {
    /// Decodes the 4-bit `NV_PFB_FBPA_FBIO_BROADCAST_DDR_MODE` field using the exact
    /// 580.178.04 `_nv045286rm` -> `_nv045287rm` -> `_nv045288rm` -> `_nv045289rm` ->
    /// `_nv045282rm` -> `_nv045284rm` -> `_nv045283rm` table.
    #[inline]
    pub const fn from_fbio_ddr_mode(ddr_mode: u8) -> Self {
        match ddr_mode & 0x0f {
            1 => Self::Sddr3,
            3 => Self::Gddr4,
            4 => Self::Gddr5,
            6 => Self::Sddr4,
            7 => Self::Hbm2,
            8 => Self::Gddr5x,
            10 => Self::Lpddr4,
            11 => Self::Hbm1,
            12 => Self::Gddr6,
            13 => Self::Gddr6x,
            14 => Self::Hbm3,
            15 => Self::Gddr7,
            other => Self::Unknown(other),
        }
    }

    /// Decodes the 4-bit `NV_PFB_FBPA_FBIO_BROADCAST_DDR_MODE` field for the chip family `arch`
    /// names (`arch` is the driver's `PMC_BOOT_0` decode `((boot0 >> 3) & 0x20 | (boot0 >> 24) &
    /// 0x1f) << 4`).
    ///
    /// Pascal GP100 has its own table; every other family keeps [`Self::from_fbio_ddr_mode`]. See
    /// [`Self::from_fbio_ddr_mode_gp100`] for the sources of the one differing entry.
    #[inline]
    pub const fn from_fbio_ddr_mode_for_arch(arch: u32, ddr_mode: u8) -> Self {
        match arch {
            0x130 => Self::from_fbio_ddr_mode_gp100(ddr_mode),
            _ => Self::from_fbio_ddr_mode(ddr_mode),
        }
    }

    /// Pascal GP100 (`PMC_BOOT_0` arch `0x130`) decoding of `NV_PFB_FBPA_FBIO_BROADCAST[3:0]`.
    ///
    /// The table is [`Self::from_fbio_ddr_mode`] with one entry corrected, because the only
    /// positive source for a *Pascal* DDR-mode byte is a measurement on our own Tesla
    /// P100-PCIE-16GB (GP100, PCI `10de:15f8`, `PMC_BOOT_0 = 0x130000a1`):
    ///
    /// | nibble | GP100 answer | source |
    /// |---|---|---|
    /// | `0x1` | SDDR3 | the `_nv045286rm`..`_nv045283rm` table shared with [`Self::from_fbio_ddr_mode`]; no Pascal board contradicts it |
    /// | `0x3` | GDDR4 | same table |
    /// | `0x4` | GDDR5 (`0x08`) | same table; measured on Pascal GP102/GP104 (`0x9a0590[3:0] = 4`, `fb_geometry_decodes_pascal_p40_and_1080ti_half_fbpa`) |
    /// | `0x6` | SDDR4 | same table |
    /// | `0x7` | HBM2 (`0x0f`) | same table; read `0x9a0590 = 7` on the V100 fixture (`fb_geometry_decodes_gv100_v100_and_cmp100_210`) |
    /// | `0x8` | GDDR5X (`0x10`) | same table; our own P104-100 reads DDR mode `8` (`decisions-clocks-0358-from-lead.md`) |
    /// | `0xa` | LPDDR4 | same table |
    /// | `0xb` | **HBM2 (`0x0f`)** | the shared table says HBM1 (`0x0e`), but the live GP100 reads `0x9a0590 = 0x0000_0d0b` (monitor report `sweep-0015Z-from-monitor.md`: "`0x9a0590`=`0x00000d0b`, read 9 times") and NVIDIA's driver answers `RAM_TYPE` index `0x0d` = `0x0f` on that same board (comparison table of the same report: stock `0x0f HBM2` against our `0x0e HBM1`). The board is the Tesla P100-PCIE-16GB named above, measured with 580.178.04; the same `0x0f` is recorded for 580.196.07 on this board. In other words the `0xb -> HBM1` row is a Volta-era row that does not describe GP100 |
    /// | `0x0`, `0x2`, `0x5`, `0x9` | unknown (`0`) | no source states them for Pascal: the shared table leaves them unmapped, and no Pascal measurement exists for any of them |
    /// | `0xc`..`0xf` | unknown (`0`) | the shared table maps them to GDDR6/GDDR6X/HBM3/GDDR7, parts Volta and later; no Pascal board reads them, so on GP100 they stay unknown rather than being guessed |
    ///
    /// Every entry the two tables agree on comes from [`Self::from_fbio_ddr_mode`]; only `0xb`
    /// differs, so no other Pascal behaviour changes, in particular GDDR5 `4` and GDDR5X `8`,
    /// the two values the GDDR5X timing guard checks.
    #[inline]
    pub const fn from_fbio_ddr_mode_gp100(ddr_mode: u8) -> Self {
        match ddr_mode & 0x0f {
            // Corrected: the live GP100 reads this and stock answers HBM2 for it.
            0xb => Self::Hbm2,
            // Every nibble no Pascal source covers stays unknown on GP100; the shared table only
            // supplies the rows a Pascal board has actually been read against (1, 3, 4, 6, 7, 8,
            // 10) and the rest (`0x0`, `0x2`, `0x5`, `0x9`, `0xc`..`0xf`) must not turn into a
            // part this chip has never been seen with.
            0x1 | 0x3 | 0x4 | 0x6 | 0x7 | 0x8 | 0xa => Self::from_fbio_ddr_mode(ddr_mode & 0x0f),
            0x0 | 0x2 | 0x5 | 0x9 | 0xc | 0xd | 0xe | 0xf => Self::Unknown(ddr_mode & 0x0f),
            other => Self::Unknown(other),
        }
    }
    /// Corresponding `NV2080_CTRL_FB_INFO_RAM_TYPE_*` value (`ctrl2080fb.h`).
    #[inline]
    pub const fn nv2080_ram_type(self) -> u32 {
        match self {
            Self::Unknown(_) => 0x00,
            Self::Gddr4 => 0x06,
            Self::Sddr3 => 0x07,
            Self::Gddr5 => 0x08,
            Self::Sddr4 => 0x0c,
            Self::Lpddr4 => 0x0d,
            Self::Hbm1 => 0x0e,
            Self::Hbm2 => 0x0f,
            Self::Gddr5x => 0x10,
            Self::Gddr6 => 0x11,
            Self::Gddr6x => 0x12,
            Self::Hbm3 => 0x14,
            Self::Gddr7 => 0x15,
        }
    }
}

/// Opt-in GDDR5X memory-timing profile selected via `gddr5x_timing_profile` /
/// `gddr5x_timing_map`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gddr5xTimingProfile {
    /// `0`: factory VBIOS timings (default; restores baseline if previously tightened).
    Stock,
    /// `1`: mild/safe tightened timings (`t0 = 20`, `t1 = 5`).
    Mild,
    /// `2`: aggressive `meth-pills` timings (`t0 = 16`, `t1 = 4`).
    Aggressive,
}

impl Gddr5xTimingProfile {
    /// Parses a numeric module parameter value (`0`, `1`, `2`). Any other value returns `None`.
    #[inline]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Stock),
            1 => Some(Self::Mild),
            2 => Some(Self::Aggressive),
            _ => None,
        }
    }

    /// Numeric profile ID (`0`, `1`, `2`).
    #[inline]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Stock => 0,
            Self::Mild => 1,
            Self::Aggressive => 2,
        }
    }

    /// Target `(t0, t1)` pair for tightened profiles, or `None` for `Stock`.
    #[inline]
    pub const fn target_t0_t1(self) -> Option<(u8, u8)> {
        match self {
            Self::Stock => None,
            Self::Mild => Some((MILD_T0, MILD_T1)),
            Self::Aggressive => Some((AGGRESSIVE_T0, AGGRESSIVE_T1)),
        }
    }
}

/// Snapshot of factory Pascal FBPA registers captured prior to any timing modification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gddr5xTimingSnapshot {
    pub boot0: u32,
    pub fbio_broadcast: u32,
    pub timing1_refresh: u32,
    pub config0: u32,
    pub config1: u32,
    pub config2: u32,
    pub config3: u32,
    pub config4: u32,
}

impl Gddr5xTimingSnapshot {
    #[inline]
    pub const fn dram_type(&self) -> DramType {
        DramType::from_fbio_ddr_mode((self.fbio_broadcast & FBIO_DDR_MODE_MASK) as u8)
    }

    #[inline]
    pub const fn t0(&self) -> u8 {
        extract_t0(self.config3)
    }

    #[inline]
    pub const fn t1(&self) -> u8 {
        extract_t1(self.config4)
    }
}

/// Result of a successful GDDR5X timing apply or restore operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gddr5xTimingOutcome {
    pub profile: Gddr5xTimingProfile,
    pub snapshot: Gddr5xTimingSnapshot,
    pub from_t0: u8,
    pub to_t0: u8,
    pub from_t1: u8,
    pub to_t1: u8,
    pub written_config3: u32,
    pub written_config4: u32,
}

/// Explicit failure modes for GDDR5X timing guardrails and rollback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gddr5xTimingError {
    /// `PMC_BOOT_0` is not Pascal `GP102` (`0x132`) or `GP104` (`0x134`).
    UnsupportedSilicon { boot0: u32 },
    /// Live `NV_PFB_FBPA_FBIO_BROADCAST[3:0]` is not `GDDR5X` (`8`).
    NotGddr5x { dram_type: DramType, raw_fbio: u32 },
    /// Register read returned a PRI bus error (`0xFFFF_FFFF` / `0xBAD*`).
    PriFault { reg: u32, value: u32 },
    /// Baseline `CONFIG0` (`tRFC`/`tRC`) or `TIMING1` (`tREFI`) is zero / unsafe.
    UnsafeRefreshOrTrfc { config0: u32, timing1_refresh: u32 },
    /// Requested `(t0, t1)` values violate safe field bounds.
    OutOfBounds { t0: u8, t1: u8 },
    /// Post-write readback did not match written value (baseline restored).
    ReadbackMismatch {
        reg: u32,
        expected: u32,
        observed: u32,
    },
    /// Automatic rollback to `baseline` failed or could not be verified on readback;
    /// callers must retain `baseline` and retry restoration before continuing or reporting success.
    RollbackFailed { baseline: Gddr5xTimingSnapshot },
    /// Underlying BAR0 I/O error.
    Io(NvStatus),
}

/// Returns `true` iff `boot0` decodes to Pascal `GP102` (`0x132`) or `GP104` (`0x134`).
#[inline]
pub const fn is_supported_pascal_gddr5x_silicon(boot0: u32) -> bool {
    if is_bus_error(boot0) || boot0 == 0 {
        return false;
    }
    let id = BootId::decode(boot0, 0);
    // Pascal architecture = 0x130; GP102 = impl 2, GP104 = impl 4.
    id.boot0_arch == 0x130 && (id.boot0_impl == 0x2 || id.boot0_impl == 0x4)
}

/// Extracts `t0` (`CONFIG3[16:9]`).
#[inline]
pub const fn extract_t0(config3: u32) -> u8 {
    ((config3 >> CONFIG3_T0_SHIFT) & CONFIG3_T0_FIELD_MASK) as u8
}

/// Extracts `t1` (`CONFIG4[20:15]`).
#[inline]
pub const fn extract_t1(config4: u32) -> u8 {
    ((config4 >> CONFIG4_T1_SHIFT) & CONFIG4_T1_FIELD_MASK) as u8
}

/// Replaces only `CONFIG3[16:9]` (`t0`), preserving all other 24 bits untouched.
#[inline]
pub const fn patch_config3_t0(config3: u32, t0: u8) -> u32 {
    (config3 & !CONFIG3_T0_REG_MASK) | (((t0 as u32) & CONFIG3_T0_FIELD_MASK) << CONFIG3_T0_SHIFT)
}

/// Replaces only `CONFIG4[20:15]` (`t1`), preserving all other 26 bits untouched.
#[inline]
pub const fn patch_config4_t1(config4: u32, t1: u8) -> u32 {
    (config4 & !CONFIG4_T1_REG_MASK) | (((t1 as u32) & CONFIG4_T1_FIELD_MASK) << CONFIG4_T1_SHIFT)
}

/// Validates that `(t0, t1)` stay inside safe GDDR5X timing bounds (never zero).
#[inline]
pub const fn validate_t0_t1_bounds(t0: u8, t1: u8) -> Result<(), Gddr5xTimingError> {
    if t0 < MIN_SAFE_T0 || t0 > MAX_SAFE_T0 || t1 < MIN_SAFE_T1 || t1 > MAX_SAFE_T1 {
        Err(Gddr5xTimingError::OutOfBounds { t0, t1 })
    } else {
        Ok(())
    }
}

/// Validates that `CONFIG0` (`tRC`/`tRFC`) and `TIMING1` (`tREFI`/refresh) are non-zero.
#[inline]
pub const fn validate_refresh_and_trfc(config0: u32, timing1_refresh: u32) -> bool {
    let trc = (config0 >> 24) & 0x7f;
    let trfc = (config0 >> 16) & 0xff;
    // Both tRC/tRFC fields and the refresh control register must be non-zero.
    trc != 0 && trfc != 0 && timing1_refresh != 0
}

fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.last() {
        if b.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

fn parse_hex_u32(s: &[u8], max_digits: usize) -> Option<u32> {
    if s.is_empty() || s.len() > max_digits {
        return None;
    }
    let mut val = 0u32;
    for &b in s {
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as u32,
            b'a'..=b'f' => (b - b'a' + 10) as u32,
            b'A'..=b'F' => (b - b'A' + 10) as u32,
            _ => return None,
        };
        val = (val << 4) | digit;
    }
    Some(val)
}

fn parse_dec_u32(s: &[u8]) -> Option<u32> {
    if s.is_empty() {
        return None;
    }
    let mut val = 0u32;
    for &b in s {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(val)
}

fn entry_is_well_formed(entry: &[u8]) -> bool {
    let eq = match entry.iter().position(|&b| b == b'=') {
        Some(pos) => pos,
        None => return false,
    };
    let lhs = trim_ascii(&entry[..eq]);
    let rhs = trim_ascii(&entry[eq + 1..]);
    let Some(raw) = parse_dec_u32(rhs) else {
        return false;
    };
    if Gddr5xTimingProfile::from_raw(raw).is_none() {
        return false;
    }
    let dot = match lhs.iter().rposition(|&b| b == b'.') {
        Some(pos) => pos,
        None => return false,
    };
    let func = match parse_hex_u32(&lhs[dot + 1..], 1) {
        Some(f) if f <= 7 => f,
        _ => return false,
    };
    let _ = func;
    let before_dot = &lhs[..dot];
    let last_colon = match before_dot.iter().rposition(|&b| b == b':') {
        Some(pos) => pos,
        None => return false,
    };
    match parse_hex_u32(&before_dot[last_colon + 1..], 2) {
        Some(d) if d <= 0x1f => {}
        _ => return false,
    }
    let prefix = &before_dot[..last_colon];
    if let Some(first_colon) = prefix.iter().rposition(|&b| b == b':') {
        let dom = &prefix[..first_colon];
        let bus = &prefix[first_colon + 1..];
        parse_hex_u32(dom, 4).is_some() && parse_hex_u32(bus, 2).is_some()
    } else {
        parse_hex_u32(prefix, 2).is_some()
    }
}

fn map_is_well_formed(map_spec: &[u8]) -> bool {
    let trimmed = trim_ascii(map_spec);
    if trimmed.is_empty() {
        return true;
    }
    for part in trimmed.split(|&b| b == b',') {
        let entry = trim_ascii(part);
        if entry.is_empty() || !entry_is_well_formed(entry) {
            return false;
        }
    }
    true
}

/// Resolves the effective GDDR5X timing profile for a PCI BDF, preferring a per-BDF
/// entry in `gddr5x_timing_map` over the global `gddr5x_timing_profile`.
///
/// An explicit per-BDF entry of `0` forces [`Gddr5xTimingProfile::Stock`] for that GPU
/// even when the global default is `1` or `2`. Any malformed map entry or invalid profile
/// value fails closed to `Stock` for every card.
pub fn effective_profile_for_bdf(
    global_raw: u32,
    map_spec: &[u8],
    domain: u16,
    bus: u8,
    dev: u8,
    func: u8,
) -> Gddr5xTimingProfile {
    if !map_spec.is_empty() && !map_is_well_formed(map_spec) {
        return Gddr5xTimingProfile::Stock;
    }
    let raw = if !map_spec.is_empty() {
        parse_bdf_clock_override_bytes(map_spec, domain, bus, dev, func).unwrap_or(global_raw)
    } else {
        global_raw
    };
    Gddr5xTimingProfile::from_raw(raw).unwrap_or(Gddr5xTimingProfile::Stock)
}

fn read_checked<R: RegisterIo + ?Sized>(io: &mut R, reg: u32) -> Result<u32, Gddr5xTimingError> {
    let val = io.read32(reg).map_err(Gddr5xTimingError::Io)?;
    if is_bus_error(val) {
        return Err(Gddr5xTimingError::PriFault { reg, value: val });
    }
    Ok(val)
}

/// Captures a factory snapshot of the Pascal GDDR5X FBPA timing registers and enforces
/// the dual silicon (`GP102`/`GP104`) + live `GDDR5X` (`FBIO_BROADCAST[3:0] == 8`) guard.
pub fn snapshot_and_verify<R: RegisterIo + ?Sized>(
    io: &mut R,
) -> Result<Gddr5xTimingSnapshot, Gddr5xTimingError> {
    let boot0 = read_checked(io, PMC_BOOT_0)?;
    if !is_supported_pascal_gddr5x_silicon(boot0) {
        return Err(Gddr5xTimingError::UnsupportedSilicon { boot0 });
    }

    let fbio_broadcast = read_checked(io, FBPA_FBIO_BROADCAST)?;
    let dram_type = DramType::from_fbio_ddr_mode((fbio_broadcast & FBIO_DDR_MODE_MASK) as u8);
    if dram_type != DramType::Gddr5x {
        return Err(Gddr5xTimingError::NotGddr5x {
            dram_type,
            raw_fbio: fbio_broadcast,
        });
    }

    let timing1_refresh = read_checked(io, FBPA_TIMING1_REFRESH)?;
    let config0 = read_checked(io, FBPA_CONFIG0)?;
    if !validate_refresh_and_trfc(config0, timing1_refresh) {
        return Err(Gddr5xTimingError::UnsafeRefreshOrTrfc {
            config0,
            timing1_refresh,
        });
    }

    let config1 = read_checked(io, FBPA_CONFIG1)?;
    let config2 = read_checked(io, FBPA_CONFIG2)?;
    let config3 = read_checked(io, FBPA_CONFIG3)?;
    let config4 = read_checked(io, FBPA_CONFIG4)?;

    Ok(Gddr5xTimingSnapshot {
        boot0,
        fbio_broadcast,
        timing1_refresh,
        config0,
        config1,
        config2,
        config3,
        config4,
    })
}

fn rollback_to_baseline<R: RegisterIo + ?Sized>(
    io: &mut R,
    baseline: &Gddr5xTimingSnapshot,
) -> Result<(), Gddr5xTimingError> {
    match read_checked(io, PMC_BOOT_0) {
        Ok(boot0) if boot0 == baseline.boot0 => {}
        _ => {
            return Err(Gddr5xTimingError::RollbackFailed {
                baseline: *baseline,
            });
        }
    }
    let w3 = io.write32(FBPA_CONFIG3, baseline.config3);
    let w4 = io.write32(FBPA_CONFIG4, baseline.config4);
    if w3.is_err() || w4.is_err() {
        return Err(Gddr5xTimingError::RollbackFailed {
            baseline: *baseline,
        });
    }
    let rb3 = read_checked(io, FBPA_CONFIG3);
    let rb4 = read_checked(io, FBPA_CONFIG4);
    match (rb3, rb4) {
        (Ok(v3), Ok(v4)) if v3 == baseline.config3 && v4 == baseline.config4 => Ok(()),
        _ => Err(Gddr5xTimingError::RollbackFailed {
            baseline: *baseline,
        }),
    }
}

/// Applies custom `(t0, t1)` values with full safety verification and automatic rollback
/// to `baseline` on any PRI fault, write error, or readback mismatch.
pub fn apply_custom_t0_t1<R: RegisterIo + ?Sized>(
    io: &mut R,
    profile: Gddr5xTimingProfile,
    baseline: Gddr5xTimingSnapshot,
    target_t0: u8,
    target_t1: u8,
) -> Result<Gddr5xTimingOutcome, Gddr5xTimingError> {
    validate_t0_t1_bounds(target_t0, target_t1)?;

    // Re-check boot0 canary before writing.
    let boot0 = read_checked(io, PMC_BOOT_0)?;
    if boot0 != baseline.boot0 || !is_supported_pascal_gddr5x_silicon(boot0) {
        return Err(Gddr5xTimingError::UnsupportedSilicon { boot0 });
    }

    let cur_cfg3 = read_checked(io, FBPA_CONFIG3)?;
    let cur_cfg4 = read_checked(io, FBPA_CONFIG4)?;
    let from_t0 = extract_t0(cur_cfg3);
    let from_t1 = extract_t1(cur_cfg4);

    let next_cfg3 = patch_config3_t0(baseline.config3, target_t0);
    let next_cfg4 = patch_config4_t1(baseline.config4, target_t1);

    if cur_cfg3 != next_cfg3 {
        if let Err(err) = io.write32(FBPA_CONFIG3, next_cfg3) {
            return Err(rollback_to_baseline(io, &baseline)
                .err()
                .unwrap_or(Gddr5xTimingError::Io(err)));
        }
    }
    if cur_cfg4 != next_cfg4 {
        if let Err(err) = io.write32(FBPA_CONFIG4, next_cfg4) {
            return Err(rollback_to_baseline(io, &baseline)
                .err()
                .unwrap_or(Gddr5xTimingError::Io(err)));
        }
    }

    // Verify readback of CONFIG3, CONFIG4, CONFIG0 (tRFC), TIMING1 (tREFI), and BOOT_0.
    let verify = (|| -> Result<(), Gddr5xTimingError> {
        let rb3 = read_checked(io, FBPA_CONFIG3)?;
        if rb3 != next_cfg3 {
            return Err(Gddr5xTimingError::ReadbackMismatch {
                reg: FBPA_CONFIG3,
                expected: next_cfg3,
                observed: rb3,
            });
        }
        let rb4 = read_checked(io, FBPA_CONFIG4)?;
        if rb4 != next_cfg4 {
            return Err(Gddr5xTimingError::ReadbackMismatch {
                reg: FBPA_CONFIG4,
                expected: next_cfg4,
                observed: rb4,
            });
        }
        let rb0 = read_checked(io, FBPA_CONFIG0)?;
        let rb_ref = read_checked(io, FBPA_TIMING1_REFRESH)?;
        if !validate_refresh_and_trfc(rb0, rb_ref) {
            return Err(Gddr5xTimingError::UnsafeRefreshOrTrfc {
                config0: rb0,
                timing1_refresh: rb_ref,
            });
        }
        let rb_boot0 = read_checked(io, PMC_BOOT_0)?;
        if rb_boot0 != baseline.boot0 {
            return Err(Gddr5xTimingError::PriFault {
                reg: PMC_BOOT_0,
                value: rb_boot0,
            });
        }
        Ok(())
    })();

    if let Err(err) = verify {
        return Err(rollback_to_baseline(io, &baseline).err().unwrap_or(err));
    }

    Ok(Gddr5xTimingOutcome {
        profile,
        snapshot: baseline,
        from_t0,
        to_t0: target_t0,
        from_t1,
        to_t1: target_t1,
        written_config3: next_cfg3,
        written_config4: next_cfg4,
    })
}

/// Captures baseline timings, verifies Pascal `GP102`/`GP104` + `GDDR5X`, and applies
/// the selected [`Gddr5xTimingProfile`].
///
/// For [`Gddr5xTimingProfile::Stock`], performs no timing writes and returns the live
/// snapshot cleanly.
pub fn apply_profile<R: RegisterIo + ?Sized>(
    io: &mut R,
    profile: Gddr5xTimingProfile,
) -> Result<Gddr5xTimingOutcome, Gddr5xTimingError> {
    let baseline = snapshot_and_verify(io)?;
    match profile.target_t0_t1() {
        None => Ok(Gddr5xTimingOutcome {
            profile: Gddr5xTimingProfile::Stock,
            snapshot: baseline,
            from_t0: baseline.t0(),
            to_t0: baseline.t0(),
            from_t1: baseline.t1(),
            to_t1: baseline.t1(),
            written_config3: baseline.config3,
            written_config4: baseline.config4,
        }),
        Some((t0, t1)) => apply_custom_t0_t1(io, profile, baseline, t0, t1),
    }
}

/// Restores the exact factory `NV_PFB_FBPA_CONFIG3` and `NV_PFB_FBPA_CONFIG4` values
/// from `snapshot` (called on `rmmod` / runtime teardown or when switching back to `Stock`).
pub fn restore_baseline<R: RegisterIo + ?Sized>(
    io: &mut R,
    snapshot: &Gddr5xTimingSnapshot,
) -> Result<(), Gddr5xTimingError> {
    let boot0 = read_checked(io, PMC_BOOT_0)?;
    if boot0 != snapshot.boot0 || !is_supported_pascal_gddr5x_silicon(boot0) {
        return Err(Gddr5xTimingError::UnsupportedSilicon { boot0 });
    }
    io.write32(FBPA_CONFIG3, snapshot.config3)
        .map_err(Gddr5xTimingError::Io)?;
    io.write32(FBPA_CONFIG4, snapshot.config4)
        .map_err(Gddr5xTimingError::Io)?;

    let rb3 = read_checked(io, FBPA_CONFIG3)?;
    if rb3 != snapshot.config3 {
        return Err(Gddr5xTimingError::ReadbackMismatch {
            reg: FBPA_CONFIG3,
            expected: snapshot.config3,
            observed: rb3,
        });
    }
    let rb4 = read_checked(io, FBPA_CONFIG4)?;
    if rb4 != snapshot.config4 {
        return Err(Gddr5xTimingError::ReadbackMismatch {
            reg: FBPA_CONFIG4,
            expected: snapshot.config4,
            observed: rb4,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use super::*;
    use alloc::collections::BTreeMap;
    use alloc::vec::Vec;

    const BOOT0_GP102_A1: u32 = 0x1320_00a1; // GTX 1080 Ti / TITAN Xp / P102-100 / Tesla P40
    const BOOT0_GP104_A1: u32 = 0x1340_00a1; // GTX 1080 / P104-100 / GTX 1070
    const BOOT0_GP100_A1: u32 = 0x1300_00a1; // Tesla P100 (HBM2)
    const BOOT0_GP106_A1: u32 = 0x1360_00a1; // GTX 1060 (GDDR5)
    const BOOT0_GV100_A1: u32 = 0x1400_00a1; // Tesla V100 (HBM2)
    const BOOT0_GM204_A1: u32 = 0x1240_00a1; // GTX 980 (Maxwell)

    // Realistic factory GTX 1080 / 1080 Ti register baseline:
    // CONFIG3 with t0 = 32 (0x20 << 9 = 0x4000) and surrounding bits preserved.
    const STOCK_CFG3: u32 = 0xabcc_4055;
    // CONFIG4 with t1 = 8 (0x08 << 15 = 0x40000) and surrounding bits preserved.
    const STOCK_CFG4: u32 = 0x1204_0321;
    // CONFIG0 with non-zero tRC (0x38 << 24) and tRFC (0x90 << 16).
    const STOCK_CFG0: u32 = 0x3890_1234;
    // TIMING1 with REFRESH_AUTO bit 31 and non-zero interval.
    const STOCK_TIMING1: u32 = 0x8000_07ff;

    struct MockBar0 {
        regs: BTreeMap<u32, u32>,
        writes: Vec<(u32, u32)>,
        corrupt_readback_reg: Option<(u32, u32)>,
        corrupt_readback_once: bool,
        fail_write_on_call: Option<usize>,
        fail_all_writes_from_call: Option<usize>,
    }

    impl MockBar0 {
        fn pascal_gddr5x(boot0: u32) -> Self {
            let mut regs = BTreeMap::new();
            regs.insert(PMC_BOOT_0, boot0);
            regs.insert(FBPA_FBIO_BROADCAST, 0x0000_0008); // DDR_MODE = 8 (GDDR5X)
            regs.insert(FBPA_TIMING1_REFRESH, STOCK_TIMING1);
            regs.insert(FBPA_CONFIG0, STOCK_CFG0);
            regs.insert(FBPA_CONFIG1, 0x2411_2233);
            regs.insert(FBPA_CONFIG2, 0x4455_6677);
            regs.insert(FBPA_CONFIG3, STOCK_CFG3);
            regs.insert(FBPA_CONFIG4, STOCK_CFG4);
            Self {
                regs,
                writes: Vec::new(),
                corrupt_readback_reg: None,
                corrupt_readback_once: false,
                fail_write_on_call: None,
                fail_all_writes_from_call: None,
            }
        }
    }

    impl RegisterIo for MockBar0 {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if let Some((reg, val)) = self.corrupt_readback_reg {
                if reg == offset && !self.writes.is_empty() {
                    if self.corrupt_readback_once {
                        self.corrupt_readback_reg = None;
                    }
                    return Ok(val);
                }
            }
            Ok(*self.regs.get(&offset).unwrap_or(&0))
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            let call_idx = self.writes.len() + 1;
            self.writes.push((offset, value));
            if self.fail_write_on_call == Some(call_idx)
                || self
                    .fail_all_writes_from_call
                    .is_some_and(|n| call_idx >= n)
            {
                return Err(NvStatus(0x40));
            }
            self.regs.insert(offset, value);
            Ok(())
        }
    }

    #[test]
    fn dram_type_table_matches_580_178_04_nv045288rm() {
        assert_eq!(DramType::from_fbio_ddr_mode(4), DramType::Gddr5);
        assert_eq!(DramType::Gddr5.nv2080_ram_type(), 0x08);
        assert_eq!(DramType::from_fbio_ddr_mode(7), DramType::Hbm2);
        assert_eq!(DramType::Hbm2.nv2080_ram_type(), 0x0f);
        assert_eq!(DramType::from_fbio_ddr_mode(8), DramType::Gddr5x);
        assert_eq!(DramType::Gddr5x.nv2080_ram_type(), 0x10);
        assert_eq!(DramType::from_fbio_ddr_mode(12), DramType::Gddr6);
        assert_eq!(DramType::from_fbio_ddr_mode(13), DramType::Gddr6x);
    }
    /// The architecture-dependent decode. `0xb` is HBM1 in the Volta-era table but HBM2 on our
    /// Pascal GP100 (source: `from_fbio_ddr_mode_gp100`); the nibbles a Pascal board actually
    /// reads are unchanged, and no unmapped nibble is invented.
    #[test]
    fn dram_type_gp100_ddr_mode_b_is_hbm2_volta_row_kept() {
        // The generic table (Volta and later) keeps its own row.
        assert_eq!(DramType::from_fbio_ddr_mode(11), DramType::Hbm1);
        assert_eq!(
            DramType::from_fbio_ddr_mode_for_arch(0x140, 11),
            DramType::Hbm1
        );
        // Pascal GP100: the live 0x9a0590 = 0x0000_0d0b reading answers HBM2 (0x0f), stock's
        // answer on the same board, not HBM1 (0x0e).
        assert_eq!(
            DramType::from_fbio_ddr_mode_for_arch(0x130, 0xb),
            DramType::Hbm2
        );
        assert_eq!(
            DramType::from_fbio_ddr_mode_for_arch(0x130, 0xb).nv2080_ram_type(),
            0x0f
        );
        // The two nibbles the GDDR5X guard and the Pascal probes rely on do not change.
        assert_eq!(
            DramType::from_fbio_ddr_mode_for_arch(0x130, FBIO_DDR_MODE_GDDR5X),
            DramType::Gddr5x
        );
        assert_eq!(
            DramType::from_fbio_ddr_mode_for_arch(0x130, 4),
            DramType::Gddr5
        );
        assert_eq!(
            DramType::from_fbio_ddr_mode_for_arch(0x130, 7),
            DramType::Hbm2
        );
        // Unknown nibbles stay unknown, on GP100 and elsewhere.
        for nibble in [0x0u8, 0x2, 0x5, 0x9, 0xc, 0xd, 0xe, 0xf] {
            assert_eq!(
                DramType::from_fbio_ddr_mode_for_arch(0x130, nibble),
                DramType::Unknown(nibble),
                "GP100 nibble {nibble:#x}"
            );
            assert_eq!(
                DramType::from_fbio_ddr_mode_for_arch(0x130, nibble).nv2080_ram_type(),
                0,
                "GP100 nibble {nibble:#x} RAM type"
            );
        }
    }

    #[test]
    fn silicon_guard_accepts_only_gp102_and_gp104() {
        assert!(is_supported_pascal_gddr5x_silicon(BOOT0_GP102_A1));
        assert!(is_supported_pascal_gddr5x_silicon(BOOT0_GP104_A1));
        assert!(!is_supported_pascal_gddr5x_silicon(BOOT0_GP100_A1));
        assert!(!is_supported_pascal_gddr5x_silicon(BOOT0_GP106_A1));
        assert!(!is_supported_pascal_gddr5x_silicon(BOOT0_GV100_A1));
        assert!(!is_supported_pascal_gddr5x_silicon(BOOT0_GM204_A1));
        assert!(!is_supported_pascal_gddr5x_silicon(u32::MAX));
        assert!(!is_supported_pascal_gddr5x_silicon(0));
    }

    #[test]
    fn rejects_gddr5_on_gp102_p40_and_gp104_1070() {
        for boot0 in [BOOT0_GP102_A1, BOOT0_GP104_A1] {
            let mut io = MockBar0::pascal_gddr5x(boot0);
            io.regs.insert(FBPA_FBIO_BROADCAST, 0x0000_0004); // GDDR5
            let err = apply_profile(&mut io, Gddr5xTimingProfile::Mild).unwrap_err();
            assert_eq!(
                err,
                Gddr5xTimingError::NotGddr5x {
                    dram_type: DramType::Gddr5,
                    raw_fbio: 0x0000_0004
                }
            );
            assert!(io.writes.is_empty());
        }
    }

    #[test]
    fn mild_and_aggressive_profiles_preserve_non_timing_bits_and_restore_cleanly() {
        let mut io = MockBar0::pascal_gddr5x(BOOT0_GP104_A1);
        assert_eq!(extract_t0(STOCK_CFG3), 32);
        assert_eq!(extract_t1(STOCK_CFG4), 8);

        let mild = apply_profile(&mut io, Gddr5xTimingProfile::Mild).unwrap();
        assert_eq!(mild.from_t0, 32);
        assert_eq!(mild.to_t0, 20);
        assert_eq!(mild.from_t1, 8);
        assert_eq!(mild.to_t1, 5);
        assert_eq!(
            mild.written_config3 & !CONFIG3_T0_REG_MASK,
            STOCK_CFG3 & !CONFIG3_T0_REG_MASK
        );
        assert_eq!(
            mild.written_config4 & !CONFIG4_T1_REG_MASK,
            STOCK_CFG4 & !CONFIG4_T1_REG_MASK
        );

        // Escalate to Aggressive using original baseline snapshot.
        let aggr = apply_custom_t0_t1(
            &mut io,
            Gddr5xTimingProfile::Aggressive,
            mild.snapshot,
            AGGRESSIVE_T0,
            AGGRESSIVE_T1,
        )
        .unwrap();
        assert_eq!(aggr.from_t0, 20);
        assert_eq!(aggr.to_t0, 16);
        assert_eq!(aggr.from_t1, 5);
        assert_eq!(aggr.to_t1, 4);
        assert_eq!(extract_t0(io.regs[&FBPA_CONFIG3]), 16);
        assert_eq!(extract_t1(io.regs[&FBPA_CONFIG4]), 4);

        // Restore exact factory baseline on teardown.
        restore_baseline(&mut io, &mild.snapshot).unwrap();
        assert_eq!(io.regs[&FBPA_CONFIG3], STOCK_CFG3);
        assert_eq!(io.regs[&FBPA_CONFIG4], STOCK_CFG4);
    }

    #[test]
    fn stock_profile_makes_zero_writes() {
        let mut io = MockBar0::pascal_gddr5x(BOOT0_GP102_A1);
        let out = apply_profile(&mut io, Gddr5xTimingProfile::Stock).unwrap();
        assert_eq!(out.profile, Gddr5xTimingProfile::Stock);
        assert_eq!(out.from_t0, 32);
        assert_eq!(out.to_t0, 32);
        assert!(io.writes.is_empty());
    }

    #[test]
    fn rejects_zero_trfc_or_trefi_and_out_of_bounds_timings() {
        let mut io = MockBar0::pascal_gddr5x(BOOT0_GP102_A1);
        io.regs.insert(FBPA_CONFIG0, 0x3800_1234); // tRFC = 0
        assert_eq!(
            apply_profile(&mut io, Gddr5xTimingProfile::Mild),
            Err(Gddr5xTimingError::UnsafeRefreshOrTrfc {
                config0: 0x3800_1234,
                timing1_refresh: STOCK_TIMING1
            })
        );

        let mut io2 = MockBar0::pascal_gddr5x(BOOT0_GP102_A1);
        io2.regs.insert(FBPA_TIMING1_REFRESH, 0);
        assert_eq!(
            apply_profile(&mut io2, Gddr5xTimingProfile::Mild),
            Err(Gddr5xTimingError::UnsafeRefreshOrTrfc {
                config0: STOCK_CFG0,
                timing1_refresh: 0
            })
        );

        let mut io3 = MockBar0::pascal_gddr5x(BOOT0_GP104_A1);
        let snap = snapshot_and_verify(&mut io3).unwrap();
        assert_eq!(
            apply_custom_t0_t1(&mut io3, Gddr5xTimingProfile::Aggressive, snap, 0, 4),
            Err(Gddr5xTimingError::OutOfBounds { t0: 0, t1: 4 })
        );
        assert_eq!(
            apply_custom_t0_t1(&mut io3, Gddr5xTimingProfile::Aggressive, snap, 16, 2),
            Err(Gddr5xTimingError::OutOfBounds { t0: 16, t1: 2 })
        );
        assert!(io3.writes.is_empty());
    }

    #[test]
    fn rolls_back_automatically_on_pri_fault_or_readback_mismatch() {
        // Transient PRI fault on verify readback -> rollback writes & verifies -> returns original PriFault.
        let mut io = MockBar0::pascal_gddr5x(BOOT0_GP104_A1);
        io.corrupt_readback_reg = Some((FBPA_CONFIG4, 0xbadf_5040));
        io.corrupt_readback_once = true;
        let err = apply_profile(&mut io, Gddr5xTimingProfile::Aggressive).unwrap_err();
        assert_eq!(
            err,
            Gddr5xTimingError::PriFault {
                reg: FBPA_CONFIG4,
                value: 0xbadf_5040
            }
        );
        // Both CONFIG3 and CONFIG4 must have been rolled back to factory values.
        assert_eq!(io.regs[&FBPA_CONFIG3], STOCK_CFG3);
        assert_eq!(io.regs[&FBPA_CONFIG4], STOCK_CFG4);

        // Trigger 1: CONFIG4 write fails AND rollback write fails -> RollbackFailed { baseline }.
        let mut io_cfg4 = MockBar0::pascal_gddr5x(BOOT0_GP104_A1);
        io_cfg4.fail_all_writes_from_call = Some(2);
        let err_cfg4 = apply_profile(&mut io_cfg4, Gddr5xTimingProfile::Aggressive).unwrap_err();
        assert!(
            matches!(err_cfg4, Gddr5xTimingError::RollbackFailed { baseline } if baseline.config3 == STOCK_CFG3 && baseline.config4 == STOCK_CFG4)
        );

        // Trigger 2: Verify fails AND rollback readback remains corrupted -> RollbackFailed { baseline }.
        let mut io_persist = MockBar0::pascal_gddr5x(BOOT0_GP104_A1);
        io_persist.corrupt_readback_reg = Some((FBPA_CONFIG4, 0xbadf_5040));
        let err_persist =
            apply_profile(&mut io_persist, Gddr5xTimingProfile::Aggressive).unwrap_err();
        assert!(
            matches!(err_persist, Gddr5xTimingError::RollbackFailed { baseline } if baseline.config3 == STOCK_CFG3 && baseline.config4 == STOCK_CFG4)
        );

        // Trigger 3: CONFIG3 write fails -> rollback attempted; if rollback succeeds returns Io, else RollbackFailed.
        let mut io_cfg3_ok = MockBar0::pascal_gddr5x(BOOT0_GP104_A1);
        io_cfg3_ok.fail_write_on_call = Some(1);
        let err_cfg3_ok =
            apply_profile(&mut io_cfg3_ok, Gddr5xTimingProfile::Aggressive).unwrap_err();
        assert_eq!(err_cfg3_ok, Gddr5xTimingError::Io(NvStatus(0x40)));
        assert_eq!(io_cfg3_ok.regs[&FBPA_CONFIG3], STOCK_CFG3);
        assert_eq!(io_cfg3_ok.regs[&FBPA_CONFIG4], STOCK_CFG4);

        let mut io_cfg3_fail = MockBar0::pascal_gddr5x(BOOT0_GP104_A1);
        io_cfg3_fail.fail_all_writes_from_call = Some(1);
        let err_cfg3_fail =
            apply_profile(&mut io_cfg3_fail, Gddr5xTimingProfile::Aggressive).unwrap_err();
        assert!(
            matches!(err_cfg3_fail, Gddr5xTimingError::RollbackFailed { baseline } if baseline.config3 == STOCK_CFG3 && baseline.config4 == STOCK_CFG4)
        );

        // Trigger 4: Post-write PMC_BOOT_0 canary mismatch -> rollback_to_baseline must recheck
        // PMC_BOOT_0 before issuing rollback writes and return RollbackFailed { baseline }.
        let mut io_canary = MockBar0::pascal_gddr5x(BOOT0_GP104_A1);
        io_canary.corrupt_readback_reg = Some((PMC_BOOT_0, BOOT0_GP100_A1));
        let err_canary =
            apply_profile(&mut io_canary, Gddr5xTimingProfile::Aggressive).unwrap_err();
        assert!(
            matches!(err_canary, Gddr5xTimingError::RollbackFailed { baseline } if baseline.config3 == STOCK_CFG3 && baseline.config4 == STOCK_CFG4)
        );
        assert_eq!(io_canary.writes.len(), 2);
    }

    #[test]
    fn per_bdf_map_overrides_global_profile_and_supports_zero_exclusion() {
        let map = b"0000:01:00.0=2,02:00.0=0";
        // Global Mild (1), BDF 01:00.0 -> Aggressive (2).
        assert_eq!(
            effective_profile_for_bdf(1, map, 0, 0x01, 0, 0),
            Gddr5xTimingProfile::Aggressive
        );
        // Explicit 0 excludes a weak-bin card even when global is 1.
        assert_eq!(
            effective_profile_for_bdf(1, map, 0, 0x02, 0, 0),
            Gddr5xTimingProfile::Stock
        );
        // Unlisted card inherits global Mild (1).
        assert_eq!(
            effective_profile_for_bdf(1, map, 0, 0x04, 0, 0),
            Gddr5xTimingProfile::Mild
        );
        // Invalid profile ID (99) anywhere in the map fails closed to Stock for EVERY card,
        // including unlisted cards that would otherwise inherit the global profile.
        let invalid_profile_map = b"01:00.0=99,02:00.0=0";
        assert_eq!(
            effective_profile_for_bdf(1, invalid_profile_map, 0, 0x01, 0, 0),
            Gddr5xTimingProfile::Stock
        );
        assert_eq!(
            effective_profile_for_bdf(1, invalid_profile_map, 0, 0x02, 0, 0),
            Gddr5xTimingProfile::Stock
        );
        assert_eq!(
            effective_profile_for_bdf(1, invalid_profile_map, 0, 0x04, 0, 0),
            Gddr5xTimingProfile::Stock
        );
        // Malformed entry (`01:00.0=x`) fails closed to Stock for EVERY card (including unlisted ones).
        assert_eq!(
            effective_profile_for_bdf(2, b"01:00.0=x", 0, 0x01, 0, 0),
            Gddr5xTimingProfile::Stock
        );
        assert_eq!(
            effective_profile_for_bdf(2, b"01:00.0=x,02:00.0=1", 0, 0x02, 0, 0),
            Gddr5xTimingProfile::Stock
        );
        assert_eq!(
            effective_profile_for_bdf(2, b"badbdf=0", 0, 0x04, 0, 0),
            Gddr5xTimingProfile::Stock
        );
        assert_eq!(
            effective_profile_for_bdf(2, b"01:00.0=1,,02:00.0=0", 0, 0x01, 0, 0),
            Gddr5xTimingProfile::Stock
        );
    }
}
