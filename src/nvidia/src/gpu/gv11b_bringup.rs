//! Pure `#![no_std]` Tegra194 (`GV11B`, `0x150:0xb`) bring-up stage plan and
//! 40-bit sysmem BAR2/WPR validation.

use super::chip_arch::BootId;
use super::gv11b_fw::GV11B_POLICY;
use crate::mmu::bar2::{encode_bind, BindMode, Error as Bar2Error, InstanceLocation};
use crate::mmu::ramin::Aperture;

/// Tegra194 `GV11B` hardware DMA address width in bits.
pub const GV11B_DMA_BITS: u8 = 40;
/// 128 KiB alignment required for ACR WPR base and size.
pub const GV11B_WPR_ALIGN_BYTES: u64 = 128 * 1024;
/// Volta `VOLTA_USERMODE_A` (`0xc361`) BAR0 doorbell window offset.
pub const GV11B_USERMODE_BAR0_OFFSET: u32 = 0x81_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gv11bStage {
    Identify,
    DevinitVbios,
    Bar2SysmemBind,
    NvlinkRebar,
    Sec2Bootstrap,
    PmuAcrSysmemWpr,
    GrGoldenContext,
    FifoSysmemUserd,
    PlatformIrq,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipReason {
    NoVbiosProm,
    NoNvlinkOrRebar,
    NoSec2Engine,
    /// `fuse_opt_priv_sec_en == 0`: no HS ACR, FECS/GPCCS load non-secure.
    NoPrivSecurity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageAction {
    Run,
    Skip(SkipReason),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BringupError {
    NotGv11b(u32),
    UnalignedBar2Instance,
    DmaOutOfRange,
    UnalignedWpr,
    EmptyWpr,
    /// `priv_sec_en` is fused but firmware left WPR1 unprogrammed (`0x100cd4`
    /// idx 2/3 read zero or inverted); nvgpu fails with `-EINVAL` here.
    MissingWpr1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv11bBringupInputs {
    pub boot0: u32,
    pub boot42: u32,
    pub bar2_inst_phys: u64,
    pub wpr_phys: u64,
    pub wpr_size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv11bBringupPlan {
    pub boot_id: BootId,
    pub bar2_block_reg: u32,
    pub wpr_phys: u64,
    pub wpr_size: u64,
    pub dma_bits: u8,
    pub usermode_bar0: u32,
}

pub const ORDERED_STAGES: [Gv11bStage; 9] = [
    Gv11bStage::Identify,
    Gv11bStage::DevinitVbios,
    Gv11bStage::Bar2SysmemBind,
    Gv11bStage::NvlinkRebar,
    Gv11bStage::Sec2Bootstrap,
    Gv11bStage::PmuAcrSysmemWpr,
    Gv11bStage::GrGoldenContext,
    Gv11bStage::FifoSysmemUserd,
    Gv11bStage::PlatformIrq,
];

/// Returns whether a pre-GSP bring-up stage runs or skips on Xavier `GV11B`.
pub const fn stage_action(stage: Gv11bStage) -> StageAction {
    match stage {
        Gv11bStage::DevinitVbios if !GV11B_POLICY.has_vbios => {
            StageAction::Skip(SkipReason::NoVbiosProm)
        }
        Gv11bStage::NvlinkRebar if !GV11B_POLICY.has_nvlink && !GV11B_POLICY.has_rebar => {
            StageAction::Skip(SkipReason::NoNvlinkOrRebar)
        }
        Gv11bStage::Sec2Bootstrap if !GV11B_POLICY.has_sec2 => {
            StageAction::Skip(SkipReason::NoSec2Engine)
        }
        _ => StageAction::Run,
    }
}

/// Cumulative Tegra194 platform bring-up levels. Levels 3-6 cover the secure
/// half: FB/MMU + ACR probe, PMU HS ACR, GR deltas, then FECS/GPCCS start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Gv11bLevel {
    /// Platform probe, RM API node and hwmon only.
    Probe = 0,
    /// Firmware load, BAR2 instance block and IRQs.
    Firmware = 1,
    /// BAR2 bind into the sysmem instance block.
    Bar2Bind = 2,
    /// FB/privring/MMU init, fuse security state and firmware-carved WPR1 read.
    FbMmuAcrProbe = 3,
    /// Non-WPR sysmem blob composition and the PMU-hosted HS ACR run.
    PmuHsAcr = 4,
    /// GR register deltas and ECC scrub.
    GrDeltasEcc = 5,
    /// FECS/GPCCS `cpuctl_alias` start and the ctxsw-ready handshake.
    CtxswStart = 6,
}

impl Gv11bLevel {
    pub const MAX: Self = Self::CtxswStart;

    /// Decodes a level number; values above `MAX` are rejected, not clamped.
    pub const fn from_u32(level: u32) -> Option<Self> {
        Some(match level {
            0 => Self::Probe,
            1 => Self::Firmware,
            2 => Self::Bar2Bind,
            3 => Self::FbMmuAcrProbe,
            4 => Self::PmuHsAcr,
            5 => Self::GrDeltasEcc,
            6 => Self::CtxswStart,
            _ => return None,
        })
    }

    /// Whether `self` (the requested level) runs `stage`.
    pub const fn includes(self, stage: Self) -> bool {
        self as u8 >= stage as u8
    }
}

/// How FECS/GPCCS reach a running state, chosen at level 3 from the fuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcrPath {
    /// `priv_sec_en == 0`: no HS ACR run (`gp10b_fuse_check_priv_security`).
    NonSecure,
    /// `priv_sec_en == 1`: the HS ACR copies the non-WPR sysmem blob into the
    /// firmware-carved WPR1 `[wpr_start, wpr_end)` and boots FECS/GPCCS from it.
    HsAcrWpr1 { wpr_start: u64, wpr_end: u64 },
}

/// Picks the ACR path from `priv_sec_en` and the WPR1 bounds read from
/// `0x100cd4` (end already includes the 128 KiB hi adjustment). WPR1 is only
/// required, and only validated, when the ACR runs.
pub const fn plan_acr_path(
    priv_sec_en: bool,
    wpr_start: u64,
    wpr_end: u64,
) -> Result<AcrPath, BringupError> {
    if !priv_sec_en {
        return Ok(AcrPath::NonSecure);
    }
    if wpr_start == 0 || wpr_end <= wpr_start {
        return Err(BringupError::MissingWpr1);
    }
    if let Err(err) = validate_sysmem_wpr(wpr_start, wpr_end - wpr_start) {
        return Err(err);
    }
    Ok(AcrPath::HsAcrWpr1 { wpr_start, wpr_end })
}

/// Whether bring-up `level` runs on the chosen ACR path. Only the PMU HS ACR
/// level depends on it; FECS/GPCCS start runs on both paths.
pub const fn level_action(level: Gv11bLevel, path: AcrPath) -> StageAction {
    match (level, path) {
        (Gv11bLevel::PmuHsAcr, AcrPath::NonSecure) => StageAction::Skip(SkipReason::NoPrivSecurity),
        _ => StageAction::Run,
    }
}

/// Validates 128 KiB alignment and 40-bit DMA bounds for a sysmem ACR WPR carver.
pub const fn validate_sysmem_wpr(phys: u64, size: u64) -> Result<(), BringupError> {
    if size == 0 {
        return Err(BringupError::EmptyWpr);
    }
    if (phys & (GV11B_WPR_ALIGN_BYTES - 1)) != 0 || (size & (GV11B_WPR_ALIGN_BYTES - 1)) != 0 {
        return Err(BringupError::UnalignedWpr);
    }
    let Some(end) = phys.checked_add(size) else {
        return Err(BringupError::DmaOutOfRange);
    };
    if end > (1u64 << GV11B_DMA_BITS) {
        return Err(BringupError::DmaOutOfRange);
    }
    Ok(())
}

/// Builds a validated `GV11B` bring-up plan without touching hardware.
pub fn build_plan(inputs: &Gv11bBringupInputs) -> Result<Gv11bBringupPlan, BringupError> {
    let boot_id = BootId::decode(inputs.boot0, inputs.boot42);
    if (boot_id.architecture, boot_id.implementation) != (0x150, 0xb) {
        return Err(BringupError::NotGv11b(inputs.boot42));
    }
    let inst = InstanceLocation {
        address: inputs.bar2_inst_phys,
        aperture: Aperture::SystemCoherent,
    };
    let bar2_block_reg = encode_bind(BindMode::Virtual, Some(inst)).map_err(|err| match err {
        Bar2Error::InstanceAddress if (inputs.bar2_inst_phys & 4095) != 0 => {
            BringupError::UnalignedBar2Instance
        }
        _ => BringupError::DmaOutOfRange,
    })?;
    validate_sysmem_wpr(inputs.wpr_phys, inputs.wpr_size)?;
    Ok(Gv11bBringupPlan {
        boot_id,
        bar2_block_reg,
        wpr_phys: inputs.wpr_phys,
        wpr_size: inputs.wpr_size,
        dma_bits: GV11B_DMA_BITS,
        usermode_bar0: GV11B_USERMODE_BAR0_OFFSET,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mmu::{self, Architecture, Protection, Pte};

    fn xavier_inputs() -> Gv11bBringupInputs {
        Gv11bBringupInputs {
            boot0: 0x15b0_00a2,
            boot42: 0x15b0_00a2,
            bar2_inst_phys: 0x1_0000_0000,
            wpr_phys: 0x2_0000_0000,
            wpr_size: 4 * 1024 * 1024,
        }
    }

    #[test]
    fn builds_valid_xavier_plan_and_checks_dma_parity() {
        let plan = build_plan(&xavier_inputs()).unwrap();
        assert_eq!(plan.boot_id.chip_id, 0x15b);
        assert_eq!(plan.bar2_block_reg, 0xe010_0000);
        assert_eq!(plan.dma_bits, 40);
        assert_eq!(plan.usermode_bar0, 0x81_0000);

        let max_page = (1u64 << GV11B_DMA_BITS) - mmu::K4;
        let ok_pte = Pte {
            address: max_page,
            aperture: mmu::Aperture::SystemCoherent,
            protection: Protection::ReadWrite,
            cached: true,
            access_counters_disabled: false,
        };
        assert!(mmu::encode_pte(Architecture::VoltaIntegrated, ok_pte, mmu::K4).is_ok());

        let oob_pte = Pte {
            address: 1u64 << GV11B_DMA_BITS,
            ..ok_pte
        };
        assert_eq!(
            mmu::encode_pte(Architecture::VoltaIntegrated, oob_pte, mmu::K4),
            Err(mmu::Error::AddressWidth)
        );
    }

    #[test]
    fn rejects_non_gv11b_and_invalid_sysmem_bounds() {
        let mut bad = xavier_inputs();
        bad.boot0 = 0x1400_00a1;
        bad.boot42 = 0x1400_00a1;
        assert_eq!(build_plan(&bad), Err(BringupError::NotGv11b(0x1400_00a1)));

        let mut bad = xavier_inputs();
        bad.bar2_inst_phys = 0x1004;
        assert_eq!(build_plan(&bad), Err(BringupError::UnalignedBar2Instance));

        let mut bad = xavier_inputs();
        bad.bar2_inst_phys = 1u64 << 40;
        assert_eq!(build_plan(&bad), Err(BringupError::DmaOutOfRange));

        let mut bad = xavier_inputs();
        bad.wpr_size = 0;
        assert_eq!(build_plan(&bad), Err(BringupError::EmptyWpr));

        let mut bad = xavier_inputs();
        bad.wpr_phys = 0x1_0000;
        assert_eq!(build_plan(&bad), Err(BringupError::UnalignedWpr));

        let mut bad = xavier_inputs();
        bad.wpr_phys = (1u64 << 40) - GV11B_WPR_ALIGN_BYTES;
        bad.wpr_size = GV11B_WPR_ALIGN_BYTES * 2;
        assert_eq!(build_plan(&bad), Err(BringupError::DmaOutOfRange));
    }

    #[test]
    fn levels_decode_and_are_cumulative() {
        for n in 0..=6 {
            assert_eq!(Gv11bLevel::from_u32(n).unwrap() as u32, n);
        }
        assert_eq!(Gv11bLevel::from_u32(7), None);
        assert_eq!(Gv11bLevel::from_u32(u32::MAX), None);
        assert_eq!(Gv11bLevel::MAX, Gv11bLevel::CtxswStart);
        let lvl = Gv11bLevel::PmuHsAcr;
        assert!(lvl.includes(Gv11bLevel::FbMmuAcrProbe));
        assert!(lvl.includes(Gv11bLevel::PmuHsAcr));
        assert!(!lvl.includes(Gv11bLevel::GrDeltasEcc));
        assert!(!lvl.includes(Gv11bLevel::CtxswStart));
    }

    #[test]
    fn acr_path_follows_fuse_and_wpr1() {
        let (lo, hi) = (0x2_0000_0000, 0x2_0040_0000);
        assert_eq!(plan_acr_path(false, 0, 0), Ok(AcrPath::NonSecure));
        assert_eq!(plan_acr_path(false, 1, 0), Ok(AcrPath::NonSecure));
        assert_eq!(
            plan_acr_path(true, lo, hi),
            Ok(AcrPath::HsAcrWpr1 {
                wpr_start: lo,
                wpr_end: hi
            })
        );
        assert_eq!(plan_acr_path(true, 0, 0), Err(BringupError::MissingWpr1));
        assert_eq!(plan_acr_path(true, 0, hi), Err(BringupError::MissingWpr1));
        assert_eq!(plan_acr_path(true, hi, lo), Err(BringupError::MissingWpr1));
        assert_eq!(plan_acr_path(true, lo, lo), Err(BringupError::MissingWpr1));
        assert_eq!(
            plan_acr_path(true, lo + 0x1000, hi),
            Err(BringupError::UnalignedWpr)
        );
        assert_eq!(
            plan_acr_path(
                true,
                (1 << GV11B_DMA_BITS) - GV11B_WPR_ALIGN_BYTES,
                (1 << GV11B_DMA_BITS) + GV11B_WPR_ALIGN_BYTES
            ),
            Err(BringupError::DmaOutOfRange)
        );

        let secure = plan_acr_path(true, lo, hi).unwrap();
        let actions = [3, 4, 5, 6].map(|n| Gv11bLevel::from_u32(n).unwrap());
        assert_eq!(
            actions.map(|l| level_action(l, AcrPath::NonSecure)),
            [
                StageAction::Run,
                StageAction::Skip(SkipReason::NoPrivSecurity),
                StageAction::Run,
                StageAction::Run,
            ]
        );
        assert_eq!(
            actions.map(|l| level_action(l, secure)),
            [StageAction::Run; 4]
        );
    }

    #[test]
    fn ordered_stages_follow_gv11b_policy() {
        let actions: [StageAction; 9] = ORDERED_STAGES.map(stage_action);
        assert_eq!(
            actions,
            [
                StageAction::Run,
                StageAction::Skip(SkipReason::NoVbiosProm),
                StageAction::Run,
                StageAction::Skip(SkipReason::NoNvlinkOrRebar),
                StageAction::Skip(SkipReason::NoSec2Engine),
                StageAction::Run,
                StageAction::Run,
                StageAction::Run,
                StageAction::Run,
            ]
        );
    }
}
