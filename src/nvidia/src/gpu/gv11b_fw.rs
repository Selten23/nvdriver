//! Tegra194 (Xavier / `GV11B`, `0x15b`) `#![no_std]` firmware header validators
//! and bring-up capability policy.
//!
//! Pure bounds-checked parsing only: no firmware bytes are embedded, signed, or
//! authenticated by this module.
use super::gr_netlist::{self, Limits, Netlist};

/// NVIDIA Tegra/nvgpu firmware binary header magic (`nvfw_bin_hdr::bin_magic`).
pub const NVFW_BIN_MAGIC: u32 = 0x10de;
/// Expected size in bytes of `nvfw_bin_hdr`.
pub const NVFW_BIN_HDR_BYTES: usize = 24;
/// Expected size in bytes of `fecs.bin` / `gpccs.bin` (`16 B ctxsw desc + 512 B BL`).
pub const FALCON_CTXSW_DESC_FILE_BYTES: usize = 528;
/// Size in bytes of the `nvgpu_ctxsw_bootloader_desc` header prefix.
pub const FALCON_CTXSW_DESC_HDR_BYTES: usize = 16;
/// Expected size in bytes of `gpmu_ucode_desc.bin` (`nvfw_ls_desc_v1`).
pub const PMU_UCODE_DESC_BYTES: usize = 0x290;
/// Maximum number of IMEM/DMEM overlays in `gpmu_ucode_desc.bin`.
pub const PMU_MAX_OVERLAYS: u32 = 64;

/// Bounded GR netlist limits for `GV11B` (`NETA_img.bin`..`NETD_img.bin`).
pub const GV11B_NETLIST_LIMITS: Limits = Limits {
    max_bytes: 256 * 1024,
    max_regions: 64,
};

/// Expected byte length of Xavier Falcon RSA signature files (`pmu_sig.bin`, `fecs_sig.bin`, `gpccs_sig.bin`).
pub const FALCON_SIG_BYTES: usize = 108;

/// Maximum bounded size for `pmu_bl.bin` container validation.
pub const PMU_BL_MAX_BYTES: usize = 64 * 1024;

/// Canonical Linux `/lib/firmware/` relative paths required for Tegra194 `GV11B` bring-up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gv11bFwFile {
    AcrUcodeProd = 0,
    PmuBl = 1,
    PmuSig = 2,
    PmuUcodeDesc = 3,
    PmuUcodeImage = 4,
    Fecs = 5,
    FecsSig = 6,
    Gpccs = 7,
    GpccsSig = 8,
    NetlistA = 9,
}

impl Gv11bFwFile {
    /// Ordered set of all 10 required `GV11B` firmware assets.
    pub const ALL_REQUIRED: [Self; 10] = [
        Self::AcrUcodeProd,
        Self::PmuBl,
        Self::PmuSig,
        Self::PmuUcodeDesc,
        Self::PmuUcodeImage,
        Self::Fecs,
        Self::FecsSig,
        Self::Gpccs,
        Self::GpccsSig,
        Self::NetlistA,
    ];

    /// Relative firmware path passed to Linux `request_firmware()`.
    pub const fn path(self) -> &'static str {
        match self {
            Self::AcrUcodeProd => "gv11b/acr_ucode_prod.bin",
            Self::PmuBl => "gv11b/pmu_bl.bin",
            Self::PmuSig => "gv11b/pmu_sig.bin",
            Self::PmuUcodeDesc => "gv11b/gpmu_ucode_desc.bin",
            Self::PmuUcodeImage => "gv11b/gpmu_ucode_image.bin",
            Self::Fecs => "gv11b/fecs.bin",
            Self::FecsSig => "gv11b/fecs_sig.bin",
            Self::Gpccs => "gv11b/gpccs.bin",
            Self::GpccsSig => "gv11b/gpccs_sig.bin",
            Self::NetlistA => "gv11b/NETA_img.bin",
        }
    }
}

/// Errors returned by [`validate_fw_bundle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BundleError {
    Acr(Error),
    PmuBl(Error),
    SigInvalidLen(Gv11bFwFile),
    PmuDesc(Error),
    PmuImageSize,
    Fecs(Error),
    Gpccs(Error),
    Netlist(gr_netlist::Error),
}

/// Validated metadata extracted from a complete 10-blob `GV11B` firmware set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv11bFwBundleSummary {
    pub acr_data_size: u32,
    pub pmu_bl_data_size: u32,
    pub pmu_app_version: u32,
    pub pmu_image_size: u32,
    pub fecs_entry_point: u32,
    pub gpccs_entry_point: u32,
    pub netlist_regions: u32,
}

/// Validates a complete 10-blob `GV11B` firmware bundle without allocating or copying payloads.
#[allow(clippy::too_many_arguments)]
pub fn validate_fw_bundle(
    acr_ucode_prod: &[u8],
    pmu_bl: &[u8],
    pmu_sig: &[u8],
    pmu_desc: &[u8],
    pmu_image: &[u8],
    fecs: &[u8],
    fecs_sig: &[u8],
    gpccs: &[u8],
    gpccs_sig: &[u8],
    netlist_a: &[u8],
) -> Result<Gv11bFwBundleSummary, BundleError> {
    let acr = parse_acr_header(acr_ucode_prod).map_err(BundleError::Acr)?;
    if pmu_bl.len() > PMU_BL_MAX_BYTES {
        return Err(BundleError::PmuBl(Error::InvalidSize));
    }
    let bl = parse_acr_header(pmu_bl).map_err(BundleError::PmuBl)?;
    if (bl.data_size & 3) != 0 {
        return Err(BundleError::PmuBl(Error::InvalidSize));
    }
    if pmu_sig.len() != FALCON_SIG_BYTES {
        return Err(BundleError::SigInvalidLen(Gv11bFwFile::PmuSig));
    }
    if fecs_sig.len() != FALCON_SIG_BYTES {
        return Err(BundleError::SigInvalidLen(Gv11bFwFile::FecsSig));
    }
    if gpccs_sig.len() != FALCON_SIG_BYTES {
        return Err(BundleError::SigInvalidLen(Gv11bFwFile::GpccsSig));
    }
    let pmu = parse_pmu_desc(pmu_desc).map_err(BundleError::PmuDesc)?;
    let Some(min_img) = pmu.required_image_bytes() else {
        return Err(BundleError::PmuDesc(Error::InvalidBounds));
    };
    if pmu_image.len() < min_img || (pmu_image.len() & 3) != 0 {
        return Err(BundleError::PmuImageSize);
    }
    let fecs_hdr = parse_falcon_desc(fecs).map_err(BundleError::Fecs)?;
    let gpccs_hdr = parse_falcon_desc(gpccs).map_err(BundleError::Gpccs)?;
    let net = parse_netlist(netlist_a).map_err(BundleError::Netlist)?;

    Ok(Gv11bFwBundleSummary {
        acr_data_size: acr.data_size,
        pmu_bl_data_size: bl.data_size,
        pmu_app_version: pmu.app_version,
        pmu_image_size: pmu.image_size,
        fecs_entry_point: fecs_hdr.entry_point,
        gpccs_entry_point: gpccs_hdr.entry_point,
        netlist_regions: net.region_count(),
    })
}

/// Hardware/platform bring-up capabilities for Tegra194 internal `GV11B`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv11bBringupPolicy {
    pub has_sec2: bool,
    pub has_vbios: bool,
    pub has_vram: bool,
    pub has_nvlink: bool,
    pub has_rebar: bool,
    pub uses_xve_eoi: bool,
    pub compute_cap: (u8, u8),
}

/// Static policy for Xavier `GV11B` (`sm_72`, unified `SYSMEM`, no SEC2/VBIOS/VRAM/NVLink/ReBAR/XVE).
pub const GV11B_POLICY: Gv11bBringupPolicy = Gv11bBringupPolicy {
    has_sec2: false,
    has_vbios: false,
    has_vram: false,
    has_nvlink: false,
    has_rebar: false,
    uses_xve_eoi: false,
    compute_cap: (7, 2),
};

/// Errors returned by `GV11B` firmware descriptor parsers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Truncated,
    InvalidMagic,
    UnsupportedVersion,
    InvalidSize,
    InvalidBounds,
}

/// Validated `acr_ucode_prod.bin` / `acr_ucode_dbg.bin` (`nvfw_bin_hdr`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcrHeader {
    pub magic: u32,
    pub version: u32,
    pub bin_size: u32,
    pub header_offset: u32,
    pub data_offset: u32,
    pub data_size: u32,
}

impl AcrHeader {
    /// Returns the validated header sub-slice from `bytes`.
    pub fn header<'a>(&self, bytes: &'a [u8]) -> Option<&'a [u8]> {
        bytes.get(self.header_offset as usize..self.data_offset as usize)
    }

    /// Returns the validated payload sub-slice from `bytes`.
    pub fn data<'a>(&self, bytes: &'a [u8]) -> Option<&'a [u8]> {
        let start = self.data_offset as usize;
        let end = start.checked_add(self.data_size as usize)?;
        bytes.get(start..end)
    }
}

/// Validated `fecs.bin` / `gpccs.bin` `nvgpu_ctxsw_bootloader_desc` header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FalconCtxswDesc {
    pub start_offset: u32,
    pub size: u32,
    pub imem_offset: u32,
    pub entry_point: u32,
}

impl FalconCtxswDesc {
    /// Returns the validated bootloader payload sub-slice after the 16-byte header.
    pub fn bootloader<'a>(&self, bytes: &'a [u8]) -> Option<&'a [u8]> {
        let start = FALCON_CTXSW_DESC_HDR_BYTES.checked_add(self.start_offset as usize)?;
        let end = start.checked_add(self.size as usize)?;
        bytes.get(start..end)
    }
}

/// Validated `gpmu_ucode_desc.bin` (`nvfw_ls_desc_v1`, `desc_size == 0x290`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PmuUcodeDesc {
    pub desc_size: u32,
    pub image_size: u32,
    pub tools_version: u32,
    pub app_version: u32,
    pub bootloader_start_offset: u32,
    pub bootloader_size: u32,
    pub bootloader_imem_offset: u32,
    pub bootloader_entry_point: u32,
    pub app_start_offset: u32,
    pub app_size: u32,
    pub app_imem_offset: u32,
    pub app_imem_entry: u32,
    pub app_dmem_offset: u32,
    pub app_resident_code_offset: u32,
    pub app_resident_code_size: u32,
    pub app_resident_data_offset: u32,
    pub app_resident_data_size: u32,
    pub nb_imem_overlays: u32,
    pub nb_dmem_overlays: u32,
    pub compressed: u32,
}

impl PmuUcodeDesc {
    /// Minimum required byte length of `gpmu_ucode_image.bin` covering `image_size`,
    /// the bootloader segment, and the app segment.
    pub fn required_image_bytes(&self) -> Option<usize> {
        let bl_end =
            (self.bootloader_start_offset as usize).checked_add(self.bootloader_size as usize)?;
        let app_end = (self.app_start_offset as usize).checked_add(self.app_size as usize)?;
        Some((self.image_size as usize).max(bl_end).max(app_end))
    }
}

pub(crate) fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Parses and bounds-checks a `GV11B` GR netlist (`NETA_img.bin`..`NETD_img.bin`).
pub fn parse_netlist(bytes: &[u8]) -> Result<Netlist<'_>, gr_netlist::Error> {
    Netlist::parse(bytes, GV11B_NETLIST_LIMITS)
}

/// Validates an `acr_ucode_prod.bin` / `acr_ucode_dbg.bin` container header.
pub fn parse_acr_header(bytes: &[u8]) -> Result<AcrHeader, Error> {
    if bytes.len() < NVFW_BIN_HDR_BYTES {
        return Err(Error::Truncated);
    }
    let magic = read_u32_le(bytes, 0x00).ok_or(Error::Truncated)?;
    if magic != NVFW_BIN_MAGIC {
        return Err(Error::InvalidMagic);
    }
    let version = read_u32_le(bytes, 0x04).ok_or(Error::Truncated)?;
    if version == 0 || version > 1 {
        return Err(Error::UnsupportedVersion);
    }
    let bin_size = read_u32_le(bytes, 0x08).ok_or(Error::Truncated)?;
    let header_offset = read_u32_le(bytes, 0x0c).ok_or(Error::Truncated)?;
    let data_offset = read_u32_le(bytes, 0x10).ok_or(Error::Truncated)?;
    let data_size = read_u32_le(bytes, 0x14).ok_or(Error::Truncated)?;

    if (bin_size as usize) < NVFW_BIN_HDR_BYTES || (bin_size as usize) > bytes.len() {
        return Err(Error::InvalidSize);
    }
    if (header_offset as usize) < NVFW_BIN_HDR_BYTES || header_offset > data_offset {
        return Err(Error::InvalidBounds);
    }
    let data_end = data_offset
        .checked_add(data_size)
        .ok_or(Error::InvalidBounds)?;
    if data_size == 0 || data_end > bin_size {
        return Err(Error::InvalidBounds);
    }

    Ok(AcrHeader {
        magic,
        version,
        bin_size,
        header_offset,
        data_offset,
        data_size,
    })
}

/// Validates a `fecs.bin` or `gpccs.bin` 528-byte context-switch bootloader descriptor.
pub fn parse_falcon_desc(bytes: &[u8]) -> Result<FalconCtxswDesc, Error> {
    if bytes.len() < FALCON_CTXSW_DESC_FILE_BYTES {
        return Err(Error::Truncated);
    }
    let start_offset = read_u32_le(bytes, 0x00).ok_or(Error::Truncated)?;
    let size = read_u32_le(bytes, 0x04).ok_or(Error::Truncated)?;
    let imem_offset = read_u32_le(bytes, 0x08).ok_or(Error::Truncated)?;
    let entry_point = read_u32_le(bytes, 0x0c).ok_or(Error::Truncated)?;

    if size == 0 || (size & 3) != 0 {
        return Err(Error::InvalidSize);
    }
    let end = FALCON_CTXSW_DESC_HDR_BYTES
        .checked_add(start_offset as usize)
        .and_then(|n| n.checked_add(size as usize))
        .ok_or(Error::InvalidBounds)?;
    let imem_end = imem_offset.checked_add(size).ok_or(Error::InvalidBounds)?;
    if end > bytes.len() || entry_point < imem_offset || entry_point >= imem_end {
        return Err(Error::InvalidBounds);
    }

    Ok(FalconCtxswDesc {
        start_offset,
        size,
        imem_offset,
        entry_point,
    })
}

/// Validates a `gpmu_ucode_desc.bin` (`desc_size == 0x290`) descriptor.
pub fn parse_pmu_desc(bytes: &[u8]) -> Result<PmuUcodeDesc, Error> {
    if bytes.len() < PMU_UCODE_DESC_BYTES {
        return Err(Error::Truncated);
    }
    let desc_size = read_u32_le(bytes, 0x00).ok_or(Error::Truncated)?;
    if desc_size as usize != PMU_UCODE_DESC_BYTES {
        return Err(Error::InvalidSize);
    }
    let image_size = read_u32_le(bytes, 0x04).ok_or(Error::Truncated)?;
    let tools_version = read_u32_le(bytes, 0x08).ok_or(Error::Truncated)?;
    let app_version = read_u32_le(bytes, 0x0c).ok_or(Error::Truncated)?;
    let bootloader_start_offset = read_u32_le(bytes, 0x50).ok_or(Error::Truncated)?;
    let bootloader_size = read_u32_le(bytes, 0x54).ok_or(Error::Truncated)?;
    let bootloader_imem_offset = read_u32_le(bytes, 0x58).ok_or(Error::Truncated)?;
    let bootloader_entry_point = read_u32_le(bytes, 0x5c).ok_or(Error::Truncated)?;
    let app_start_offset = read_u32_le(bytes, 0x60).ok_or(Error::Truncated)?;
    let app_size = read_u32_le(bytes, 0x64).ok_or(Error::Truncated)?;
    let app_imem_offset = read_u32_le(bytes, 0x68).ok_or(Error::Truncated)?;
    let app_imem_entry = read_u32_le(bytes, 0x6c).ok_or(Error::Truncated)?;
    let app_dmem_offset = read_u32_le(bytes, 0x70).ok_or(Error::Truncated)?;
    let app_resident_code_offset = read_u32_le(bytes, 0x74).ok_or(Error::Truncated)?;
    let app_resident_code_size = read_u32_le(bytes, 0x78).ok_or(Error::Truncated)?;
    let app_resident_data_offset = read_u32_le(bytes, 0x7c).ok_or(Error::Truncated)?;
    let app_resident_data_size = read_u32_le(bytes, 0x80).ok_or(Error::Truncated)?;
    let nb_imem_overlays = read_u32_le(bytes, 0x84).ok_or(Error::Truncated)?;
    let nb_dmem_overlays = read_u32_le(bytes, 0x88).ok_or(Error::Truncated)?;
    let compressed = read_u32_le(bytes, 0x28c).ok_or(Error::Truncated)?;

    if image_size == 0 || bootloader_size == 0 || app_size == 0 {
        return Err(Error::InvalidSize);
    }
    let total_overlays = nb_imem_overlays
        .checked_add(nb_dmem_overlays)
        .ok_or(Error::InvalidBounds)?;
    if total_overlays > PMU_MAX_OVERLAYS {
        return Err(Error::InvalidBounds);
    }
    let bl_imem_end = bootloader_imem_offset
        .checked_add(bootloader_size)
        .ok_or(Error::InvalidBounds)?;
    if bootloader_start_offset
        .checked_add(bootloader_size)
        .is_none()
        || bootloader_entry_point < bootloader_imem_offset
        || bootloader_entry_point >= bl_imem_end
        || app_start_offset.checked_add(app_size).is_none()
    {
        return Err(Error::InvalidBounds);
    }
    let code_end = app_resident_code_offset
        .checked_add(app_resident_code_size)
        .ok_or(Error::InvalidBounds)?;
    let data_end = app_resident_data_offset
        .checked_add(app_resident_data_size)
        .ok_or(Error::InvalidBounds)?;
    let app_imem_span = if app_resident_code_size != 0 {
        app_resident_code_size
    } else {
        app_size
    };
    let app_imem_end = app_imem_offset
        .checked_add(app_imem_span)
        .ok_or(Error::InvalidBounds)?;
    if code_end > app_size
        || data_end > app_size
        || app_imem_entry < app_imem_offset
        || app_imem_entry >= app_imem_end
    {
        return Err(Error::InvalidBounds);
    }

    Ok(PmuUcodeDesc {
        desc_size,
        image_size,
        tools_version,
        app_version,
        bootloader_start_offset,
        bootloader_size,
        bootloader_imem_offset,
        bootloader_entry_point,
        app_start_offset,
        app_size,
        app_imem_offset,
        app_imem_entry,
        app_dmem_offset,
        app_resident_code_offset,
        app_resident_code_size,
        app_resident_data_offset,
        app_resident_data_size,
        nb_imem_overlays,
        nb_dmem_overlays,
        compressed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_u32(buf: &mut [u8], offset: usize, value: u32) {
        buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn gv11b_policy_constants() {
        let policy = core::hint::black_box(GV11B_POLICY);
        assert!(!policy.has_sec2);
        assert!(!policy.has_vbios);
        assert!(!policy.has_vram);
        assert!(!policy.has_nvlink);
        assert!(!policy.has_rebar);
        assert!(!policy.uses_xve_eoi);
        assert_eq!(policy.compute_cap, (7, 2));
    }

    #[test]
    fn acr_header_accepts_live_layout_and_rejects_malformed() {
        let mut buf = [0u8; 24832];
        for (i, word) in [0x10de, 0x1, 0x6100, 0x100, 0x200, 0x5f00]
            .into_iter()
            .enumerate()
        {
            put_u32(&mut buf, i * 4, word);
        }
        let hdr = parse_acr_header(&buf).unwrap();
        assert_eq!(hdr.magic, 0x10de);
        assert_eq!(hdr.version, 1);
        assert_eq!(hdr.bin_size, 24832);
        assert_eq!(hdr.header(&buf).unwrap().len(), 0x100);
        assert_eq!(hdr.data(&buf).unwrap().len(), 0x5f00);

        // Truncated below header.
        assert_eq!(parse_acr_header(&buf[..20]), Err(Error::Truncated));

        // Bad magic.
        let mut bad = buf;
        put_u32(&mut bad, 0, 0xdead_beef);
        assert_eq!(parse_acr_header(&bad), Err(Error::InvalidMagic));

        // Unsupported version.
        let mut bad = buf;
        put_u32(&mut bad, 4, 0);
        assert_eq!(parse_acr_header(&bad), Err(Error::UnsupportedVersion));

        // bin_size exceeds buffer.
        let mut bad = buf;
        put_u32(&mut bad, 8, 0x6200);
        assert_eq!(parse_acr_header(&bad), Err(Error::InvalidSize));

        // data_offset + data_size overflows bin_size.
        let mut bad = buf;
        put_u32(&mut bad, 0x14, 0x5f04);
        assert_eq!(parse_acr_header(&bad), Err(Error::InvalidBounds));

        // header_offset inside bin_hdr.
        let mut bad = buf;
        put_u32(&mut bad, 0x0c, 16);
        assert_eq!(parse_acr_header(&bad), Err(Error::InvalidBounds));
    }

    #[test]
    fn falcon_desc_accepts_fecs_gpccs_and_rejects_malformed() {
        let mut fecs = [0u8; FALCON_CTXSW_DESC_FILE_BYTES];
        put_u32(&mut fecs, 0x00, 0);
        put_u32(&mut fecs, 0x04, 0x100);
        put_u32(&mut fecs, 0x08, 0x7e00);
        put_u32(&mut fecs, 0x0c, 0x7e00);
        let parsed = parse_falcon_desc(&fecs).unwrap();
        assert_eq!(parsed.size, 0x100);
        assert_eq!(parsed.imem_offset, 0x7e00);
        assert_eq!(parsed.bootloader(&fecs).unwrap().len(), 0x100);

        let mut gpccs = [0u8; FALCON_CTXSW_DESC_FILE_BYTES];
        put_u32(&mut gpccs, 0x00, 0);
        put_u32(&mut gpccs, 0x04, 0x100);
        put_u32(&mut gpccs, 0x08, 0x3400);
        put_u32(&mut gpccs, 0x0c, 0x3400);
        assert_eq!(parse_falcon_desc(&gpccs).unwrap().entry_point, 0x3400);

        // Short file.
        assert_eq!(parse_falcon_desc(&fecs[..527]), Err(Error::Truncated));

        // Unaligned size.
        let mut bad = fecs;
        put_u32(&mut bad, 0x04, 0x101);
        assert_eq!(parse_falcon_desc(&bad), Err(Error::InvalidSize));

        // Bounds past end of 528 B file.
        let mut bad = fecs;
        put_u32(&mut bad, 0x04, 0x300);
        assert_eq!(parse_falcon_desc(&bad), Err(Error::InvalidBounds));

        // Entry point below IMEM offset.
        let mut bad = fecs;
        put_u32(&mut bad, 0x0c, 0x7d00);
        assert_eq!(parse_falcon_desc(&bad), Err(Error::InvalidBounds));

        // Entry point at/beyond imem_offset + size.
        let mut bad = fecs;
        put_u32(&mut bad, 0x0c, 0x7e00 + 0x100);
        assert_eq!(parse_falcon_desc(&bad), Err(Error::InvalidBounds));
    }

    #[test]
    fn pmu_desc_accepts_live_layout_and_rejects_malformed() {
        let mut desc = [0u8; PMU_UCODE_DESC_BYTES];
        put_u32(&mut desc, 0x00, 0x290);
        put_u32(&mut desc, 0x04, 0xc600);
        put_u32(&mut desc, 0x08, 2);
        put_u32(&mut desc, 0x0c, 0x17d_8e8f);
        put_u32(&mut desc, 0x50, 0);
        put_u32(&mut desc, 0x54, 0x109);
        put_u32(&mut desc, 0x58, 0x5e00);
        put_u32(&mut desc, 0x5c, 0x5e00);
        put_u32(&mut desc, 0x60, 0x200);
        put_u32(&mut desc, 0x64, 0x17700);
        put_u32(&mut desc, 0x74, 0);
        put_u32(&mut desc, 0x78, 0x1c9c);
        put_u32(&mut desc, 0x7c, 0x7600);
        put_u32(&mut desc, 0x80, 0x1124);
        put_u32(&mut desc, 0x84, 14);
        put_u32(&mut desc, 0x88, 20);

        let parsed = parse_pmu_desc(&desc).unwrap();
        assert_eq!(parsed.desc_size, 0x290);
        assert_eq!(parsed.app_version, 0x17d_8e8f);
        assert_eq!(parsed.nb_imem_overlays, 14);
        assert_eq!(parsed.nb_dmem_overlays, 20);

        assert_eq!(parse_pmu_desc(&desc[..0x28f]), Err(Error::Truncated));

        let mut bad = desc;
        put_u32(&mut bad, 0x00, 0x280);
        assert_eq!(parse_pmu_desc(&bad), Err(Error::InvalidSize));

        let mut bad = desc;
        put_u32(&mut bad, 0x84, 45);
        put_u32(&mut bad, 0x88, 20);
        assert_eq!(parse_pmu_desc(&bad), Err(Error::InvalidBounds));

        let mut bad = desc;
        put_u32(&mut bad, 0x7c, 0x17700);
        put_u32(&mut bad, 0x80, 4);
        assert_eq!(parse_pmu_desc(&bad), Err(Error::InvalidBounds));

        // Bootloader entry point at/beyond bootloader_imem_offset + bootloader_size.
        let mut bad = desc;
        put_u32(&mut bad, 0x5c, 0x5e00 + 0x109);
        assert_eq!(parse_pmu_desc(&bad), Err(Error::InvalidBounds));

        // App entry point below app_imem_offset.
        let mut bad = desc;
        put_u32(&mut bad, 0x68, 0x100);
        put_u32(&mut bad, 0x6c, 0x80);
        assert_eq!(parse_pmu_desc(&bad), Err(Error::InvalidBounds));

        // App entry point at/beyond app_imem_offset + app_resident_code_size.
        let mut bad = desc;
        put_u32(&mut bad, 0x6c, 0x1c9c);
        assert_eq!(parse_pmu_desc(&bad), Err(Error::InvalidBounds));
    }

    #[test]
    fn netlist_parser_delegates_with_gv11b_limits() {
        // Synthetic 1-region netlist: header(8) + entry(12) + 4B payload = 24 bytes.
        let mut net = [0u8; 24];
        put_u32(&mut net, 0, 0);
        put_u32(&mut net, 4, 1);
        put_u32(&mut net, 8, 1);
        put_u32(&mut net, 12, 4);
        put_u32(&mut net, 16, 20);
        put_u32(&mut net, 20, 0x1234_5678);

        let parsed = parse_netlist(&net).unwrap();
        assert_eq!(parsed.region_count(), 1);
        assert_eq!(parsed.get(1).unwrap().bytes, &0x1234_5678u32.to_le_bytes());

        // Over-region-count rejected by GV11B_NETLIST_LIMITS.
        let mut bad = [0u8; 8];
        put_u32(&mut bad, 4, 65);
        assert_eq!(parse_netlist(&bad).err(), Some(gr_netlist::Error::Budget));
    }

    #[test]
    fn fw_bundle_validates_all_ten_assets_and_rejects_bad_inputs() {
        assert_eq!(Gv11bFwFile::ALL_REQUIRED.len(), 10);
        assert_eq!(Gv11bFwFile::AcrUcodeProd.path(), "gv11b/acr_ucode_prod.bin");
        assert_eq!(Gv11bFwFile::NetlistA.path(), "gv11b/NETA_img.bin");

        let mut acr = [0u8; 24832];
        for (i, w) in [0x10de, 1, 0x6100, 0x100, 0x200, 0x5f00]
            .into_iter()
            .enumerate()
        {
            put_u32(&mut acr, i * 4, w);
        }
        let mut bl = [0u8; 1280];
        for (i, w) in [0x10de, 1, 0x500, 0x100, 0x200, 0x300]
            .into_iter()
            .enumerate()
        {
            put_u32(&mut bl, i * 4, w);
        }
        let sig = [0xa5u8; FALCON_SIG_BYTES];
        let mut pmu_desc = [0u8; PMU_UCODE_DESC_BYTES];
        put_u32(&mut pmu_desc, 0x00, 0x290);
        put_u32(&mut pmu_desc, 0x04, 0x400);
        put_u32(&mut pmu_desc, 0x08, 2);
        put_u32(&mut pmu_desc, 0x0c, 0x17d_8e8f);
        put_u32(&mut pmu_desc, 0x50, 0);
        put_u32(&mut pmu_desc, 0x54, 0x100);
        put_u32(&mut pmu_desc, 0x58, 0x5e00);
        put_u32(&mut pmu_desc, 0x5c, 0x5e00);
        put_u32(&mut pmu_desc, 0x60, 0x200);
        put_u32(&mut pmu_desc, 0x64, 0x400);
        let pmu_img = [0u8; 0x600];

        let mut fecs = [0u8; FALCON_CTXSW_DESC_FILE_BYTES];
        put_u32(&mut fecs, 0x04, 0x100);
        put_u32(&mut fecs, 0x08, 0x7e00);
        put_u32(&mut fecs, 0x0c, 0x7e00);

        let mut gpccs = [0u8; FALCON_CTXSW_DESC_FILE_BYTES];
        put_u32(&mut gpccs, 0x04, 0x100);
        put_u32(&mut gpccs, 0x08, 0x3400);
        put_u32(&mut gpccs, 0x0c, 0x3400);

        let mut net = [0u8; 24];
        put_u32(&mut net, 4, 1);
        put_u32(&mut net, 8, 1);
        put_u32(&mut net, 12, 4);
        put_u32(&mut net, 16, 20);

        let summary = validate_fw_bundle(
            &acr, &bl, &sig, &pmu_desc, &pmu_img, &fecs, &sig, &gpccs, &sig, &net,
        )
        .unwrap();
        assert_eq!(summary.acr_data_size, 0x5f00);
        assert_eq!(summary.pmu_bl_data_size, 0x300);
        assert_eq!(summary.pmu_app_version, 0x17d_8e8f);
        assert_eq!(summary.pmu_image_size, 0x400);
        assert_eq!(summary.fecs_entry_point, 0x7e00);
        assert_eq!(summary.gpccs_entry_point, 0x3400);
        assert_eq!(summary.netlist_regions, 1);

        assert_eq!(
            validate_fw_bundle(
                &acr,
                &bl,
                &sig[..100],
                &pmu_desc,
                &pmu_img,
                &fecs,
                &sig,
                &gpccs,
                &sig,
                &net,
            ),
            Err(BundleError::SigInvalidLen(Gv11bFwFile::PmuSig))
        );
        assert_eq!(
            validate_fw_bundle(
                &acr,
                &bl,
                &sig,
                &pmu_desc,
                &pmu_img[..0x3fc],
                &fecs,
                &sig,
                &gpccs,
                &sig,
                &net,
            ),
            Err(BundleError::PmuImageSize)
        );
        assert_eq!(
            validate_fw_bundle(
                &acr,
                &bl,
                &sig,
                &pmu_desc,
                &pmu_img[..0x5fc],
                &fecs,
                &sig,
                &gpccs,
                &sig,
                &net,
            ),
            Err(BundleError::PmuImageSize)
        );
    }

    #[test]
    fn pmu_desc_rejects_segment_offset_overflow() {
        let mut pmu_desc = [0u8; PMU_UCODE_DESC_BYTES];
        put_u32(&mut pmu_desc, 0x00, 0x290);
        put_u32(&mut pmu_desc, 0x04, 0x400);
        put_u32(&mut pmu_desc, 0x50, u32::MAX - 0x10);
        put_u32(&mut pmu_desc, 0x54, 0x100);
        put_u32(&mut pmu_desc, 0x58, 0x5e00);
        put_u32(&mut pmu_desc, 0x5c, 0x5e00);
        put_u32(&mut pmu_desc, 0x60, 0);
        put_u32(&mut pmu_desc, 0x64, 0x200);
        assert_eq!(parse_pmu_desc(&pmu_desc), Err(Error::InvalidBounds));

        put_u32(&mut pmu_desc, 0x50, 0);
        put_u32(&mut pmu_desc, 0x60, u32::MAX - 0x10);
        assert_eq!(parse_pmu_desc(&pmu_desc), Err(Error::InvalidBounds));
    }
}
