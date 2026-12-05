//! Clean-room `#![no_std]` EDID 1.4 / CEA-861 mode parser and NVKMS timing
//! validator for `NVKMS_IOCTL_VALIDATE_MODE_INDEX` (`cmd = 7`) and
//! `NVKMS_IOCTL_VALIDATE_MODE` (`cmd = 8`).
//!
//! Designed for tiny kernel stack frames (`<= 256` B) with zero heap allocation
//! and zero `memcpy`/`memset` runtime dependencies.

use super::EINVAL;

/// Maximum pixel dimensions matching NVKMS / NvDisplay hardware limits.
pub const MAX_DISPLAY_WIDTH: u32 = 16384;
pub const MAX_DISPLAY_HEIGHT: u32 = 16384;
/// Maximum pixel clock in kHz (2.4 GHz covers 8K@60 / 4K@240 DSC).
pub const MAX_PIXEL_CLOCK_KHZ: u32 = 2_400_000;

/// Sync polarity / scan mode flags matching Linux DRM / NVKMS conventions.
pub const MODE_FLAG_PHSYNC: u32 = 1 << 0;
pub const MODE_FLAG_NHSYNC: u32 = 1 << 1;
pub const MODE_FLAG_PVSYNC: u32 = 1 << 2;
pub const MODE_FLAG_NVSYNC: u32 = 1 << 3;
pub const MODE_FLAG_INTERLACE: u32 = 1 << 4;

/// C-ABI mode timing descriptor shared with `nvidia_rs_modeset.c`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvkmsModeTiming {
    pub pixel_clock_khz: u32,
    pub hdisplay: u32,
    pub hsync_start: u32,
    pub hsync_end: u32,
    pub htotal: u32,
    pub vdisplay: u32,
    pub vsync_start: u32,
    pub vsync_end: u32,
    pub vtotal: u32,
    pub flags: u32,
    pub width_mm: u32,
    pub height_mm: u32,
    pub refresh_mhz: u32,
    pub preferred: u8,
    pub pad: [u8; 3],
}

/// Fallback VESA modes exposed when an EDID has no parseable timings.
const FALLBACK_MODES: [NvkmsModeTiming; 5] = [
    NvkmsModeTiming {
        pixel_clock_khz: 148_500,
        hdisplay: 1920,
        hsync_start: 2008,
        hsync_end: 2052,
        htotal: 2200,
        vdisplay: 1080,
        vsync_start: 1084,
        vsync_end: 1089,
        vtotal: 1125,
        flags: MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        width_mm: 530,
        height_mm: 300,
        refresh_mhz: 60_000,
        preferred: 1,
        pad: [0; 3],
    },
    NvkmsModeTiming {
        pixel_clock_khz: 74_250,
        hdisplay: 1280,
        hsync_start: 1390,
        hsync_end: 1430,
        htotal: 1650,
        vdisplay: 720,
        vsync_start: 725,
        vsync_end: 730,
        vtotal: 750,
        flags: MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        width_mm: 530,
        height_mm: 300,
        refresh_mhz: 60_000,
        preferred: 0,
        pad: [0; 3],
    },
    NvkmsModeTiming {
        pixel_clock_khz: 65_000,
        hdisplay: 1024,
        hsync_start: 1048,
        hsync_end: 1184,
        htotal: 1344,
        vdisplay: 768,
        vsync_start: 771,
        vsync_end: 777,
        vtotal: 806,
        flags: MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC,
        width_mm: 530,
        height_mm: 300,
        refresh_mhz: 60_004,
        preferred: 0,
        pad: [0; 3],
    },
    NvkmsModeTiming {
        pixel_clock_khz: 40_000,
        hdisplay: 800,
        hsync_start: 840,
        hsync_end: 968,
        htotal: 1056,
        vdisplay: 600,
        vsync_start: 601,
        vsync_end: 605,
        vtotal: 628,
        flags: MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        width_mm: 530,
        height_mm: 300,
        refresh_mhz: 60_317,
        preferred: 0,
        pad: [0; 3],
    },
    NvkmsModeTiming {
        pixel_clock_khz: 25_175,
        hdisplay: 640,
        hsync_start: 656,
        hsync_end: 752,
        htotal: 800,
        vdisplay: 480,
        vsync_start: 490,
        vsync_end: 492,
        vtotal: 525,
        flags: MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC,
        width_mm: 530,
        height_mm: 300,
        refresh_mhz: 59_940,
        preferred: 0,
        pad: [0; 3],
    },
];

/// Validates a 128-byte EDID base block header and checksum.
pub fn edid_base_block_valid(edid: &[u8]) -> bool {
    if edid.len() < 128 {
        return false;
    }
    const HEADER: [u8; 8] = [0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00];
    let mut i = 0;
    while i < 8 {
        if edid[i] != HEADER[i] {
            return false;
        }
        i += 1;
    }
    let mut sum: u8 = 0;
    i = 0;
    while i < 128 {
        sum = sum.wrapping_add(edid[i]);
        i += 1;
    }
    sum == 0
}

/// Computes refresh rate in milli-Hz from pixel clock (kHz) and raster totals.
pub const fn compute_refresh_mhz(pclk_khz: u32, htotal: u32, vtotal: u32) -> u32 {
    if pclk_khz == 0 || htotal == 0 || vtotal == 0 {
        return 0;
    }
    let denom = (htotal as u64) * (vtotal as u64);
    let num = (pclk_khz as u64) * 1_000_000u64;
    (num / denom) as u32
}

/// Validates mode timings against hardware resolution and pixel-clock limits.
pub const fn validate_mode_timing(
    m: &NvkmsModeTiming,
    max_w: u32,
    max_h: u32,
    max_pclk_khz: u32,
) -> Result<(), i32> {
    if m.pixel_clock_khz == 0 || m.pixel_clock_khz > max_pclk_khz {
        return Err(EINVAL);
    }
    if m.hdisplay == 0 || m.hdisplay > max_w || m.vdisplay == 0 || m.vdisplay > max_h {
        return Err(EINVAL);
    }
    if m.hsync_start <= m.hdisplay || m.hsync_end <= m.hsync_start || m.htotal <= m.hsync_end {
        return Err(EINVAL);
    }
    if m.htotal > 0x7fff || m.vtotal > 0x7fff {
        return Err(EINVAL);
    }
    if m.vsync_start <= m.vdisplay || m.vsync_end <= m.vsync_start || m.vtotal <= m.vsync_end {
        return Err(EINVAL);
    }
    Ok(())
}

/// Decodes an 18-byte EDID Detailed Timing Descriptor (DTD) into `NvkmsModeTiming`.
pub fn parse_dtd(
    dtd: &[u8],
    fallback_w_mm: u32,
    fallback_h_mm: u32,
    preferred: bool,
) -> Option<NvkmsModeTiming> {
    if dtd.len() < 18 {
        return None;
    }
    let pclk_10khz = u16::from_le_bytes([dtd[0], dtd[1]]) as u32;
    if pclk_10khz == 0 {
        return None;
    }
    let pixel_clock_khz = pclk_10khz * 10;
    let hactive = (dtd[2] as u32) | (((dtd[4] as u32) & 0xf0) << 4);
    let hblank = (dtd[3] as u32) | (((dtd[4] as u32) & 0x0f) << 8);
    let vactive = (dtd[5] as u32) | (((dtd[7] as u32) & 0xf0) << 4);
    let vblank = (dtd[6] as u32) | (((dtd[7] as u32) & 0x0f) << 8);
    let hsync_off = (dtd[8] as u32) | (((dtd[11] as u32) & 0xc0) << 2);
    let hsync_width = (dtd[9] as u32) | (((dtd[11] as u32) & 0x30) << 4);
    let vsync_off = (((dtd[10] as u32) & 0xf0) >> 4) | (((dtd[11] as u32) & 0x0c) << 2);
    let vsync_width = ((dtd[10] as u32) & 0x0f) | (((dtd[11] as u32) & 0x03) << 4);
    let w_mm = (dtd[12] as u32) | (((dtd[14] as u32) & 0xf0) << 4);
    let h_mm = (dtd[13] as u32) | (((dtd[14] as u32) & 0x0f) << 8);

    let mut flags = 0u32;
    if (dtd[17] & 0x80) != 0 {
        flags |= MODE_FLAG_INTERLACE;
    }
    if (dtd[17] & 0x18) == 0x18 {
        flags |= if (dtd[17] & 0x02) != 0 {
            MODE_FLAG_PHSYNC
        } else {
            MODE_FLAG_NHSYNC
        };
        flags |= if (dtd[17] & 0x04) != 0 {
            MODE_FLAG_PVSYNC
        } else {
            MODE_FLAG_NVSYNC
        };
    } else {
        flags |= MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC;
    }

    let interlaced = (flags & MODE_FLAG_INTERLACE) != 0;
    let hsync_start = hactive.saturating_add(hsync_off);
    let hsync_end = hsync_start.saturating_add(hsync_width);
    let htotal = hactive.saturating_add(hblank);
    // EDID DTDs encode vertical active/blank/sync in field lines for interlaced modes;
    // normalize interlaced vertical dimensions to full frame lines (matching drm_edid / NVKMS).
    let v_scale = if interlaced { 2u32 } else { 1u32 };
    let vdisplay_frame = vactive.saturating_mul(v_scale);
    let vsync_start = vdisplay_frame.saturating_add(vsync_off.saturating_mul(v_scale));
    let vsync_end = vsync_start.saturating_add(vsync_width.saturating_mul(v_scale));
    let vtotal = vdisplay_frame
        .saturating_add(vblank.saturating_mul(v_scale))
        .saturating_add(if interlaced { 1 } else { 0 });

    let timing = NvkmsModeTiming {
        pixel_clock_khz,
        hdisplay: hactive,
        hsync_start,
        hsync_end,
        htotal,
        vdisplay: vdisplay_frame,
        vsync_start,
        vsync_end,
        vtotal,
        flags,
        width_mm: if w_mm != 0 { w_mm } else { fallback_w_mm },
        height_mm: if h_mm != 0 { h_mm } else { fallback_h_mm },
        refresh_mhz: compute_refresh_mhz(
            pixel_clock_khz,
            htotal,
            if interlaced { vtotal / 2 } else { vtotal },
        ),
        preferred: if preferred { 1 } else { 0 },
        pad: [0; 3],
    };
    if validate_mode_timing(
        &timing,
        MAX_DISPLAY_WIDTH,
        MAX_DISPLAY_HEIGHT,
        MAX_PIXEL_CLOCK_KHZ,
    )
    .is_ok()
    {
        Some(timing)
    } else {
        None
    }
}

/// Synthesizes CVT-reduced-blanking-style VESA timings for EDID Standard Timing entries.
fn synthesize_standard_timing(
    hdisplay: u32,
    vdisplay: u32,
    refresh_hz: u32,
    w_mm: u32,
    h_mm: u32,
) -> Option<NvkmsModeTiming> {
    if hdisplay < 320 || vdisplay < 200 || !(24..=240).contains(&refresh_hz) {
        return None;
    }
    let hsync_start = hdisplay + 48;
    let hsync_end = hsync_start + 32;
    let htotal = hdisplay + 160;
    let vsync_start = vdisplay + 3;
    let vsync_end = vsync_start + 6;
    let vtotal = vdisplay + 32;
    let pclk_khz = (((htotal as u64) * (vtotal as u64) * (refresh_hz as u64)) / 1000) as u32;
    let timing = NvkmsModeTiming {
        pixel_clock_khz: pclk_khz,
        hdisplay,
        hsync_start,
        hsync_end,
        htotal,
        vdisplay,
        vsync_start,
        vsync_end,
        vtotal,
        flags: MODE_FLAG_PHSYNC | MODE_FLAG_NVSYNC,
        width_mm: w_mm,
        height_mm: h_mm,
        refresh_mhz: compute_refresh_mhz(pclk_khz, htotal, vtotal),
        preferred: 0,
        pad: [0; 3],
    };
    if validate_mode_timing(
        &timing,
        MAX_DISPLAY_WIDTH,
        MAX_DISPLAY_HEIGHT,
        MAX_PIXEL_CLOCK_KHZ,
    )
    .is_ok()
    {
        Some(timing)
    } else {
        None
    }
}

/// Exact CTA-861 Short Video Descriptor (VIC) timing lookup for common desktop/TV modes.
fn cta_vic_timing(vic: u8, w_mm: u32, h_mm: u32) -> Option<NvkmsModeTiming> {
    // (pclk_khz, hdisp, hss, hse, htot, vdisp, vss, vse, vtot, flags)
    let (pclk, hd, hss, hse, ht, vd, vss, vse, vt, flags) = match vic {
        1 => (
            25_175,
            640,
            656,
            752,
            800,
            480,
            490,
            492,
            525,
            MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC,
        ),
        2 | 3 => (
            27_000,
            720,
            736,
            798,
            858,
            480,
            489,
            495,
            525,
            MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC,
        ),
        4 => (
            74_250,
            1280,
            1390,
            1430,
            1650,
            720,
            725,
            730,
            750,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        16 => (
            148_500,
            1920,
            2008,
            2052,
            2200,
            1080,
            1084,
            1089,
            1125,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        19 => (
            74_250,
            1280,
            1720,
            1760,
            1980,
            720,
            725,
            730,
            750,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        31 => (
            148_500,
            1920,
            2448,
            2492,
            2640,
            1080,
            1084,
            1089,
            1125,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        32 => (
            74_250,
            1920,
            2558,
            2602,
            2750,
            1080,
            1084,
            1089,
            1125,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        34 => (
            74_250,
            1920,
            2008,
            2052,
            2200,
            1080,
            1084,
            1089,
            1125,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        63 => (
            297_000,
            1920,
            2008,
            2052,
            2200,
            1080,
            1084,
            1089,
            1125,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        93 => (
            297_000,
            3840,
            5116,
            5204,
            5500,
            2160,
            2168,
            2178,
            2250,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        95 => (
            297_000,
            3840,
            4016,
            4104,
            4400,
            2160,
            2168,
            2178,
            2250,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        96 => (
            594_000,
            3840,
            4896,
            4984,
            5280,
            2160,
            2168,
            2178,
            2250,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        97 => (
            594_000,
            3840,
            4016,
            4104,
            4400,
            2160,
            2168,
            2178,
            2250,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        117 => (
            1_188_000,
            3840,
            4896,
            4984,
            5280,
            2160,
            2168,
            2178,
            2250,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        118 => (
            1_188_000,
            3840,
            4016,
            4104,
            4400,
            2160,
            2168,
            2178,
            2250,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        _ => return None,
    };
    Some(NvkmsModeTiming {
        pixel_clock_khz: pclk,
        hdisplay: hd,
        hsync_start: hss,
        hsync_end: hse,
        htotal: ht,
        vdisplay: vd,
        vsync_start: vss,
        vsync_end: vse,
        vtotal: vt,
        flags,
        width_mm: w_mm,
        height_mm: h_mm,
        refresh_mhz: compute_refresh_mhz(pclk, ht, vt),
        preferred: 0,
        pad: [0; 3],
    })
}

/// Computes a 64-bit FNV-1a fingerprint across all selectable timing fields so distinct
/// modes (e.g. 1920x1080@60Hz vs 1920x1080@62Hz) are never merged while exact duplicates are.
fn mode_timing_hash(m: &NvkmsModeTiming) -> u64 {
    let fields = [
        m.pixel_clock_khz,
        m.hdisplay,
        m.hsync_start,
        m.hsync_end,
        m.htotal,
        m.vdisplay,
        m.vsync_start,
        m.vsync_end,
        m.vtotal,
        m.flags,
    ];
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < fields.len() {
        let bytes = fields[i].to_le_bytes();
        let mut b = 0;
        while b < 4 {
            h ^= bytes[b] as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            b += 1;
        }
        i += 1;
    }
    h
}

/// Compact exact-timing dedup state split into two 64-byte halves so LLVM emits inline
/// stores (zero `memset` calls) and keeps kernel stack usage minimal.
struct ModeSelector {
    target_index: u32,
    count: u32,
    seen_lo: [u32; 48],
    seen_hi: [u32; 48],
    seen_len: usize,
    matched: Option<NvkmsModeTiming>,
}

impl ModeSelector {
    #[inline(always)]
    fn new(target_index: u32) -> Self {
        Self {
            target_index,
            count: 0,
            // Initialize via `black_box(0)` so LLVM does not lower large stack array
            // zeroing into a `memset` libcall (disallowed in kernel-open/nvidia/nv-rust.o_binary).
            seen_lo: [core::hint::black_box(0u32); 48],
            seen_hi: [core::hint::black_box(0u32); 48],
            seen_len: 0,
            matched: None,
        }
    }

    fn offer(&mut self, mode: NvkmsModeTiming) {
        let key = mode_timing_hash(&mode);
        let lo = key as u32;
        let hi = (key >> 32) as u32;
        let mut i = 0;
        while i < self.seen_len {
            if self.seen_lo[i] == lo && self.seen_hi[i] == hi {
                return;
            }
            i += 1;
        }
        if self.seen_len < self.seen_lo.len() {
            self.seen_lo[self.seen_len] = lo;
            self.seen_hi[self.seen_len] = hi;
            self.seen_len += 1;
        }
        if self.count == self.target_index {
            self.matched = Some(mode);
        }
        self.count += 1;
    }
}

/// Enumerates EDID modes (base DTDs, CEA-861 extension DTDs, Standard Timings,
/// Established Timings, and VESA fallback) and writes mode `mode_index` into `out`.
///
/// Returns:
/// - `0` when `mode_index` is valid and written into `out`
/// - `1` when `mode_index >= total_modes` (`end = true` in `NVKMS_IOCTL_VALIDATE_MODE_INDEX`)
pub fn validate_mode_index_from_edid(
    edid: &[u8],
    mode_index: u32,
    out: &mut NvkmsModeTiming,
) -> i32 {
    let mut sel = ModeSelector::new(mode_index);

    if edid_base_block_valid(edid) {
        let w_mm = (edid[21] as u32) * 10;
        let h_mm = (edid[22] as u32) * 10;

        // 1. Base-block Detailed Timing Descriptors (4 slots at bytes 54..126).
        let mut slot = 0usize;
        while slot < 4 {
            let off = 54 + slot * 18;
            if let Some(m) = parse_dtd(&edid[off..off + 18], w_mm, h_mm, slot == 0) {
                sel.offer(m);
            }
            slot += 1;
        }

        // 2. CEA-861 extension block DTDs (tag 0x02 at 128-byte boundaries).
        let ext_blocks = (edid[126] as usize).min((edid.len() / 128).saturating_sub(1));
        let mut ext = 0usize;
        while ext < ext_blocks {
            let base = 128 * (ext + 1);
            let blk = &edid[base..base + 128];
            let mut sum: u8 = 0;
            let mut b = 0;
            while b < 128 {
                sum = sum.wrapping_add(blk[b]);
                b += 1;
            }
            if sum == 0 && blk[0] == 0x02 {
                let dtd_start = (blk[2] as usize).min(127);
                // 2a. CTA-861 Data Block Collection (bytes 4..dtd_start): decode Video Data
                // Blocks (tag 2) Short Video Descriptors (VICs) for VIC-only modes (e.g. 4K60).
                let mut pos = 4usize;
                while pos < dtd_start {
                    let hdr = blk[pos];
                    let tag = (hdr >> 5) & 0x7;
                    let len = (hdr & 0x1f) as usize;
                    pos += 1;
                    let end = pos.saturating_add(len).min(dtd_start);
                    if tag == 2 {
                        let mut j = pos;
                        while j < end {
                            let svd = blk[j];
                            // CTA-861-G: 1..=64 mask bit 7 (native flag); 129..=192 also mask bit 7.
                            let vic = if (svd & 0x7f) <= 64 { svd & 0x7f } else { svd };
                            if let Some(m) = cta_vic_timing(vic, w_mm, h_mm) {
                                sel.offer(m);
                            }
                            j += 1;
                        }
                    }
                    pos = end;
                }
                // 2b. CTA-861 extension DTDs (bytes dtd_start..127).
                let mut dtd_off = dtd_start;
                while dtd_off >= 4 && dtd_off + 18 <= 127 {
                    if let Some(m) = parse_dtd(&blk[dtd_off..dtd_off + 18], w_mm, h_mm, false) {
                        sel.offer(m);
                    }
                    dtd_off += 18;
                }
            }
            ext += 1;
        }

        // 3. Standard Timings (8 entries at bytes 38..54).
        let mut st = 0usize;
        while st < 8 {
            let b0 = edid[38 + st * 2];
            let b1 = edid[39 + st * 2];
            if !(b0 == 0x01 && b1 == 0x01) && b0 != 0x00 {
                let h = ((b0 as u32) + 31) * 8;
                let v = match (b1 >> 6) & 0x3 {
                    0 => (h * 10) / 16,
                    1 => (h * 3) / 4,
                    2 => (h * 4) / 5,
                    _ => (h * 9) / 16,
                };
                let refresh = ((b1 & 0x3f) as u32) + 60;
                if let Some(m) = synthesize_standard_timing(h, v, refresh, w_mm, h_mm) {
                    sel.offer(m);
                }
            }
            st += 1;
        }

        // 4. Established Timings (bytes 35..37).
        if (edid[36] & 0x08) != 0 {
            sel.offer(FALLBACK_MODES[2]); // 1024x768@60
        }
        if (edid[35] & 0x01) != 0 {
            sel.offer(FALLBACK_MODES[3]); // 800x600@60
        }
        if (edid[35] & 0x20) != 0 {
            sel.offer(FALLBACK_MODES[4]); // 640x480@60
        }
    }

    if sel.count == 0 {
        let mut i = 0;
        while i < FALLBACK_MODES.len() {
            sel.offer(FALLBACK_MODES[i]);
            i += 1;
        }
    }

    if let Some(mode) = sel.matched {
        *out = mode;
        0
    } else {
        1
    }
}

/// Extracts monitor name string (EDID descriptor tag `0xfc`) into `out_name`.
pub fn extract_edid_monitor_name(edid: &[u8], out_name: &mut [u8]) -> usize {
    if !edid_base_block_valid(edid) || out_name.is_empty() {
        return 0;
    }
    let mut slot = 0usize;
    while slot < 4 {
        let off = 54 + slot * 18;
        if edid[off] == 0 && edid[off + 1] == 0 && edid[off + 2] == 0 && edid[off + 3] == 0xfc {
            let src = &edid[off + 5..off + 18];
            let mut len = 0usize;
            while len < src.len() && len + 1 < out_name.len() {
                let ch = src[len];
                if ch == b'\n' || ch == b'\r' || ch == 0 {
                    break;
                }
                out_name[len] = ch;
                len += 1;
            }
            while len > 0 && out_name[len - 1] == b' ' {
                len -= 1;
            }
            out_name[len] = 0;
            return len;
        }
        slot += 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIRTUAL_EDID: [u8; 128] = [
        0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x3a, 0xd6, 0x01, 0x00, 0x01, 0x00, 0x00,
        0x00, 0x01, 0x24, 0x01, 0x04, 0xa5, 0x35, 0x1e, 0x78, 0x02, 0xee, 0x95, 0xa3, 0x54, 0x4c,
        0x99, 0x26, 0x0f, 0x50, 0x54, 0x21, 0x08, 0x00, 0xd1, 0xc0, 0x81, 0xc0, 0x81, 0x80, 0x95,
        0x00, 0xb3, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x3a, 0x80, 0x18, 0x71, 0x38,
        0x2d, 0x40, 0x58, 0x2c, 0x45, 0x00, 0x0f, 0x28, 0x21, 0x00, 0x00, 0x1e, 0x00, 0x00, 0x00,
        0xfd, 0x00, 0x30, 0x90, 0x1e, 0xa0, 0x20, 0x00, 0x0a, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        0x00, 0x00, 0x00, 0xfc, 0x00, 0x4e, 0x56, 0x44, 0x52, 0x49, 0x56, 0x45, 0x52, 0x20, 0x44,
        0x50, 0x0a, 0x20, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xee,
    ];

    #[test]
    fn virtual_edid_parses_1080p_preferred_and_standard_modes() {
        assert!(edid_base_block_valid(&VIRTUAL_EDID));
        let mut mode = NvkmsModeTiming::default();
        assert_eq!(
            validate_mode_index_from_edid(&VIRTUAL_EDID, 0, &mut mode),
            0
        );
        assert_eq!(mode.hdisplay, 1920);
        assert_eq!(mode.vdisplay, 1080);
        assert_eq!(mode.pixel_clock_khz, 148_500);
        assert_eq!(mode.htotal, 2200);
        assert_eq!(mode.vtotal, 1125);
        assert_eq!(mode.preferred, 1);

        let mut count = 0u32;
        while validate_mode_index_from_edid(&VIRTUAL_EDID, count, &mut mode) == 0 {
            assert_eq!(
                validate_mode_timing(
                    &mode,
                    MAX_DISPLAY_WIDTH,
                    MAX_DISPLAY_HEIGHT,
                    MAX_PIXEL_CLOCK_KHZ
                ),
                Ok(())
            );
            count += 1;
            assert!(count < 32);
        }
        assert!(count >= 5);

        let mut name = [0u8; 32];
        let nlen = extract_edid_monitor_name(&VIRTUAL_EDID, &mut name);
        assert_eq!(&name[..nlen], b"NVDRIVER DP");
    }

    #[test]
    fn fallback_modes_activate_when_edid_empty_or_corrupt() {
        let mut mode = NvkmsModeTiming::default();
        assert_eq!(validate_mode_index_from_edid(&[], 0, &mut mode), 0);
        assert_eq!(mode.hdisplay, 1920);
        assert_eq!(mode.vdisplay, 1080);
        assert_eq!(validate_mode_index_from_edid(&[], 5, &mut mode), 1);

        let mut bad = VIRTUAL_EDID;
        bad[127] ^= 0xff;
        assert!(!edid_base_block_valid(&bad));
        assert_eq!(validate_mode_index_from_edid(&bad, 0, &mut mode), 0);
    }

    #[test]
    fn validate_mode_timing_rejects_invalid_rasters() {
        let good = FALLBACK_MODES[0];
        assert_eq!(
            validate_mode_timing(
                &good,
                MAX_DISPLAY_WIDTH,
                MAX_DISPLAY_HEIGHT,
                MAX_PIXEL_CLOCK_KHZ
            ),
            Ok(())
        );
        let mut bad = good;
        bad.pixel_clock_khz = 0;
        assert_eq!(
            validate_mode_timing(
                &bad,
                MAX_DISPLAY_WIDTH,
                MAX_DISPLAY_HEIGHT,
                MAX_PIXEL_CLOCK_KHZ
            ),
            Err(EINVAL)
        );
        let mut bad_h = good;
        bad_h.hsync_start = bad_h.hdisplay;
        assert_eq!(
            validate_mode_timing(
                &bad_h,
                MAX_DISPLAY_WIDTH,
                MAX_DISPLAY_HEIGHT,
                MAX_PIXEL_CLOCK_KHZ
            ),
            Err(EINVAL)
        );
        let mut bad_tot = good;
        bad_tot.htotal = 0x8000;
        assert_eq!(
            validate_mode_timing(
                &bad_tot,
                MAX_DISPLAY_WIDTH,
                MAX_DISPLAY_HEIGHT,
                MAX_PIXEL_CLOCK_KHZ
            ),
            Err(EINVAL)
        );
    }

    #[test]
    fn distinct_refresh_rates_interlaced_dtd_and_cta_vic_modes_enumerate() {
        // 1. 1920x1080@60Hz and 1920x1080@62Hz must stay distinct while exact duplicates collapse.
        let mut sel = ModeSelector::new(1);
        let m60 = FALLBACK_MODES[0];
        let mut m62 = m60;
        m62.pixel_clock_khz = 153_450;
        m62.refresh_mhz = compute_refresh_mhz(m62.pixel_clock_khz, m62.htotal, m62.vtotal);
        sel.offer(m60);
        sel.offer(m60); // exact duplicate -> suppressed
        sel.offer(m62); // distinct 62Hz -> preserved at index 1
        assert_eq!(sel.count, 2);
        assert_eq!(sel.matched.unwrap().pixel_clock_khz, 153_450);

        // 2. Interlaced 1080i DTD (540 field lines) normalizes to 1080 frame lines.
        let dtd_1080i: [u8; 18] = [
            0x01, 0x1d, // 74.25 MHz
            0x80, 0x18, 0x71, // hactive=1920, hblank=280
            0x1c, 0x16, 0x20, // vactive=540 (field), vblank=22 (field)
            0x58, 0x2c, // hsync_off=88, hsync_w=44
            0x25, 0x00, // vsync_off=2, vsync_w=5
            0x0f, 0x28, 0x21, 0x00, 0x00, 0x9e, // interlaced | digital separate +H +V
        ];
        let m1080i = parse_dtd(&dtd_1080i, 530, 300, false).expect("1080i DTD");
        assert_eq!(m1080i.hdisplay, 1920);
        assert_eq!(m1080i.vdisplay, 1080);
        assert_eq!(m1080i.vtotal, 1125);
        assert_ne!(m1080i.flags & MODE_FLAG_INTERLACE, 0);

        // 3. CTA-861 Video Data Block VIC-only 4K60 (VIC 97) enumerates even when base block has 1080p60.
        let mut edid = [0u8; 256];
        edid[..128].copy_from_slice(&VIRTUAL_EDID);
        edid[126] = 1; // 1 extension block
        let mut sum: u8 = 0;
        for b in &edid[..127] {
            sum = sum.wrapping_add(*b);
        }
        edid[127] = 0u8.wrapping_sub(sum);
        // CTA extension block with Video Data Block containing VIC 97 (3840x2160@60Hz).
        edid[128] = 0x02; // CTA tag
        edid[129] = 0x03; // rev 3
        edid[130] = 6; // DTDs start at byte 6
        edid[131] = 0x00;
        edid[132] = (2 << 5) | 1; // Video Data Block, length 1
        edid[133] = 97; // VIC 97 = 3840x2160@60
        let mut esum: u8 = 0;
        for b in &edid[128..255] {
            esum = esum.wrapping_add(*b);
        }
        edid[255] = 0u8.wrapping_sub(esum);

        let mut found_4k = false;
        let mut idx = 0u32;
        let mut mode = NvkmsModeTiming::default();
        while validate_mode_index_from_edid(&edid, idx, &mut mode) == 0 && idx < 32 {
            if mode.hdisplay == 3840 && mode.vdisplay == 2160 && mode.pixel_clock_khz == 594_000 {
                found_4k = true;
            }
            idx += 1;
        }
        assert!(found_4k, "CTA VIC-only 4K60 must be enumerated");
    }
}
