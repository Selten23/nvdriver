//! NVML / `nvidia-smi -q` RM control handlers derived from REA of 580.178.04
//! (`nv-kernel.o_binary`) and verified against canonical stock Tesla V100-SXM2-32GB
//! captures.
//!
//! All handlers are `#[inline(never)]` to keep the main `gpu.rs` dispatch frame well
//! below the 1,024-byte kernel stack limit.
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

#[inline(always)]
fn get(buf: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
    ])
}

#[inline(always)]
fn put(buf: &mut [u8], offset: usize, value: u32) {
    let bytes = value.to_le_bytes();
    buf[offset] = bytes[0];
    buf[offset + 1] = bytes[1];
    buf[offset + 2] = bytes[2];
    buf[offset + 3] = bytes[3];
}

#[inline(never)]
fn zero_slice(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = core::hint::black_box(0);
    }
}

#[inline(never)]
fn apply_words(buf: &mut [u8], words: &[(usize, u32)]) {
    for &(off, val) in words {
        if off + 4 <= buf.len() {
            put(buf, off, val);
        }
    }
}

/// BAR0 window of the GPU's PROM (`NV_PROM_DATA`, 1 MiB).
const PROM_BASE: u64 = 0x30_0000;
const PROM_BYTES: u32 = 0x10_0000;

/// Reads PROM byte `off` through 32-bit BAR0 reads.
#[inline(always)]
fn prom_u8(rd32: &mut impl FnMut(u64) -> u32, off: u32) -> u8 {
    let w = rd32(PROM_BASE + u64::from(off & !3));
    ((w >> ((off & 3) * 8)) & 0xff) as u8
}

/// Finds the BIT header (`ff b8 "BIT" 00`) in the first 4 KiB of the PROM and returns
/// `(bit_offset, header_bytes, token_bytes, token_count)` when the header is usable.
fn prom_bit_header(rd32: &mut impl FnMut(u64) -> u32) -> Option<(u32, u32, u32, u32)> {
    let mut off = 0u32;
    while off + 12 <= 0x1000 {
        if prom_u8(rd32, off) == 0xff
            && prom_u8(rd32, off + 1) == 0xb8
            && prom_u8(rd32, off + 2) == b'B'
            && prom_u8(rd32, off + 3) == b'I'
            && prom_u8(rd32, off + 4) == b'T'
            && prom_u8(rd32, off + 5) == 0x00
        {
            let hdr_sz = u32::from(prom_u8(rd32, off + 8));
            let tok_sz = u32::from(prom_u8(rd32, off + 9));
            let tok_cnt = u32::from(prom_u8(rd32, off + 10));
            if hdr_sz < 12 || tok_sz < 6 || tok_cnt == 0 || tok_cnt > 64 {
                return None;
            }
            return Some((off, hdr_sz, tok_sz, tok_cnt));
        }
        off += 1;
    }
    None
}

/// Data pointer of the BIT token entry at `p` (16-bit, or 32-bit for 8-byte entries).
fn prom_bit_token_pointer(rd32: &mut impl FnMut(u64) -> u32, p: u32, tok_sz: u32) -> u32 {
    if tok_sz >= 8 {
        u32::from_le_bytes([
            prom_u8(rd32, p + 4),
            prom_u8(rd32, p + 5),
            prom_u8(rd32, p + 6),
            prom_u8(rd32, p + 7),
        ])
    } else {
        u32::from(u16::from_le_bytes([
            prom_u8(rd32, p + 4),
            prom_u8(rd32, p + 5),
        ]))
    }
}

/// Reads `(bios_version, oem_version)` from the GPU's PROM BIT `'B'` (`BIOSDATA`) token
/// at BAR0 `0x30_0000` without allocating a ROM buffer on the stack.
#[inline(never)]
pub fn read_prom_bios_version(mut rd32: impl FnMut(u64) -> u32) -> Option<(u32, u8)> {
    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header(&mut rd32)?;
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        if prom_u8(&mut rd32, p) == 0x42 {
            let dptr = prom_bit_token_pointer(&mut rd32, p, tok_sz);
            if dptr < 0x10000 {
                let bver = u32::from_le_bytes([
                    prom_u8(&mut rd32, dptr),
                    prom_u8(&mut rd32, dptr + 1),
                    prom_u8(&mut rd32, dptr + 2),
                    prom_u8(&mut rd32, dptr + 3),
                ]);
                let oem = prom_u8(&mut rd32, dptr + 4);
                if bver != 0 && bver != 0xffff_ffff {
                    return Some((bver, oem));
                }
            }
        }
        i += 1;
    }
    None
}

/// The chip SKU in the VBIOS: the first three characters of the 12-byte string at BIT `i`
/// (v2) + 0x30 (envytools `envy_bios_parse_bit_i`, field `unk30`). On a Tesla P100 the string
/// reads `<chip SKU 3><SKU mod 1><project 4><project SKU 4>` (chip SKU, then the project that
/// also names the InfoROM image, e.g. "H400"), the field order of
/// `NV2080_CTRL_BIOS_GET_SKU_INFO_PARAMS`, and the chip SKU is what
/// `NV2080_CTRL_CMD_GPU_GET_CHIP_DETAILS` puts between the device id and the revision. Returns
/// the SKU NUL-terminated (`NV2080_MAX_CHIP_SKU_LENGTH` = 4), or None unless the three
/// characters are ASCII alphanumerics.
pub fn chip_sku_from_bit_i(info: &[u8]) -> Option<[u8; 4]> {
    let sku = info.get(0x30..0x33)?;
    if !sku.iter().all(u8::is_ascii_alphanumeric) {
        return None;
    }
    Some([sku[0], sku[1], sku[2], 0])
}

/// Reads the chip SKU (`chip_sku_from_bit_i`) through the BAR0 PROM window (`0x300000`): BIT
/// in the first 4 KiB, token `i` version 2 of at least 0x33 bytes.
pub fn read_prom_chip_sku(mut rd32: impl FnMut(u64) -> u32) -> Option<[u8; 4]> {
    let mut rd_u8 = |off: u32| prom_byte(&mut rd32, off);
    let (data, size) = prom_bit_token(&mut rd_u8, b'i', 2)?;
    if size < 0x33 || data == 0 {
        return None;
    }
    let mut info = [0u8; 0x33];
    for (j, byte) in info.iter_mut().enumerate().skip(0x30) {
        *byte = rd_u8(data + j as u32)?;
    }
    chip_sku_from_bit_i(&info)
}

/// One byte of the VBIOS through the PROM window (BAR0 0x300000); `None` on a PRI error.
fn prom_byte(rd32: &mut impl FnMut(u64) -> u32, off: u32) -> Option<u8> {
    const PROM_BASE: u64 = 0x30_0000;
    let w = rd32(PROM_BASE + u64::from(off & !3));
    if (w >> 20) == 0xbad {
        return None;
    }
    Some(((w >> ((off & 3) * 8)) & 0xff) as u8)
}

/// The data pointer and size of BIT token `id` with data version `version`, translated past
/// image 0 by the `_nv060069rm` `PCIR` rule.
///
/// [`prom_bit_token`] finds the raw pointer; this wraps it with the rule
/// [`read_prom_vbios_p0_clocks`] applies ([`prom_expansion_rom_delta`] + [`adjust_prom_ptr`]),
/// so both readers reach the same bytes by construction rather than by a second implementation
/// of the translation. A pointer that is zero, unreadable, past the end of the PROM, or whose
/// token data would run past the PROM window is not returned.
fn prom_bit_tokens(
    mut rd32: &mut impl FnMut(u64) -> u32,
    id: u8,
    version: u8,
) -> Option<(u32, u16, u32, u32)> {
    // The expansion chain is read first, so the byte closure that borrows the reader for the
    // token walk comes after it and the two borrows never overlap.
    let (image0_end, expansion_delta) = prom_expansion_rom_delta(rd32);
    let mut rd_u8 = |off: u32| prom_byte(&mut rd32, off);
    let (data, size) = prom_bit_token(&mut rd_u8, id, version)?;
    drop(rd_u8);
    let data = adjust_prom_ptr(data, image0_end, expansion_delta)?;
    if u32::from(size) > PROM_BYTES - data {
        return None;
    }
    Some((data, size, image0_end, expansion_delta))
}
/// The data pointer and size of BIT token `id` with data version `version`, found by scanning
/// the first 4 KiB of the image for the BIT header. `None` when absent or unreadable.
fn prom_bit_token(
    rd_u8: &mut impl FnMut(u32) -> Option<u8>,
    id: u8,
    version: u8,
) -> Option<(u32, u16)> {
    let mut bit = None;
    let mut off = 0u32;
    while off + 12 <= 0x1000 {
        if rd_u8(off)? == 0xff
            && rd_u8(off + 1)? == 0xb8
            && rd_u8(off + 2)? == b'B'
            && rd_u8(off + 3)? == b'I'
            && rd_u8(off + 4)? == b'T'
            && rd_u8(off + 5)? == 0
        {
            bit = Some(off);
            break;
        }
        off += 1;
    }
    let bit = bit?;
    let header = u32::from(rd_u8(bit + 8)?);
    let token = u32::from(rd_u8(bit + 9)?);
    let count = u32::from(rd_u8(bit + 10)?);
    if header < 12 || token < 6 || count == 0 || count > 64 {
        return None;
    }
    for i in 0..count {
        let p = bit + header + i * token;
        if rd_u8(p)? != id || rd_u8(p + 1)? != version {
            continue;
        }
        let size = u16::from_le_bytes([rd_u8(p + 2)?, rd_u8(p + 3)?]);
        let data = u32::from(u16::from_le_bytes([rd_u8(p + 4)?, rd_u8(p + 5)?]));
        return Some((data, size));
    }
    None
}

/// GP100: the top GPC clock of P0 in the VBIOS, in kHz.
///
/// BIT `P` v2, pointer +0x00, is the P-state 5.x table (`gp100_perf_tables::Pstates`): header
/// `50 0a 03 count 06 clocks ..`, then `count` records of 3 + 6 * clocks bytes. The P0 record
/// has level 15; its domain-0 bounds sit at +3 (u16 nominal) and +5 (u32: min bits 13:0, max
/// bits 27:14), in MHz. Domain 0 is the GPC domain (the frequency controllers name GPC0..5
/// on it) and counts GPC2CLK, twice the GPC clock: NVIDIA's driver asks the PMU for 2379000
/// kHz to run the GPC at 1189.5 MHz, and its idle request of 810000 kHz is this domain's P0
/// nominal 810 (report 18). So the GPC maximum is max / 2.
///
/// Both P100 cards store 2657, which gives 1328.5 MHz; NVIDIA's driver prints "Max Clocks:
/// Graphics 1328 MHz" on both.
pub fn read_prom_gp100_gpc_max_khz(rd32: impl FnMut(u64) -> u32) -> Option<u32> {
    read_prom_gp100_p0_max_khz(rd32, GP100_GPC_DOMAIN)
}

/// GP100 VBIOS clock domain of the GPC clock (see [`read_prom_gp100_gpc_max_khz`]).
pub const GP100_GPC_DOMAIN: u32 = 0;
/// GP100 VBIOS clock domain of the video clock.
///
/// Tied down from the recordings of NVIDIA's driver on both cards (report 18):
/// - `nvidia-smi -q` reads the PMU clock counter for PMU domain 0x1000 twice and 0x8000 once,
///   and prints Graphics, SM and Video (Memory is not a PMU counter). So Video is 0x8000.
/// - The operating points name 0x1000, 0x4000, 0x2000, 0x8000. Their idle point,
///   810/1544/1544/1670 MHz (GPC2CLK-style, twice the clock), is the P0 nominal of VBIOS
///   domains 0, 1, 2 and 4; 1670 is domain 4's alone. So 0x8000 is domain 4.
/// - Check: the top operating point asks 2379000 kHz of 0x8000, and NVIDIA's driver printed
///   "Clocks: Video 1189 MHz" under load. Domain 4's P0 maximum, 2657, gives the 1328 MHz
///   NVIDIA prints for "Max Clocks: Video".
pub const GP100_VIDEO_DOMAIN: u32 = 4;

/// GP100: the P0 maximum of VBIOS clock domain `domain` in kHz, for the domains that count
/// twice the clock (0, 1, 2 and 4; see [`read_prom_gp100_gpc_max_khz`] for the table).
///
/// The `'P'` token data pointer is translated with the same `_nv060069rm` `PCIR` rule that
/// [`read_prom_vbios_p0_clocks`] applies ([`prom_expansion_rom_delta`] + [`adjust_prom_ptr`]
/// through [`prom_bit_tokens`]), so a P-state table stored past image 0 is reachable and the
/// two readers cannot disagree about which bytes are the table. On both of our P100 dumps the
/// pointer stays inside image 0 (`0xb05a < image0_end 0xf400`), where the translation is the
/// identity and the answer is unchanged; on the P104 dump the pointer is `0x1d155 >=
/// image0_end 0xf200` and only the `+0x10800` shift reaches the table, the same shift that
/// makes upstream #636 read 5005 MHz of MCLK there.
pub fn read_prom_gp100_p0_max_khz(mut rd32: impl FnMut(u64) -> u32, domain: u32) -> Option<u32> {
    // The 'P' token pointer goes through the same `_nv060069rm` translation as the per-board
    // reader (`prom_bit_tokens`).
    let (data, size, image0_end, expansion_delta) = prom_bit_tokens(&mut rd32, b'P', 2)?;
    if size < 4 || data == 0 {
        return None;
    }
    // Both pointers go through the same rule: the `'P'` token data pointer, and the P-state
    // table pointer the token data holds. On the P104-100 dump the table pointer is 0x1d155,
    // past image 0 (0xf200), and only the +0x10800 shift reaches the table.
    let mut u32_at = |off: u32| Some(prom_u32(&mut rd32, off));
    let table = adjust_prom_ptr(u32_at(data)?, image0_end, expansion_delta)?;
    if table == 0 {
        return None;
    }
    let head = u32_at(table)?.to_le_bytes();
    let per_clock = u32_at(table + 4)? & 0xff;
    let clocks = (u32_at(table + 4)? >> 8) & 0xff;
    if head[0] != 0x50 || head[1] != 10 || head[2] != 3 || per_clock != 6 {
        return None;
    }
    let count = u32::from(head[3]);
    if count == 0 || count > 16 || clocks == 0 || clocks > 16 || domain >= clocks {
        return None;
    }
    let record = 3 + 6 * clocks;
    for i in 0..count {
        let at = table + 10 + i * record;
        let level = u32_at(at)? & 0xff;
        if level != 15 {
            continue;
        }
        let param1 = u32_at(at + 5 + 6 * domain)?;
        let max_mhz = (param1 >> 14) & 0x3fff;
        if param1 >> 28 != 0 || max_mhz == 0 {
            return None;
        }
        return Some(max_mhz * 500);
    }
    None
}

/// 0x208001a4 `NV2080_CTRL_CMD_GPU_GET_CHIP_DETAILS` from known parts: PCI device id, the
/// VBIOS chip SKU and the chip major/minor revision (`GPU_PART_NUMBER_FMT` "%04X-%s-%X%X").
#[inline(never)]
pub fn gpu_chip_details(
    device_id: u16,
    chip_sku: [u8; 4],
    major: u32,
    minor: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    put(params, 0x00, u32::from(device_id));
    params[0x04..0x08].copy_from_slice(&chip_sku);
    put(params, 0x08, major);
    put(params, 0x0c, minor);
    status::OK
}

/// The VBIOS ECC gate of 580.178.04, read from the PROM BIT `'i'` (`0x69`) tokens: bit 0 of
/// data byte `0x43`, as `Some(bit)`, or `None` where stock leaves the gate unset.
///
/// `_nv037435rm` visits every BIT token (loop counter against the header's token count,
/// continue at `0x261250`) and handles each `'i'` token the same way [D]:
/// - data version above 2: logged and skipped (`0x261a8c` -> `0x262c28`);
/// - data version 2 with a size above `0x43`: `cmp ecx,0x43; jbe` at `0x26321f` falls
///   through, OBJVBIOS+0x2c2 = 1 and OBJVBIOS+0x53c = unpacked slot 43 (`[r11+0xac]`), which
///   is data byte `0x43` under every format with 20 or more trailing bytes;
/// - data version 2 with a size of `0x43` or less, and versions 0/1: OBJVBIOS+0x53c = 0
///   (`0x262e94`), OBJVBIOS+0x2c2 untouched.
///
/// +0x2c2 is written nowhere else in `_nv037435rm`, so it stays set once any `'i'` token set it,
/// while +0x53c follows the last `'i'` token handled. With +0x2c2 set and bit 0 of +0x53c
/// clear, on silicon (GPU+0x90e and GPU+0x4de2 clear), stock:
/// - returns `NV_ERR_NOT_SUPPORTED` from `0x2080012f` (`_nv031075rm+0x8b6`) [D];
/// - does not enable FB/L2 ECC in MemorySystem ECC init (`_nv044618rm`) [D];
/// - does not load the InfoROM `EEN` object, id 0xf (`_nv037353rm`) [D].
///
/// A token whose data does not fit the PROM window is skipped, standing in for a failed
/// unpack (`_nv060179rm` non-zero -> `0x261ba1` -> next token).
///
/// This repeats the BIT walk of `gpu::rom_bit` on purpose: that module parses a ROM image
/// copied into a buffer, while this one reads the PROM through 32-bit BAR0 reads with no
/// stack buffer (kernel frames are capped at 1 KiB), like `read_prom_bios_version`.
#[inline(never)]
pub fn read_prom_vbios_ecc_capable(mut rd32: impl FnMut(u64) -> u32) -> Option<bool> {
    const TOKEN_INFO: u8 = 0x69;
    const ECC_FLAGS_BYTE: u32 = 0x43;
    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header(&mut rd32)?;
    let mut gate_set = false;
    let mut gate_bit = false;
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        i += 1;
        if prom_u8(&mut rd32, p) != TOKEN_INFO {
            continue;
        }
        let version = prom_u8(&mut rd32, p + 1);
        if version > 2 {
            continue;
        }
        let size = u32::from(u16::from_le_bytes([
            prom_u8(&mut rd32, p + 2),
            prom_u8(&mut rd32, p + 3),
        ]));
        let dptr = prom_bit_token_pointer(&mut rd32, p, tok_sz);
        if dptr >= PROM_BYTES || size > PROM_BYTES - dptr {
            continue;
        }
        if version == 2 && size > ECC_FLAGS_BYTE {
            gate_set = true;
            gate_bit = prom_u8(&mut rd32, dptr + ECC_FLAGS_BYTE) & 1 != 0;
        } else {
            gate_bit = false;
        }
    }
    if gate_set {
        Some(gate_bit)
    } else {
        None
    }
}

/// Finds the BIT header (`ff b8 "BIT" 00`) in the first 4 KiB of the PROM and returns
/// `(bit_offset, header_bytes, token_bytes, token_count)` when the header is usable and its
/// 8-bit checksum (`sum(bytes[0..hdr_sz]) == 0 mod 256`) passes.
fn prom_bit_header_checked(rd32: &mut impl FnMut(u64) -> u32) -> Option<(u32, u32, u32, u32)> {
    let mut off = 0u32;
    while off + 12 <= 0x1000 {
        if prom_u8(rd32, off) == 0xff
            && prom_u8(rd32, off + 1) == 0xb8
            && prom_u8(rd32, off + 2) == b'B'
            && prom_u8(rd32, off + 3) == b'I'
            && prom_u8(rd32, off + 4) == b'T'
            && prom_u8(rd32, off + 5) == 0x00
        {
            let hdr_sz = u32::from(prom_u8(rd32, off + 8));
            let tok_sz = u32::from(prom_u8(rd32, off + 9));
            let tok_cnt = u32::from(prom_u8(rd32, off + 10));
            if hdr_sz >= 12
                && tok_sz >= 6
                && tok_cnt > 0
                && tok_cnt <= 64
                && off.saturating_add(hdr_sz) <= PROM_BYTES
            {
                let mut sum = 0u8;
                let mut k = 0u32;
                while k < hdr_sz {
                    sum = sum.wrapping_add(prom_u8(rd32, off + k));
                    k += 1;
                }
                if sum == 0 {
                    return Some((off, hdr_sz, tok_sz, tok_cnt));
                }
            }
        }
        off += 1;
    }
    None
}

/// Per-board P0 / Boost / CUDA_MAX clock ratings (kHz) parsed from the GPU's PROM VBIOS
/// (`BIT 'C'` Clock Domains 3.0/3.5 + `BIT 'P'` P-state 5.0 / Virtual P-state 2.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosP0Clocks {
    pub base_gpc_khz: u32,
    pub boost_gpc_khz: u32,
    pub cuda_max_gpc_khz: u32,
    pub p0_mclk_khz: u32,
}

#[inline(always)]
fn prom_u16(rd32: &mut impl FnMut(u64) -> u32, off: u32) -> u16 {
    u16::from_le_bytes([prom_u8(rd32, off), prom_u8(rd32, off + 1)])
}

#[inline(always)]
fn prom_u32(rd32: &mut impl FnMut(u64) -> u32, off: u32) -> u32 {
    u32::from_le_bytes([
        prom_u8(rd32, off),
        prom_u8(rd32, off + 1),
        prom_u8(rd32, off + 2),
        prom_u8(rd32, off + 3),
    ])
}

/// Computes `(image0_end, expansion_delta)` from the PCI ROM `PCIR` chain (`_nv060069rm`:
/// BIT pointers past `image0_end` are shifted by the total UEFI/expansion image length).
fn prom_expansion_rom_delta(rd32: &mut impl FnMut(u64) -> u32) -> (u32, u32) {
    let mut off = 0u32;
    let mut image0_end = 0u32;
    let mut expansion_delta = 0u32;
    let mut idx = 0u32;
    while idx < 4 && off + 0x1c <= PROM_BYTES {
        if prom_u8(rd32, off) != 0x55 || prom_u8(rd32, off + 1) != 0xaa {
            break;
        }
        let pcir_off = u32::from(prom_u16(rd32, off + 0x18));
        let Some(pcir) = off.checked_add(pcir_off) else {
            break;
        };
        if pcir + 0x18 > PROM_BYTES {
            break;
        }
        if prom_u8(rd32, pcir) != b'P'
            || prom_u8(rd32, pcir + 1) != b'C'
            || prom_u8(rd32, pcir + 2) != b'I'
            || prom_u8(rd32, pcir + 3) != b'R'
        {
            break;
        }
        let img_len = u32::from(prom_u16(rd32, pcir + 0x10)).saturating_mul(512);
        if img_len == 0 {
            break;
        }
        let code_type = prom_u8(rd32, pcir + 0x14);
        let indicator = prom_u8(rd32, pcir + 0x15);
        if off == 0 {
            image0_end = img_len;
        } else if code_type == 0x03 {
            expansion_delta = expansion_delta.saturating_add(img_len);
        }
        if (indicator & 0x80) != 0 {
            break;
        }
        let Some(next) = off.checked_add(img_len) else {
            break;
        };
        off = next;
        idx += 1;
    }
    (image0_end, expansion_delta)
}

#[inline(always)]
fn adjust_prom_ptr(raw_ptr: u32, image0_end: u32, expansion_delta: u32) -> Option<u32> {
    if raw_ptr == 0 {
        return None;
    }
    let ptr = if image0_end != 0 && raw_ptr >= image0_end {
        raw_ptr.checked_add(expansion_delta)?
    } else {
        raw_ptr
    };
    (ptr < PROM_BYTES).then_some(ptr)
}

/// Reads per-board `(base_gpc_khz, boost_gpc_khz, p0_mclk_khz)` from PROM VBIOS tables
/// (`BIT 'C'` Clock Domains 3.0/3.5 `_nv013024rm`/`_nv059905rm`, `BIT 'P'` P-state 5.0
/// `_nv013091rm`/`_nv013087rm`/`_nv000258rm`, and Virtual P-state 2.0 `_nv013055rm`)
/// through 32-bit BAR0 reads with no stack ROM buffer.
#[inline(never)]
pub fn read_prom_vbios_p0_clocks(mut rd32: impl FnMut(u64) -> u32) -> Option<VbiosP0Clocks> {
    const TOKEN_CLOCK: u8 = 0x43;
    const TOKEN_PERF: u8 = 0x50;

    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header_checked(&mut rd32)?;
    let (image0_end, expansion_delta) = prom_expansion_rom_delta(&mut rd32);

    let mut clocks_table_raw = 0u32;
    let mut perf_table_raw = 0u32;
    let mut vpstate_raw = 0u32;

    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        i += 1;
        let tid = prom_u8(&mut rd32, p);
        let tver = prom_u8(&mut rd32, p + 1);
        let tsize = u32::from(prom_u16(&mut rd32, p + 2));
        let Some(dptr) = adjust_prom_ptr(
            prom_bit_token_pointer(&mut rd32, p, tok_sz),
            image0_end,
            expansion_delta,
        ) else {
            continue;
        };
        if tsize > PROM_BYTES - dptr {
            continue;
        }
        if tid == TOKEN_CLOCK && tver == 2 && tsize >= 12 {
            clocks_table_raw = prom_u32(&mut rd32, dptr + 0x08);
        } else if tid == TOKEN_PERF && tver == 2 && tsize >= 4 {
            perf_table_raw = prom_u32(&mut rd32, dptr);
            if tsize >= 0x3c {
                vpstate_raw = prom_u32(&mut rd32, dptr + 0x38);
            }
        }
    }

    // 1. Decode clock domain index map from BIT 'C'[2] (`clocksHAL` at header +4, `_nv059905rm`).
    let cptr = adjust_prom_ptr(clocks_table_raw, image0_end, expansion_delta)?;
    if cptr + 5 > PROM_BYTES {
        return None;
    }
    let cver = prom_u8(&mut rd32, cptr);
    let chsz = prom_u8(&mut rd32, cptr + 1);
    if !matches!(cver, 0x10 | 0x35) || chsz < 5 {
        return None;
    }
    let clocks_hal = prom_u8(&mut rd32, cptr + 4);
    let (gpc_idx, gpc_div2, mclk_idx) = match clocks_hal {
        0 | 1 => (0u32, true, 3u32), // GP100/GP102/GP104/GP106: clk[0]=GPC2CLK, clk[3]=MCLK
        2 => (0u32, true, 2u32),     // GP107/GP108: clk[0]=GPC2CLK, clk[2]=MCLK
        3..=9 => (0u32, false, 2u32), // GV100+: clk[0]=GPCCLK, clk[2]=MCLK
        _ => return None,
    };

    // 2. Parse P-state Table 5.0 (`0x50`) for P0 (`level == 0x0f`).
    let mut p0_gpc_nom = 0u32;
    let mut p0_gpc_max = 0u32;
    let mut p0_mclk_mhz = 0u32;
    if let Some(pptr) = adjust_prom_ptr(perf_table_raw, image0_end, expansion_delta) {
        if pptr < PROM_BYTES && prom_u8(&mut rd32, pptr) == 0x40 {
            // Maxwell P-state 4.0 uses a different layout; keep arch defaults instead of
            // partially overlaying VPSTATE without P-state 5.0 validation.
            return None;
        }
        if pptr + 10 <= PROM_BYTES && prom_u8(&mut rd32, pptr) == 0x50 {
            let phsz = u32::from(prom_u8(&mut rd32, pptr + 1));
            let bsz = u32::from(prom_u8(&mut rd32, pptr + 2));
            let bcnt = u32::from(prom_u8(&mut rd32, pptr + 3));
            let csz = u32::from(prom_u8(&mut rd32, pptr + 4));
            let ccnt = u32::from(prom_u8(&mut rd32, pptr + 5));
            let entry_stride = bsz.saturating_add(csz.saturating_mul(ccnt));
            if phsz >= 10
                && bsz >= 2
                && bcnt <= 16
                && csz >= 6
                && ccnt <= 32
                && gpc_idx < ccnt
                && mclk_idx < ccnt
            {
                let mut pi = 0u32;
                while pi < bcnt {
                    let eo = pptr
                        .saturating_add(phsz)
                        .saturating_add(pi.saturating_mul(entry_stride));
                    if eo.saturating_add(entry_stride) > PROM_BYTES {
                        break;
                    }
                    if prom_u8(&mut rd32, eo) == 0x0f {
                        let gpc_off = eo + bsz + gpc_idx * csz;
                        let gpc_w0 = u32::from(prom_u16(&mut rd32, gpc_off)) & 0x3fff;
                        let gpc_d1 = prom_u32(&mut rd32, gpc_off + 2);
                        p0_gpc_nom = gpc_w0;
                        p0_gpc_max = (gpc_d1 >> 14) & 0x3fff;

                        let mclk_off = eo + bsz + mclk_idx * csz;
                        let mclk_w0 = u32::from(prom_u16(&mut rd32, mclk_off)) & 0x3fff;
                        let mclk_d1 = prom_u32(&mut rd32, mclk_off + 2);
                        p0_mclk_mhz = mclk_w0.max((mclk_d1 >> 14) & 0x3fff);
                        break;
                    }
                    pi += 1;
                }
            }
        }
    }

    // 3. Overlay Virtual P-state Table 2.0 (`0x20`/`0x21`, `_nv013055rm`) for Base / Boost / CUDA_MAX.
    let mut vp_base_gpc = 0u32;
    let mut vp_boost_gpc = 0u32;
    let mut vp_cuda_gpc = 0u32;
    let mut vp_mclk_mhz = 0u32;
    if let Some(vptr) = adjust_prom_ptr(vpstate_raw, image0_end, expansion_delta) {
        if vptr + 11 <= PROM_BYTES {
            let vver = prom_u8(&mut rd32, vptr);
            let vhsz = u32::from(prom_u8(&mut rd32, vptr + 1));
            let vbsz = u32::from(prom_u8(&mut rd32, vptr + 2));
            let vccnt = u32::from(prom_u8(&mut rd32, vptr + 3));
            let vcsz = u32::from(prom_u8(&mut rd32, vptr + 4));
            let vbcnt = u32::from(prom_u8(&mut rd32, vptr + 5));
            let vstride = vbsz.saturating_add(vcsz.saturating_mul(vccnt));
            if matches!(vver, 0x20 | 0x21)
                && vhsz >= 11
                && vptr.saturating_add(vhsz) <= PROM_BYTES
                && vbsz >= 1
                && vcsz >= 4
                && vbcnt <= 32
                && vccnt <= 32
            {
                let rated_idx = prom_u8(&mut rd32, vptr + 6); // semantic 0x11 RATED_TDP (Base)
                let turbo_idx = prom_u8(&mut rd32, vptr + 7); // semantic 0x12 TURBO_BOOST
                let boost_idx = prom_u8(&mut rd32, vptr + 8); // semantic 0x10 BOOST
                let cuda_idx = if vhsz >= 12 {
                    prom_u8(&mut rd32, vptr + 11) // semantic 0x13 CUDA_MAX
                } else {
                    0xff
                };
                let mut read_vp_clk = |idx: u8, clk_idx: u32| -> u32 {
                    let idx_u32 = u32::from(idx);
                    if idx_u32 >= vbcnt || clk_idx >= vccnt {
                        return 0;
                    }
                    let co = vptr
                        .saturating_add(vhsz)
                        .saturating_add(idx_u32.saturating_mul(vstride))
                        .saturating_add(vbsz)
                        .saturating_add(clk_idx.saturating_mul(vcsz));
                    if co.saturating_add(4) > PROM_BYTES {
                        return 0;
                    }
                    prom_u32(&mut rd32, co) & 0x3fff
                };
                let raw_rated = read_vp_clk(rated_idx, gpc_idx);
                let raw_turbo = read_vp_clk(turbo_idx, gpc_idx);
                let raw_boost = read_vp_clk(boost_idx, gpc_idx);
                let raw_cuda = read_vp_clk(cuda_idx, gpc_idx);

                vp_base_gpc = if raw_rated != 0 { raw_rated } else { raw_boost };
                vp_boost_gpc = if raw_boost != 0 {
                    raw_boost
                } else if raw_turbo != 0 {
                    raw_turbo
                } else {
                    raw_cuda
                };
                vp_cuda_gpc = if raw_cuda != 0 {
                    raw_cuda
                } else if raw_turbo != 0 {
                    raw_turbo
                } else {
                    raw_boost
                };
                vp_mclk_mhz = read_vp_clk(rated_idx, mclk_idx);
                if vp_mclk_mhz == 0 {
                    vp_mclk_mhz = read_vp_clk(cuda_idx, mclk_idx);
                }
                if vp_mclk_mhz == 0 {
                    vp_mclk_mhz = read_vp_clk(turbo_idx, mclk_idx);
                }
            }
        }
    }

    let base_gpc_mhz = if vp_base_gpc != 0 {
        vp_base_gpc
    } else if p0_gpc_nom != 0 {
        p0_gpc_nom
    } else {
        p0_gpc_max
    };
    let boost_gpc_mhz = if vp_boost_gpc != 0 {
        vp_boost_gpc
    } else {
        p0_gpc_max
    };
    let cuda_max_gpc_mhz = if vp_cuda_gpc != 0 {
        vp_cuda_gpc
    } else {
        p0_gpc_max
    };
    let mclk_mhz = if p0_mclk_mhz != 0 {
        p0_mclk_mhz
    } else {
        vp_mclk_mhz
    };

    let gpc_scale = if gpc_div2 { 500u32 } else { 1000u32 };
    let base_gpc_khz = base_gpc_mhz.saturating_mul(gpc_scale);
    let boost_gpc_khz = boost_gpc_mhz.saturating_mul(gpc_scale).max(base_gpc_khz);
    let cuda_max_gpc_khz = cuda_max_gpc_mhz.saturating_mul(gpc_scale).max(base_gpc_khz);
    let p0_mclk_khz = mclk_mhz.saturating_mul(1000);

    if !(100_000..=3_500_000).contains(&base_gpc_khz)
        || !(100_000..=3_500_000).contains(&boost_gpc_khz)
        || !(100_000..=3_500_000).contains(&cuda_max_gpc_khz)
        || !(100_000..=10_000_000).contains(&p0_mclk_khz)
    {
        return None;
    }

    Some(VbiosP0Clocks {
        base_gpc_khz,
        boost_gpc_khz,
        cuda_max_gpc_khz,
        p0_mclk_khz,
    })
}

/// 0x20800802 `NV2080_CTRL_CMD_BIOS_GET_INFO` (v1 converter, 16-byte top params +
/// `count * 8` nested list of `(index, data)` pairs) using live PROM BIT VBIOS version.
#[inline(never)]
pub fn bios_info_v1_with_version(
    bios_version: u32,
    oem_version: u8,
    params: &[u8],
    nested: &mut [u8],
) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    let count = get(params, 0) as usize;
    let list_ptr = u64::from(get(params, 8)) | (u64::from(get(params, 12)) << 32);
    if list_ptr == 0 || count == 0 || count > 32 || nested.len() < 8 * count {
        return status::INVALID_ARGUMENT;
    }
    for i in 0..count {
        let idx = get(nested, 8 * i);
        let val = match idx {
            0 => bios_version,
            1 => u32::from(oem_version),
            _ => return status::INVALID_ARGUMENT,
        };
        put(nested, 8 * i + 4, val);
    }
    status::OK
}

/// 0x20800802 `NV2080_CTRL_CMD_BIOS_GET_INFO` with default GV100 VBIOS fallback.
#[inline(never)]
pub fn bios_info_v1(params: &[u8], nested: &mut [u8]) -> NvStatus {
    bios_info_v1_with_version(0x8800_4300, 0x03, params, nested)
}

/// 0x2080013f `_nv057831rm` (`NV2080_CTRL_CMD_GPU_GET_OEM_BOARD_INFO`, 136 bytes),
/// populated from live SPI/PROM InfoROM `OBD` when available; returns `NOT_SUPPORTED`
/// when no live OBD object is present instead of fabricating a board serial number.
#[inline(never)]
pub fn gpu_oem_board_info_from_inforom(
    inforom: Option<&crate::gpu::inforom_spi::LiveInfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 136 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    let Some(obd) = inforom.and_then(|ir| ir.obd) else {
        return status::NOT_SUPPORTED;
    };
    put(params, 0x00, obd.build_date);
    if obd.marketing_name[0] != 0 {
        let mut i = 0usize;
        while i < 24 {
            params[0x04 + i] = core::hint::black_box(obd.marketing_name[i]);
            i += 1;
        }
    }
    if obd.serial_number[0] != 0 {
        let mut i = 0usize;
        while i < 16 {
            params[0x1c + i] = core::hint::black_box(obd.serial_number[i]);
            i += 1;
        }
    }
    if obd.part_number[0] != 0 {
        let mut i = 0usize;
        while i < 20 {
            params[0x44 + i] = core::hint::black_box(obd.part_number[i]);
            i += 1;
        }
    }
    status::OK
}

/// 0x2080013f `_nv057831rm` (`NV2080_CTRL_CMD_GPU_GET_OEM_BOARD_INFO`, 136 bytes).
/// Returns `NOT_SUPPORTED` when no live InfoROM OBD object is available instead of
/// fabricating a single-board V100-SXM2 serial number (`0322718017841`).
#[inline(never)]
pub fn gpu_oem_board_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 136 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    status::NOT_SUPPORTED
}

/// 0x208001a4 `_nv057788rm` -> `_nv030456rm` (`NV2080_CTRL_CMD_GPU_GET_ID_INFO` /
/// GPU part number, 16 bytes): `"1DB5-896-A1"`.
#[inline(never)]
pub fn gpu_part_number(device_id: u16, params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    put(params, 0x00, u32::from(device_id));
    put(params, 0x04, 0x0036_3938); // "896\0"
    put(params, 0x08, 0x0000_000a); // major rev A
    put(params, 0x0c, 0x0000_0001); // minor rev 1
    status::OK
}

/// 0x20800156 `_nv057818rm` (`NV2080_CTRL_CMD_GPU_GET_INFOROM_IMAGE_VERSION`, 16 bytes),
/// populated from live SPI/PROM InfoROM `IMG` when available.
#[inline(never)]
pub fn gpu_inforom_image_version_from_inforom(
    inforom: Option<&crate::gpu::inforom_spi::LiveInfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    if let Some(ir) = inforom {
        let mut ver = [0u8; 16];
        if ir.format_image_version(&mut ver) {
            let mut i = 0usize;
            while i < 16 {
                params[i] = ver[i];
                i += 1;
            }
            return status::OK;
        }
    }
    zero_slice(params);
    status::NOT_SUPPORTED
}

/// 0x20800156 `_nv057818rm` -> `_nv037086rm` (`NV2080_CTRL_CMD_GPU_GET_INFOROM_IMAGE_VERSION`,
/// 16 bytes): returns `NOT_SUPPORTED` when no live InfoROM `IMG` object was read.
#[inline(never)]
pub fn gpu_inforom_image_version(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    status::NOT_SUPPORTED
}

/// 0x2080014b `_nv057819rm` -> `_nv037095rm` (`NV2080_CTRL_CMD_GPU_GET_INFOROM_OBJECT_VERSION`,
/// 5 bytes: `[type0, type1, type2, major, minor]`).
#[inline(never)]
pub fn gpu_inforom_object_version(params: &mut [u8]) -> NvStatus {
    if params.len() < 5 {
        return status::INVALID_PARAM_STRUCT;
    }
    let tag = [params[0], params[1], params[2]];
    let (major, minor) = match &tag {
        b"OBD" => (1, 1),
        b"ECC" => (5, 0),
        b"EEN" => (1, 0),
        b"PBL" => (3, 0),
        _ => return status::OBJECT_NOT_FOUND, // 0x57 (matches stock for PWR/CFG)
    };
    params[3] = major;
    params[4] = minor;
    status::OK
}

/// 0x2080013f `NV2080_CTRL_CMD_GPU_GET_OEM_BOARD_INFO` on GP100, from the InfoROM OBD
/// object read out of the flash file system (`gp100_inforom`). The fields of
/// `NV2080_CTRL_GPU_GET_OEM_BOARD_INFO_PARAMS` (`ctrl2080gpu.h`) up to
/// `board699PartNumber` are, in order and size, the fields of `INFOROM_OBD_OBJECT_V1_XX`
/// after its 8-byte header (`ifrstruct.h`), so they are copied as they are:
/// buildDate 0x00, marketingName 0x04, serialNumber 0x1c, memory fields 0x2c..0x47,
/// productPartNumber 0x47 ("Board Part Number"), boardRevision 0x5b, boardType 0x5e,
/// board699PartNumber 0x5f. board965PartNumber (0x73) is not in a v1 OBD and stays 0.
/// `NOT_SUPPORTED` without an intact OBD.
#[inline(never)]
pub fn gp100_oem_board_info(
    inforom: Option<&crate::gpu::gp100_inforom::Gp100InfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 136 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    let Some(obd) = inforom.and_then(|ir| ir.obd()) else {
        return status::NOT_SUPPORTED;
    };
    let mut i = 0usize;
    while i < 0x73 {
        params[i] = core::hint::black_box(obd[8 + i]);
        i += 1;
    }
    status::OK
}

/// 0x20800156 `NV2080_CTRL_CMD_GPU_GET_INFOROM_IMAGE_VERSION` on GP100: the IMG version
/// string of the flash file system (`"H400.0201.00.06"`); `NOT_SUPPORTED` without it.
#[inline(never)]
pub fn gp100_inforom_image_version(
    inforom: Option<&crate::gpu::gp100_inforom::Gp100InfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    let mut version = [0u8; 16];
    if !inforom.is_some_and(|ir| ir.image_version_into(&mut version)) {
        return status::NOT_SUPPORTED;
    }
    let mut i = 0usize;
    while i < 16 {
        params[i] = core::hint::black_box(version[i]);
        i += 1;
    }
    status::OK
}

/// 0x2080014b `NV2080_CTRL_CMD_GPU_GET_INFOROM_OBJECT_VERSION` on GP100: the version in the
/// object header of the flash file system (ECC 4.1, OBD 1.1, EEN 1.0, PBL 3.0 on both
/// P100s). nvidia-smi's "OEM Object" is the OBD answer. An object the InfoROM does not hold
/// (PWR on the P100) and every object while the InfoROM is unread answer
/// `OBJECT_NOT_FOUND`, which nvidia-smi shows as N/A.
#[inline(never)]
pub fn gp100_inforom_object_version(
    inforom: Option<&crate::gpu::gp100_inforom::Gp100InfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 5 {
        return status::INVALID_PARAM_STRUCT;
    }
    let tag = [params[0], params[1], params[2]];
    match inforom.and_then(|ir| ir.object_version(&tag)) {
        Some((version, subversion)) => {
            params[3] = version;
            params[4] = subversion;
            status::OK
        }
        None => status::OBJECT_NOT_FOUND,
    }
}

/// 0x20800133 (`NV2080_CTRL_CMD_GPU_QUERY_ECC_CONFIGURATION`, 8 bytes).
#[inline(never)]
pub fn gpu_query_ecc_configuration(ecc_enabled: bool, params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    let val = u32::from(ecc_enabled);
    put(params, 0, val);
    put(params, 4, val);
    status::OK
}

/// 0x2080b400 (`NV2080_CTRL_CMD_ECC_GET_AGGREGATE_ERROR_COUNTS`, 1440 bytes = 36 × 40-byte
/// `NV2080_CTRL_ECC_COUNTS` entries).
///
/// Unit index mapping verified directly from `libnvidia-ml.so.580.178.04` (`0xd8420` jump table
/// at `0x1be6c0` and `0xd87a0` parser):
/// - unit 0 (`0x000`): `LRF` (`NVML_MEMORY_LOCATION_REGISTER_FILE`)
/// - unit 1 (`0x028`): `CBU` (`NVML_MEMORY_LOCATION_CBU`)
/// - unit 3 (`0x078`): `L1TAG` (`NVML_MEMORY_LOCATION_L1_CACHE`)
/// - unit 4 (`0x0a0`): `SHM` (`NVML_MEMORY_LOCATION_L1_CACHE`)
/// - unit 8 (`0x140`): `LTC` (`NVML_MEMORY_LOCATION_L2_CACHE`)
/// - unit 9 (`0x168`): `DRAM` (`NVML_MEMORY_LOCATION_DEVICE_MEMORY`)
///
/// Each 40-byte `NV2080_CTRL_ECC_COUNTS` record layout (`0xd87ef`, `0xd8843`):
/// - `+0x00`: `flags` (`u32`, bit 0 = `VALID`, bit 1 = `UNIQUE_VALID`)
/// - `+0x08`: `correctedTotalCounts` (`u64`)
/// - `+0x10`: `correctedUniqueCounts` (`u64`)
/// - `+0x18`: `uncorrectedTotalCounts` (`u64`)
/// - `+0x20`: `uncorrectedUniqueCounts` (`u64`)
#[inline(never)]
pub fn ecc_aggregate_error_counts(ecc_enabled: bool, params: &mut [u8]) -> NvStatus {
    ecc_aggregate_error_counts_with_dram(ecc_enabled, 0, 0, params)
}

/// 0x2080b400 with live BAR0 FBPA DRAM SBE/DBE counts at `NV2080_ECC_UNITS_DRAM` (unit 9, `0x168`).
#[inline(never)]
pub fn ecc_aggregate_error_counts_with_dram(
    ecc_enabled: bool,
    dram_sbe: u64,
    dram_dbe: u64,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 1440 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    if ecc_enabled {
        const WORDS: [(usize, u32); 6] = [
            (0x000, 0x3), // unit 0: LRF (Register File): VALID | UNIQUE_VALID
            (0x028, 0x3), // unit 1: CBU: VALID | UNIQUE_VALID
            (0x078, 0x3), // unit 3: L1TAG: VALID | UNIQUE_VALID
            (0x0a0, 0x3), // unit 4: SHM: VALID | UNIQUE_VALID
            (0x140, 0x1), // unit 8: LTC (L2): VALID
            (0x168, 0x1), // unit 9: DRAM (Device Memory): VALID
        ];
        apply_words(params, &WORDS);
        // Unit 9 (DRAM) starts at 9 * 0x28 = 0x168:
        //   +0x08 (0x170) = correctedTotalCounts (SBE)
        //   +0x18 (0x180) = uncorrectedTotalCounts (DBE)
        put(params, 0x170, dram_sbe as u32);
        put(params, 0x174, (dram_sbe >> 32) as u32);
        put(params, 0x180, dram_dbe as u32);
        put(params, 0x184, (dram_dbe >> 32) as u32);
    }
    status::OK
}

/// 0x2080b402 (`NV2080_CTRL_CMD_ECC_GET_DETAILED_ERROR_COUNTS`, 56 bytes).
#[inline(never)]
pub fn ecc_detailed_error_counts(ecc_enabled: bool, params: &mut [u8]) -> NvStatus {
    ecc_detailed_error_counts_with_dram(ecc_enabled, &[0; 16], &[0; 16], params)
}

/// 0x2080b402 with live per-partition BAR0 FBPA DRAM SBE/DBE counts.
///
/// Verified against `libnvidia-ml.so.580.178.04` (`0xd8e1e..0xd8ea7`):
/// - `+0x00`: `unit` (`9` = `NV2080_ECC_UNITS_DRAM`)
/// - `+0x04`: `location` (FBPA partition index `0..16`)
/// - `+0x08`: `sublocation` (subpartition index `0..2`; `per_fbpa_*` already sums both
///   subpartitions, so report it on `sublocation == 0` to prevent 2x double-counting)
/// - `+0x10`: `eccCounts.flags` (`0x1` for DRAM/LTC, `0x3` for SRAM units)
/// - `+0x18`: `eccCounts.correctedTotalCounts` (`u64`, SBE)
/// - `+0x20`: `eccCounts.correctedUniqueCounts` (`u64`)
/// - `+0x28`: `eccCounts.uncorrectedTotalCounts` (`u64`, DBE)
/// - `+0x30`: `eccCounts.uncorrectedUniqueCounts` (`u64`)
#[inline(never)]
pub fn ecc_detailed_error_counts_with_dram(
    ecc_enabled: bool,
    per_fbpa_sbe: &[u16; 16],
    per_fbpa_dbe: &[u16; 16],
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 56 {
        return status::INVALID_PARAM_STRUCT;
    }
    let unit = get(params, 0);
    let loc = get(params, 4);
    let subloc = get(params, 8);
    zero_slice(params);
    put(params, 0, unit);
    put(params, 4, loc);
    put(params, 8, subloc);
    if ecc_enabled {
        let flags = if unit == 8 || unit == 9 { 0x1 } else { 0x3 };
        put(params, 0x10, flags);
        if unit == 9 && subloc == 0 && (loc as usize) < per_fbpa_sbe.len() {
            let sbe = u32::from(per_fbpa_sbe[loc as usize]);
            let dbe = u32::from(per_fbpa_dbe[loc as usize]);
            put(params, 0x18, sbe);
            put(params, 0x28, dbe);
        }
    }
    status::OK
}

/// 0xc3e10101 `_nv029277rm` (`NVC3E1_CTRL_CMD_FB_GET_ECC_COUNTS`, 1552 = 0x610 bytes).
/// Exact 580.178.04 layout verified from `libnvidia-ml.so.580.178.04` (`0xd833f..0xd83cf`):
/// zeroes all 1552 bytes, sets header `sliceCount=4`, `subPartitionCount=2`,
/// `partitionCount=16`, and populates DRAM entries at
/// `(5 + partition * 6 + subpartition) * 16` (`{ u64 uncorrected_dbe, u64 corrected_sbe }`).
#[inline(never)]
pub fn fb_ecc_get_errors_with_dram(
    ecc_enabled: bool,
    per_fbpa_sbe: &[u16; 16],
    per_fbpa_dbe: &[u16; 16],
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 0x610 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    put(params, 0x00, 4); // sliceCount
    put(params, 0x04, 2); // subPartitionCount
    put(params, 0x08, 16); // partitionCount
    put(params, 0x0c, 0); // flags
    if ecc_enabled {
        let mut part = 0usize;
        while part < 16 {
            let off = (5 + part * 6) * 16;
            if off + 16 <= params.len() {
                // +0x00 = uncorrected (DBE), +0x08 = corrected (SBE).
                put(params, off, u32::from(per_fbpa_dbe[part]));
                put(params, off + 8, u32::from(per_fbpa_sbe[part]));
            }
            part += 1;
        }
    }
    status::OK
}

/// 0x20800513 `_nv058657rm` (`NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2`, 1432 bytes).
#[inline(never)]
pub fn thermal_system_execute_v2(temp_celsius: i32, params: &mut [u8]) -> NvStatus {
    if params.len() < 1432 {
        return status::INVALID_PARAM_STRUCT;
    }
    let count = get(params, 20) as usize;
    if count > 32 {
        return status::INVALID_ARGUMENT;
    }
    if get(params, 0) != 1 || get(params, 4) != 0 || get(params, 8) != 0x2c {
        return status::NOT_SUPPORTED;
    }
    let mut ok_count = get(params, 16);
    let temp_c = temp_celsius as u32;
    for i in 0..count {
        let base = 24 + 44 * i;
        put(params, base + 4, 0); // executed = 0
        let opcode = get(params, base + 8);
        let arg = get(params, base + 12);
        match opcode {
            0x100 | 0x500 => {
                put(params, base, 0);
                put(params, base + 4, 1);
                put(params, base + 12, 1); // 1 sensor (GPU)
                ok_count = ok_count.saturating_add(1);
            }
            0x101 | 0x510 if arg == 0 => {
                put(params, base, 0);
                put(params, base + 4, 1);
                put(params, base + 16, 1); // TARGET_GPU
                ok_count = ok_count.saturating_add(1);
            }
            0x540 if arg == 0 => {
                put(params, base, 0);
                put(params, base + 4, 1);
                put(params, base + 16, 0);
                put(params, base + 20, 127);
                ok_count = ok_count.saturating_add(1);
            }
            0x101 | 0x301 if arg == 1 => {
                if temp_celsius > 0 {
                    put(params, base, 0);
                    put(params, base + 4, 1);
                    put(params, base + 16, temp_c);
                    ok_count = ok_count.saturating_add(1);
                } else {
                    put(params, base, status::NOT_SUPPORTED.0);
                }
            }
            0x1500 if arg == 0 => {
                if temp_celsius > 0 {
                    put(params, base, 0);
                    put(params, base + 4, 1);
                    put(params, base + 16, temp_c);
                    ok_count = ok_count.saturating_add(1);
                } else {
                    put(params, base, status::NOT_SUPPORTED.0);
                }
            }
            _ => {}
        }
    }
    put(params, 16, ok_count);
    status::OK
}

/// 0x20808546 `_nv058647rm` -> `_nv016237rm` (`NV2080_CTRL_CMD_THERMAL_GENERIC_CTRL` /
/// thermal event temperature thresholds, 24 bytes).
#[inline(never)]
pub fn thermal_event_temp(params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    let event_id = params[0];
    let (temp_fxp, factor_a, factor_b, flags) = match event_id {
        0x0a => (0x5a00, 0x20, 0x100, 0x7), // 90 C
        0x0c => (0x5900, 0x20, 0x100, 0x7), // 89 C
        0x0d => (0x5700, 0x80, 0x100, 0x7), // 87 C (GPU Slowdown Temp)
        0x12 | 0x13 => (0xfff8, 0x100, 0x100, 0x0),
        0x16 => (0x5a00, 0x1, 0x1, 0x7), // 90 C (GPU Shutdown Temp)
        _ => return status::NOT_SUPPORTED,
    };
    put(params, 0x04, temp_fxp);
    put(params, 0x0c, factor_a);
    put(params, 0x10, factor_b);
    params[0x14] = flags;
    status::OK
}

/// 0x2080852a `_nv058653rm` (`NV2080_CTRL_CMD_THERMAL_POLICY_GET_INFO`, 1784 bytes):
/// GPU Max Operating Temp (83 C = 0x5300) and Memory Max Operating Temp (85 C = 0x5500).
#[inline(never)]
pub fn thermal_policy_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 1784 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 28] = [
        (0x00, 0xff),
        (0x04, 0x3),
        (0x08, 0x3),
        (0x10, 0x1ffff),
        (0x14, 0x1000_0001),
        (0x38, 0x4),
        (0x40, 0x5300), // GPU max operating 83 C
        (0x44, 0x5300),
        (0x48, 0x5300),
        (0x50, 0xff),
        (0x54, 0x1),
        (0x60, 0xff),
        (0x64, 0x1),
        (0x70, 0xff),
        (0x74, 0x1),
        (0x88, 0x1388),
        (0xa4, 0x1c04),
        (0xac, 0x5500), // Memory max operating 85 C
        (0xb0, 0x5500),
        (0xb4, 0x5500),
        (0xbc, 0xff),
        (0xc0, 0x1),
        (0xcc, 0xff),
        (0xd0, 0x1),
        (0xdc, 0xff),
        (0xe0, 0x1),
        (0xf4, 0x1388),
        (0x0c, 0x0),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080852c `_nv058652rm` (`NV2080_CTRL_CMD_THERMAL_POLICY_GET_CONTROL`, 1440 bytes).
#[inline(never)]
pub fn thermal_policy_control(params: &mut [u8]) -> NvStatus {
    if params.len() < 1440 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 26] = [
        (0x00, 0xff),
        (0x04, 0x3),
        (0x08, 0x3),
        (0x0c, 0xff00),
        (0x10, 0xff00),
        (0x14, 0xff00),
        (0x18, 0xff00),
        (0x1c, 0xff00),
        (0x20, 0x4),
        (0x24, 0x5300),
        (0x2c, 0xc8),
        (0x5c, 0xffff_0103),
        (0x60, 0x452f8),
        (0x64, 0x5400),
        (0x68, 0x5300),
        (0x6c, 0x5200),
        (0x70, 0x5000),
        (0x78, 0x4),
        (0x7c, 0x5500),
        (0x84, 0x64),
        (0xb4, 0xffff_0103),
        (0xb8, 0x454f8),
        (0xbc, 0x5600),
        (0xc0, 0x5500),
        (0xc4, 0x5400),
        (0xc8, 0x5008),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x20808536 `_nv058643rm` (`NV2080_CTRL_CMD_THERMAL_DEVICE_GET_INFO`, 1812 bytes).
#[inline(never)]
pub fn thermal_device_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 1812 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 25] = [
        (0x000, 0x1),
        (0x004, 0xfa7f),
        (0x014, 0x1),
        (0x018, 0x100),
        (0x04c, 0x2),
        (0x084, 0x2),
        (0x088, 0x100),
        (0x0bc, 0x2),
        (0x0c0, 0x200),
        (0x0f4, 0x2),
        (0x0f8, 0x300),
        (0x12c, 0x2),
        (0x130, 0x400),
        (0x164, 0x2),
        (0x168, 0x500),
        (0x20c, 0x3),
        (0x27c, 0x10),
        (0x2b4, 0x10),
        (0x2b8, 0x100),
        (0x2ec, 0x10),
        (0x2f0, 0x200),
        (0x324, 0x10),
        (0x328, 0x300),
        (0x35c, 0x11),
        (0x008, 0x0),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080853a `_nv058638rm` (`NV2080_CTRL_CMD_THERMAL_CHANNEL_GET_INFO`, 1456 bytes).
#[inline(never)]
pub fn thermal_channel_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 1456 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    // Expose channels 0 (GPU_AVG), 1 (GPU_MAX), and 28 (0x1c = Memory HBM2).
    const WORDS: [(usize, u32); 26] = [
        (0x000, 0x1),
        (0x004, 0x1000_0003), // channels 0, 1, 28
        (0x024, 0x1cff_0100), // priChIdx: GPU_AVG=0, GPU_MAX=1, BOARD=0xff, MEMORY=28
        (0x028, 0xff),
        // Channel 0 (GPU_AVG)
        (0x030, 0x1),
        (0x034, 0x1),
        (0x038, 0xffff_d800),
        (0x03c, 0x9600),
        (0x040, 0x1),
        (0x044, 0x100),
        (0x050, 0x00c1_0000),
        (0x054, 0x500),
        // Channel 1 (GPU_MAX)
        (0x05c, 0x101),
        (0x060, 0x1),
        (0x064, 0xffff_d800),
        (0x068, 0x9600),
        (0x06c, 0x1),
        (0x070, 0x100),
        (0x07c, 0x1_0000),
        (0x080, 0x600),
        // Channel 28 (0x1c = MEMORY HBM2)
        (0x500, 0x0001_0301),
        (0x504, 0x1),
        (0x50c, 0x7f00),
        (0x514, 0x100),
        (0x520, 0x00c0_0000),
        (0x524, 0xf),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080853a on GP100 (Tesla P100): the GPU_AVG and GPU_MAX channels of the GV100 answer
/// without its memory channel. The P100 VBIOS thermal channel table names no memory channel
/// (header byte 7 = 0xff, both cards; `gp100_vbios_rom_tests`), and this driver has no memory
/// temperature source on GP100: the channel status copies the GPU temperature into every
/// channel, so a memory channel would show the GPU temperature as "Memory Current Temp".
#[inline(never)]
pub fn thermal_channel_info_gp100(params: &mut [u8]) -> NvStatus {
    let rc = thermal_channel_info(params);
    if rc != status::OK {
        return rc;
    }
    put(params, 0x004, 0x0000_0003); // channels 0, 1
    put(params, 0x024, 0xffff_0100); // priChIdx: GPU_AVG=0, GPU_MAX=1, BOARD/MEMORY=0xff
    for offset in (0x500..0x528).step_by(4) {
        put(params, offset, 0);
    }
    status::OK
}

/// 0x20808542 `_nv058650rm` (`NV2080_CTRL_CMD_THERMAL_GENERIC_CTRL` / event stats, 504 bytes).
#[inline(never)]
pub fn thermal_event_stats(params: &mut [u8]) -> NvStatus {
    if params.len() < 504 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    put(params, 0, 0x00cc_3404);
    status::OK
}

/// 0x2080a014 `_nv058406rm` (`NV2080_CTRL_CMD_PERF_GET_PERF_DECREASE_INFO`, 12 bytes).
#[inline(never)]
pub fn perf_get_perf_decrease_info_a014(params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    put(params, 4, 0x4);
    status::OK
}

/// 0x2080853b `_nv058639rm` (`NV2080_CTRL_CMD_THERMAL_CHANNEL_GET_STATUS`, 1832 bytes).
#[inline(never)]
pub fn thermal_channel_status(temp_celsius: i32, params: &mut [u8]) -> NvStatus {
    if params.len() < 1832 {
        return status::INVALID_PARAM_STRUCT;
    }
    if temp_celsius <= 0 {
        return status::NOT_SUPPORTED;
    }
    let req_mask = get(params, 4);
    zero_slice(params);
    put(params, 0, 0x1);
    put(params, 4, req_mask);
    let temp_fxp = (temp_celsius as u32) << 8;
    for ch in 0..32usize {
        if (req_mask & (1u32 << ch)) != 0 {
            let base = 0x28 + ch * 0x38;
            if base + 8 <= params.len() {
                put(params, base, 0x1); // valid
                put(params, base + 4, temp_fxp);
            }
        }
    }
    status::OK
}

/// 0x2080a080 `_nv058498rm` (`NV2080_CTRL_CMD_PERF_GET_CURRENT_CLOCKS_THROTTLE_REASONS`,
/// 52 bytes): GV100 supported mask with zero active throttle reasons.
#[inline(never)]
pub fn perf_current_clocks_throttle_reasons(params: &mut [u8]) -> NvStatus {
    if params.len() < 52 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 5] = [
        (0x00, 0xff),
        (0x04, 0x3f),
        (0x08, 0x20),
        (0x0c, 0x3f),
        (0x10, 0x3f),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080a081 `_nv058499rm` (`NV2080_CTRL_CMD_PERF_GET_CLOCKS_THROTTLE_REASONS_COUNTERS`,
/// 1872 bytes): GV100 throttle reason counters (all 0 us).
#[inline(never)]
pub fn perf_clocks_throttle_reasons_counters(params: &mut [u8]) -> NvStatus {
    if params.len() < 1872 {
        return status::INVALID_PARAM_STRUCT;
    }
    let req_mask = get(params, 0xc);
    let mask = if req_mask != 0 { req_mask } else { 0x3f };
    zero_slice(params);
    put(params, 0x00, 0xff);
    put(params, 0x04, 0x3f);
    put(params, 0x08, 0x20);
    put(params, 0x0c, mask);
    put(params, 0x10, 0x1000_0000); // non-zero timestamp_lo
    put(params, 0x14, 0x0000_0001); // timestamp_hi
    status::OK
}

/// 0x2080a618 `_nv058593rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_INFO`, 8620 bytes):
/// GV100-SXM2-32GB power policy info (Min=150W, Default=300W, Max=300W).
#[inline(never)]
pub fn pmgr_pwr_policy_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 8620 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 59] = [
        (0x0000, 0x130),
        (0x0004, 0x8013),
        (0x0008, 0x8001),
        (0x0010, 0x12),
        (0x0028, 0x00ff_ff04),
        (0x002c, 0x14),
        (0x0030, 0x0014_0014),
        (0x0034, 0x32),
        (0x0038, 0x1),
        (0x0044, 0xffff_04ff),
        (0x0048, 0xffff_ff0f),
        (0x004c, 0xffff_ffff),
        (0x0050, 0xffff_ffff),
        (0x0054, 0x00ff_ffff),
        (0x0058, 0x30),
        (0x005c, 0x10b),
        (0x0060, 0x11170),
        (0x0064, 0x4c_4f28),
        (0x0068, 0x4c_4f28),
        (0x006c, 0xffff_ffff),
        (0x0070, 0xffff_ffff),
        (0x0074, 0xffff_ffff),
        (0x0088, 0x00ff_0000),
        (0x008c, 0x0001_0001),
        (0x0090, 0xffff),
        (0x0130, 0x1),
        (0x013c, 0x30),
        (0x0140, 0x703),
        (0x0144, 0x1),
        (0x0148, 0xf_4628),
        (0x014c, 0xf_4628),
        (0x0150, 0xffff_ffff),
        (0x0154, 0xffff_ffff),
        (0x0158, 0xffff_ffff),
        (0x0164, 0x1_0000),
        (0x0214, 0x1),
        (0x03e8, 0x30),
        (0x03ec, 0x3),
        (0x03f0, 0x249f0), // 150,000 mW (Min Power Limit)
        (0x03f4, 0x493e0), // 300,000 mW (Default Power Limit)
        (0x03f8, 0x493e0), // 300,000 mW (Max Power Limit)
        (0x03fc, 0xffff_ffff),
        (0x0400, 0xffff_ffff),
        (0x0404, 0xffff_ffff),
        (0x04c0, 0x1),
        (0x0db4, 0x30),
        (0x0db8, 0x10b),
        (0x0dbc, 0x1),
        (0x0dc0, 0x4c_4f28),
        (0x0dc4, 0x4c_4f28),
        (0x0dc8, 0xffff_ffff),
        (0x0dcc, 0xffff_ffff),
        (0x0dd0, 0xffff_ffff),
        (0x0de4, 0x00ff_0001),
        (0x0de8, 0x0001_0001),
        (0x0dec, 0xffff),
        (0x0e8c, 0x1),
        (0x1cd8, 0x3),
        (0x217c, 0x7fff_ffff),
    ];
    apply_words(params, &WORDS);
    put(params, 0x1ce0, 0x1000_0000);
    put(params, 0x1d00, 0x100);
    put(params, 0x1d04, 0x1000_0000);
    put(params, 0x215c, 0xff);
    put(params, 0x2164, 0xff);
    put(params, 0x216c, 0xff);
    put(params, 0x2174, 0xff);
    status::OK
}

/// 0x2080a612 `_nv058589rm` (`NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_INFO`, 11680 bytes).
#[inline(never)]
pub fn pmgr_pwr_monitor_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 11680 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 22] = [
        (0x0000, 0x1),
        (0x0008, 0x83),
        (0x000c, 0x1),
        (0x0010, 0xffff_ff00),
        (0x0014, 0x00ff_ffff),
        (0x0018, 0x64),
        (0x001c, 0xf503),
        (0x0028, 0x1000),
        (0x0034, 0x1000),
        (0x0038, 0xfa),
        (0x0158, 0x103),
        (0x0164, 0x1000),
        (0x0170, 0x1000),
        (0x0178, 0x600),
        (0x08c0, 0xf101),
        (0x08cc, 0x1000),
        (0x08d8, 0x1000),
        (0x08e0, 0x6_0500),
        (0x279c, 0x60),
        (0x2890, 0x100),
        (0x2898, 0xffff_f000),
        (0x28c8, 0x1000),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080a613 `_nv058590rm` (`NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS`, 16916 bytes):
/// Reports live V100-SXM2-32GB board power draw in milliwatts.
#[inline(never)]
pub fn pmgr_pwr_monitor_status_with_mw(power_mw: u32, params: &mut [u8]) -> NvStatus {
    if params.len() < 16916 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 26] = [
        (0x000, 0xff),
        (0x004, 0x83),
        (0x008, 0x9a4c), // 39,500 mW totalGpuPowermW
        (0x00c, 0x303),
        (0x010, 0x9a4c),
        (0x014, 0xc8a),
        (0x018, 0xbb_8000),
        (0x01c, 0x3a65),
        (0x024, 0x9a4c),
        (0x028, 0xc8a),
        (0x02c, 0xbb_8000),
        (0x030, 0x3a65),
        (0x038, 0xeade_57e0),
        (0x03c, 0x18eb_7fc7),
        (0x210, 0x303),
        (0x214, 0x8fd6),
        (0x218, 0xbfc8),
        (0x21c, 0xb_71b0),
        (0x220, 0x3604),
        (0x228, 0x8fd6),
        (0x22c, 0xbfc8),
        (0x230, 0xb_71b0),
        (0x234, 0x3604),
        (0xe28, 0x101),
        (0xe2c, 0xa3e),
        (0xe38, 0x455),
    ];
    apply_words(params, &WORDS);
    if power_mw == 0 {
        return status::NOT_SUPPORTED;
    }
    let mw = power_mw.clamp(25_000, 300_000);
    put(params, 0x008, mw);
    put(params, 0x010, mw);
    put(params, 0x024, mw);
    status::OK
}

/// 0x2080a613 with default 39.50 W idle fallback.
#[inline(never)]
pub fn pmgr_pwr_monitor_status(params: &mut [u8]) -> NvStatus {
    pmgr_pwr_monitor_status_with_mw(39_500, params)
}

pub const PMGR_PWR_LIMIT_MIN_MW: u32 = 150_000;
pub const PMGR_PWR_LIMIT_DEFAULT_MW: u32 = 300_000;
pub const PMGR_PWR_LIMIT_MAX_MW: u32 = 300_000;

/// Power policy envelope in milliwatts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PwrLimits {
    pub min_mw: u32,
    pub default_mw: u32,
    pub max_mw: u32,
}

pub const GV100_PWR_LIMITS: PwrLimits = PwrLimits {
    min_mw: PMGR_PWR_LIMIT_MIN_MW,
    default_mw: PMGR_PWR_LIMIT_DEFAULT_MW,
    max_mw: PMGR_PWR_LIMIT_MAX_MW,
};

/// Xavier nvpmodel default (`MODE_15W`) power budget in mW.
const GV11B_PWR_DEFAULT_MW: u32 = 15_000;

/// Tegra194 Jetson AGX Xavier (`GV11B`) SoC power envelope: bounds come from the
/// `gv11b_dvfs` module envelope, the default is the 15 W nvpmodel mode.
pub const GV11B_PWR_LIMITS: PwrLimits = PwrLimits {
    min_mw: crate::gpu::gv11b_dvfs::GV11B_POWER_MIN_MW,
    default_mw: GV11B_PWR_DEFAULT_MW,
    max_mw: crate::gpu::gv11b_dvfs::GV11B_POWER_MAX_MW,
};

/// Tesla P100 PCIe (`GP100`) board envelope (`125 W`..`250 W`, `250 W` default). Stored and
/// reported only: nothing under this driver enforces a power limit on GP100.
pub const GP100_PWR_LIMITS: PwrLimits = PwrLimits {
    min_mw: 125_000,
    default_mw: 250_000,
    max_mw: 250_000,
};
/// `PMC_BOOT_0` architecture / implementation of Tegra194 `GV11B`.
const GV11B_ARCH: u32 = 0x150;
const GV11B_IMPL: u32 = 0xb;

/// True when `[arch, imp, rev]` identifies Tegra194 `GV11B`.
const fn is_gv11b_arch(arch: [u32; 3]) -> bool {
    arch[0] == GV11B_ARCH && arch[1] == GV11B_IMPL
}

/// Returns the power policy envelope for `[arch, imp, rev]`.
pub const fn pwr_limits_for_arch(arch: [u32; 3]) -> PwrLimits {
    if is_gv11b_arch(arch) {
        GV11B_PWR_LIMITS
    } else if arch[0] == 0x130 && arch[1] == 0 {
        GP100_PWR_LIMITS
    } else {
        GV100_PWR_LIMITS
    }
}

/// Architecture-aware `0x2080a618` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_INFO`, 8620 bytes).
#[inline(never)]
pub fn pmgr_pwr_policy_info_for_limits(limits: PwrLimits, params: &mut [u8]) -> NvStatus {
    let st = pmgr_pwr_policy_info(params);
    if st == status::OK {
        put(params, 0x03f0, limits.min_mw);
        put(params, 0x03f4, limits.default_mw);
        put(params, 0x03f8, limits.max_mw);
    }
    st
}

/// Architecture-aware `0x2080e61e` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET`).
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_set_for_limits(
    limits: PwrLimits,
    limit_mw_slot: &mut u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    let policy_idx = params[0];
    let client_idx = params[1];
    if policy_idx > 0x12 {
        return status::NOT_SUPPORTED;
    }
    let req_mw = get(params, 4);
    if req_mw == 0xffff_ffff && client_idx != 0xfe {
        *limit_mw_slot = limits.default_mw;
        return status::OK;
    }
    if !(limits.min_mw..=limits.max_mw).contains(&req_mw) {
        return status::INVALID_ARGUMENT;
    }
    *limit_mw_slot = req_mw;
    status::OK
}

/// 0x2080e61e `_nv058597rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET`,
/// 12 bytes): validates policy index (`<= 0x12`), client index, and `[min, max]` mW bounds
/// (or `0xffff_ffff` reset when `client_idx != 0xfe`) and updates `limit_mw_slot`.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_set(limit_mw_slot: &mut u32, params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_arb_input_set_for_limits(GV100_PWR_LIMITS, limit_mw_slot, params)
}

#[inline(never)]
fn resolved_limit_mw(limit_mw: u32, default_mw: u32) -> u32 {
    if limit_mw == 0 {
        default_mw
    } else {
        limit_mw
    }
}

/// Architecture-aware `0x2080a61d` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET`).
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_get_for_limits(
    limits: PwrLimits,
    limit_mw: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    put(params, 4, resolved_limit_mw(limit_mw, limits.default_mw));
    status::OK
}

/// 0x2080a61d `_nv058596rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET`,
/// 12 bytes): returns the active arbitrated input limit in mW.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_get_mw(limit_mw: u32, params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_arb_input_get_for_limits(GV100_PWR_LIMITS, limit_mw, params)
}

/// 0x2080a61d with default 300,000 mW limit.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_get(params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_arb_input_get_mw(PMGR_PWR_LIMIT_DEFAULT_MW, params)
}

/// Architecture-aware `0x2080a61f` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET`).
#[inline(never)]
pub fn pmgr_pwr_policy_limit_get_for_limits(
    limits: PwrLimits,
    limit_mw: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    put(params, 4, resolved_limit_mw(limit_mw, limits.default_mw));
    status::OK
}

/// 0x2080a61f `_nv058598rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET`,
/// 8 bytes): returns the active power policy limit in mW.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_get_mw(limit_mw: u32, params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_get_for_limits(GV100_PWR_LIMITS, limit_mw, params)
}

/// 0x2080a61f with default 300,000 mW limit.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_get(params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_get_mw(PMGR_PWR_LIMIT_DEFAULT_MW, params)
}

/// Architecture-aware `0x2080a61a` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_CONTROL`).
#[inline(never)]
pub fn pmgr_pwr_policy_control_for_limits(
    limits: PwrLimits,
    limit_mw: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 4432 {
        return status::INVALID_PARAM_STRUCT;
    }
    let mask = get(params, 0x10);
    zero_slice(params);
    put(params, 0x0c, 0xff);
    put(params, 0x10, if mask != 0 { mask } else { 0x10 });
    put(params, 0x204, 0x3);
    put(
        params,
        0x208,
        resolved_limit_mw(limit_mw, limits.default_mw),
    );
    status::OK
}

/// 0x2080a61a `_nv058592rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_CONTROL`, 4432 bytes).
#[inline(never)]
pub fn pmgr_pwr_policy_control_mw(limit_mw: u32, params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_control_for_limits(GV100_PWR_LIMITS, limit_mw, params)
}

/// 0x2080a61a with default 300,000 mW limit.
#[inline(never)]
pub fn pmgr_pwr_policy_control(params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_control_mw(PMGR_PWR_LIMIT_DEFAULT_MW, params)
}

/// 0x2080a0a7 `_nv058503rm` (`NV2080_CTRL_CMD_PERF_PSTATES_GET_INFO`, 14988 bytes):
/// GV100-SXM2-32GB P0 clock ranges (Graphics max 1530 MHz, Memory 877 MHz, Video 1372 MHz).
#[inline(never)]
pub fn perf_pstates_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 14988 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 72] = [
        (0x000, 0x4),
        (0x004, 0x8),
        (0x008, 0x30),
        (0x588, 0x3),
        (0x58c, 0x1),
        (0x590, 0x480),
        (0x594, 0x3_ff00),
        (0x598, 0xffff_0000),
        (0x59c, 0x5),
        (0x5a0, 0x2_0f58), // GPCCLK min 135 MHz
        (0x5a4, 0x2_0f58),
        (0x5a8, 0x17_5890), // GPCCLK max 1530 MHz
        (0x5ac, 0x17_5890),
        (0x5b0, 0x8_77f8),
        (0x5b4, 0x8_77f8),
        (0x5b8, 0x6),
        (0x5bc, 0x8_77f8),
        (0x5c0, 0x8_77f8),
        (0x5c4, 0x16_1458),
        (0x5c8, 0x16_1458),
        (0x5cc, 0x8_77f8),
        (0x5d0, 0x8_77f8),
        (0x5d4, 0x5),
        (0x5d8, 0xd_61c8), // MCLK 877 MHz
        (0x5dc, 0xd_61c8),
        (0x5e0, 0xd_61c8),
        (0x5e4, 0xd_61c8),
        (0x5e8, 0xd_61c8),
        (0x5ec, 0xd_61c8),
        (0x5f0, 0x6),
        (0x5f4, 0x8_77f8),
        (0x5f8, 0x8_77f8),
        (0x5fc, 0x15_9f28),
        (0x600, 0x15_9f28),
        (0x604, 0x8_77f8),
        (0x608, 0x8_77f8),
        (0x60c, 0x6),
        (0x610, 0x8_3d60),
        (0x614, 0x8_3d60),
        (0x618, 0x8_3d60),
        (0x61c, 0x8_3d60),
        (0x620, 0x8_3d60),
        (0x624, 0x8_3d60),
        (0x628, 0x6),
        (0x62c, 0x8_77f8),
        (0x630, 0x8_77f8),
        (0x634, 0x14_ef60), // NVDCLK / Video max 1372 MHz
        (0x638, 0x14_ef60),
        (0x63c, 0x8_77f8),
        (0x640, 0x8_77f8),
        (0x644, 0x3),
        (0x648, 0x8_3d60),
        (0x64c, 0x8_3d60),
        (0x650, 0x8_3d60),
        (0x654, 0x8_3d60),
        (0x658, 0x8_3d60),
        (0x65c, 0x8_3d60),
        (0x660, 0x5),
        (0x664, 0xc_5c10),
        (0x668, 0xc_5c10),
        (0x66c, 0xc_5c10),
        (0x670, 0xc_5c10),
        (0x674, 0xc_5c10),
        (0x678, 0xc_5c10),
        (0x67c, 0x3),
        (0x680, 0x3),
        (0x684, 0x3),
        (0x688, 0x3),
        (0x68c, 0x3),
        (0x690, 0x3),
        (0x694, 0x3),
        (0x698, 0x3),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080a0a8 `_nv058504rm` (`NV2080_CTRL_CMD_PERF_PSTATES_GET_STATUS`, 19724 bytes).
#[inline(never)]
pub fn perf_pstates_status(params: &mut [u8]) -> NvStatus {
    if params.len() < 19724 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 67] = [
        (0x000, 0x4),
        (0x004, 0x8),
        (0x008, 0x30),
        (0x744, 0x303),
        (0x74c, 0x5),
        (0x750, 0x2_0f58),
        (0x754, 0x2_0f58),
        (0x758, 0x17_5890), // 1530 MHz
        (0x75c, 0x17_5890),
        (0x760, 0x8_77f8),
        (0x764, 0x8_77f8),
        (0x768, 0x6),
        (0x76c, 0x8_77f8),
        (0x770, 0x8_77f8),
        (0x774, 0x16_1458),
        (0x778, 0x16_1458),
        (0x77c, 0x8_77f8),
        (0x780, 0x8_77f8),
        (0x784, 0x5),
        (0x788, 0xd_61c8), // 877 MHz
        (0x78c, 0xd_61c8),
        (0x790, 0xd_61c8),
        (0x794, 0xd_61c8),
        (0x798, 0xd_61c8),
        (0x79c, 0xd_61c8),
        (0x7a0, 0x6),
        (0x7a4, 0x8_77f8),
        (0x7a8, 0x8_77f8),
        (0x7ac, 0x15_9f28),
        (0x7b0, 0x15_9f28),
        (0x7b4, 0x8_77f8),
        (0x7b8, 0x8_77f8),
        (0x7bc, 0x6),
        (0x7c0, 0x8_3d60),
        (0x7c4, 0x8_3d60),
        (0x7c8, 0x8_3d60),
        (0x7cc, 0x8_3d60),
        (0x7d0, 0x8_3d60),
        (0x7d4, 0x8_3d60),
        (0x7d8, 0x6),
        (0x7dc, 0x8_77f8),
        (0x7e0, 0x8_77f8),
        (0x7e4, 0x14_ef60), // 1372 MHz
        (0x7e8, 0x14_ef60),
        (0x7ec, 0x8_77f8),
        (0x7f0, 0x8_77f8),
        (0x7f4, 0x3),
        (0x7f8, 0x8_3d60),
        (0x800, 0x8_3d60),
        (0x808, 0x8_3d60),
        (0x810, 0x5),
        (0x814, 0xc_5c10),
        (0x818, 0xc_5c10),
        (0x81c, 0xc_5c10),
        (0x820, 0xc_5c10),
        (0x824, 0xc_5c10),
        (0x828, 0xc_5c10),
        (0x82c, 0x3),
        (0x830, 0x3),
        (0x838, 0x3),
        (0x840, 0x3),
        (0x848, 0x3),
        (0x00c, 0x0),
        (0x010, 0x0),
        (0x014, 0x0),
        (0x018, 0x0),
        (0x01c, 0x0),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// MCLK words of the P0 entry in [`perf_pstates_info`] (all 877 MHz in the GV100 table).
pub const PSTATES_INFO_MCLK_WORDS: [usize; 6] = [0x5d8, 0x5dc, 0x5e0, 0x5e4, 0x5e8, 0x5ec];
/// MCLK words of the P0 entry in [`perf_pstates_status`] (all 877 MHz in the GV100 table).
pub const PSTATES_STATUS_MCLK_WORDS: [usize; 6] = [0x788, 0x78c, 0x790, 0x794, 0x798, 0x79c];

/// `0x2080a0a7` with the P0 memory clock replaced by `mclk_khz` when given. GP100 has one
/// memory clock (the HBM2 PLL, no memory P-states), so its P0 min/max/nominal are the live
/// clock; 0 when the PLL has not been read. `None` keeps the GV100 table.
#[inline(never)]
pub fn perf_pstates_info_with_mclk(mclk_khz: Option<u32>, params: &mut [u8]) -> NvStatus {
    let st = perf_pstates_info(params);
    if let (status::OK, Some(khz)) = (st, mclk_khz) {
        for off in PSTATES_INFO_MCLK_WORDS {
            put(params, off, khz);
        }
    }
    st
}

/// `0x2080a0a8` with the P0 memory clock replaced by `mclk_khz` when given (see
/// [`perf_pstates_info_with_mclk`]).
#[inline(never)]
pub fn perf_pstates_status_with_mclk(mclk_khz: Option<u32>, params: &mut [u8]) -> NvStatus {
    let st = perf_pstates_status(params);
    if let (status::OK, Some(khz)) = (st, mclk_khz) {
        for off in PSTATES_STATUS_MCLK_WORDS {
            put(params, off, khz);
        }
    }
    st
}

/// GPC max words of the P0 entry in [`perf_pstates_info`] (1530 MHz in the GV100 table).
pub const PSTATES_INFO_GPC_MAX_WORDS: [usize; 2] = [0x5a8, 0x5ac];
/// Video (NVDCLK) max words of the P0 entry in [`perf_pstates_info`] (1372 MHz, GV100).
pub const PSTATES_INFO_VIDEO_MAX_WORDS: [usize; 2] = [0x634, 0x638];
/// GPC max words of the P0 entry in [`perf_pstates_status`].
pub const PSTATES_STATUS_GPC_MAX_WORDS: [usize; 2] = [0x758, 0x75c];
/// Video max words of the P0 entry in [`perf_pstates_status`].
pub const PSTATES_STATUS_VIDEO_MAX_WORDS: [usize; 2] = [0x7e4, 0x7e8];

/// The GP100 P0 maxima from the VBIOS P-state table, in kHz; `None` while unread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gp100MaxClocks {
    /// Domain [`GP100_GPC_DOMAIN`]: "Max Clocks" Graphics and SM.
    pub gpc_khz: Option<u32>,
    /// Domain [`GP100_VIDEO_DOMAIN`]: "Max Clocks" Video.
    pub video_khz: Option<u32>,
}

/// GP100 P-state words over the GV100 table: the live memory clock (see
/// [`perf_pstates_info_with_mclk`]) and the GPC and video maxima from the VBIOS
/// ([`Gp100MaxClocks`]). A maximum that could not be read is 0, never GV100's 1530/1372 MHz.
fn gp100_pstate_words(
    params: &mut [u8],
    max: Gp100MaxClocks,
    gpc_words: [usize; 2],
    video_words: [usize; 2],
) {
    for off in gpc_words {
        put(params, off, max.gpc_khz.unwrap_or(0));
    }
    for off in video_words {
        put(params, off, max.video_khz.unwrap_or(0));
    }
}

/// `0x2080a0a7` on GP100 (see [`gp100_pstate_words`]).
#[inline(never)]
pub fn perf_pstates_info_gp100(mclk_khz: u32, max: Gp100MaxClocks, params: &mut [u8]) -> NvStatus {
    let st = perf_pstates_info_with_mclk(Some(mclk_khz), params);
    if st == status::OK {
        gp100_pstate_words(
            params,
            max,
            PSTATES_INFO_GPC_MAX_WORDS,
            PSTATES_INFO_VIDEO_MAX_WORDS,
        );
    }
    st
}

/// `0x2080a0a8` on GP100 (see [`gp100_pstate_words`]).
#[inline(never)]
pub fn perf_pstates_status_gp100(
    mclk_khz: u32,
    max: Gp100MaxClocks,
    params: &mut [u8],
) -> NvStatus {
    let st = perf_pstates_status_with_mclk(Some(mclk_khz), params);
    if st == status::OK {
        gp100_pstate_words(
            params,
            max,
            PSTATES_STATUS_GPC_MAX_WORDS,
            PSTATES_STATUS_VIDEO_MAX_WORDS,
        );
    }
    st
}

/// 0x20809019 `_nv057530rm` (`NV2080_CTRL_CMD_CLK_CLK_DOMAINS_GET_INFO`, 10800 bytes).
#[inline(never)]
pub fn clk_domains_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 10800 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 67] = [
        (0x000, 0xff),
        (0x004, 0x3ff),
        (0x008, 0x331),
        (0x00c, 0x38_007f),
        (0x010, 0x3c_0037),
        (0x014, 0x38_0037),
        (0x018, 0x85),
        (0x01c, 0x5),
        (0x024, 0x3e8),
        (0x028, 0xffff_0000),
        (0x030, 0x1_0505),
        (0x034, 0x1),
        (0x038, 0x3f),
        (0x03c, 0x1),
        (0x048, 0x1),
        (0x04c, 0x404),
        (0x060, 0x101),
        (0x068, 0x2a),
        (0x180, 0x1_0606),
        (0x184, 0x2),
        (0x18c, 0xffff_ffff),
        (0x190, 0xff00),
        (0x198, 0x1),
        (0x19c, 0x808),
        (0x1b0, 0x202),
        (0x2d0, 0x505),
        (0x2d4, 0x10),
        (0x2dc, 0x4),
        (0x2e0, 0x100),
        (0x2e8, 0x1),
        (0x2ec, 0x303),
        (0x300, 0xff03),
        (0x420, 0x1_0606),
        (0x424, 0x4),
        (0x42c, 0xffff_ffff),
        (0x430, 0xff00),
        (0x438, 0x1),
        (0x43c, 0x909),
        (0x450, 0x404),
        (0x570, 0x606),
        (0x574, 0x8),
        (0x57c, 0xffff_ffff),
        (0x580, 0xff00),
        (0x588, 0x1),
        (0x58c, 0x705),
        (0x5a0, 0xff05),
        (0x5a4, 0x700),
        (0x6c0, 0x1_0606),
        (0x6c4, 0x10_0000),
        (0x6cc, 0xffff_ffff),
        (0x6d0, 0xff00),
        (0x6d8, 0x1),
        (0x6dc, 0xa0a),
        (0x6f0, 0x606),
        (0x810, 0x303),
        (0x814, 0x8_0000),
        (0x81c, 0xffff_ffff),
        (0x820, 0x021c_ff00),
        (0x960, 0x505),
        (0x964, 0x40),
        (0x96c, 0xffff_ffff),
        (0x970, 0xff00),
        (0x978, 0x1),
        (0x97c, 0x200),
        (0x990, 0xff07),
        (0x998, 0x10),
        (0xab0, 0x303),
    ];
    apply_words(params, &WORDS);
    put(params, 0xab4, 0x20_0000);
    put(params, 0xabc, 0xffff_ffff);
    put(params, 0xac0, 0x3_ff00);
    put(params, 0xc00, 0x1_0303);
    put(params, 0xc04, 0x20);
    put(params, 0xc0c, 0xffff_ffff);
    put(params, 0xc10, 0xff00);
    status::OK
}

/// 0x2080a0a4 `_nv058555rm` (`NV2080_CTRL_CMD_PERF_VPSTATES_GET_INFO`, 67396 bytes):
/// GV100-SXM2-32GB VPStates (Applications Clocks 1290/877 MHz, Boost 1530 MHz).
#[inline(never)]
pub fn perf_vpstates_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 67396 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 34] = [
        (0x000, 0x3),
        (0x004, 0x3ff),
        (0x024, 0x30),
        (0x028, 0xa),
        (0x02c, 0xffff_ffff),
        (0x030, 0xffff_ffff),
        (0x034, 0xffff_ffff),
        (0x038, 0x0904_ffff),
        (0x03c, 0x0103_0002),
        (0x040, 0xffff_ffff),
        (0x044, 0xffff_ffff),
        // VPState 0: Rated TDP / Default Applications Clocks (1290 MHz / 877 MHz)
        (0x04c, 0x303),
        (0x050, 0x050a_0000),
        (0x054, 0x050a_050a),
        (0x058, 0x050a),
        (0x060, 0x036d_0000),
        (0x064, 0x036d_036d),
        (0x068, 0x036d),
        // VPState 1: Boost (1530 MHz)
        (0x154, 0x303),
        (0x158, 0x05fa_0000),
        (0x15c, 0x05fa_05fa),
        (0x160, 0x05fa),
        // VPState 2: Rated TDP copy (1290 MHz)
        (0x25c, 0x303),
        (0x260, 0x050a_0000),
        (0x264, 0x050a_050a),
        (0x268, 0x050a),
        // VPState 3: Max Customer Boost (1530 MHz)
        (0x364, 0x303),
        (0x368, 0x05fa_0000),
        (0x36c, 0x05fa_05fa),
        (0x370, 0x05fa),
        // VPState 4..9 markers
        (0x46c, 0x303),
        (0x574, 0x303),
        (0x67c, 0x303),
        (0x784, 0x303),
    ];
    apply_words(params, &WORDS);
    put(params, 0x88c, 0x303);
    put(params, 0x994, 0x303);
    status::OK
}

/// 0x2080a0a6 `_nv058554rm` (`NV2080_CTRL_CMD_PERF_VPSTATES_GET_CONTROL`, 34720 bytes).
#[inline(never)]
pub fn perf_vpstates_control(params: &mut [u8]) -> NvStatus {
    if params.len() < 34720 {
        return status::INVALID_PARAM_STRUCT;
    }
    let default_flag = get(params, 0x24);
    zero_slice(params);
    put(params, 0x00, if default_flag != 0 { 0xff } else { 0x3 });
    put(params, 0x04, 0x3ff);
    put(params, 0x24, default_flag);
    const WORDS: [(usize, u32); 20] = [
        // VPState 0: 1290 MHz / 877 MHz
        (0x028, 0x303),
        (0x02c, 0x050a_0000),
        (0x030, 0x050a),
        (0x034, 0x036d_0000),
        (0x038, 0x036d),
        // VPState 1: 1530 MHz
        (0x0b0, 0x303),
        (0x0b4, 0x05fa_0000),
        (0x0b8, 0x05fa),
        // VPState 2: 1290 MHz
        (0x138, 0x303),
        (0x13c, 0x050a_0000),
        (0x140, 0x050a),
        // VPState 3: 1530 MHz
        (0x1c0, 0x303),
        (0x1c4, 0x05fa_0000),
        (0x1c8, 0x05fa),
        (0x248, 0x303),
        (0x2d0, 0x303),
        (0x358, 0x303),
        (0x3e0, 0x303),
        (0x468, 0x303),
        (0x4f0, 0x303),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080a060 `_nv058420rm` (`NV2080_CTRL_CMD_PERF_GET_PSTATES20_DATA` /
/// boost clock info, 28 bytes).
#[inline(never)]
pub fn perf_pstates20_boost(params: &mut [u8]) -> NvStatus {
    if params.len() < 28 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 6] = [
        (0x00, 0x27),
        (0x04, 0x1),
        (0x08, 0x1_0e00),
        (0x0c, 0xa),
        (0x10, 0x38_0037),
        (0x18, 0x11),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// Extracts live GPU temperature in degrees C from a successful
/// `0x2080_0513` (`NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2`) reply.
pub fn parse_thermal_system_execute_v2_temp_c(params: &[u8]) -> Option<u32> {
    if params.len() < 1432 || get(params, 0) != 1 || get(params, 8) != 0x2c {
        return None;
    }
    let count = (get(params, 20) as usize).min(32);
    for i in 0..count {
        let base = 24 + 44 * i;
        if get(params, base) != 0 || get(params, base + 4) == 0 {
            continue;
        }
        let opcode = get(params, base + 8);
        let arg = get(params, base + 12);
        // 0x1500 = NV2080_CTRL_THERMAL_SYSTEM_GET_CURRENT_TEMP_OPCODE (arg 0 = GPU sensor).
        // Do not match 0x101 (GET_INFO_TARGET_TYPE) or 0x301 (GET_INFO_PROVIDER_TYPE).
        if opcode == 0x1500 && arg == 0 {
            let temp = get(params, base + 16);
            if (1..=150).contains(&temp) {
                return Some(temp);
            }
        }
    }
    None
}

/// Extracts `(event_id, temp_c)` from a successful
/// `0x2080_8546` (`NV2080_CTRL_CMD_THERMAL_GENERIC_CTRL` event threshold) reply.
pub fn parse_thermal_event_temp_c(params: &[u8]) -> Option<(u8, u32)> {
    if params.len() < 24 {
        return None;
    }
    let event_id = params[0];
    let temp_c = (get(params, 4) as i32) >> 8;
    if (1..=150).contains(&temp_c) {
        Some((event_id, temp_c as u32))
    } else {
        None
    }
}

/// Extracts `totalGpuPowermW` from a successful
/// `0x2080_a613` (`NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS`) reply.
pub fn parse_pmgr_pwr_monitor_mw(params: &[u8]) -> Option<u32> {
    if params.len() < 16 {
        return None;
    }
    let mw = get(params, 0x008);
    if (100..=1_500_000).contains(&mw) {
        Some(mw)
    } else {
        None
    }
}

/// Extracts the active power policy limit in mW from a successful
/// `0x2080_a61f` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET`) reply.
pub fn parse_pmgr_pwr_limit_mw(params: &[u8]) -> Option<u32> {
    if params.len() < 8 {
        return None;
    }
    let mw = get(params, 0x004);
    if (1_000..=1_500_000).contains(&mw) {
        Some(mw)
    } else {
        None
    }
}

/// Extracts `(gpc_khz, mclk_khz)` from a successful
/// `0x2080_9004` (`NV2080_CTRL_CMD_CLK_GET_INFO_V2`) reply.
pub fn parse_clk_info_v2_khz(params: &[u8]) -> (Option<u32>, Option<u32>) {
    if params.len() < 8 {
        return (None, None);
    }
    let count = (get(params, 4) as usize).min(31);
    if 8 + count * 48 > params.len() {
        return (None, None);
    }
    let mut gpc = None;
    let mut mclk = None;
    for i in 0..count {
        let base = 8 + i * 48;
        let dom = get(params, base + 4);
        let freq = get(params, base + 8);
        if freq == 0 {
            continue;
        }
        match dom {
            0x0000_0001 => gpc = Some(freq),
            0x0000_0010 => mclk = Some(freq),
            _ => {}
        }
    }
    (gpc, mclk)
}

/// Extracts `(gpu_util_pct, mem_util_pct)` from a successful
/// `0x2080_a097` (`NV2080_CTRL_CMD_PERF_GET_UTILIZATION_V2`) reply.
pub fn parse_perf_util_v2_pct(params: &[u8]) -> (Option<u32>, Option<u32>) {
    if params.len() < 1168 || get(params, 0x48c) == 0 {
        return (None, None);
    }
    let num_domains = (get(params, 0) as usize).min(32);
    let mut gpu = None;
    let mut mem = None;
    for i in 0..num_domains {
        let dom = get(params, 4 + 16 * i);
        let pct = get(params, 8 + 16 * i).min(100);
        match dom {
            0x1 => gpu = Some(pct),
            0x10 => mem = Some(pct),
            _ => {}
        }
    }
    (gpu, mem)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    /// A PROM image with a BIT `P` v2 token whose +0x00 pointer leads to a P-state 5.x table
    /// with two records (levels 0 and 15, ten clocks each).
    fn gp100_pstate_prom(p0_gpc_max_mhz: u32) -> std::vec::Vec<u8> {
        let mut prom = std::vec![0u8; 0x1000];
        prom[0x100..0x106].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x108] = 12;
        prom[0x109] = 6;
        prom[0x10a] = 2;
        prom[0x10c..0x112].copy_from_slice(&[b'i', 2, 0x10, 0, 0x00, 0x02]);
        prom[0x112..0x118].copy_from_slice(&[b'P', 2, 0x9c, 0, 0x00, 0x03]);
        prom[0x300..0x304].copy_from_slice(&0x400u32.to_le_bytes());
        prom[0x400..0x40a].copy_from_slice(&[0x50, 10, 3, 2, 6, 10, 0, 15, 0, 0]);
        for (i, level) in [0u8, 15].into_iter().enumerate() {
            let at = 0x40a + i * 63;
            prom[at] = level;
            let max = if level == 15 { p0_gpc_max_mhz } else { 810 };
            prom[at + 3..at + 5].copy_from_slice(&810u16.to_le_bytes());
            prom[at + 5..at + 9].copy_from_slice(&(810 | (max << 14)).to_le_bytes());
        }
        prom
    }

    fn pstate_reader(prom: &[u8]) -> impl Fn(u64) -> u32 + '_ {
        |addr| {
            let at = (addr - 0x30_0000) as usize;
            prom.get(at..at + 4)
                .map_or(0xbadf_1100, |b| u32::from_le_bytes(b.try_into().unwrap()))
        }
    }

    #[test]
    fn gp100_gpc_max_is_half_the_p0_domain0_maximum() {
        let prom = gp100_pstate_prom(2657);
        assert_eq!(
            read_prom_gp100_gpc_max_khz(pstate_reader(&prom)),
            Some(1_328_500)
        );
        // The 'i' token is still found through the shared BIT lookup (it points at zeros).
        assert_eq!(read_prom_chip_sku(pstate_reader(&prom)), None);
        // Domain 4 (video) of the fixture's P0 record is blank; domain 10 does not exist.
        assert_eq!(
            read_prom_gp100_p0_max_khz(pstate_reader(&prom), GP100_VIDEO_DOMAIN),
            None
        );
        assert_eq!(read_prom_gp100_p0_max_khz(pstate_reader(&prom), 10), None);
        let mut video = prom.clone();
        let at = 0x40a + 63 + 3 + 6 * 4;
        video[at + 2..at + 6].copy_from_slice(&(1670 | (2657u32 << 14)).to_le_bytes());
        assert_eq!(
            read_prom_gp100_p0_max_khz(pstate_reader(&video), GP100_VIDEO_DOMAIN),
            Some(1_328_500)
        );
        // No P0 record, a wrong header, a zero maximum, or PRI errors: unknown.
        let mut no_p0 = prom.clone();
        no_p0[0x40a + 63] = 14;
        assert_eq!(read_prom_gp100_gpc_max_khz(pstate_reader(&no_p0)), None);
        let mut bad = prom.clone();
        bad[0x402] = 4;
        assert_eq!(read_prom_gp100_gpc_max_khz(pstate_reader(&bad)), None);
        assert_eq!(
            read_prom_gp100_gpc_max_khz(pstate_reader(&gp100_pstate_prom(0))),
            None
        );
        assert_eq!(read_prom_gp100_gpc_max_khz(|_| 0xbadf_1100), None);
    }

    #[test]
    fn read_prom_bios_version_parses_bit_biosdata() {
        let mut prom = [0u8; 0x300];
        // BIT header at 0x1b0 (matching live GV100 VBIOS 88.00.80.00.01).
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12; // header_size
        prom[0x1b9] = 6; // token_size
        prom[0x1ba] = 1; // token_entries
                         // Token 0 at 0x1bc: 'B' (0x42), ver=2, size=0x2c, ptr=0x023e
        prom[0x1bc..0x1c2].copy_from_slice(&[0x42, 0x02, 0x2c, 0x00, 0x3e, 0x02]);
        // BIOSDATA at 0x23e: bios_version = 0x8800_8000, oem_version = 0x01
        prom[0x23e..0x242].copy_from_slice(&0x8800_8000u32.to_le_bytes());
        prom[0x242] = 0x01;

        let got = read_prom_bios_version(|addr| {
            let off = (addr - 0x30_0000) as usize;
            if off + 4 <= prom.len() {
                u32::from_le_bytes([prom[off], prom[off + 1], prom[off + 2], prom[off + 3]])
            } else {
                0
            }
        });
        assert_eq!(got, Some((0x8800_8000, 0x01)));

        let mut params = [0u8; 16];
        params[0..4].copy_from_slice(&2u32.to_le_bytes());
        params[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut nested = [0u8; 16];
        nested[0..4].copy_from_slice(&0u32.to_le_bytes());
        nested[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            bios_info_v1_with_version(0x8800_8000, 0x01, &params, &mut nested),
            status::OK
        );
        assert_eq!(
            u32::from_le_bytes([nested[4], nested[5], nested[6], nested[7]]),
            0x8800_8000
        );
        assert_eq!(
            u32::from_le_bytes([nested[12], nested[13], nested[14], nested[15]]),
            0x01
        );
    }

    /// PROM with a BIT header at 0x1b0 holding one token `(id, version, size, ptr)` whose
    /// data starts at 0x400 with byte 0x43 = `flags`.
    fn prom_with_token(id: u8, version: u8, size: u16, flags: u8) -> [u8; 0x600] {
        let mut prom = [0u8; 0x600];
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = 6;
        prom[0x1ba] = 1;
        let s = size.to_le_bytes();
        prom[0x1bc..0x1c2].copy_from_slice(&[id, version, s[0], s[1], 0x00, 0x04]);
        prom[0x400 + 0x43] = flags;
        prom
    }

    fn prom_reader(prom: &[u8]) -> impl FnMut(u64) -> u32 + '_ {
        move |addr| {
            let off = (addr - 0x30_0000) as usize;
            if off + 4 <= prom.len() {
                u32::from_le_bytes([prom[off], prom[off + 1], prom[off + 2], prom[off + 3]])
            } else {
                0
            }
        }
    }

    /// `_nv037435rm`: `'i'` v2 with more than 0x43 data bytes sets the gate from byte 0x43;
    /// anything else leaves it unset.
    #[test]
    fn read_prom_vbios_ecc_capable_follows_bit_info_v2_byte_0x43() {
        let p = prom_with_token(b'i', 2, 0x44, 0xfe);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_token(b'i', 2, 0x8b, 0x01);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(true));
        let p = prom_with_token(b'i', 2, 0x43, 0x00);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
        let p = prom_with_token(b'i', 1, 0x8b, 0x00);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
        let p = prom_with_token(b'B', 2, 0x8b, 0x00);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
        assert_eq!(read_prom_vbios_ecc_capable(|_| 0), None);
    }

    /// PROM with a BIT header at 0x1b0 and `tok_sz`-byte token entries
    /// `(id, version, size, data pointer)`; byte 0x43 of the data at 0x400 is `0x01` and of
    /// the data at 0x500 is `0xfe`.
    fn prom_with_tokens(tok_sz: u8, tokens: &[(u8, u8, u16, u32)]) -> [u8; 0x600] {
        let mut prom = [0u8; 0x600];
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = tok_sz;
        prom[0x1ba] = tokens.len() as u8;
        let mut p = 0x1bc;
        for &(id, version, size, ptr) in tokens {
            let s = size.to_le_bytes();
            prom[p..p + 4].copy_from_slice(&[id, version, s[0], s[1]]);
            let ptr = ptr.to_le_bytes();
            let n = if tok_sz >= 8 { 4 } else { 2 };
            prom[p + 4..p + 4 + n].copy_from_slice(&ptr[..n]);
            p += usize::from(tok_sz);
        }
        prom[0x400 + 0x43] = 0x01;
        prom[0x500 + 0x43] = 0xfe;
        prom
    }

    /// 8-byte entries carry 32-bit pointers; an `'i'` token after other tokens is found;
    /// data that does not fit the 1 MiB PROM window is skipped.
    #[test]
    fn read_prom_vbios_ecc_capable_entry_layouts_and_bounds() {
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x500)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x400)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(true));
        let p = prom_with_tokens(
            6,
            &[
                (b'B', 2, 0x2c, 0x23e),
                (b'2', 1, 4, 0x300),
                (b'i', 2, 0x8b, 0x500),
            ],
        );
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x10_0000 - 0x43)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x10_0000 - 0x44)]);
        assert_eq!(
            read_prom_vbios_ecc_capable(|a| {
                if a == 0x30_0000 + 0x10_0000 - 4 {
                    0x0100_0000
                } else {
                    prom_reader(&p)(a)
                }
            }),
            Some(true)
        );
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x10_0000)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
    }

    /// `_nv037435rm` visits every token: +0x2c2 stays set once a v2 `'i'` token above 0x43
    /// bytes set it, +0x53c follows the last `'i'` token handled, version > 2 is skipped.
    #[test]
    fn read_prom_vbios_ecc_capable_follows_every_info_token() {
        let p = prom_with_tokens(6, &[(b'i', 2, 0x44, 0x400), (b'i', 2, 0x40, 0x400)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_tokens(6, &[(b'i', 2, 0x44, 0x400), (b'i', 1, 0x44, 0x400)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_tokens(6, &[(b'i', 2, 0x44, 0x500), (b'i', 2, 0x44, 0x400)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(true));
        let p = prom_with_tokens(6, &[(b'i', 2, 0x44, 0x400), (b'i', 3, 0x44, 0x500)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(true));
        let p = prom_with_tokens(6, &[(b'i', 2, 0x40, 0x400), (b'i', 3, 0x44, 0x500)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
    }

    #[test]
    fn gpu_oem_board_info_from_inforom_populates_live_obd_and_rejects_absent() {
        let mut params = [0xa5u8; 136];
        // Short buffer returns INVALID_PARAM_STRUCT.
        assert_eq!(
            gpu_oem_board_info_from_inforom(None, &mut params[..135]),
            status::INVALID_PARAM_STRUCT
        );
        // No InfoROM / no OBD returns NOT_SUPPORTED and zeroes params.
        assert_eq!(
            gpu_oem_board_info_from_inforom(None, &mut params),
            status::NOT_SUPPORTED
        );
        assert!(params.iter().all(|&b| b == 0));

        let mut ir = crate::gpu::inforom_spi::LiveInfoRom::empty();
        ir.valid = true;
        assert_eq!(
            gpu_oem_board_info_from_inforom(Some(&ir), &mut params),
            status::NOT_SUPPORTED
        );

        let mut obd = crate::gpu::vbios_devinit::InfoRomObd {
            header: crate::gpu::vbios_devinit::InfoRomObjectHeader {
                object_type: *b"OBD",
                version: 1,
                subversion: 1,
                size: 128,
                checksum: 0,
            },
            build_date: 0x2018_0615,
            marketing_name: [0; 24],
            serial_number: [0; 16],
            part_number: [0; 20],
        };
        obd.marketing_name[..10].copy_from_slice(b"Tesla V100");
        obd.serial_number[..13].copy_from_slice(b"0322718017841");
        obd.part_number[..15].copy_from_slice(b"699-2G503-0201-");
        ir.obd = Some(obd);

        assert_eq!(
            gpu_oem_board_info_from_inforom(Some(&ir), &mut params),
            status::OK
        );
        assert_eq!(
            u32::from_le_bytes([params[0], params[1], params[2], params[3]]),
            0x2018_0615
        );
        assert_eq!(&params[0x04..0x0e], b"Tesla V100");
        assert_eq!(&params[0x1c..0x29], b"0322718017841");
        assert_eq!(&params[0x44..0x53], b"699-2G503-0201-");
    }

    #[test]
    fn telemetry_parsers_extract_live_gsp_rm_fields() {
        // 0x2080_0513 thermal execute v2
        let mut therm = [0u8; 1432];
        put(&mut therm, 0, 1);
        put(&mut therm, 8, 0x2c);
        put(&mut therm, 20, 1);
        put(&mut therm, 24 + 8, 0x1500);
        put(&mut therm, 24 + 12, 0);
        assert_eq!(thermal_system_execute_v2(50, &mut therm), status::OK);
        assert_eq!(parse_thermal_system_execute_v2_temp_c(&therm), Some(50));

        // 0x101 (GET_INFO_TARGET_TYPE) and 0x301 (GET_INFO_PROVIDER_TYPE) must not be treated as temps.
        for (op, arg, val) in [(0x101u32, 1u32, 2u32), (0x301u32, 1u32, 4u32)] {
            let mut q = [0u8; 1432];
            put(&mut q, 0, 1);
            put(&mut q, 8, 0x2c);
            put(&mut q, 20, 1);
            put(&mut q, 24, 0);
            put(&mut q, 24 + 4, 1);
            put(&mut q, 24 + 8, op);
            put(&mut q, 24 + 12, arg);
            put(&mut q, 24 + 16, val);
            assert_eq!(parse_thermal_system_execute_v2_temp_c(&q), None);
        }

        // 0x2080_8546 thermal slowdown (0x0d = 97 C) and shutdown (0x16 = 100 C)
        let mut ev = [0u8; 24];
        ev[0] = 0x0d;
        put(&mut ev, 4, 97u32 << 8);
        assert_eq!(parse_thermal_event_temp_c(&ev), Some((0x0d, 97)));
        ev[0] = 0x16;
        put(&mut ev, 4, 100u32 << 8);
        assert_eq!(parse_thermal_event_temp_c(&ev), Some((0x16, 100)));

        // 0x2080_a613 power monitor (10.05 W = 10050 mW)
        let mut pwr = [0u8; 64];
        put(&mut pwr, 0x008, 10_050);
        assert_eq!(parse_pmgr_pwr_monitor_mw(&pwr), Some(10_050));

        // 0x2080_a61f power policy limit (35.00 W = 35000 mW)
        let mut lim = [0u8; 8];
        put(&mut lim, 4, 35_000);
        assert_eq!(parse_pmgr_pwr_limit_mw(&lim), Some(35_000));

        // 0x2080_9004 clock info v2 (GPC 1057 MHz, MCLK 5500 MHz)
        let mut clk = [0u8; 8 + 2 * 48];
        put(&mut clk, 4, 2);
        put(&mut clk, 8 + 4, 0x0000_0001);
        put(&mut clk, 8 + 8, 1_057_000);
        put(&mut clk, 8 + 48 + 4, 0x0000_0010);
        put(&mut clk, 8 + 48 + 8, 5_500_000);
        assert_eq!(
            parse_clk_info_v2_khz(&clk),
            (Some(1_057_000), Some(5_500_000))
        );

        // 0x2080_a097 utilization v2 (GPU 42%, MEM 17%)
        let mut util = [0u8; 1168];
        put(&mut util, 0, 2);
        put(&mut util, 4, 0x1);
        put(&mut util, 8, 42);
        put(&mut util, 20, 0x10);
        put(&mut util, 24, 17);
        put(&mut util, 0x48c, 1);
        assert_eq!(parse_perf_util_v2_pct(&util), (Some(42), Some(17)));

        // Invalid / short buffers return None.
        assert_eq!(parse_thermal_system_execute_v2_temp_c(&[0u8; 16]), None);
        assert_eq!(parse_thermal_event_temp_c(&[0u8; 8]), None);
        assert_eq!(parse_pmgr_pwr_monitor_mw(&[0u8; 8]), None);
        assert_eq!(parse_pmgr_pwr_limit_mw(&[0u8; 4]), None);
        assert_eq!(parse_clk_info_v2_khz(&[0u8; 4]), (None, None));
        assert_eq!(parse_perf_util_v2_pct(&[0u8; 32]), (None, None));
    }

    #[test]
    fn gv11b_power_limits_enforce_xavier_envelope() {
        let gv11b = pwr_limits_for_arch([0x150, 0xb, 0xa2]);
        assert_eq!(gv11b, GV11B_PWR_LIMITS);
        assert_eq!(pwr_limits_for_arch([0x140, 0, 0xa1]), GV100_PWR_LIMITS);

        let mut info = [0u8; 8620];
        assert_eq!(
            pmgr_pwr_policy_info_for_limits(gv11b, &mut info),
            status::OK
        );
        assert_eq!(get(&info, 0x03f0), 10_000);
        assert_eq!(get(&info, 0x03f4), 15_000);
        assert_eq!(get(&info, 0x03f8), 30_000);

        let mut slot = gv11b.default_mw;
        let mut req = [0u8; 12];
        put(&mut req, 4, 25_000);
        assert_eq!(
            pmgr_pwr_policy_limit_arb_input_set_for_limits(gv11b, &mut slot, &mut req),
            status::OK
        );
        assert_eq!(slot, 25_000);

        put(&mut req, 4, 5_000);
        assert_eq!(
            pmgr_pwr_policy_limit_arb_input_set_for_limits(gv11b, &mut slot, &mut req),
            status::INVALID_ARGUMENT
        );
        put(&mut req, 4, 40_000);
        assert_eq!(
            pmgr_pwr_policy_limit_arb_input_set_for_limits(gv11b, &mut slot, &mut req),
            status::INVALID_ARGUMENT
        );
        assert_eq!(slot, 25_000);

        put(&mut req, 4, 0xffff_ffff);
        assert_eq!(
            pmgr_pwr_policy_limit_arb_input_set_for_limits(gv11b, &mut slot, &mut req),
            status::OK
        );
        assert_eq!(slot, 15_000);
    }

    #[test]
    fn gp100_pstates_memory_clock_is_the_live_hbm2_clock() {
        let mut info = [0u8; 14988];
        assert_eq!(perf_pstates_info_with_mclk(None, &mut info), status::OK);
        assert_eq!(get(&info, 0x5d8), 877_000);
        assert_eq!(
            perf_pstates_info_with_mclk(Some(729_000), &mut info),
            status::OK
        );
        for off in PSTATES_INFO_MCLK_WORDS {
            assert_eq!(get(&info, off), 729_000);
        }
        // GPC words are untouched.
        assert_eq!(get(&info, 0x5a8), 1_530_000);

        let mut st = [0u8; 19724];
        assert_eq!(perf_pstates_status_with_mclk(None, &mut st), status::OK);
        assert_eq!(get(&st, 0x788), 877_000);
        assert_eq!(
            perf_pstates_status_with_mclk(Some(715_500), &mut st),
            status::OK
        );
        for off in PSTATES_STATUS_MCLK_WORDS {
            assert_eq!(get(&st, off), 715_500);
        }
        let mut short = [0u8; 8];
        assert_eq!(
            perf_pstates_info_with_mclk(Some(1), &mut short),
            status::INVALID_PARAM_STRUCT
        );
    }

    #[test]
    fn gp100_power_limits_are_the_p100_envelope() {
        let gp100 = pwr_limits_for_arch([0x130, 0, 0xa1]);
        assert_eq!(gp100, GP100_PWR_LIMITS);
        // GP107 and the other Pascal chips keep their envelope.
        assert_eq!(pwr_limits_for_arch([0x130, 7, 0xa1]), GV100_PWR_LIMITS);

        let mut info = [0u8; 8620];
        assert_eq!(
            pmgr_pwr_policy_info_for_limits(gp100, &mut info),
            status::OK
        );
        assert_eq!(get(&info, 0x03f0), 125_000);
        assert_eq!(get(&info, 0x03f4), 250_000);
        assert_eq!(get(&info, 0x03f8), 250_000);

        // nvidia-smi -pl 125 and -pl 200 are stored, -pl 124 and -pl 251 refused.
        let mut slot = gp100.default_mw;
        let mut req = [0u8; 12];
        for mw in [125_000, 200_000, 250_000] {
            put(&mut req, 4, mw);
            assert_eq!(
                pmgr_pwr_policy_limit_arb_input_set_for_limits(gp100, &mut slot, &mut req),
                status::OK
            );
            assert_eq!(slot, mw);
        }
        for mw in [124_000, 251_000, 300_000] {
            put(&mut req, 4, mw);
            assert_eq!(
                pmgr_pwr_policy_limit_arb_input_set_for_limits(gp100, &mut slot, &mut req),
                status::INVALID_ARGUMENT
            );
        }
        assert_eq!(slot, 250_000);
        let mut out = [0u8; 8];
        assert_eq!(
            pmgr_pwr_policy_limit_get_for_limits(gp100, 0, &mut out),
            status::OK
        );
        assert_eq!(get(&out, 4), 250_000);
        put(&mut req, 4, 0xffff_ffff);
        slot = 125_000;
        assert_eq!(
            pmgr_pwr_policy_limit_arb_input_set_for_limits(gp100, &mut slot, &mut req),
            status::OK
        );
        assert_eq!(slot, 250_000);
    }

    /// A synthetic PROM: BIT at 0x40 with a `B` token and an `i` v2 token whose data starts at
    /// 0x200; `info` is placed at 0x200.
    fn prom_with_bit_i(version: u8, size: u16, info: &[u8]) -> std::vec::Vec<u8> {
        let mut rom = std::vec![0u8; 0x1000];
        rom[0x40..0x46].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0]);
        rom[0x48] = 12;
        rom[0x49] = 6;
        rom[0x4a] = 2;
        rom[0x4c..0x52].copy_from_slice(&[b'B', 2, 0x10, 0, 0x00, 0x01]);
        rom[0x52..0x54].copy_from_slice(&[b'i', version]);
        rom[0x54..0x56].copy_from_slice(&size.to_le_bytes());
        rom[0x56..0x58].copy_from_slice(&0x200u16.to_le_bytes());
        rom[0x200..0x200 + info.len()].copy_from_slice(info);
        rom
    }

    // prom_reader: the shared helper above (from master's ECC-gate tests) serves these too.

    #[test]
    fn gp100_chip_sku_comes_from_bit_i_string() {
        let mut info = [0u8; 0x44];
        info[0x30..0x3c].copy_from_slice(b"1230X9990777");
        assert_eq!(chip_sku_from_bit_i(&info), Some(*b"123\0"));
        let rom = prom_with_bit_i(2, 0x44, &info);
        assert_eq!(read_prom_chip_sku(prom_reader(&rom)), Some(*b"123\0"));
        // Wrong token version, too short a token, a non-alphanumeric SKU, no BIT, PRI errors.
        let rom = prom_with_bit_i(1, 0x44, &info);
        assert_eq!(read_prom_chip_sku(prom_reader(&rom)), None);
        let rom = prom_with_bit_i(2, 0x30, &info);
        assert_eq!(read_prom_chip_sku(prom_reader(&rom)), None);
        let mut blank = info;
        blank[0x31] = 0;
        assert_eq!(chip_sku_from_bit_i(&blank), None);
        let rom = prom_with_bit_i(2, 0x44, &blank);
        assert_eq!(read_prom_chip_sku(prom_reader(&rom)), None);
        assert_eq!(chip_sku_from_bit_i(&info[..0x32]), None);
        let empty = std::vec![0u8; 0x1000];
        assert_eq!(read_prom_chip_sku(prom_reader(&empty)), None);
        assert_eq!(read_prom_chip_sku(|_| 0xbadf_1100), None);
    }

    #[test]
    fn gp100_chip_details_format_fields() {
        let mut params = [0xffu8; 16];
        assert_eq!(
            gpu_chip_details(0x15f8, *b"892\0", 0xa, 1, &mut params),
            status::OK
        );
        assert_eq!(get(&params, 0), 0x15f8);
        assert_eq!(&params[4..8], b"892\0");
        assert_eq!((get(&params, 8), get(&params, 12)), (0xa, 1));
        assert_eq!(
            gpu_chip_details(0x15f8, *b"892\0", 0xa, 1, &mut [0u8; 15]),
            status::INVALID_PARAM_STRUCT
        );
    }

    #[test]
    fn gv11b_power_limits_follow_dvfs_envelope() {
        use crate::gpu::gv11b_dvfs::{
            build_gv11b_hwmon_sample, max_gpcclk_for_power_mw, GV11B_GPCCLK_OPP_KHZ,
        };
        let l = GV11B_PWR_LIMITS;
        assert!(l.min_mw <= l.default_mw && l.default_mw <= l.max_mw);
        // The hwmon power cap and the RM policy envelope must agree at both ends.
        for mw in [l.min_mw, l.default_mw, l.max_mw] {
            let cap_uw = build_gv11b_hwmon_sample(None, None, None, mw).power_cap_uw;
            assert_eq!(cap_uw, u64::from(mw) * 1000);
            assert!(GV11B_GPCCLK_OPP_KHZ.contains(&max_gpcclk_for_power_mw(mw)));
        }
        // Only arch 0x150 / impl 0xb is GV11B; GV100 (0x140) and other impls are not.
        assert!(is_gv11b_arch([0x150, 0xb, 0]));
        assert!(!is_gv11b_arch([0x150, 0x0, 0]));
        assert!(!is_gv11b_arch([0x140, 0xb, 0]));
    }

    #[test]
    fn read_prom_vbios_p0_clocks_parses_pascal_p40_1080ti_and_volta_v100() {
        // Build a synthetic PCI ROM with a 0x1000-byte x86 image 0 + 0x0800-byte UEFI image 1
        // so BIT pointers > 0x1000 exercise the expansion-ROM delta shift (`_nv060069rm`).
        let build_rom = |clocks_hal: u8,
                         p0_gpc_nom: u16,
                         p0_gpc_max: u16,
                         p0_mclk: u16,
                         vp_base_gpc: Option<u16>,
                         vp_cuda_gpc: Option<u16>|
         -> [u8; 0x3000] {
            let mut rom = [0u8; 0x3000];
            // Image 0 at 0x0000: len = 0x1000 (8 * 512), code_type = 0x00, ind = 0x00
            rom[0] = 0x55;
            rom[1] = 0xaa;
            rom[0x18..0x1a].copy_from_slice(&0x0040u16.to_le_bytes());
            rom[0x40..0x44].copy_from_slice(b"PCIR");
            rom[0x50..0x52].copy_from_slice(&8u16.to_le_bytes());
            rom[0x54] = 0x00;
            rom[0x55] = 0x00;
            // Image 1 at 0x1000: len = 0x0800 (4 * 512), code_type = 0x03 (UEFI), ind = 0x80
            rom[0x1000] = 0x55;
            rom[0x1001] = 0xaa;
            rom[0x1018..0x101a].copy_from_slice(&0x0040u16.to_le_bytes());
            rom[0x1040..0x1044].copy_from_slice(b"PCIR");
            rom[0x1050..0x1052].copy_from_slice(&4u16.to_le_bytes());
            rom[0x1054] = 0x03;
            rom[0x1055] = 0x80;

            // BIT header at 0x100 with 2 tokens: 'C' (0x43) and 'P' (0x50)
            rom[0x100..0x106].copy_from_slice(b"\xff\xb8BIT\x00");
            rom[0x108] = 12; // hdr_sz
            rom[0x109] = 6; // tok_sz
            rom[0x10a] = 2; // tok_cnt
            let cksum = rom[0x100..0x10b]
                .iter()
                .fold(0u8, |acc, &b| acc.wrapping_add(b));
            rom[0x10b] = 0u8.wrapping_sub(cksum);
            // Token 0: 'C' v2, size 12, dptr 0x200
            rom[0x10c] = 0x43;
            rom[0x10d] = 2;
            rom[0x10e..0x110].copy_from_slice(&12u16.to_le_bytes());
            rom[0x110..0x112].copy_from_slice(&0x0200u16.to_le_bytes());
            // Token 1: 'P' v2, size 0x40, dptr 0x220
            rom[0x112] = 0x50;
            rom[0x113] = 2;
            rom[0x114..0x116].copy_from_slice(&0x0040u16.to_le_bytes());
            rom[0x116..0x118].copy_from_slice(&0x0220u16.to_le_bytes());

            // BIT 'C'[2] clocks_table_ptr = 0x0400 (inside image 0, unshifted)
            rom[0x208..0x20c].copy_from_slice(&0x0400u32.to_le_bytes());
            rom[0x400] = 0x10; // ver
            rom[0x401] = 7; // hsz
            rom[0x402] = 9; // esz
            rom[0x403] = 10; // ecnt
            rom[0x404] = clocks_hal;

            // BIT 'P'[+0x00] perf_table_ptr = 0x1200 (raw > 0x1000 -> actual 0x1200 + 0x0800 = 0x1a00)
            rom[0x220..0x224].copy_from_slice(&0x1200u32.to_le_bytes());
            let p5 = 0x1a00usize;
            rom[p5] = 0x50; // ver 5.0
            rom[p5 + 1] = 10; // hsz
            rom[p5 + 2] = 3; // bsz
            rom[p5 + 3] = 2; // bcnt (entry 0 = 0xff skipped, entry 1 = 0x0f P0)
            rom[p5 + 4] = 6; // csz
            rom[p5 + 5] = 10; // ccnt
            let stride = 3 + 6 * 10;
            rom[p5 + 10] = 0xff; // skipped entry
            let p0 = p5 + 10 + stride;
            rom[p0] = 0x0f; // P0
            let mclk_idx: usize = if clocks_hal <= 1 { 3 } else { 2 };
            // clk[0] = GPC
            let gpc_off = p0 + 3;
            rom[gpc_off..gpc_off + 2].copy_from_slice(&p0_gpc_nom.to_le_bytes());
            let gpc_d1 = (u32::from(p0_gpc_max) << 14) | u32::from(p0_gpc_nom);
            rom[gpc_off + 2..gpc_off + 6].copy_from_slice(&gpc_d1.to_le_bytes());
            // clk[mclk_idx] = MCLK
            let mclk_off = p0 + 3 + mclk_idx * 6;
            rom[mclk_off..mclk_off + 2].copy_from_slice(&p0_mclk.to_le_bytes());
            let mclk_d1 = (u32::from(p0_mclk) << 14) | u32::from(p0_mclk);
            rom[mclk_off + 2..mclk_off + 6].copy_from_slice(&mclk_d1.to_le_bytes());

            // Optional VPSTATE 2.0 at raw 0x1400 -> actual 0x1c00
            if let (Some(base), Some(cuda)) = (vp_base_gpc, vp_cuda_gpc) {
                rom[0x220 + 0x38..0x220 + 0x3c].copy_from_slice(&0x1400u32.to_le_bytes());
                let vp = 0x1c00usize;
                rom[vp] = 0x20; // ver 2.0
                rom[vp + 1] = 18; // hsz
                rom[vp + 2] = 1; // bsz
                rom[vp + 3] = 10; // ccnt
                rom[vp + 4] = 4; // csz
                rom[vp + 5] = 2; // bcnt
                rom[vp + 6] = 0; // RATED_TDP -> vp[0]
                rom[vp + 7] = 1; // TURBO_BOOST -> vp[1]
                rom[vp + 8] = 0; // BOOST -> vp[0]
                rom[vp + 11] = 1; // CUDA_MAX -> vp[1]
                let vstride = 1 + 4 * 10;
                rom[vp + 18] = 15;
                rom[vp + 18 + 1..vp + 18 + 5].copy_from_slice(&u32::from(base).to_le_bytes());
                rom[vp + 18 + vstride] = 15;
                rom[vp + 18 + vstride + 1..vp + 18 + vstride + 5]
                    .copy_from_slice(&u32::from(cuda).to_le_bytes());
            }
            rom
        };

        let read_rom = |rom: &[u8]| {
            read_prom_vbios_p0_clocks(|addr| {
                let off = (addr - PROM_BASE) as usize;
                if off + 4 <= rom.len() {
                    u32::from_le_bytes(rom[off..off + 4].try_into().unwrap())
                } else {
                    0xffff_ffff
                }
            })
        };

        // 1. Tesla P40 (GP102, clocksHAL=1 -> GPC2CLK/2, MCLK at clk[3]): 3062/2=1531 MHz, 3615 MHz MCLK.
        let p40 = build_rom(1, 2606, 3062, 3615, None, None);
        assert_eq!(
            read_rom(&p40),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_303_000,
                boost_gpc_khz: 1_531_000,
                cuda_max_gpc_khz: 1_531_000,
                p0_mclk_khz: 3_615_000,
            })
        );

        // 2. GTX 1080 Ti (GP102, clocksHAL=1, VPSTATE 2.0): Base 1480 MHz, BOOST 1480 MHz, CUDA_MAX 1607 MHz, P0 MCLK 5505 MHz.
        let ti = build_rom(1, 2960, 3164, 5505, Some(2960), Some(3214));
        assert_eq!(
            read_rom(&ti),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_480_000,
                boost_gpc_khz: 1_480_000,
                cuda_max_gpc_khz: 1_607_000,
                p0_mclk_khz: 5_505_000,
            })
        );

        // 3. Tesla V100 (GV100, clocksHAL=3 -> 1x GPCCLK, MCLK at clk[2]): Base 1290 MHz, BOOST 1290 MHz, CUDA_MAX 1530 MHz, MCLK 877 MHz.
        let v100 = build_rom(3, 555, 1530, 877, Some(1290), Some(1530));
        assert_eq!(
            read_rom(&v100),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_290_000,
                boost_gpc_khz: 1_290_000,
                cuda_max_gpc_khz: 1_530_000,
                p0_mclk_khz: 877_000,
            })
        );

        // 4. Corrupt BIT header checksum is rejected.
        let mut bad_cksum = v100;
        bad_cksum[0x10b] ^= 1;
        assert_eq!(read_rom(&bad_cksum), None);

        // 5. Maxwell P-state 4.0 (0x40) is rejected even when VPSTATE 2.0 is present.
        let mut maxwell_p4 = ti;
        maxwell_p4[0x1a00] = 0x40;
        assert_eq!(read_rom(&maxwell_p4), None);

        // 6. Empty / un-POSTed PROM safely returns None.
        assert_eq!(read_prom_vbios_p0_clocks(|_| 0xffff_ffff), None);
    }
    /// A compact synthetic PROM with the P104-100 address arithmetic: image 0 is 0x1000 bytes and
    /// a UEFI image 1 of 0x800 bytes follows it, so every `'C'`/`'P'` pointer that lies past image 0
    /// is shifted by 0x800 exactly as the real dumps are (`_nv060069rm`). The two parameter sets
    /// reproduce the two real dumps number for number (see the comment on this builder); a reader
    /// without the shift reads zeros and returns `None`.
    fn prom_with_relocated_pstate_table(
        clocks_hal: u8,
        gpc_nom: u16,
        gpc_max: u16,
        mclk: u16,
        vp_hsz: u8,
        vp_ccnt: u8,
        vp_rated: u8,
        vp_turbo: u8,
        vp_boost: u8,
        vp_cuda: u8,
        vp_entries: [u16; 4],
    ) -> [u8; 0x3000] {
        let mut rom = [0u8; 0x3000];
        // Image 0: length 0x1000, code type 0x00.
        rom[0] = 0x55;
        rom[1] = 0xaa;
        rom[0x18..0x1a].copy_from_slice(&0x0040u16.to_le_bytes());
        rom[0x40..0x44].copy_from_slice(b"PCIR");
        rom[0x50..0x52].copy_from_slice(&8u16.to_le_bytes());
        // Image 1 at 0x1000: length 0x0800, code type 0x03 (UEFI), last image.
        rom[0x1000] = 0x55;
        rom[0x1001] = 0xaa;
        rom[0x1018..0x101a].copy_from_slice(&0x0040u16.to_le_bytes());
        rom[0x1040..0x1044].copy_from_slice(b"PCIR");
        rom[0x1050..0x1052].copy_from_slice(&4u16.to_le_bytes());
        rom[0x1054] = 0x03;
        rom[0x1055] = 0x80;
        // BIT header at 0x100 with three tokens.
        rom[0x100..0x106].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        rom[0x108] = 12;
        rom[0x109] = 6;
        rom[0x10a] = 3;
        let cksum = rom[0x100..0x10b]
            .iter()
            .fold(0u8, |a, &b| a.wrapping_add(b));
        rom[0x10b] = 0u8.wrapping_sub(cksum);
        // 'i' v2, data at 0x2c0.
        rom[0x10c] = b'i';
        rom[0x10d] = 2;
        rom[0x10e..0x110].copy_from_slice(&0x10u16.to_le_bytes());
        rom[0x110..0x112].copy_from_slice(&0x02c0u16.to_le_bytes());
        // 'C' v2, data at 0x230; its clocks-table pointer 0x1900 is past image 0 -> 0x2100.
        rom[0x112] = 0x43;
        rom[0x113] = 2;
        rom[0x114..0x116].copy_from_slice(&12u16.to_le_bytes());
        rom[0x116..0x118].copy_from_slice(&0x0230u16.to_le_bytes());
        // 'P' v2, data at 0x220; the table pointer it holds (0x1e00) is past image 0 -> 0x2600.
        rom[0x118] = 0x50;
        rom[0x119] = 2;
        rom[0x11a..0x11c].copy_from_slice(&0x6cu16.to_le_bytes());
        rom[0x11c..0x11e].copy_from_slice(&0x0220u16.to_le_bytes());
        rom[0x238..0x23c].copy_from_slice(&0x1900u32.to_le_bytes());
        // Clock Domains table at its translated address 0x2100: ver 0x10, hsz 7, esz 5, ecnt 4.
        rom[0x2100] = 0x10;
        rom[0x2101] = 7;
        rom[0x2102] = 5;
        rom[0x2103] = 4;
        rom[0x2104] = clocks_hal;
        rom[0x220..0x224].copy_from_slice(&0x1e00u32.to_le_bytes());
        rom[0x258..0x25c].copy_from_slice(&0x1f00u32.to_le_bytes());
        // P-state 5.0 at 0x2600 (raw 0x1e00 + 0x800): ver 0x50, phsz 10, bsz 3, bcnt 1, csz 6,
        // ccnt 10; one P0 record (level 0x0f) whose clock 0 is the GPC and clock 2/3 the MCLK.
        let p5 = 0x2600usize;
        rom[p5] = 0x50;
        rom[p5 + 1] = 10;
        rom[p5 + 2] = 3;
        rom[p5 + 3] = 1;
        rom[p5 + 4] = 6;
        rom[p5 + 5] = 10;
        let p0 = p5 + 10;
        rom[p0] = 0x0f;
        // Every clock entry carries its nominal in the low 16 bits and its maximum in bits
        // [29:16]; the reader takes `nominal.max((word >> 14) & 0x3fff)`. The GPC entry and the
        // MCLK entry are both stated explicitly, so neither number is implied by a neighbour.
        let mclk_idx = if clocks_hal <= 1 { 3usize } else { 2 };
        for clock in 0..10usize {
            let (nominal, maximum) = if clock == mclk_idx {
                (mclk, mclk)
            } else {
                (gpc_nom, gpc_max)
            };
            let at = p0 + 3 + 6 * clock;
            rom[at..at + 2].copy_from_slice(&nominal.to_le_bytes());
            rom[at + 2..at + 6]
                .copy_from_slice(&(u32::from(maximum) << 14 | u32::from(nominal)).to_le_bytes());
        }
        // Virtual P-state 2.0 at 0x2700 (raw 0x1f00 + 0x800), with the real dumps' field sizes and
        // semantic indices; entries 0..3 come from `vp_entries`.
        let vp = 0x2700usize;
        rom[vp] = 0x20;
        rom[vp + 1] = vp_hsz;
        rom[vp + 2] = 1;
        rom[vp + 3] = vp_ccnt;
        rom[vp + 4] = 4;
        rom[vp + 5] = 4;
        rom[vp + 6] = vp_rated;
        rom[vp + 7] = vp_turbo;
        rom[vp + 8] = vp_boost;
        rom[vp + 11] = vp_cuda;
        let vstride = 1 + 4 * usize::from(vp_ccnt);
        for (entry, value) in vp_entries.iter().enumerate() {
            let at = vp + usize::from(vp_hsz) + entry * vstride;
            rom[at] = 0x0f;
            rom[at + 1..at + 5].copy_from_slice(&u32::from(*value).to_le_bytes());
        }
        rom
    }

    /// Task 3: our GP100 reader and the upstream per-board reader must translate the same
    /// pointers and agree on the numbers the real dumps give. Both tables of the fixture sit past
    /// image 0 (the P104-100 case): a reader without the `+0x800` shift reads zeros and returns
    /// `None`, which is what our reader did before this change.
    ///
    /// Real dumps (measured with these same readers): P100 base 1_189_500 / cuda_max 1_328_500 /
    /// MCLK 715_000; P104 base 1_607_000 / MCLK 5_005_000.
    #[test]
    fn prom_p0_readers_agree_on_relocated_tables() {
        let read_rom = |rom: &[u8]| {
            read_prom_vbios_p0_clocks(|addr| {
                let off = (addr - PROM_BASE) as usize;
                if off + 4 <= rom.len() {
                    u32::from_le_bytes(rom[off..off + 4].try_into().unwrap())
                } else {
                    0xffff_ffff
                }
            })
        };
        let read_ours = |rom: &[u8]| {
            read_prom_gp100_gpc_max_khz(|addr| {
                let off = (addr - PROM_BASE) as usize;
                if off + 4 <= rom.len() {
                    u32::from_le_bytes(rom[off..off + 4].try_into().unwrap())
                } else {
                    0xffff_ffff
                }
            })
        };

        // GP100 / Tesla P100: 2379 -> base 1189.5 MHz (the /2 GPC2CLK domain), CUDA_MAX 2657 ->
        // 1328.5 MHz, MCLK 715 MHz.
        let p100 = prom_with_relocated_pstate_table(
            1,
            2379,
            2657,
            715,
            16,
            10,
            0,
            2,
            1,
            3,
            [2379, 2379, 0, 2657],
        );
        assert_eq!(
            read_rom(&p100),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_189_500,
                boost_gpc_khz: 1_189_500,
                cuda_max_gpc_khz: 1_328_500,
                p0_mclk_khz: 715_000,
            })
        );
        assert_eq!(read_ours(&p100), Some(1_328_500));

        // GP104 / P104-100: GPC domain /2, base 1607 MHz (the 3214 of the VPSTATE entries),
        // MCLK 5005 MHz; CUDA_MAX has no usable entry, so the upstream reader keeps the base.
        let p104 = prom_with_relocated_pstate_table(
            2,
            1139,
            3822,
            5005,
            18,
            15,
            0,
            2,
            1,
            0xff,
            [3214, 3214, 3214, 0],
        );
        assert_eq!(
            read_rom(&p104),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_607_000,
                boost_gpc_khz: 1_607_000,
                cuda_max_gpc_khz: 1_607_000,
                p0_mclk_khz: 5_005_000,
            })
        );
        assert_eq!(read_ours(&p104), Some(1_911_000));
    }
}
