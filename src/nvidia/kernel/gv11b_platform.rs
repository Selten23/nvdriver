//! Stack-bounded `#![no_std]` kernel FFI helpers for Tegra194 `GV11B` firmware
//! validation and unified-sysmem BAR2 setup.
use core::slice;
use nv_rs_core::{gpu::gv11b_fw, mmu::bar2};

const EINVAL: i32 = -22;

fn valid_opt_out<T>(out: *mut T) -> bool {
    out.is_null() || out.is_aligned()
}

unsafe fn byte_slice<'a>(bytes: *const u8, len: usize) -> Option<&'a [u8]> {
    if bytes.is_null() || len == 0 || len > isize::MAX as usize {
        return None;
    }
    Some(unsafe { slice::from_raw_parts(bytes, len) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_validate_acr(
    bytes: *const u8,
    len: usize,
    out_data_offset: *mut u32,
    out_data_size: *mut u32,
) -> i32 {
    if !valid_opt_out(out_data_offset) || !valid_opt_out(out_data_size) {
        return EINVAL;
    }
    let Some(data) = (unsafe { byte_slice(bytes, len) }) else {
        return EINVAL;
    };
    let Ok(hdr) = gv11b_fw::parse_acr_header(data) else {
        return EINVAL;
    };
    if !out_data_offset.is_null() {
        unsafe { out_data_offset.write(hdr.data_offset) };
    }
    if !out_data_size.is_null() {
        unsafe { out_data_size.write(hdr.data_size) };
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_validate_falcon_desc(
    bytes: *const u8,
    len: usize,
    out_imem_offset: *mut u32,
    out_entry: *mut u32,
) -> i32 {
    if !valid_opt_out(out_imem_offset) || !valid_opt_out(out_entry) {
        return EINVAL;
    }
    let Some(data) = (unsafe { byte_slice(bytes, len) }) else {
        return EINVAL;
    };
    let Ok(desc) = gv11b_fw::parse_falcon_desc(data) else {
        return EINVAL;
    };
    if !out_imem_offset.is_null() {
        unsafe { out_imem_offset.write(desc.imem_offset) };
    }
    if !out_entry.is_null() {
        unsafe { out_entry.write(desc.entry_point) };
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_validate_pmu_desc(
    bytes: *const u8,
    len: usize,
    image_len: usize,
    out_image_size: *mut u32,
) -> i32 {
    if !valid_opt_out(out_image_size) {
        return EINVAL;
    }
    let Some(data) = (unsafe { byte_slice(bytes, len) }) else {
        return EINVAL;
    };
    let Ok(desc) = gv11b_fw::parse_pmu_desc(data) else {
        return EINVAL;
    };
    let Some(min_img) = desc.required_image_bytes() else {
        return EINVAL;
    };
    if image_len < min_img || (image_len & 3) != 0 {
        return EINVAL;
    }
    if !out_image_size.is_null() {
        unsafe { out_image_size.write(desc.image_size) };
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_validate_netlist(
    bytes: *const u8,
    len: usize,
    out_regions: *mut u32,
) -> i32 {
    if !valid_opt_out(out_regions) {
        return EINVAL;
    }
    let Some(data) = (unsafe { byte_slice(bytes, len) }) else {
        return EINVAL;
    };
    let Ok(net) = gv11b_fw::parse_netlist(data) else {
        return EINVAL;
    };
    if !out_regions.is_null() {
        unsafe { out_regions.write(net.region_count()) };
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_encode_bar2_bind(inst_dma: u64, out_reg: *mut u32) -> i32 {
    if out_reg.is_null() || !out_reg.is_aligned() {
        return EINVAL;
    }
    let Ok(reg) = bar2::encode_gv11b_sysmem_bind(inst_dma) else {
        return EINVAL;
    };
    unsafe { out_reg.write(reg) };
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr;

    fn put_u32(buf: &mut [u8], offset: usize, value: u32) {
        buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn ffi_validates_acr_falcon_pmu_netlist_and_bar2() {
        let mut acr = [0u8; 24832];
        for (i, w) in [0x10de, 1, 0x6100, 0x100, 0x200, 0x5f00]
            .into_iter()
            .enumerate()
        {
            put_u32(&mut acr, i * 4, w);
        }
        let mut off = 0u32;
        let mut sz = 0u32;
        unsafe {
            assert_eq!(
                nv_rs_gv11b_validate_acr(acr.as_ptr(), acr.len(), &mut off, &mut sz),
                0
            );
            assert_eq!(off, 0x200);
            assert_eq!(sz, 0x5f00);
            assert_eq!(
                nv_rs_gv11b_validate_acr(ptr::null(), 24832, &mut off, &mut sz),
                EINVAL
            );
        }

        let mut fecs = [0u8; gv11b_fw::FALCON_CTXSW_DESC_FILE_BYTES];
        put_u32(&mut fecs, 0x04, 0x100);
        put_u32(&mut fecs, 0x08, 0x7e00);
        put_u32(&mut fecs, 0x0c, 0x7e00);
        let mut imem = 0u32;
        let mut entry = 0u32;
        unsafe {
            assert_eq!(
                nv_rs_gv11b_validate_falcon_desc(fecs.as_ptr(), fecs.len(), &mut imem, &mut entry),
                0
            );
            assert_eq!(imem, 0x7e00);
            assert_eq!(entry, 0x7e00);
            assert_eq!(
                nv_rs_gv11b_validate_falcon_desc(fecs.as_ptr(), 16, &mut imem, &mut entry),
                EINVAL
            );
        }

        let mut desc = [0u8; gv11b_fw::PMU_UCODE_DESC_BYTES];
        put_u32(&mut desc, 0x00, 0x290);
        put_u32(&mut desc, 0x04, 0x400);
        put_u32(&mut desc, 0x54, 0x100);
        put_u32(&mut desc, 0x58, 0x5e00);
        put_u32(&mut desc, 0x5c, 0x5e00);
        put_u32(&mut desc, 0x64, 0x400);
        let mut img_sz = 0u32;
        unsafe {
            assert_eq!(
                nv_rs_gv11b_validate_pmu_desc(desc.as_ptr(), desc.len(), 0x400, &mut img_sz),
                0
            );
            assert_eq!(img_sz, 0x400);
            assert_eq!(
                nv_rs_gv11b_validate_pmu_desc(desc.as_ptr(), desc.len(), 0x3fc, &mut img_sz),
                EINVAL
            );
        }

        let mut net = [0u8; 24];
        put_u32(&mut net, 4, 1);
        put_u32(&mut net, 8, 1);
        put_u32(&mut net, 12, 4);
        put_u32(&mut net, 16, 20);
        let mut regions = 0u32;
        unsafe {
            assert_eq!(
                nv_rs_gv11b_validate_netlist(net.as_ptr(), net.len(), &mut regions),
                0
            );
            assert_eq!(regions, 1);
        }

        let mut reg = 0u32;
        let mut aligned = [0u32; 2];
        unsafe {
            let bad = aligned.as_mut_ptr().cast::<u8>().add(1).cast::<u32>();
            assert_eq!(nv_rs_gv11b_encode_bar2_bind(0x8000_0000, &mut reg), 0);
            assert_eq!(reg, 0xe008_0000);
            assert_eq!(nv_rs_gv11b_encode_bar2_bind(0, &mut reg), EINVAL);
            assert_eq!(nv_rs_gv11b_encode_bar2_bind(1u64 << 40, &mut reg), EINVAL);
            assert_eq!(nv_rs_gv11b_encode_bar2_bind(0x8000_0000, ptr::null_mut()), EINVAL);
            assert_eq!(nv_rs_gv11b_encode_bar2_bind(0x8000_0000, bad), EINVAL);
            assert_eq!(nv_rs_gv11b_validate_acr(acr.as_ptr(), acr.len(), &mut off, bad), EINVAL);
            assert_eq!(
                nv_rs_gv11b_validate_acr(acr.as_ptr(), (isize::MAX as usize) + 1, &mut off, &mut img_sz),
                EINVAL
            );
            assert_eq!(nv_rs_gv11b_validate_falcon_desc(fecs.as_ptr(), fecs.len(), bad, &mut entry), EINVAL);
            assert_eq!(nv_rs_gv11b_validate_pmu_desc(desc.as_ptr(), desc.len(), 0x400, bad), EINVAL);
            assert_eq!(nv_rs_gv11b_validate_netlist(net.as_ptr(), net.len(), bad), EINVAL);
        }
    }
}
