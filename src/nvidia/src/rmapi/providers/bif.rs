//! PCIe atomics capability words of the bus-interface object: OBJBIF (GPU+0x1e88) +0xbf0,
//! thirteen records of a byte and a word, eight bytes apart. 0x2080182a
//! (`_nv057446rm` -> `_nv057447rm`) copies them for the GPU itself (first parameter word
//! 0); any other first word is NOT_SUPPORTED, as is a GPU without OBJBIF and KernelBif or
//! whose bus type (GPU+0x200) is not 3.
//!
//! After the original's constructors every record is zero, and the capture of an
//! initialized V100 shows zero records too; no writer was searched for.
//!
//! The bus-type gate is [`gpu_atomics_on_bus`]: an integrated GPU off PCIe (GV11B on
//! Tegra194) gets NOT_SUPPORTED whatever bus-type value its GPU+0x200 holds, because only
//! the value 3 passes. Which value 580 stores there for a Tegra iGPU, and whether it
//! constructs OBJBIF/KernelBif at all, is not recorded here.
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

pub const ATOMICS_RECORDS: usize = 13;
pub const ATOMICS_PARAMS: usize = 112;
/// GPU+0x200 value that `_nv057446rm` accepts: PCI Express.
pub const BUS_TYPE_PCI_EXPRESS: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Atomics {
    pub records: [(u8, u32); ATOMICS_RECORDS],
}

impl Atomics {
    pub const fn new() -> Self {
        Self {
            records: [(0, 0); ATOMICS_RECORDS],
        }
    }
}

impl Default for Atomics {
    fn default() -> Self {
        Self::new()
    }
}

/// `_nv057447rm` on a PCIe GPU with both bus-interface objects.
pub fn supported_gpu_atomics(atomics: &Atomics, params: &mut [u8]) -> NvStatus {
    gpu_atomics_on_bus(BUS_TYPE_PCI_EXPRESS, atomics, params)
}

/// `_nv057446rm` -> `_nv057447rm` for a GPU with both bus-interface objects whose GPU+0x200
/// holds `bus_type`. The bus-type and first-word refusals return the same status and
/// write nothing, so their order is not observable.
pub fn gpu_atomics_on_bus(bus_type: u32, atomics: &Atomics, params: &mut [u8]) -> NvStatus {
    if params.len() < ATOMICS_PARAMS {
        return status::INVALID_ARGUMENT;
    }
    if bus_type != BUS_TYPE_PCI_EXPRESS || params[..4] != [0; 4] {
        return status::NOT_SUPPORTED;
    }
    for (index, (flag, word)) in atomics.records.iter().enumerate() {
        params[8 + 8 * index] = *flag;
        params[12 + 8 * index..16 + 8 * index].copy_from_slice(&word.to_le_bytes());
    }
    status::OK
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled() -> Atomics {
        let mut atomics = Atomics::new();
        atomics.records[0] = (1, 0x1234_5678);
        atomics
    }

    #[test]
    fn a_pcie_gpu_gets_its_records() {
        let mut params = [0u8; ATOMICS_PARAMS];
        assert_eq!(supported_gpu_atomics(&filled(), &mut params), status::OK);
        assert_eq!(params[8], 1);
        assert_eq!(params[12..16], 0x1234_5678u32.to_le_bytes());
    }

    #[test]
    fn a_gpu_off_pcie_is_refused_untouched() {
        let mut params = [0u8; ATOMICS_PARAMS];
        for bus_type in [0, 1, 2, 4, 8] {
            assert_eq!(
                gpu_atomics_on_bus(bus_type, &filled(), &mut params),
                status::NOT_SUPPORTED
            );
            assert_eq!(params, [0u8; ATOMICS_PARAMS]);
        }
    }

    #[test]
    fn a_short_buffer_is_an_invalid_argument_on_any_bus() {
        let mut params = [0u8; ATOMICS_PARAMS - 1];
        assert_eq!(
            gpu_atomics_on_bus(8, &filled(), &mut params),
            status::INVALID_ARGUMENT
        );
    }
}
