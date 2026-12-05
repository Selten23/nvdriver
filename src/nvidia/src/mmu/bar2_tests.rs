use super::*;
#[test]
fn actual_format_factory_uses_present_family_and_configured_big_page() {
    for actual in [0, 65536, 131072, 4096] {
        let formats = Formats::initialize_selected(RuntimeVariant::PfMonolithic, actual).unwrap();
        for version in [0, 1, 2, 3, 4] {
            for requested in [0, 4096, 65536, 131072] {
                let selected = if requested != 0 {
                    requested
                } else if actual == 0 {
                    65536
                } else {
                    actual
                };
                let fmt = formats.get(version, requested);
                assert_eq!(
                    fmt.is_some(),
                    matches!(version, 0 | 2) && matches!(selected, 65536 | 131072)
                );
                if let Some(f) = fmt {
                    assert_eq!(f.big_page_size(), selected);
                    assert_eq!(f.version(), 2);
                    let levels = f.levels();
                    assert_eq!((levels[0].low, levels[0].high), (47, 48));
                    assert_eq!(levels[3].children, 2);
                    assert_eq!((levels[5].low, levels[5].high), (12, 20));
                    assert_eq!(levels[4].low, if selected == 65536 { 16 } else { 17 });
                }
            }
        }
    }
    assert!(Formats::initialize_selected(RuntimeVariant::Vf, 65536).is_err());
}
#[test]
fn full_board_demand_and_actual_windows_are_mandatory() {
    let format = Formats::initialize_selected(RuntimeVariant::PfMonolithic, 65536)
        .unwrap()
        .default_format()
        .unwrap();
    let demand = HiddenDemand::from_actual(8192, 4097, &[1024, 2048], 4096).unwrap();
    assert_eq!(demand.bytes(), 24576);
    let hidden = Window::new(0x2000000, 0x2006000).unwrap();
    let visible = Window::new(0, 0x2000000).unwrap();
    let plan = BoardPlan::from_actual(format, Some(visible), hidden, demand, 0).unwrap();
    assert_eq!(plan.va_limit(), 0x2005fff);
    assert_eq!(plan.demand().nonreplayable_bytes(), 8192);
    assert_eq!(
        BoardPlan::from_actual(format, Some(visible), hidden, demand, 7),
        Err(Error::ExistingLimit)
    );
    assert_eq!(
        BoardPlan::from_actual(
            format,
            Some(visible),
            Window::new(0x2000000, 0x2002000).unwrap(),
            demand,
            0
        ),
        Err(Error::Demand)
    );
    assert_eq!(
        BoardPlan::from_actual(
            format,
            Some(visible),
            Window::new(0x1000, 0x2000000).unwrap(),
            demand,
            0
        ),
        Err(Error::Window)
    );
    assert_eq!(
        HiddenDemand::from_actual(u32::MAX, 1, &[], 0),
        Err(Error::Overflow)
    );
    assert_eq!(
        HiddenDemand::from_actual(4096, 4096, &[u32::MAX], 1),
        Err(Error::Overflow)
    );
    assert_eq!(Window::new(0, 1u64 << 50), Err(Error::Window));
}
#[path = "bar2_vectors.rs"]
mod original;
#[test]
fn original_initialized_format_and_complete_bar2_instance_byte_vectors() {
    use crate::mmu::ramin::{self, Aperture, BaseFeatures, RootDescriptor, Target};
    for &(version, supported) in original::SUPPORT {
        assert_eq!(Formats::version_supported(version), supported);
    }
    for row in original::LEVELS {
        let formats =
            Formats::initialize_selected(RuntimeVariant::PfMonolithic, row.big_page).unwrap();
        assert_eq!(
            formats
                .default_format()
                .unwrap()
                .encode_levels(row.base)
                .unwrap(),
            row.bytes
        );
    }
    for &(actual, version, requested, expected) in original::GETTERS {
        let formats = Formats::initialize_selected(RuntimeVariant::PfMonolithic, actual).unwrap();
        assert_eq!(
            formats
                .get(version, requested)
                .map_or(0, Format::big_page_size),
            expected
        );
    }
    for row in original::INSTANCES {
        let aperture = match row.aperture {
            0 => Aperture::Video,
            2 => Aperture::SystemCoherent,
            3 => Aperture::SystemNoncoherent,
            _ => panic!("original aperture"),
        };
        let pdb = ramin::encode_pdb(
            Some(RootDescriptor {
                dma_address: row.address,
                aperture,
                volatile: row.volatile,
            }),
            Target::Base,
            false,
            BaseFeatures {
                version2: true,
                big_page_64k: row.big_page == 65536,
            },
        )
        .unwrap();
        let mut instance = [0u8; 528];
        pdb.apply_unpublished(&mut instance).unwrap();
        instance[520..528].copy_from_slice(&(row.limit | 4095).to_le_bytes());
        assert_eq!(&instance[512..528], &row.bytes);
    }
}
// The register/timeout trace fields are consumed by the actual kernel/C suite.
#[allow(dead_code)]
#[path = "bar2_bind_vectors.rs"]
mod original_bind;
#[test]
fn complete_original_bind_register_words_match_and_unsafe_truncation_is_rejected() {
    use crate::mmu::ramin::Aperture;
    for row in original_bind::VECTORS {
        let mode = if row.virtual_mode {
            BindMode::Virtual
        } else {
            BindMode::Physical
        };
        let aperture = match row.aperture {
            0 => Aperture::Video,
            2 => Aperture::SystemCoherent,
            3 => Aperture::SystemNoncoherent,
            _ => panic!("original target"),
        };
        assert_eq!(
            encode_bind(
                mode,
                Some(InstanceLocation {
                    address: row.address,
                    aperture
                })
            ),
            Ok(row.word)
        );
    }
    assert_eq!(
        encode_bind(BindMode::Virtual, None),
        Err(Error::InstanceAddress)
    );
    for address in [1, (1u64 << 40)] {
        assert_eq!(
            encode_bind(
                BindMode::Virtual,
                Some(InstanceLocation {
                    address,
                    aperture: Aperture::SystemCoherent
                })
            ),
            Err(Error::InstanceAddress)
        );
    }
    assert_eq!(encode_bind(BindMode::Physical, None), Ok(0x40000000));
}

#[test]
fn gv11b_sysmem_bar2_bind_enforces_coherent_40bit_dma_and_alignment() {
    assert_eq!(encode_gv11b_sysmem_bind(0x1_2345_0000), Ok(0xe012_3450));
    assert_eq!(
        encode_gv11b_sysmem_bind((1u64 << 40) - 4096),
        Ok(0xefff_ffff)
    );
    for invalid in [0u64, 1, 2048, 0x1_0000_0001, 1u64 << 40, u64::MAX - 4095] {
        assert_eq!(
            encode_gv11b_sysmem_bind(invalid),
            Err(Error::InstanceAddress)
        );
    }
}
