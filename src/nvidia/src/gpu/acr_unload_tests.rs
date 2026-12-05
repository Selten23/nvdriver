extern crate std;
use super::*;
use crate::gpu::{
    acr_load::tests::{firmware, model, numbers, status_of, Model},
    wpr_blob::tests::sha256,
};
use std::{boxed::Box, format, string::String, string::ToString, vec, vec::Vec};

impl Services for Model {
    fn power_slot_160(&mut self) -> Result<NvStatus, NvStatus> {
        let status = self.n("pg");
        self.trace.push(format!("pg:{status:x}"));
        Ok(NvStatus(status))
    }
    fn interrupt_service(&mut self) -> Result<(), NvStatus> {
        self.trace.push("is:0".to_string());
        Ok(())
    }
    fn memory_slot_f10(&mut self) -> Result<(), NvStatus> {
        self.trace.push("mf".to_string());
        Ok(())
    }
    fn vbios_slot_1b8(&mut self) -> Result<(), NvStatus> {
        self.trace.push("vb".to_string());
        Ok(())
    }
}

fn inputs_of(model: &Model) -> Inputs {
    let flag = |key: &str| model.n(key) != 0;
    Inputs {
        acr: AcrBytes {
            byte_37b: flag("a37b"),
            byte_37f: flag("a37f"),
            byte_390: flag("a390"),
            byte_391: flag("a391"),
            ..AcrBytes::GV100
        },
        gpu: GpuFlags {
            byte_915: flag("g915"),
            byte_917: flag("g917"),
            byte_918: flag("g918"),
            byte_919: false,
            byte_926: flag("g926"),
        },
        gpu_91d: flag("g91d"),
        gpu_69e4: model.n("g69e4"),
        gpu_22c0_1eb: flag("o1eb"),
        gpu_914: flag("g914"),
        gpu_252c: model.n("g252c"),
        gpu_97c: flag("g97c"),
        gpu_4de4: flag("g4de4"),
        gpu_e00: model.n("ge00") as u16,
        gpu_997: false,
        mc_present: flag("mc"),
        pmu_9a2: flag("p9a2"),
        pmu_state: model.n("ps"),
        gpu_1e70_108: flag("k108"),
        lpwr_234: flag("lp234"),
        memory_8ccf: flag("m8ccf"),
        vbios_2d8: flag("v2d8"),
        // The harness has a GPU+22c8 object without the +11d8 child.
        clock: clock_gating::Inputs {
            gpu_22c8: Some(clock_gating::Object22c8 {
                ptr_11c0: false,
                byte_269: false,
                byte_280: false,
                child_11d8: None,
            }),
            gpu_6d41: false,
        },
        // What the emulated stack held in the three reserved words and in
        // the two argument words of the boot descriptor.
        stale: [0, 0, 0x800, 0, 0],
        max_imem_words: 0x1_0000,
    }
}

/// The gate on the readings of transcript lines 37715 to 37722 (OBJACR
/// PreInitLocked reaches it at first open) and on those the traced Load left.
#[test]
fn gate_reads_region_1_as_the_transcript_shows() {
    let mut empty = model("g6=0 fail=", "100cd4=fffe02,3,8000000,8000001", "", &[]);
    assert!(!region_set(&mut empty, AcrBytes::GV100).unwrap());
    assert_eq!(
        empty.trace.join(" "),
        "g6:0 w:100cd4:2 r:100cd4:fffe02 w:100cd4:3 r:100cd4:3 w:100cd4:0 r:100cd4:8000000 \
         w:100cd4:1 r:100cd4:8000001"
    );
    let mut set = model(
        "g6=0 fail=",
        "100cd4=7fde802,7fdf403,80000c0,80000c1",
        "",
        &[],
    );
    assert!(region_set(&mut set, AcrBytes::GV100).unwrap());
    // OBJACR+37b set: no register access.
    let mut disabled = model("g6=0 fail=", "", "", &[]);
    let acr = AcrBytes {
        byte_37b: true,
        ..AcrBytes::GV100
    };
    assert!(!region_set(&mut disabled, acr).unwrap());
    assert!(disabled.trace.is_empty());
    assert_eq!(pmu().base, 0x10_a000);
    assert_eq!(DMA_WORDS + DMA_INDEX * 4, 0x10_ae10);
}

#[test]
#[ignore = "requires the original-instruction oracle and the GV100 firmware container"]
fn compare_original_acr_unload() {
    let oracle = std::fs::read_to_string(
        std::env::var_os("NV_RS_ACR_UNLOAD_ORACLE").expect("run the oracle harness first"),
    )
    .unwrap();
    let expected_image =
        std::fs::read(std::env::var_os("NV_RS_ACR_UNLOAD_IMAGE").expect("run the harness"))
            .unwrap();
    let firmware = firmware();
    let pack = Pack::parse(&firmware.bytes).unwrap();
    assert!(records_present(&pack));
    let mut workspace = Box::new(Workspace::new());
    let mut scratch = vec![0u8; scratch_bytes(&pack).unwrap()];
    let (mut rows, mut images) = (0, 0);
    for (number, line) in oracle.lines().enumerate() {
        let fields: Vec<&str> = line.split('|').collect();
        let context = format!("row {} {}", number + 1, fields[1]);
        assert_eq!(fields[0], "U", "{context}");
        // The constructor's read of the fuse word is not part of the row.
        let dma = numbers(
            fields[1]
                .split_whitespace()
                .find_map(|item| item.strip_prefix("dma="))
                .unwrap(),
            ',',
        );
        let mut model = model(fields[1], fields[2], fields[3], &dma);
        let fuse = model.n("fuse");
        model.reads.entry(0x10_ac08).or_insert_with(|| vec![fuse]);
        let inputs = inputs_of(&model);
        let (mut image, rest) = prepare(&mut model, &pack, &mut workspace, &mut scratch)
            .unwrap()
            .unwrap();
        assert_eq!(model.trace, [format!("r:10ac08:{fuse:x}")], "{context}");
        model.trace.clear();
        assert_eq!(image.upload_bytes(), 0x1800);
        let mut falcon = PmuFalcon {
            byte_3a7: model.n("f3a7") != 0,
            // What the PMU configuration leaves in the harness state.
            byte_3aa: true,
            byte_3af: model.n("f3af") != 0,
            byte_3bb: model.n("f3bb") != 0,
            ..PmuFalcon::default()
        };
        let mut pmu_state = PmuState::default();
        let mut acr_37d = false;
        let result = unload(
            &mut model,
            &pack,
            &mut workspace,
            &mut image,
            rest,
            &mut falcon,
            &mut pmu_state,
            &mut acr_37d,
            &inputs,
        );
        assert_eq!(model.trace.join(" "), fields[7], "{context}");
        assert_eq!(status_of(result), fields[4], "{context}");
        let uploaded = model
            .allocations
            .iter()
            .find(|allocation| allocation.address.is_some());
        let state: String = format!(
            "a37d={:x} a37f={:x} pf60={:x} p42f={:x} pf34={:x} pf38={:x} pf40=0 f3a7={:x} \
             f3aa={:x} f28c4=0 img={}",
            u8::from(acr_37d),
            u8::from(inputs.acr.byte_37f),
            pmu_state.word_f60,
            u8::from(pmu_state.byte_42f),
            u8::from(pmu_state.saved_mailbox.is_some()),
            pmu_state.saved_mailbox.unwrap_or(0),
            u8::from(falcon.byte_3a7),
            u8::from(falcon.byte_3aa),
            uploaded.map_or("-".to_string(), |allocation| sha256(&allocation.data))
        );
        assert_eq!(state, fields[5], "{context}");
        if let Some(allocation) = uploaded {
            if fuse == 0 && model.trace.iter().any(|token| token.starts_with("s:")) {
                assert_eq!(allocation.data, expected_image, "{context}");
                images += 1;
            }
        }
        rows += 1;
    }
    assert!(rows >= 171 && images >= 100, "{rows} rows, {images} images");
}

fn gp104_cold_pmu() -> Model {
    // Cold P4 inputs. The reset readbacks and the final halt are emulated.
    model(
        "fail= a37b=0 a37f=1 a390=0 a391=0 g252c=0 g4de4=0 g69e4=0 g914=0 g915=1 \
         g917=0 g918=0 g91d=0 g926=0 g97c=0 ge00=0 k108=0 lp234=1 m8ccf=0 mc=1 \
         o1eb=0 p9a2=0 pg=0 ps=0 v2d8=0",
        "10a040=300 80=8f 20c=206cd0cc 10a3c0=0,1,1,1,1,1,1,1,1,1,1,1,0 \
         1221fc=0 10a3c4=77 10a10c=80 10a04c=0 0=134000a1 10ae24=110 10a268=100 \
         2240c=0 10a108=400e0100 10a100=20,32",
        "",
        &[],
    )
}

#[test]
fn gp104_halt_checks_post_before_requesting_a_stop() {
    let mut io = gp104_cold_pmu();
    let inputs = inputs_of(&io);
    let state = PmuFalcon {
        byte_3b6: true,
        byte_3bb: true,
        ..PmuFalcon::default()
    };
    assert_eq!(halt(&mut io, &pmu(), &state, &inputs), Ok(NvStatus::OK));
    assert_eq!(io.trace, ["gs:1", "r:2240c:0", "gs:0"]);

    io.trace.clear();
    io.reads.insert(0x2240c, vec![2]);
    io.reads.insert(0x10a048, vec![0]);
    io.reads.insert(0x10a0a4, vec![0x200]);
    assert_eq!(halt(&mut io, &pmu(), &state, &inputs), Ok(NvStatus::OK));
    assert_eq!(
        io.trace,
        [
            "gs:1",
            "r:2240c:2",
            "pg:0",
            "ts:0:0",
            "r:10a048:0",
            "w:10a048:100",
            "w:10a0a4:2",
            "r:10a0a4:200",
            "gs:0"
        ]
    );
}

#[test]
#[ignore = "requires the stock 580.178.04 PMU loader and the captured P4 board PROM"]
fn gp104_devinit_launch_matches_original() {
    use crate::gpu::vbios_devinit;

    let board = std::fs::read(std::env::var_os("NV_RS_P4_PROM").unwrap()).unwrap();
    let image = vbios_devinit::parse_devinit_from_rom(&board).unwrap();
    let mut code = vec![0; vbios_devinit::MAX_DEVINIT_DMA_BYTES];
    let mut data = vec![0; vbios_devinit::MAX_DEVINIT_DMA_BYTES];
    let packed = vbios_devinit::pack_devinit_buffers(&board, &image, &mut code, &mut data).unwrap();
    let descriptor = vbios_devinit::build_pmu_bl_desc(&packed, 0x1_2345_6000, 0x2_3456_7000);
    let mut io = gp104_cold_pmu();
    let inputs = inputs_of(&io);
    let fw = std::fs::read(std::env::var_os("NV_RS_GP104_DEVINIT_FIRMWARE").unwrap()).unwrap();
    let pack = Pack::parse(&fw).unwrap();
    let mut workspace = Box::new(Workspace::new());
    let mut scratch = vec![0; loader_scratch_bytes(&pack).unwrap()];
    let mut falcon = PmuFalcon {
        byte_3b6: true,
        byte_3bb: true,
        ..PmuFalcon::default()
    };
    let mut pmu = PmuState::default();
    let status = launch(
        &mut io,
        &pack,
        &mut workspace,
        &mut scratch,
        &mut falcon,
        &mut pmu,
        &inputs,
        &descriptor,
        vbios_devinit::PMU_IMAGE_TYPE_DEVINIT,
    );
    assert_eq!(status, Ok(NvStatus::OK));
    assert_eq!(pmu.word_f60, 0xb);
    let registers: Vec<_> = io
        .trace
        .iter()
        .map(String::as_str)
        .filter(|entry| entry.starts_with("r:") || entry.starts_with("w:"))
        .collect();
    assert_eq!(registers.len(), 215);
    assert_eq!(
        sha256(registers.join(" ").as_bytes()),
        "ae77c6d78a06dbd57a6287a4475a6611499d28406a26ebae11ac96f2cbbcbb00"
    );
    for (mc_present, post, expected) in [
        (true, 2, NvStatus::OK),
        (true, 0, acr_load::GENERIC),
        (false, 2, NvStatus::NOT_SUPPORTED),
        (false, 0, acr_load::GENERIC),
    ] {
        let mut io = gp104_cold_pmu();
        io.reads.insert(0x1728, vec![0]);
        io.reads.insert(0x1724, vec![0x6800_e208]);
        io.reads.insert(0x1594, vec![0x7000_501b]);
        io.reads.insert(0x1598, vec![0x2208_1000]);
        io.reads.insert(0x10_a100, vec![0x20, 0x20, 0x32]);
        let post_reads = if mc_present {
            vec![0, post]
        } else {
            vec![post]
        };
        io.reads.insert(0x2_240c, post_reads);
        let inputs = Inputs {
            mc_present,
            ..inputs
        };
        let mut pmu = PmuState::default();
        let status = gp104_devinit_on_pmu(
            &mut io,
            &pack,
            &mut workspace,
            &mut scratch,
            &mut falcon,
            &mut pmu,
            &inputs,
            &descriptor,
        );
        assert_eq!(status, Ok(expected));
        assert_eq!(pmu.word_f60, NO_IMAGE);
        assert_eq!(io.trace.last(), Some(&format!("r:2240c:{post:x}")));
    }
}

/// A container with one record per `(descriptor, decoded size)` at payload
/// offsets that follow the record table. `flags = 0` keeps stored == decoded,
/// which is what `Pack::parse` checks for a container it accepts.
fn container(records: &[(u32, u32)]) -> Vec<u8> {
    let table_end = 48 + 64 * records.len();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"NVRSFW01");
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&(records.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&[0x5a; 32]);
    let mut payload = Vec::new();
    for (descriptor, decoded) in records {
        bytes.extend_from_slice(&descriptor.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes()); // bundle: selected directly
        bytes.extend_from_slice(&0u32.to_le_bytes()); // tag: selected directly
        bytes.extend_from_slice(&decoded.to_le_bytes());
        bytes.extend_from_slice(&decoded.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&((table_end + payload.len()) as u32).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes()); // record word at +28, unused here
        bytes.extend_from_slice(&[0u8; 32]); // stored sha256, not verified here
        payload.resize(payload.len() + *decoded as usize, 0x11);
    }
    bytes.extend_from_slice(&payload);
    bytes
}

/// The GP104 first-open Devinit selects the stock PMU boot loader by descriptor
/// (`0x114fb00` and `0x114fb18`, bundle `0x11432e0` of `_nv052066rm`). The
/// 12-record `gp10x` container staged for the P104-100 carries the SEC2 pair of
/// bundle `0x1143308` instead (`0x114fad0`, `0x114fae8`), so the Devinit cannot
/// run from it and has to be refused before the PMU is touched, not discovered
/// as a layout error inside the launcher.
#[test]
fn devinit_loader_presence_follows_the_stock_descriptors() {
    let stocked = container(&[(LOADER_HEADER, 0x18), (LOADER_CODE, 0x300)]);
    let pack = Pack::parse(&stocked).unwrap();
    assert!(devinit_loader_present(&pack));
    assert!(loader_scratch_bytes(&pack).is_ok());

    let sec2_only = container(&[(0x0114_fad0, 0x18), (0x0114_fae8, 0x300)]);
    let pack = Pack::parse(&sec2_only).unwrap();
    assert!(!devinit_loader_present(&pack));
    assert!(loader_scratch_bytes(&pack).is_err());
}
