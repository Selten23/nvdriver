//! Tests for `gp100_clock_direct`: the pure decisions against the capture that produced them,
//! and a register model of this board's clock state for the apply/restore pair.

extern crate std;

use super::*;
use nv_rs_abi::NvStatus;

/// The board every capture in this module was taken on: `10de:15f8` rev a1.
const BOARD: Board = Board::P100;

/// A different P100 stepping, for the identity refusal.
const BOARD_OTHER_REVISION: Board = Board {
    device: BOARD_DEVICE_P100,
    revision: 0xa2,
};

/// A different board (P100-PCIE-12GB carries `0x15f7`).
const BOARD_OTHER_DEVICE: Board = Board {
    device: 0x15f7,
    revision: BOARD_REVISION_P100,
};

/// One register file standing in for the GPU, plus the failures it can be told to model: whether
/// the loops follow a write, whether the GPIO pins follow the line registers, and the three ways
/// a rail or a readback can lie (a pin that needs the trigger, a pin that never follows, a duty
/// write that is dropped, a DEBUG2 read that does not answer).
struct Model {
    regs: std::vec::Vec<(u32, u32)>,
    loop_follows: bool,
    pins_follow: bool,
    /// The pins follow the line registers only after `VID_TRIGGER`, as the hardware does when
    /// the update is latched.
    trigger_moves_pins: bool,
    /// A write to `CORE_PWM_DUTY` is accepted and dropped: the PWM rail does not move.
    stuck_duty: bool,
    /// Every DEBUG2 read returns the bus-error word instead of the loop's NDIV.
    debug2_bus_error: bool,
    writes: u32,
}

impl Model {
    fn new(initial: &[(u32, u32)]) -> Self {
        Self {
            regs: initial.to_vec(),
            loop_follows: true,
            pins_follow: true,
            trigger_moves_pins: false,
            stuck_duty: false,
            debug2_bus_error: false,
            writes: 0,
        }
    }

    fn raw(&self, offset: u32) -> u32 {
        for &(o, v) in &self.regs {
            if o == offset {
                return v;
            }
        }
        u32::MAX
    }

    fn put(&mut self, offset: u32, value: u32) {
        for (o, v) in self.regs.iter_mut() {
            if *o == offset {
                *v = value;
                return;
            }
        }
        self.regs.push((offset, value));
    }
}

impl RegisterIo for Model {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        if self.debug2_bus_error
            && DOMAINS
                .iter()
                .any(|domain| offset == domain.block + NAFLL_OFF_DEBUG2)
        {
            // The word a failed MMIO read returns: its NDIV field reads 255, which every
            // supported target would pass.
            return Ok(0xbadf_0000);
        }
        for domain in DOMAINS {
            if offset == domain.block + NAFLL_OFF_DEBUG2 {
                let ndiv = if self.loop_follows {
                    request_ndiv(self.raw(domain.block + NAFLL_OFF_SW_FREQ_REQ))
                } else {
                    domain.boot_ndiv
                };
                return Ok((ndiv as u32) << NAFLL_DEBUG2_NDIV_SHIFT);
            }
        }
        Ok(self.raw(offset))
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.writes += 1;
        if offset == CORE_PWM_DUTY && self.stuck_duty {
            // Accepted on the bus, never taken by the regulator.
            return Ok(());
        }
        // A write to a line register commands its OUT bit; the pin level (`LINE_IN`) is not the
        // word's to set, so a saved word written back does not carry the pin with it. Only the
        // pin-follow and trigger paths below move a pin, which is what makes a restore that
        // omits the trigger visible: the pin stays where it was.
        let value = if VID_LINES.contains(&offset) {
            (value & !LINE_IN) | (self.raw(offset) & LINE_IN)
        } else {
            value
        };
        self.put(offset, value);
        if offset == VID_TRIGGER && self.trigger_moves_pins {
            for &register in &VID_LINES {
                let word = self.raw(register);
                self.put(
                    register,
                    (word & !LINE_IN) | ((word & LINE_OUT) >> 12) << 14,
                );
            }
            return Ok(());
        }
        // A plain driven output drives its pin: the level register reflects OUT.
        if VID_LINES.contains(&offset) && self.pins_follow {
            if let Some(level) = vid_line_level(value) {
                let word = (value & !LINE_IN) | (level << 14);
                self.put(offset, word);
            }
        }
        Ok(())
    }
}

/// The boot state of this board's clock registers, exactly as the stock capture read them
/// (`regs-watch.jsonl`, the 405 MHz samples).
fn captured_boot_state() -> std::vec::Vec<(u32, u32)> {
    std::vec![
        (PMC_BOOT_0, BOOT0_GP100),
        (0x13_2a00, 0x0000_0001),
        (0x13_2a50, 0x0000_20f0),
        (0x13_2a58, 0x00f0_0204),
        (0x13_6400, 0x0000_0001),
        (0x13_6450, 0x0000_3df0),
        (0x13_6458, 0x00f0_03d4),
        (0x13_6e00, 0x0000_0001),
        (0x13_6e50, 0x0000_42f0),
        (0x13_6e58, 0x00f0_0424),
        (CORE_PWM_PERIOD, 0x0000_00a0),
        (CORE_PWM_DUTY, 0x0000_0042),
        (0xd610, 0x0000_7000),
        (0xd614, 0x0000_7000),
        (0xd618, 0x0000_7000),
        (0xd628, 0x0000_7000),
        (0xd62c, 0x0000_2000),
        (0xd638, 0x0000_2000),
        (0xd67c, 0x0000_7000),
    ]
}

/// The top point the stock driver reached on this board (`paired-samples.txt`: NDIV 106 at
/// 1328 MHz; the rails from the 105 point of `regs-watch.jsonl`).
fn captured_top_state() -> std::vec::Vec<(u32, u32)> {
    std::vec![
        (PMC_BOOT_0, BOOT0_GP100),
        (0x13_2a00, 0x0000_0001),
        (0x13_2a50, 0x0000_69f0),
        (0x13_2a58, 0x00f0_06a4),
        (0x13_6400, 0x0000_0001),
        (0x13_6450, 0x0000_67f0),
        (0x13_6458, 0x00f0_0684),
        (0x13_6e00, 0x0000_0001),
        (0x13_6e50, 0x0000_5ef0),
        (0x13_6e58, 0x00f0_05f4),
        (CORE_PWM_PERIOD, 0x0000_00a0),
        (CORE_PWM_DUTY, 0x0000_0053),
        (0xd610, 0x0000_7000),
        (0xd614, 0x0000_2000),
        (0xd618, 0x0000_7000),
        (0xd628, 0x0000_7000),
        (0xd62c, 0x0000_7000),
        (0xd638, 0x0000_7000),
        (0xd67c, 0x0000_2000),
    ]
}

#[test]
fn ndiv_step_reproduces_every_captured_point() {
    // (NDIV, the SM clock nvidia-smi printed in the same sample) from regs-watch.jsonl and
    // paired-samples.txt. The ramp transients are not listed: their nvidia-smi reading lags the
    // register read.
    let points = [
        (32u16, 405_000u32),
        (95, 1_189_000),
        (105, 1_316_000),
        (106, 1_328_000),
    ];
    for (ndiv, khz) in points {
        assert_eq!(ndiv_for_khz(khz), Some(ndiv), "khz {khz}");
        assert_eq!(khz_for_ndiv(ndiv), ndiv as u32 * NAFLL_NDIV_STEP_KHZ);
    }
}

#[test]
fn the_prom_p0_maximum_maps_to_the_boards_top_ndiv() {
    // BIT 'P' v2 P0 max, domain 0: 2657 in GPC2CLK units = 1328.5 MHz
    // (`read_prom_gp100_gpc_max_khz`), which is the NDIV 106 the stock driver's own word asks
    // for.
    assert_eq!(GPC_TOP_KHZ, 1_328_500);
    assert_eq!(ndiv_for_khz(GPC_TOP_KHZ), Some(106));
    assert_eq!(NAFLL_NDIV_MAX, 106);
}

/// Every request word the stock capture read on this board as `(NDIV, word)`: GPC, XBAR and
/// SYS from `regs-watch.jsonl` (46 samples; 12, 7 and 6 distinct NDIVs) plus the top point the
/// reference pass read (`paired-samples.txt`: GPC NDIV 106). The three domains carry the same
/// bits outside NDIV, so one word per NDIV is the whole search space the capture leaves.
fn captured_words() -> std::vec::Vec<(u16, u32)> {
    std::vec![
        // GPC, 0x13_2a58.
        (32, 0x00f0_0204),
        (34, 0x00f0_0224),
        (35, 0x00f0_0234),
        (37, 0x00f0_0254),
        (41, 0x00f0_0294),
        (42, 0x00f0_02a4),
        (67, 0x00f0_0434),
        (85, 0x00f0_0554),
        (92, 0x00f0_05c4),
        (93, 0x00f0_05d4),
        (95, 0x00f0_05f4),
        (105, 0x00f0_0694),
        (106, 0x00f0_06a4),
        // XBAR, 0x13_6458.
        (61, 0x00f0_03d4),
        (67, 0x00f0_0434),
        (85, 0x00f0_0554),
        (91, 0x00f0_05b4),
        (92, 0x00f0_05c4),
        (95, 0x00f0_05f4),
        (104, 0x00f0_0684),
        // SYS, 0x13_6e58.
        (66, 0x00f0_0424),
        (77, 0x00f0_04d4),
        (82, 0x00f0_0524),
        (83, 0x00f0_0534),
        (86, 0x00f0_0564),
        (95, 0x00f0_05f4),
    ]
}

#[test]
fn every_captured_word_has_the_same_bits_outside_ndiv() {
    for (ndiv, word) in captured_words() {
        assert_eq!(request_ndiv(word), ndiv, "word {word:#010x}");
        assert_eq!(
            word & !NAFLL_NDIV_MASK,
            NAFLL_SW_REQ_INVARIANT,
            "word {word:#010x}"
        );
        // The word the move writes for that NDIV is the captured one, bit for bit.
        assert_eq!(captured_request_word(ndiv), word, "ndiv {ndiv}");
    }
    // The words of the move: the three domains at the top, and the boot point.
    assert_eq!(captured_request_word(106), 0x00f0_06a4);
    assert_eq!(captured_request_word(104), 0x00f0_0684);
    assert_eq!(captured_request_word(95), 0x00f0_05f4);
    assert_eq!(captured_request_word(32), 0x00f0_0204);
    // The bits this card boots with under this driver are not the capture's, and are not what
    // the move writes (`pd-stages.txt`: `gpc_raw 0x002006ac` after the move).
    assert_ne!(captured_request_word(106), 0x0020_06ac);
    assert_ne!(0x0020_020c & !NAFLL_NDIV_MASK, NAFLL_SW_REQ_INVARIANT);
    // `request_word` still replaces only the NDIV field: the way out uses it.
    assert_eq!(request_word(0x0020_020c, 106), 0x0020_06ac);
    assert_eq!(request_word(0x00f0_0204, 32), 0x00f0_0204);
}

#[test]
fn debug2_carries_the_loop_ndiv() {
    assert_eq!(debug2_ndiv(0x0000_20f0), 32);
    assert_eq!(debug2_ndiv(0x0000_69f0), 105);
    assert_eq!(debug2_ndiv(0x0000_5ef0), 94);
}

#[test]
fn the_loop_up_bit_is_ctrl_bit_zero() {
    assert!(ctrl_loop_up(0x0000_0001));
    assert!(!ctrl_loop_up(0x0000_0000));
    assert!(!ctrl_loop_up(0xbadf_5040));
    assert!(!ctrl_loop_up(u32::MAX));
    assert!(is_bus_error(0xbadf_5040));
    assert!(is_bus_error(0xbad0_0000));
    assert!(!is_bus_error(0x00f0_0204));
}

#[test]
fn rail_pairs_follow_the_capture() {
    // The two captured ends, the intermediate points, and the rule for a target above the last
    // captured point.
    assert_eq!(
        core_point_for_ndiv(32),
        Some(CorePoint {
            ndiv: 32,
            duty: 66,
            vid_code: 79
        })
    );
    assert_eq!(core_point_for_ndiv(40).map(|p| p.ndiv), Some(32));
    assert_eq!(core_point_for_ndiv(95).map(|p| p.duty), Some(73));
    assert_eq!(
        core_point_for_ndiv(106),
        Some(CorePoint {
            ndiv: 105,
            duty: 83,
            vid_code: 61
        })
    );
    // The measured ends of the rail pairs, and the voltages they stand for.
    assert_eq!(vid_microvolts(79), 706_250);
    assert_eq!(pwm_microvolts(66, 160), 712_500);
    assert_eq!(vid_microvolts(61), 818_750);
    assert_eq!(pwm_microvolts(83, 160), 818_750);
    // Both rails rise together: the duty climbs while the code falls.
    assert!(CORE_POINTS[6].duty > CORE_POINTS[0].duty);
    assert!(CORE_POINTS[6].vid_code < CORE_POINTS[0].vid_code);
}

#[test]
fn vid_code_decodes_both_captured_line_sets() {
    let boot = [0x7000u32, 0x7000, 0x7000, 0x7000, 0x2000, 0x2000, 0x7000];
    let top = [0x7000u32, 0x2000, 0x7000, 0x7000, 0x7000, 0x7000, 0x2000];
    assert_eq!(vid_code(&boot), Some(79));
    assert_eq!(vid_code(&top), Some(61));
    // A line that is not a plain driven output has no code: OE clear, MODE set, OUT_NEG set.
    // 0x6000 is a valid level-0 line (OE set, OUT clear, IN high), not a broken one.
    assert_eq!(
        vid_code(&[0x6000, 0x7000, 0x7000, 0x7000, 0x7000, 0x7000, 0x7000]),
        Some(126)
    );
    assert_eq!(
        vid_code(&[0x4000, 0x7000, 0x7000, 0x7000, 0x7000, 0x7000, 0x7000]),
        None
    );
    assert_eq!(
        vid_code(&[0x7040, 0x7000, 0x7000, 0x7000, 0x7000, 0x7000, 0x7000]),
        None
    );
    assert_eq!(
        vid_code(&[0xf000, 0x7000, 0x7000, 0x7000, 0x7000, 0x7000, 0x7000]),
        None
    );
    assert_eq!(vid_code(&boot[..6]), None);
}

#[test]
fn a_line_write_only_touches_the_out_bit() {
    // Level 1 -> 0 and 0 -> 1, with OE, IN, OUT_NEG, MODE and the special index preserved.
    assert_eq!(vid_line_word(0x7000, 0), Some(0x6000));
    assert_eq!(vid_line_word(0x2000, 1), Some(0x3000));
    assert_eq!(vid_line_word(0x6000, 0), Some(0x6000));
    assert_eq!(vid_line_word(0x6000, 1), Some(0x7000));
    assert_eq!(vid_line_word(0x3000, 0), Some(0x2000));
    assert_eq!(vid_line_word(0xf000, 0), None);
    assert_eq!(vid_line_word(0x4000, 0), None);
    assert_eq!(vid_line_word(0x7040, 0), None);
}

#[test]
fn a_refusal_names_a_code_and_the_register_it_stopped_at() {
    assert_eq!(Refusal::NotGp100(0x1340_00a1).code(), 1);
    assert_eq!(Refusal::NotAbove.code(), 2);
    assert_eq!(
        Refusal::NotReady {
            block: 0x13_2a00,
            word: 0xbadf_5040
        }
        .code(),
        3
    );
    assert_eq!(
        Refusal::LoopIgnored {
            block: 0x13_2a00,
            ndiv: 32
        }
        .word(),
        32
    );
    let line = Refusal::VidLineNotPlain {
        register: 0xd614,
        word: 0xf000,
    };
    assert_eq!(
        (line.code(), line.register(), line.word()),
        (6, 0xd614, 0xf000)
    );
    assert_eq!(Refusal::NotAbove.register(), 0);
    assert_eq!(Refusal::BadTarget.code(), 7);
    assert_eq!(
        Refusal::RailNotCaptured {
            duty: 62,
            vid_code: 78
        }
        .code(),
        9
    );
    assert_eq!(
        Refusal::RailNotCaptured {
            duty: 62,
            vid_code: 78
        }
        .register(),
        CORE_PWM_DUTY
    );
    assert_eq!(
        Refusal::RailNotCaptured {
            duty: 62,
            vid_code: 78
        }
        .word(),
        62 | 78 << 16
    );
    // A rail that did not take the value the move wrote carries its own code, register and pair:
    // the caller must be able to tell it from a clean refusal (`RefusedAfterWrite`).
    let unconfirmed = Refusal::RailNotConfirmed {
        duty: 83,
        vid_code: 79,
    };
    assert_eq!(
        (
            unconfirmed.code(),
            unconfirmed.register(),
            unconfirmed.word()
        ),
        (10, CORE_PWM_DUTY, 83 | 79 << 16)
    );
}

#[test]
fn a_prom_maximum_between_two_steps_rounds_down() {
    // The caller passes the board's PROM P0 *maximum*. 1320 MHz is between NDIV 105 (1312.5)
    // and 106 (1325), and a maximum must select the step at or below it, never above.
    assert_eq!(ndiv_for_khz(1_320_000), Some(105));
    assert!(khz_for_ndiv(105) <= 1_320_000);
    assert!(khz_for_ndiv(106) > 1_320_000);
    // A target exactly on a step is that step, and the captured maximum still selects the
    // captured top point (1328.5 -> 106).
    assert_eq!(ndiv_for_khz(1_325_000), Some(106));
    assert_eq!(ndiv_for_khz(GPC_TOP_KHZ), Some(106));
    assert_eq!(ndiv_for_khz(405_000), Some(32));
    assert_eq!(ndiv_for_khz(0), None);
}

/// A duty register keeps the trigger bit of the last write pending, so a compare masks it.
fn masked(offset: u32, value: u32) -> u32 {
    if offset == CORE_PWM_DUTY {
        value & PWM_DUTY_MASK
    } else {
        value
    }
}

/// The table's first point is the pair this board's own boot sample carries. `apply`'s rail
/// guard compares a live card against it, so the two must not drift: this test moves if either
/// `CORE_POINTS[0]` or the captured boot state does.
#[test]
fn boot_rail_pair_is_the_captured_boot_point() {
    let boot = captured_boot_state();
    let value_of = |register: u32| {
        boot.iter()
            .find(|(offset, _)| *offset == register)
            .map(|(_, value)| *value)
            .unwrap()
    };
    let duty = value_of(CORE_PWM_DUTY) & PWM_DUTY_MASK;
    let lines: std::vec::Vec<u32> = VID_LINES
        .iter()
        .map(|&register| value_of(register))
        .collect();
    assert_eq!(value_of(CORE_PWM_PERIOD), CORE_PWM_PERIOD_VALUE);
    assert_eq!(duty, CORE_POINTS[0].duty as u32);
    assert_eq!(vid_code(&lines), Some(CORE_POINTS[0].vid_code as u32));
    assert_eq!(CORE_POINTS[0].ndiv, NAFLL_NDIV_MIN);
}

/// A sibling `10de:15f8` rev a1 card that boots on a different rail pair is refused before
/// anything is written: the voltages in `CORE_POINTS` are this card's calibration, and the
/// driver has no per-card one to put in their place.
#[test]
fn apply_refuses_a_board_whose_boot_rail_is_not_the_captured_pair() {
    let changed = |register: u32, value: u32| {
        let mut state = captured_boot_state();
        for entry in state.iter_mut() {
            if entry.0 == register {
                entry.1 = value;
            }
        }
        state
    };
    // The two boot rails dcr000 measured on other cards of the same id and revision, one
    // GPIO-VID line flipped (code 79 -> 15), and another PWM period.
    let cases = [
        changed(CORE_PWM_DUTY, 0x3e),
        changed(CORE_PWM_DUTY, 0x43),
        changed(VID_LINES[6], 0x2000),
        changed(CORE_PWM_PERIOD, 0x0000_00a1),
    ];
    for state in cases {
        let mut model = Model::new(&state);
        let outcome = apply(&mut model, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {});
        assert!(
            matches!(outcome, Outcome::Refused(Refusal::RailNotCaptured { .. })),
            "{outcome:?}"
        );
        assert_eq!(model.writes, 0, "the guard must run before the first write");
        // The three loops are still at the words this card booted with.
        assert_eq!(model.raw(0x13_2a58), 0x00f0_0204);
        assert_eq!(model.raw(0x13_6458), 0x00f0_03d4);
        assert_eq!(model.raw(0x13_6e58), 0x00f0_0424);
    }
}

/// A card whose line registers encode the captured pair while a pin has not followed them: the
/// gate admits on the pair the regulator *sees*, so this is refused before the first write rather
/// than after the rails have already moved.
#[test]
fn apply_refuses_a_board_whose_pin_does_not_carry_the_commanded_code() {
    let mut state = captured_boot_state();
    for entry in state.iter_mut() {
        if entry.0 == VID_LINES[0] {
            // The command still encodes code 79 (OE and OUT set) while the pin reads 0.
            entry.1 = LINE_OE | LINE_OUT;
        }
    }
    let mut model = Model::new(&state);
    let outcome = apply(&mut model, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {});
    assert_eq!(
        outcome,
        Outcome::Refused(Refusal::RailNotCaptured {
            duty: 66,
            vid_code: 78
        })
    );
    assert_eq!(model.writes, 0, "the gate must run before the first write");
    assert_eq!(pin_code(&model), 78);
}

#[test]
fn apply_raises_the_three_loops_and_both_rails_to_the_captured_top() {
    let mut model = Model::new(&captured_boot_state());
    let polls = core::cell::Cell::new(0u32);
    let outcome = apply(&mut model, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {
        polls.set(polls.get() + 1)
    });
    let Outcome::Applied { applied, .. } = outcome else {
        panic!("apply refused: {outcome:?}");
    };
    assert_eq!(applied.from_ndiv, 32);
    assert_eq!(applied.to_ndiv, 106);
    assert_eq!(applied.to_khz, 1_325_000);
    assert_eq!((applied.duty, applied.vid_code), (83, 61));
    assert!(!applied.word_untouched);
    assert!(polls.get() > 0);
    // Every loop is at the word the stock capture read on this board.
    assert_eq!(model.raw(0x13_2a58), 0x00f0_06a4);
    assert_eq!(model.raw(0x13_6458), 0x00f0_0684);
    assert_eq!(model.raw(0x13_6e58), 0x00f0_05f4);
    // Both rails at the captured top point.
    assert_eq!(model.raw(CORE_PWM_PERIOD), 0x0000_00a0);
    assert_eq!(model.raw(CORE_PWM_DUTY), PWM_TRIGGER | 83);
    assert_eq!(model.raw(0xd610), 0x7000);
    assert_eq!(model.raw(0xd614), 0x2000);
    assert_eq!(model.raw(0xd618), 0x7000);
    assert_eq!(model.raw(0xd628), 0x7000);
    assert_eq!(model.raw(0xd62c), 0x7000);
    assert_eq!(model.raw(0xd638), 0x7000);
    assert_eq!(model.raw(0xd67c), 0x2000);
    // The loop's own DEBUG2 followed the request on every domain.
    let gpc_debug2 = model.read32(0x13_2a00 + NAFLL_OFF_DEBUG2).unwrap();
    assert_eq!(debug2_ndiv(gpc_debug2), 106);
    let sys_debug2 = model.read32(0x13_6e00 + NAFLL_OFF_DEBUG2).unwrap();
    assert_eq!(debug2_ndiv(sys_debug2), 95);
    assert_eq!(
        vid_code(&[0x7000, 0x2000, 0x7000, 0x7000, 0x7000, 0x7000, 0x2000]),
        Some(61)
    );
}

#[test]
fn apply_restores_everything_when_the_loop_ignores_the_write() {
    // The GP104 failure mode: the word takes the write, the loop does not move.
    let mut model = Model::new(&captured_boot_state());
    model.loop_follows = false;
    let outcome = apply(&mut model, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {});
    assert!(matches!(
        outcome,
        Outcome::Refused(Refusal::LoopIgnored { block, .. }) if block == 0x13_6e00
    ));
    // Nothing left behind: the boot state exactly.
    for (offset, value) in captured_boot_state() {
        if offset == 0x13_2a50 || offset == 0x13_6450 || offset == 0x13_6e50 {
            continue; // DEBUG2 is modelled, not stored
        }
        assert_eq!(
            masked(offset, model.raw(offset)),
            masked(offset, value),
            "offset {offset:#x}"
        );
    }
}

#[test]
fn apply_refuses_anything_but_a_gp100_and_never_lowers() {
    let mut model = Model::new(&captured_boot_state());
    let writes = model.writes;
    assert_eq!(
        apply(&mut model, BOARD, 0x1340_00a1, GPC_TOP_KHZ, |_| {}),
        Outcome::Refused(Refusal::NotGp100(0x1340_00a1))
    );
    assert_eq!(model.writes, writes);
    // Already at the top: a refusal, and no write at all.
    let mut top = Model::new(&captured_top_state());
    let writes = top.writes;
    assert_eq!(
        apply(&mut top, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {}),
        Outcome::Refused(Refusal::NotAbove)
    );
    assert_eq!(top.writes, writes);
}

#[test]
fn the_board_identity_is_the_captured_device_and_revision() {
    assert_eq!(Board::P100.device, 0x15f8);
    assert_eq!(Board::P100.revision, 0xa1);
    assert!(Board::P100.known());
    assert!(!BOARD_OTHER_REVISION.known());
    assert!(!BOARD_OTHER_DEVICE.known());
    // The host boot0 carries the same revision in its nibbles (major 7:4, minor 3:0), and on
    // this part the composition lands on the low byte exactly, so the PCI revision and the chip
    // revision are one reading here.
    assert_eq!(chip_revision(BOOT0_GP100), BOARD_REVISION_P100);
    assert_eq!(BOOT0_GP100 & 0xff, BOARD_REVISION_P100 as u32);
    assert_eq!(chip_revision(0x1300_00a2), 0xa2);
    assert_eq!(chip_revision(0x1300_00b0), 0xb0);
    // The satellite window drops those nibbles: it is the same chip, not a revision reading,
    // and it must therefore never be the source of the identity gate.
    assert_eq!(chip_revision(BOOT0_GP100_SATELLITE), 0);
    assert_ne!(BOOT0_GP100_SATELLITE, BOOT0_GP100);
}

#[test]
fn apply_refuses_another_board_before_reading_or_writing() {
    for board in [BOARD_OTHER_REVISION, BOARD_OTHER_DEVICE] {
        let mut model = Model::new(&captured_boot_state());
        let writes = model.writes;
        assert_eq!(
            apply(&mut model, board, BOOT0_GP100, GPC_TOP_KHZ, |_| {}),
            Outcome::Refused(Refusal::NotThisBoard {
                device: board.device,
                revision: board.revision
            })
        );
        // Nothing was touched: not one write, and the request word is where the boot left it.
        assert_eq!(model.writes, writes);
        assert_eq!(model.raw(0x13_2a58), 0x00f0_0204);
        assert_eq!(model.raw(0xd614), 0x7000);
    }
    // The refusal says which identity it read, and carries its own code.
    let refusal = Refusal::NotThisBoard {
        device: 0x15f7,
        revision: 0xa1,
    };
    assert_eq!(refusal.code(), 8);
    assert_eq!(refusal.register(), 0);
    assert_eq!(refusal.word(), 0x00a1_15f7);
}

#[test]
fn apply_refuses_a_loop_that_is_not_up() {
    let mut state = captured_boot_state();
    for (offset, value) in state.iter_mut() {
        if *offset == 0x13_2a00 {
            *value = 0x0000_0000;
        }
    }
    let mut model = Model::new(&state);
    let writes = model.writes;
    assert_eq!(
        apply(&mut model, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {}),
        Outcome::Refused(Refusal::NotReady {
            block: 0x13_2a00,
            word: 0
        })
    );
    assert_eq!(model.writes, writes);
}

#[test]
fn apply_refuses_a_line_that_is_not_a_plain_output() {
    let mut state = captured_boot_state();
    for (offset, value) in state.iter_mut() {
        if *offset == 0xd614 {
            *value = 0xf000; // OUT_NEG set: the OUT bit is no longer the level
        }
    }
    let mut model = Model::new(&state);
    let writes = model.writes;
    assert_eq!(
        apply(&mut model, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {}),
        Outcome::Refused(Refusal::VidLineNotPlain {
            register: 0xd614,
            word: 0xf000
        })
    );
    assert_eq!(model.writes, writes);
}

/// The words this card boots with under this driver: the live runs read another value outside
/// NDIV than the capture did (`0x0020_000c` against `0x00f0_0004`; `run-clockon2/pd-stages.txt`
/// has `gpc_raw 0x002006ac`, `xbar_raw 0x0020068c`, `sys_raw 0x002005fc` after the move, and
/// `run-clockoff/` the same shape before it). The XBAR and SYS NDIVs are the ones the live runs
/// read in the boot state (750 MHz = 60, 812.5 MHz = 65).
fn our_driver_boot_state() -> std::vec::Vec<(u32, u32)> {
    let mut state = captured_boot_state();
    for (offset, value) in state.iter_mut() {
        match *offset {
            0x13_2a58 => *value = 0x0020_020c,
            0x13_6458 => *value = 0x0020_03cc,
            0x13_6e58 => *value = 0x0020_041c,
            _ => {}
        }
    }
    state
}

#[test]
fn apply_reports_a_request_word_that_lacks_the_captured_invariant() {
    let mut state = captured_boot_state();
    for (offset, value) in state.iter_mut() {
        if *offset == 0x13_2a58 {
            *value = 0x00e0_0204; // a top half no sample of the capture carries
        }
    }
    let mut model = Model::new(&state);
    let Outcome::Applied { applied, .. } =
        apply(&mut model, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {})
    else {
        panic!("apply refused");
    };
    // Reported, and the word it writes is the capture's, not the boot word's.
    assert!(applied.word_untouched);
    assert_eq!(model.raw(0x13_2a58), 0x00f0_06a4);
}

#[test]
fn the_move_writes_the_captured_word_from_the_drivers_own_boot_mode() {
    let mut model = Model::new(&our_driver_boot_state());
    assert_eq!(model.raw(0x13_2a58), 0x0020_020c);
    let Outcome::Applied { applied, saved } =
        apply(&mut model, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {})
    else {
        panic!("apply refused");
    };
    assert!(applied.word_untouched);
    // The three words the move leaves are the three the capture read at those NDIVs, on a card
    // that booted with other bits there.
    assert_eq!(model.raw(0x13_2a58), 0x00f0_06a4);
    assert_eq!(model.raw(0x13_6458), 0x00f0_0684);
    assert_eq!(model.raw(0x13_6e58), 0x00f0_05f4);
    // The loop is at the target NDIV on the GPC domain.
    let gpc_debug2 = model.read32(0x13_2a00 + NAFLL_OFF_DEBUG2).unwrap();
    assert_eq!(debug2_ndiv(gpc_debug2), 106);
    // And the card's own words come back exactly: the rollback does not leave the captured mode
    // behind.
    restore(&mut model, &saved, |_| {});
    assert_eq!(model.raw(0x13_2a58), 0x0020_020c);
    assert_eq!(model.raw(0x13_6458), 0x0020_03cc);
    assert_eq!(model.raw(0x13_6e58), 0x0020_041c);
}

#[test]
fn restore_puts_the_captured_boot_state_back() {
    let mut model = Model::new(&captured_boot_state());
    let Outcome::Applied { saved, .. } = apply(&mut model, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {})
    else {
        panic!("apply refused");
    };
    // The rollback is confirmed, not merely written: every loop is back on its saved NDIV and
    // both rails read back their saved pair.
    assert!(restore(&mut model, &saved, |_| {}));
    for (offset, value) in captured_boot_state() {
        if offset == 0x13_2a50 || offset == 0x13_6450 || offset == 0x13_6e50 {
            continue;
        }
        assert_eq!(
            masked(offset, model.raw(offset)),
            masked(offset, value),
            "offset {offset:#x}"
        );
    }
    assert_eq!(model.raw(CORE_PWM_DUTY) & PWM_DUTY_MASK, 0x42);
    assert_eq!(model.raw(0xd62c), 0x2000);
    assert_eq!(model.raw(0xd67c), 0x7000);
}

/// The code the seven GPIO-VID pins actually carry (`LINE_IN`), which is what the regulator
/// sees: a line register that drives a level is not the same thing as a pin that took it.
fn pin_code(model: &Model) -> u32 {
    let mut code = 0;
    for (bit, register) in VID_LINES.iter().enumerate() {
        code |= ((model.raw(*register) & LINE_IN) >> 14) << bit;
    }
    code
}

#[test]
fn a_pin_that_follows_the_trigger_is_applied() {
    let mut model = Model::new(&captured_boot_state());
    model.pins_follow = false;
    model.trigger_moves_pins = true;
    let Outcome::Applied { saved, .. } = apply(&mut model, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {})
    else {
        panic!("apply refused");
    };
    // The pins lagged the line writes, the trigger latched them, and only then did the clocks
    // go up: the rail the regulator sees is the point's.
    assert_eq!(model.raw(VID_TRIGGER), 1);
    assert_eq!(pin_code(&model), 61);
    assert_eq!(model.raw(0x13_2a58), 0x00f0_06a4);
    // The restore follows the same rule, and it is confirmed: the pins are back at the boot
    // code and the lines at their saved words.
    assert!(restore(&mut model, &saved, |_| {}));
    assert_eq!(pin_code(&model), 79);
    assert_eq!(model.raw(0xd610), 0x7000);
    assert_eq!(model.raw(0xd614), 0x7000);
    assert_eq!(model.raw(CORE_PWM_DUTY), PWM_TRIGGER | 0x42);
}

#[test]
fn a_pin_that_never_follows_refuses_without_raising_the_clocks() {
    let mut model = Model::new(&captured_boot_state());
    model.pins_follow = false;
    let outcome = apply(&mut model, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {});
    // The trigger was written and the pin still did not move, so the GPIO rail the regulator
    // sees is not the one the move wrote. No clock goes up on that evidence.
    assert!(
        matches!(
            outcome,
            Outcome::Refused(Refusal::RailNotConfirmed {
                duty: 83,
                vid_code: 79
            })
        ),
        "{outcome:?}"
    );
    assert_eq!(model.raw(VID_TRIGGER), 1);
    // Every loop is still at the word the card booted with: the frequency never moved, and the
    // rollback is confirmed, so this is a clean refusal rather than a partly changed board.
    assert_eq!(model.raw(0x13_2a58), 0x00f0_0204);
    assert_eq!(model.raw(0x13_6458), 0x00f0_03d4);
    assert_eq!(model.raw(0x13_6e58), 0x00f0_0424);
    assert_eq!(model.raw(CORE_PWM_PERIOD), CORE_PWM_PERIOD_VALUE);
    assert_eq!(model.raw(CORE_PWM_DUTY) & PWM_DUTY_MASK, 66);
    assert_eq!(pin_code(&model), 79);
}

#[test]
fn a_pwm_write_that_does_not_land_refuses_without_raising_the_clocks() {
    let mut model = Model::new(&captured_boot_state());
    model.stuck_duty = true;
    let outcome = apply(&mut model, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {});
    // The duty write was accepted and dropped: the PWM rail is still at the boot point. The
    // slave is read back before the master moves, so the GPIO-VID rail is still on the card's
    // boot code (79, not the point's 61) and the refusal names the pair the regulator is
    // actually on. The move never enters the interval with the PWM rail below the VID rail.
    assert!(
        matches!(
            outcome,
            Outcome::Refused(Refusal::RailNotConfirmed {
                duty: 66,
                vid_code: 79
            })
        ),
        "{outcome:?}"
    );
    // The master never rose: the pins are where the card booted.
    assert_eq!(pin_code(&model), 79);
    assert_eq!(model.raw(0x13_2a58), 0x00f0_0204);
    assert_eq!(model.raw(0x13_6e58), 0x00f0_0424);
}

#[test]
fn a_debug2_read_that_does_not_answer_is_not_a_completed_move() {
    let mut model = Model::new(&captured_boot_state());
    model.debug2_bus_error = true;
    let outcome = apply(&mut model, BOARD, BOOT0_GP100, GPC_TOP_KHZ, |_| {});
    // The all-ones word a failed read returns decodes as NDIV 255, above every supported
    // target: read as success it would report a move the loop never made.
    let Outcome::RefusedAfterWrite { refusal, saved } = outcome else {
        panic!("expected an unconfirmed rollback, got {outcome:?}");
    };
    assert_eq!(
        refusal,
        Refusal::NotReady {
            block: 0x13_6e00,
            word: 0xbadf_0000
        }
    );
    // The rollback could not be confirmed either, because DEBUG2 is unreadable on the way out.
    // The rails are therefore left *up* under a clock that may still be raised, and the caller
    // is handed the boot state it would need to try again: this is the outcome that must not
    // be reported as the clean `Refused`.
    assert_eq!(model.raw(CORE_PWM_DUTY) & PWM_DUTY_MASK, 83);
    assert_eq!(saved.sw_req[0], 0x00f0_0204);
    assert_eq!(saved.pwm_duty & PWM_DUTY_MASK, 66);
    assert_eq!(saved.vid_lines[0], 0x7000);
}
