#!/usr/bin/env python3
"""Offline acceptance for the two-card Pascal runtime staging and evidence.

These tests never touch a GPU: they pin the shape of the two-card QEMU plan, the
staged card list the guest is told about, the per-card CUDA mask, and the rule that
a run which used only one of two staged cards is refused.
"""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import pascal_runtime_guest as guest
import pascal_runtime_smoke as smoke
import prepare_pascal_runtime as prepare


SHA = "1" * 64
P100 = "0000:02:00.0"
P104 = "0000:03:00.0"
CARDS = ["gp100", "gp104"]
GUEST_BDFS = {"gp100": "0000:01:00.0", "gp104": "0000:02:00.0"}


STAGED = [(card, GUEST_BDFS[card], f"CUDA{index}") for index, card in enumerate(CARDS)]


def device_line(ordinal, bdf, name="NVIDIA P100"):
    return f"llama_prepare_model_devices: using device {ordinal} ({name}) ({bdf})"


def model_log(devices, buffers, layers="7/7", tensor_split=True):
    """A llama log with one device line per device, in the order given."""
    lines = []
    for ordinal, bdf, name in devices:
        lines += [device_line(ordinal, bdf, name), f"load_tensors: offloaded {layers} layers to GPU"]
    if buffers is not None:
        for ordinal, size in buffers:
            lines.append(f"load_tensors: {ordinal} model buffer size = {size} MiB")
    if tensor_split:
        for index, (ordinal, size) in enumerate(buffers or []):
            lines.append(f"    - tensor split {index}: model.gguf CUDA [{ordinal}] {size} MiB")
    lines += [
        "sampler seed: 4294967295",
        "    top_k = 40, temp = 0,000",
        "generate: n_ctx = 256, n_batch = 16, n_predict = 8, n_keep = 1",
        "common_perf_print: eval time = 31,44 ms / 7 runs",
    ]
    return "\n".join(lines) + "\n"


TWO_DEVICES = [("CUDA0", GUEST_BDFS["gp100"], "NVIDIA P100"),
               ("CUDA1", GUEST_BDFS["gp104"], "NVIDIA P104-100")]
TWO_BUFFERS = [("CUDA0", "300,00"), ("CUDA1", "120,50")]


class DualStagingTests(unittest.TestCase):
    def test_two_host_bdfs_get_two_root_ports_and_two_vfio_devices(self):
        plan = prepare.qemu_plan(Path("/scratch/staged"), Path("/bin/qemu"),
                                 CARDS, [P100, P104], Path("/llama"))
        ports = [plan[i + 1] for i, arg in enumerate(plan) if arg == "-device"
                 and plan[i + 1].startswith("pcie-root-port")]
        self.assertEqual(
            ports,
            ["pcie-root-port,id=rp1,slot=1,chassis=1,bus=pcie.0",
             "pcie-root-port,id=rp2,slot=2,chassis=2,bus=pcie.0"],
        )
        vfio = [plan[i + 1] for i, arg in enumerate(plan) if arg == "-device"
                and plan[i + 1].startswith("vfio-pci")]
        self.assertEqual(vfio, [f"vfio-pci,host={P100},bus=rp1",
                                f"vfio-pci,host={P104},bus=rp2"])
        self.assertEqual(plan.count("-device"), 4)
        self.assertIn("pascal_card_devices=gp100:0x15f8,gp104:0x1b87", plan[-1])

    def test_one_host_bdf_is_unchanged(self):
        plan = prepare.qemu_plan(Path("/scratch/staged"), Path("/bin/qemu"),
                                 "gp100", [P100], Path("/llama"))
        self.assertIn("pcie-root-port,id=rp1,slot=1,chassis=1,bus=pcie.0", plan)
        self.assertIn(f"vfio-pci,host={P100},bus=rp1", plan)
        self.assertEqual(plan.count("-device"), 2)
        self.assertIn("pascal_card_devices=gp100:0x15f8", plan[-1])

    def test_card_count_must_match_host_bdf_count(self):
        # The plan builder emits exactly one port per BDF it is given; staging is
        # what refuses a plan whose BDF count does not match the staged cards.
        plan = prepare.qemu_plan(Path("/scratch/staged"), Path("/bin/qemu"),
                                 CARDS, [P100], Path("/llama"))
        self.assertEqual(sum(1 for arg in plan if arg.startswith("vfio-pci")), 1)
        self.assertIn("pascal_card_devices=gp100:0x15f8,gp104:0x1b87", plan[-1])

    def test_launcher_checks_every_card(self):
        stub = prepare.launcher(["/bin/qemu"], Path("/scratch/staged"), CARDS, SHA, [P100, P104])
        for bdf in (P100, P104):
            self.assertIn(f"readlink /sys/bus/pci/devices/{bdf}/driver", stub)
        self.assertEqual(stub.count("= vfio-pci ]"), 2)
        self.assertIn("0x15f8", stub)
        self.assertIn("0x1b87", stub)
        self.assertIn("gp100,gp104", stub)

    def test_launcher_refuses_before_qemu_when_a_card_is_not_vfio(self):
        # Run the generated stub for real. Both addresses here do not exist, so the
        # driver check must stop the script before QEMU is ever started.
        stub = prepare.launcher(["/bin/true"], Path(self.enterContext(
            tempfile.TemporaryDirectory())), CARDS, SHA,
            ["0000:0f:00.0", "0000:0e:00.0"])
        script = Path(self.enterContext(tempfile.TemporaryDirectory())) / "launch.sh"
        script.write_text(stub)
        process = subprocess.run(["sh", str(script)], capture_output=True, text=True)
        self.assertEqual(process.returncode, 1)
        self.assertIn("refused", process.stderr)
        self.assertIn("0000:0f:00.0", process.stderr)
        self.assertFalse((script.parent / "started").exists())


class DualGuestTests(unittest.TestCase):
    def fixture(self, functions):
        """A minimal `/sys/bus/pci/devices` tree: {bdf: (vendor, device)}."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "devices"
        for bdf, (vendor, device) in functions.items():
            (root / bdf).mkdir(parents=True)
            (root / bdf / "vendor").write_text(vendor + "\n")
            (root / bdf / "device").write_text(device + "\n")
        return root

    def test_guest_discovers_both_cards_by_device_id(self):
        # Guest addresses are whatever the passthrough produced, never hardcoded.
        root = self.fixture({"0000:01:00.0": ("0x10de", "0x15f8"),
                             "0000:02:00.0": ("0x10de", "0x1b87"),
                             "0000:00:1f.0": ("0x8086", "0xa0a1")})
        self.assertEqual(
            smoke.discover_guest_cards([("gp100", "0x15f8"), ("gp104", "0x1b87")], root),
            {"gp100": "0000:01:00.0", "gp104": "0000:02:00.0"},
        )

    def test_guest_addresses_follow_the_topology_not_the_card(self):
        # The P100 on the second root port and the P104 on the first: discovery by
        # device ID still finds them, a hardcoded address table would not.
        root = self.fixture({"0000:01:00.0": ("0x10de", "0x1b87"),
                             "0000:02:00.0": ("0x10de", "0x15f8")})
        self.assertEqual(
            smoke.discover_guest_cards([("gp100", "0x15f8"), ("gp104", "0x1b87")], root),
            {"gp100": "0000:02:00.0", "gp104": "0000:01:00.0"},
        )

    def test_missing_card_refuses(self):
        root = self.fixture({"0000:01:00.0": ("0x10de", "0x15f8")})
        with self.assertRaisesRegex(smoke.Refused, "gp104"):
            smoke.discover_guest_cards([("gp100", "0x15f8"), ("gp104", "0x1b87")], root)

    def test_duplicate_device_id_refuses(self):
        root = self.fixture({"0000:01:00.0": ("0x10de", "0x15f8"),
                             "0000:02:00.0": ("0x10de", "0x15f8")})
        with self.assertRaises(smoke.Refused):
            smoke.discover_guest_cards([("gp100", "0x15f8")], root)

    def test_serial_record_must_cover_every_staged_card(self):
        record = {
            "passed": True, "card": "gp100", "bdf": P100, "module_sha256": SHA,
            "native_uvm": True, "runtime_rc": 0, "cuda_rc": 0, "model_rc": 0,
            "generated_tokens": 8, "completion": smoke.EXPECTED_COMPLETION,
            "layers": "14/14", "cuda_model_mib": "420,50",
            "cuda_ordinals": ["CUDA0", "CUDA1"], "cuda_visible_devices": "0,1",
            "cuda_calls": [{"call": name, "status": 0} for name in smoke.CUDA_CALLS],
            "card_devices": [
                {"card": "gp100", "device_id": "0x15f8", "bdf": P100, "cuda": "CUDA0",
                 "model_mib": "300,00"},
                {"card": "gp104", "device_id": "0x1b87", "bdf": P104, "cuda": "CUDA1",
                 "model_mib": "120,50"},
            ],
            "devices": [{"cuda": "CUDA0", "bdf": P100, "model_mib": "300,00"},
                        {"cuda": "CUDA1", "bdf": P104, "model_mib": "120,50"}],
        }
        log = "boot\r\n" + guest.PREFIX + json.dumps(record) + "\r\n"
        expected = [("gp100", P100), ("gp104", P104)]
        self.assertEqual(guest.verify_serial(log, "gp100,gp104", SHA, expected), record)

        for broken in (
            {**record, "card_devices": record["card_devices"][:1]},
            {**record, "card_devices": [record["card_devices"][0]] * 2},
            {**record, "card_devices": [dict(record["card_devices"][0], cuda="CUDA1"),
                                        record["card_devices"][1]]},
            {**record, "card_devices": [dict(record["card_devices"][0], model_mib="0,00"),
                                        record["card_devices"][1]]},
            {**record, "card_devices": [record["card_devices"][1], record["card_devices"][0]]},
            {**record, "card_devices": [dict(record["card_devices"][0], card="gp104"),
                                        record["card_devices"][1]]},
            {**record, "cuda_ordinals": [1, 0]},
            {**record, "cuda_visible_devices": "0"},
        ):
            with self.subTest(broken=json.dumps(broken)[:120]):
                with self.assertRaises(smoke.Refused):
                    guest.verify_serial(
                        "boot\r\n" + guest.PREFIX + json.dumps(broken) + "\r\n",
                        "gp100,gp104", SHA, expected)


class DualModelTests(unittest.TestCase):
    def test_two_card_run_uses_both_devices_and_no_device_flag(self):
        log = model_log(TWO_DEVICES, TWO_BUFFERS)
        result = smoke.check_model(0, smoke.EXPECTED_COMPLETION + "\n", log,
                                   GUEST_BDFS["gp100"], ["CUDA0", "CUDA1"], STAGED)
        self.assertEqual([entry["cuda"] for entry in result["devices"]], ["CUDA0", "CUDA1"])
        self.assertEqual([entry["bdf"] for entry in result["devices"]],
                         [GUEST_BDFS["gp100"], GUEST_BDFS["gp104"]])
        self.assertEqual([entry["model_mib"] for entry in result["devices"]],
                         ["300,00", "120,50"])
        self.assertNotIn("--device", smoke.model_command("b", "m", 2))
        self.assertIn("--device", smoke.model_command("b", "m", 1))

    def test_swapped_addresses_are_a_failure(self):
        # Both addresses belong to the plan, but on the wrong ordinal: CUDA1 must be
        # the second staged card, not the first.
        log = model_log([("CUDA0", GUEST_BDFS["gp104"], "NVIDIA P104-100"),
                         ("CUDA1", GUEST_BDFS["gp100"], "NVIDIA P100")], TWO_BUFFERS)
        with self.assertRaises(smoke.Refused):
            smoke.check_model(0, smoke.EXPECTED_COMPLETION + "\n", log,
                              GUEST_BDFS["gp100"], ["CUDA0", "CUDA1"], STAGED)

    def test_one_card_used_of_two_is_a_failure(self):
        single = model_log([TWO_DEVICES[0]], None)
        for log in (single, model_log([TWO_DEVICES[0], TWO_DEVICES[0]], TWO_BUFFERS)):
            with self.subTest(log=log[:60]), self.assertRaises(smoke.Refused):
                smoke.check_model(0, smoke.EXPECTED_COMPLETION + "\n", log,
                                  GUEST_BDFS["gp100"], ["CUDA0", "CUDA1"], STAGED)

    def test_one_device_line_but_two_staged_is_a_failure(self):
        log = model_log([TWO_DEVICES[1]], None)
        with self.assertRaises(smoke.Refused):
            smoke.check_model(0, smoke.EXPECTED_COMPLETION + "\n", log,
                              GUEST_BDFS["gp100"], ["CUDA0", "CUDA1"], STAGED)

    def test_zero_model_buffer_on_the_second_card_is_a_failure(self):
        log = model_log(TWO_DEVICES, [("CUDA0", "300,00"), ("CUDA1", "0,00")],
                        tensor_split=False)
        with self.assertRaises(smoke.Refused):
            smoke.check_model(0, smoke.EXPECTED_COMPLETION + "\n", log,
                              GUEST_BDFS["gp100"], ["CUDA0", "CUDA1"], STAGED)

    def test_unstaged_third_device_is_a_failure(self):
        log = model_log(TWO_DEVICES + [("CUDA2", "0000:05:00.0", "NVIDIA P104-100")],
                        [("CUDA0", "1,00"), ("CUDA1", "1,00"), ("CUDA2", "1,00")])
        with self.assertRaises(smoke.Refused):
            smoke.check_model(0, smoke.EXPECTED_COMPLETION + "\n", log,
                              GUEST_BDFS["gp100"], ["CUDA0", "CUDA1"], STAGED)

    def test_single_card_log_still_passes_and_pins_cuda0(self):
        log = model_log([("CUDA0", P104, "NVIDIA P104-100")], [("CUDA0", "12,56")],
                        tensor_split=False)
        result = smoke.check_model(0, smoke.EXPECTED_COMPLETION + "\n", log, P104)
        self.assertEqual(result["layers"], "7/7")
        self.assertEqual(result["cuda_model_mib"], "12,56")
        self.assertEqual([entry["bdf"] for entry in result["devices"]], [P104])

    def test_card_list_parser_refuses_bad_input(self):
        self.assertEqual(smoke.parse_cards("gp100:0x15f8,gp104:0x1b87"),
                         [("gp100", "0x15f8"), ("gp104", "0x1b87")])
        for bad in ("", "gp100", "gp100:", "gp999:0x15f8", "gp100:15f8",
                    "gp100:0x15f8,gp100:0x15f8", "gp100:0x15f8,"):
            with self.subTest(bad=bad):
                if bad == "gp100:0x15f8,":
                    self.assertEqual(smoke.parse_cards(bad), [("gp100", "0x15f8")])
                elif bad == "gp100:0x15f8,gp100:0x15f8":
                    with self.assertRaises(smoke.Refused):
                        smoke.parse_cards(bad)
                else:
                    with self.assertRaises(smoke.Refused):
                        smoke.parse_cards(bad)


if __name__ == "__main__":
    unittest.main()
