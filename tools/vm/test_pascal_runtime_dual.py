#!/usr/bin/env python3
"""Offline acceptance for the two-card Pascal runtime staging and evidence.

These tests never touch a GPU: they pin the shape of the two-card QEMU plan, the
staged card list the guest is told about, the per-card CUDA mask, and the rule that
a run which used only one of two staged cards is refused.

`GuestChainTests` goes further and executes the guest itself against a fixture PCI
bus, because a test that only ever staged a plan cannot see how the guest resolved
a card to a bus function.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pascal_runtime_guest as guest
import pascal_runtime_smoke as smoke
import prepare_pascal_runtime as prepare


SHA = "1" * 64
P100 = "0000:02:00.0"
P104 = "0000:03:00.0"
CARDS = ["gp100", "gp104"]
GUEST_BDFS = {"gp100": "0000:01:00.0", "gp104": "0000:02:00.0"}


STAGED = [(card, GUEST_BDFS[card], f"CUDA{index}") for index, card in enumerate(CARDS)]


def pci_tree(root, functions):
    """A minimal `/sys/bus/pci/devices` tree: {bdf: (vendor, device)}."""
    for bdf, (vendor, device) in functions.items():
        (root / bdf).mkdir(parents=True)
        (root / bdf / "vendor").write_text(vendor + "\n")
        (root / bdf / "device").write_text(device + "\n")
    return root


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

    def test_gp100_plans_stage_the_stock_cold_post(self):
        # The GP100 first open needs pascal_gp100_cold_post=1: without it the driver's ACR
        # note 4c470026 stays 0 and the open ends in Err(-19). A GP104-only plan carries no
        # gp100 option at all, and the flag is an option of its own, not a substring.
        for cards, bdfs in (("gp100", [P100]), (CARDS, [P100, P104])):
            plan = prepare.qemu_plan(Path("/scratch/staged"), Path("/bin/qemu"),
                                     cards, bdfs, Path("/llama"))
            self.assertIn("pascal_gp100_cold_post=1", plan[-1].split())
        p104 = prepare.qemu_plan(Path("/scratch/staged"), Path("/bin/qemu"),
                                 "gp104", P104, Path("/llama"))
        self.assertNotIn("pascal_gp100_cold_post=1", p104[-1].split())
        self.assertIn("pascal_card_devices=gp104:0x1b87", p104[-1])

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
        return pci_tree(root, functions)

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
            {**record, "cuda_visible_devices": "0,0"},
            {key: value for key, value in record.items() if key != "layers"},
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
                    "gp100:0x1b87", "gp100:0x15f8,gp100:0x15f8", "gp100:0x15f8,"):
            with self.subTest(bad=bad):
                if bad == "gp100:0x15f8,":
                    self.assertEqual(smoke.parse_cards(bad), [("gp100", "0x15f8")])
                elif bad == "gp100:0x15f8,gp100:0x15f8":
                    with self.assertRaises(smoke.Refused):
                        smoke.parse_cards(bad)
                else:
                    with self.assertRaises(smoke.Refused):
                        smoke.parse_cards(bad)

    def test_staged_card_names_become_device_ids(self):
        self.assertEqual(smoke.staged_cards(["gp104"]), [("gp104", "0x1b87")])
        self.assertEqual(smoke.staged_cards(["gp100", "gp104"]),
                         [("gp100", "0x15f8"), ("gp104", "0x1b87")])
        for bad in ([], ["gp999"], ["gp104", "gp104"]):
            with self.subTest(bad=bad), self.assertRaises(smoke.Refused):
                smoke.staged_cards(bad)


def serial(record):
    return "boot\r\n" + guest.PREFIX + json.dumps(record) + "\r\n"


def card_report(entries, visible="0,1"):
    """`[(card, guest BDF, model MiB), ...]` -> what the inner runner reports."""
    return {
        "passed": True,
        "cuda_ordinals": [f"CUDA{index}" for index in range(len(entries))],
        "cuda_visible_devices": visible,
        "card_devices": [
            {"card": card, "device_id": smoke.CARDS[card], "bdf": bdf,
             "cuda": f"CUDA{index}", "model_mib": mib}
            for index, (card, bdf, mib) in enumerate(entries)],
    }


def card_log(entries, tensor_split=True):
    """`[(card, guest BDF, model MiB), ...]` -> the llama log of that run."""
    return model_log([(f"CUDA{index}", bdf, f"NVIDIA {card}")
                      for index, (card, bdf, _) in enumerate(entries)],
                     [(f"CUDA{index}", mib) for index, (_, _, mib) in enumerate(entries)],
                     tensor_split=tensor_split)


class GuestChainTests(unittest.TestCase):
    """Execute the guest chain itself against a fixture PCI bus.

    The staging tests above only ever built a plan, and the guest code that turns a
    staged card into a guest bus function was never run offline; a device ID passed
    off as an address therefore reached the hardware. `chain()` runs the real
    `pascal_runtime_guest.run_guest` with every absolute guest path pointed at a
    fixture tree, so discovery, the insmod parameters, the namespace command and the
    durable record are all exercised here.
    """

    def chain(self, cards, functions, cmdline, report=None, model_text=""):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cmdline_file = work / "cmdline"
        cmdline_file.write_text(f"{smoke.GUEST_MARKER} {cmdline}\n")
        module = work / "nvidia_rs.ko"
        module.write_bytes(b"fixture module")
        llama = work / "llama-completion"
        llama.write_bytes(b"")
        sysfs = pci_tree(work / "sys", functions)
        result = work / "result"
        result.mkdir()
        (result / "cuda.out").write_text("".join(
            json.dumps({"call": name, "status": 0}) + "\n" for name in smoke.CUDA_CALLS))
        (result / "model-command.json").write_text(json.dumps({"returncode": 0}))
        (result / "model.out").write_text(smoke.EXPECTED_COMPLETION + "\n")
        (result / "model.log").write_text(model_text)
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(list(argv))
            if argv[0] == "/bin/insmod":
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            return SimpleNamespace(returncode=0, stdout=json.dumps(report), stderr="")

        real_path = Path

        def guest_path(*parts):
            # A revision that reads the kernel command line directly still has to
            # be drivable by this test, so the path is redirected, not just patched.
            return cmdline_file if parts == ("/proc/cmdline",) else real_path(*parts)

        sha256 = hashlib.sha256(module.read_bytes()).hexdigest()
        with patch.object(guest, "MODULE", module), \
                patch.object(guest, "CMDLINE", cmdline_file, create=True), \
                patch.object(guest, "SYSFS", sysfs, create=True), \
                patch.object(guest, "LLAMA", llama, create=True), \
                patch.object(guest, "RESULT", result), \
                patch.object(guest, "require_nodes", lambda cards, dev=None: None,
                             create=True), \
                patch.object(guest, "Path", guest_path), \
                patch.object(guest.subprocess, "run", fake_run):
            # `main` prints the record together with the terminal verdict, and that
            # is the line the host verifier parses.
            record = {"passed": True, **guest.run_guest(cards, sha256)}
        return record, calls, sha256

    def test_guest_bus_decides_the_address_of_one_and_two_cards(self):
        one = pci_tree(Path(self.enterContext(tempfile.TemporaryDirectory())) / "sys",
                       {"0000:01:00.0": ("0x10de", "0x1b87")})
        self.assertEqual(guest.discovered_bdfs(["gp104"], one),
                         [("gp104", "0000:01:00.0")])
        two = pci_tree(Path(self.enterContext(tempfile.TemporaryDirectory())) / "sys",
                       {"0000:01:00.0": ("0x10de", "0x15f8"),
                        "0000:02:00.0": ("0x10de", "0x1b87"),
                        "0000:00:1f.0": ("0x8086", "0xa0a1")})
        self.assertEqual(guest.discovered_bdfs(CARDS, two),
                         [("gp100", "0000:01:00.0"), ("gp104", "0000:02:00.0")])

    def test_a_card_that_is_absent_refuses_by_device_id(self):
        root = pci_tree(Path(self.enterContext(tempfile.TemporaryDirectory())) / "sys",
                        {"0000:01:00.0": ("0x10de", "0x1b87")})
        with self.assertRaisesRegex(smoke.Refused, "0x15f8"):
            guest.discovered_bdfs(["gp100"], root)

    def test_single_card_run_hands_the_discovered_address_to_every_stage(self):
        entries = [("gp104", "0000:01:00.0", "12,56")]
        record, calls, sha256 = self.chain(
            "gp104", {"0000:01:00.0": ("0x10de", "0x1b87")},
            "pascal_card_devices=gp104:0x1b87", card_report(entries, visible="0"),
            card_log(entries, tensor_split=False))
        insmod, namespace = calls
        self.assertIn("pci_target=0000:01:00.0", insmod)
        self.assertNotIn("0x1b87", " ".join(insmod))
        self.assertEqual([namespace[i + 1] for i, arg in enumerate(namespace)
                          if arg == "--bdf"], ["0=0000:01:00.0"])
        self.assertEqual([namespace[i + 1] for i, arg in enumerate(namespace)
                          if arg == "--gpu-node"], ["0=/dev/nvidia-rs-rmapi-gpu0"])
        self.assertEqual(record["bdf"], "0000:01:00.0")
        self.assertEqual([entry["bdf"] for entry in record["card_devices"]],
                         ["0000:01:00.0"])
        self.assertEqual(guest.verify_serial(serial(record), "gp104", sha256), record)

    def test_two_card_run_hands_both_discovered_addresses_to_every_stage(self):
        entries = [("gp100", "0000:01:00.0", "300,00"),
                   ("gp104", "0000:02:00.0", "120,50")]
        record, calls, sha256 = self.chain(
            CARDS, {"0000:01:00.0": ("0x10de", "0x15f8"),
                    "0000:02:00.0": ("0x10de", "0x1b87")},
            "pascal_card_devices=gp100:0x15f8,gp104:0x1b87",
            card_report(entries), card_log(entries))
        insmod, namespace = calls
        self.assertIn("pci_target=0000:01:00.0,0000:02:00.0", insmod)
        self.assertFalse(any("0x15f8" in arg or "0x1b87" in arg for arg in insmod))
        self.assertEqual([namespace[i + 1] for i, arg in enumerate(namespace)
                          if arg == "--bdf"], ["0=0000:01:00.0", "1=0000:02:00.0"])
        self.assertEqual([namespace[i + 1] for i, arg in enumerate(namespace)
                          if arg == "--gpu-node"],
                         ["0=/dev/nvidia-rs-rmapi-gpu0", "1=/dev/nvidia-rs-rmapi-gpu1"])
        self.assertEqual(record["bdf"], "0000:01:00.0")
        self.assertEqual([entry["bdf"] for entry in record["card_devices"]],
                         ["0000:01:00.0", "0000:02:00.0"])
        self.assertEqual([entry["cuda"] for entry in record["card_devices"]],
                         ["CUDA0", "CUDA1"])
        self.assertEqual(guest.verify_serial(serial(record), "gp100,gp104", sha256), record)

    def test_two_card_run_follows_the_guest_bus_not_the_staged_order(self):
        # The P104 on the first guest bus and the P100 on the second: the addresses
        # follow the passthrough, and the CUDA mask follows the guest bus too.
        entries = [("gp100", "0000:02:00.0", "300,00"),
                   ("gp104", "0000:01:00.0", "120,50")]
        record, calls, sha256 = self.chain(
            CARDS, {"0000:01:00.0": ("0x10de", "0x1b87"),
                    "0000:02:00.0": ("0x10de", "0x15f8")},
            "pascal_card_devices=gp100:0x15f8,gp104:0x1b87",
            card_report(entries, visible="1,0"), card_log(entries))
        insmod, _ = calls
        self.assertIn("pci_target=0000:02:00.0,0000:01:00.0", insmod)
        self.assertEqual(record["cuda_visible_devices"], "1,0")
        self.assertEqual(guest.verify_serial(serial(record), "gp100,gp104", sha256), record)

    def test_a_guest_started_for_other_cards_refuses(self):
        with self.assertRaisesRegex(smoke.Refused, "command line"):
            self.chain(CARDS, {"0000:01:00.0": ("0x10de", "0x15f8"),
                               "0000:02:00.0": ("0x10de", "0x1b87")},
                       "pascal_card_devices=gp104:0x1b87")

    def test_a_stage_that_names_another_address_refuses(self):
        entries = [("gp100", "0000:01:00.0", "300,00"),
                   ("gp104", "0000:02:00.0", "120,50")]
        report = card_report(entries)
        report["card_devices"][1]["bdf"] = "0000:09:00.0"
        with self.assertRaisesRegex(smoke.Refused, "0000:09:00.0"):
            self.chain(CARDS, {"0000:01:00.0": ("0x10de", "0x15f8"),
                               "0000:02:00.0": ("0x10de", "0x1b87")},
                       "pascal_card_devices=gp100:0x15f8,gp104:0x1b87",
                       report, card_log(entries))

    def test_native_nodes_are_required_for_every_card(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("nvidia-rs-rmapi-ctl", "nvidia-rs-rmapi-gpu0", "nvidia-rs-uvm"):
            (root / name).write_text("")
        with self.assertRaisesRegex(smoke.Refused, "nvidia-rs-rmapi-ctl"):
            guest.require_nodes(["gp100"], root)
        with patch.object(guest.stat, "S_ISCHR", lambda mode: True):
            guest.require_nodes(["gp100"], root)
            with self.assertRaises(FileNotFoundError):
                guest.require_nodes(["gp100", "gp104"], root)

    def test_inner_runner_takes_the_card_names_the_launcher_passes(self):
        seen = {}

        def fake_guest_cards(expected):
            seen["expected"] = expected
            return {card: "0000:01:00.0" for card, _ in expected}

        args = SimpleNamespace(cards=CARDS, llama=Path(__file__), model=Path(__file__),
                               cuda_smoke=Path(__file__), output=Path("/nonexistent"))
        with patch.object(smoke, "guest_cards", fake_guest_cards), \
                self.assertRaisesRegex(smoke.Refused, "SHA-256"):
            smoke.run_guest(args)
        self.assertEqual(seen["expected"], [("gp100", "0x15f8"), ("gp104", "0x1b87")])


if __name__ == "__main__":
    unittest.main()
