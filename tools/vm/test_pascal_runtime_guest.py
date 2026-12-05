"""Offline staging and serial acceptance tests for the Pascal runtime guest."""

import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import pascal_runtime_guest as guest
import prepare_pascal_runtime as prepare
from pascal_runtime_smoke import CUDA_CALLS, EXPECTED_COMPLETION, Refused


SHA = "1" * 64
POSITIVE = {
    "passed": True, "card": "gp104", "bdf": "0000:03:00.0",
    "module_sha256": SHA, "native_uvm": True, "runtime_rc": 0, "cuda_rc": 0,
    "model_rc": 0, "layers": "7/7", "generated_tokens": 8, "cuda_model_mib": "12.56",
    "completion": EXPECTED_COMPLETION,
    "cuda_calls": [{"call": name, "status": 0} for name in CUDA_CALLS],
    # One durable record per staged card: every card must be present, on its own
    # ordinal, with its own model memory. Single-card records keep this shape.
    "card_devices": [{"card": "gp104", "device_id": "0x1b87", "bdf": "0000:03:00.0",
                      "cuda": "CUDA0", "model_mib": "12.56"}],
    "devices": [{"cuda": "CUDA0", "bdf": "0000:03:00.0", "model_mib": "12.56"}],
}


def serial(value):
    return "boot\r\n" + guest.PREFIX + json.dumps(value) + "\r\n"


class RuntimeGuestTests(unittest.TestCase):
    def test_complete_record_survives_reset(self):
        log = serial(POSITIVE) + "QEMU: guest reset\n"
        self.assertEqual(guest.verify_serial(log, "gp104", SHA), POSITIVE)

    def test_rejects_missing_duplicate_and_bad_evidence(self):
        logs = [
            "boot only",
            serial(POSITIVE) * 2,
            serial({**POSITIVE, "runtime_rc": 1}),
            serial({**POSITIVE, "native_uvm": False}),
            serial({**POSITIVE, "bdf": "0000:01:00.0"}),
            serial({**POSITIVE, "layers": "6/7"}),
            serial({**POSITIVE, "cuda_model_mib": "0,00"}),
            serial({**POSITIVE, "cuda_calls": POSITIVE["cuda_calls"][:-1]}),
            serial({**POSITIVE, "module_sha256": "2" * 64}),
        ]
        for log in logs:
            with self.subTest(log=log), self.assertRaises(Refused):
                guest.verify_serial(log, "gp104", SHA)

    def test_guest_refusal_preserves_primary_diagnostic(self):
        log = serial({"passed": False, "error": "target PCI function absent"})
        with self.assertRaisesRegex(Refused, "guest refused: target PCI function absent"):
            guest.verify_serial(log, "gp104", SHA)

    def test_module_sha_refused_before_pci_or_load(self):
        with tempfile.TemporaryDirectory() as root:
            module = Path(root) / "nvidia_rs.ko"
            module.write_bytes(b"fixture")
            with patch.object(guest, "MODULE", module), \
                 patch.object(Path, "read_text", return_value="pascal_runtime_smoke_guest=1"), \
                 patch.object(guest, "require_pci") as pci, \
                 patch.object(guest.subprocess, "run") as load, self.assertRaises(Refused):
                guest.run_guest("gp104", SHA)
            pci.assert_not_called()
            load.assert_not_called()

    def test_gp104_firmware_requires_sec2_and_devinit_loader_records(self):
        def pack(records, offset_override=None):
            data_start = 48 + len(records) * 64
            header = b"NVRSFW01" + struct.pack("<II", 1, len(records)) + bytes(32)
            table = b"".join(
                struct.pack("<8I32x", index, bundle, tag, 1, 1, 0,
                            data_start + index if offset_override is None else offset_override, 0)
                for index, (bundle, tag) in enumerate(records)
            )
            return header + table + b"x" * len(records)

        sec2 = ((0x011401D8, 0x12), (0x011401D8, 0x23))
        devinit = ((0x011432E0, 0x12), (0x011432E0, 0x23))
        # The 12-record gp10x container staged for the P104-100 until then: the SEC2 pair is
        # there, the Devinit PMU boot loader of bundle 0x011432E0 is not, so the GP104
        # first-open Devinit cannot run and the guest must not be staged with it.
        p104_pack = sec2 + ((0x01143308, 0x12), (0x01143308, 0x23))
        with tempfile.TemporaryDirectory() as root:
            artifact = Path(root) / "gp10x.fw"
            for accepted in (sec2 + devinit, devinit + sec2):
                artifact.write_bytes(pack(accepted))
                prepare.require_gp104_loaders(artifact)
            for data in (pack(sec2), pack(devinit), pack(p104_pack),
                         pack((sec2[0], devinit[0])),
                         pack(sec2 + devinit, 12),
                         pack(sec2 + devinit)[:-1], pack(sec2 + devinit)[:50]):
                with self.subTest(data=data), self.assertRaises(SystemExit):
                    artifact.write_bytes(data)
                    prepare.require_gp104_loaders(artifact)

    def test_staged_plans_do_not_add_an_unrequested_bridge_or_passthrough(self):
        out = Path("/scratch/staged")
        qemu = Path("/bin/qemu-system-x86_64")
        plan = prepare.qemu_plan(out, qemu, "gp104", None, Path("/llama"))
        self.assertIn("q35,accel=tcg", plan)
        shares = [plan[i + 1] for i, arg in enumerate(plan) if arg == "-virtfs"]
        self.assertEqual(len(shares), 2)
        self.assertTrue(all("readonly=on" in share for share in shares))
        self.assertFalse(any("vfio-pci" in arg or "mount_tag=repo" in arg for arg in plan))
        pci = prepare.qemu_plan(out, qemu, "gp104", "0000:02:00.0", Path("/llama"))
        self.assertIn("vfio-pci,host=0000:02:00.0,bus=rp1", pci)
        self.assertIn("pascal_runtime_smoke_guest=1", pci[-1])
        self.assertIn("pascal_card_devices=gp104:0x1b87", pci[-1])
        self.assertIn("/dev/nvidia-rs-uvm",
                      guest.command(["gp104"], {"gp104": POSITIVE["bdf"]}))


if __name__ == "__main__":
    unittest.main()
