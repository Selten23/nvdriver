"""Offline tests for the guest teardown and the second load.

These never touch a kernel module: they pin the contract that the teardown reports what
the kernel said instead of raising, that every staged card is unbound before the module
is removed, and that a passing run's record is printed before the teardown starts, so a
teardown defect cannot take the run's evidence with it.
"""

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import pascal_runtime_guest as guest

BDFS = [("gp100", "0000:01:00.0"), ("gp104", "0000:02:00.0")]
SHA = "1" * 64
REFUSED = SimpleNamespace(returncode=1,
                          stderr="rmmod: ERROR: Module nvidia_rs is in use")
REMOVED = SimpleNamespace(returncode=0, stderr="")


def harness(root, counts, runs):
    """A guest tree and the patches that make `unload_driver` runnable offline.

    `runs` is the `subprocess.run` side effect: a list of results, or a callable that
    takes the argv. A callable lets a test model devtmpfs, which removes the module's
    nodes when the module actually goes.
    """
    dev = root / "dev"
    dev.mkdir(parents=True)
    (dev / "nvidia-rs-rmapi-gpu0").write_text("")
    (dev / "nvidia-rs-uvm").write_text("")
    drivers = root / "drivers" / guest.MODULE_NAME
    drivers.mkdir(parents=True)
    (drivers / "unbind").write_text("")
    remaining = iter(counts)
    return dev, drivers, [
        patch.object(guest, "DEV", dev),
        patch.object(guest, "DRIVER_SYSFS", drivers),
        patch.object(guest, "discovered_bdfs", return_value=BDFS),
        patch.object(guest, "module_use_count", side_effect=lambda: next(remaining)),
        patch.object(Path, "exists", return_value=True),
        patch.object(guest.subprocess, "run", side_effect=runs),
    ]


class TeardownTests(unittest.TestCase):
    def test_refused_rmmod_while_bound_then_unbind_then_remove(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev, drivers, patches = harness(root, [2, 0, None], [REFUSED, REMOVED])
            calls = []

            def fake_run(argv, **_kwargs):
                calls.append(list(argv))
                if len(calls) == 1:
                    return REFUSED
                for node in dev.glob("nvidia-rs-*"):
                    node.unlink()
                return REMOVED

            patches[-1] = patch.object(guest.subprocess, "run", side_effect=fake_run)
            for item in patches:
                item.start()
                self.addCleanup(item.stop)
            report = guest.unload_driver(["gp100", "gp104"])
            self.assertEqual((drivers / "unbind").read_text(), "0000:02:00.0\n")
            self.assertEqual([argv[0] for argv in calls],
                             ["/bin/rmmod", "/bin/rmmod"])
        # The first rmmod is attempted while both cards are still bound, and the kernel's
        # refusal is recorded rather than raised.
        self.assertEqual(report["rmmod_while_bound_rc"], 1)
        self.assertIn("in use", report["rmmod_while_bound_stderr"])
        self.assertEqual([entry["bdf"] for entry in report["unbind"]],
                         ["0000:01:00.0", "0000:02:00.0"])
        self.assertEqual([entry["rc"] for entry in report["unbind"]], [0, 0])
        self.assertEqual(report["module_use_count_before"], 2)
        self.assertEqual(report["module_use_count_after_unbind"], 0)
        self.assertEqual(report["rmmod_rc"], 0)
        self.assertIsNone(report["module_use_count_after"])
        self.assertEqual(report["nodes_after"], {})
        self.assertEqual(report["nvidia_nodes_after"], [])
        self.assertTrue(report["rmmod_available"])

    def test_a_module_that_stays_bound_is_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev, _, patches = harness(Path(tmp), [2, 2, 2], [REFUSED, REFUSED])
            for item in patches:
                item.start()
                self.addCleanup(item.stop)
            report = guest.unload_driver(["gp100", "gp104"])
        self.assertEqual(report["rmmod_rc"], 1)
        self.assertEqual(report["module_use_count_after"], 2)
        self.assertIn("nvidia-rs-rmapi-gpu0", report["nodes_after"])

    def test_lifecycle_prints_the_run_before_touching_the_module(self):
        result = {"passed": True, "cards": ["gp100", "gp104"], "layers": "7/7",
                  "perf": {"decode_tok_s": 1.0}}
        teardown = {"module_use_count_after": None, "nodes_after": {}}
        stream = io.StringIO()
        with patch.object(guest, "unload_driver", return_value=teardown) as unload, \
             contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            rc = guest.lifecycle(["gp100", "gp104"], SHA, result)
        self.assertEqual(rc, 0)
        unload.assert_called_once()
        lines = [line for line in stream.getvalue().splitlines() if line.startswith("PASCAL_")]
        self.assertEqual([line.split(" ", 1)[0] for line in lines],
                         ["PASCAL_PARITY_RUN", "PASCAL_PARITY_UNLOAD_START",
                          "PASCAL_PARITY_UNLOAD", guest.PREFIX.strip()])
        record = json.loads(lines[-1][len(guest.PREFIX):])
        self.assertIs(record["passed"], True)
        self.assertEqual(record["teardown_rc"], 0)
        self.assertEqual(record["unload"], teardown)

    def test_a_failed_reload_is_recorded_and_priced_into_the_exit_code(self):
        result = {"passed": True, "cards": ["gp100", "gp104"]}
        teardown = {"module_use_count_after": None}
        stream = io.StringIO()
        with patch.object(guest, "unload_driver", return_value=teardown), \
             patch.object(guest, "reload_driver",
                          return_value={"passed": False, "error": "no nodes"}), \
             patch.object(guest, "cmdline_value",
                          side_effect=lambda name, default: "1" if name ==
                          "pascal_reload_check" else default), \
             contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            rc = guest.lifecycle(["gp100", "gp104"], SHA, result)
        self.assertEqual(rc, 1)
        record = json.loads(stream.getvalue().split(guest.PREFIX)[-1])
        self.assertIs(record["passed"], True)       # the smoke itself still passed
        self.assertEqual(record["teardown_rc"], 1)  # the teardown verdict is separate
        self.assertEqual(record["reload"], {"passed": False, "error": "no nodes"})

    def test_a_module_that_was_already_removed_is_not_a_failure(self):
        result = {"passed": True, "cards": ["gp100", "gp104"]}
        stream = io.StringIO()
        with patch.object(guest, "unload_driver",
                          return_value={"module_use_count_after": None}), \
             patch.object(guest, "cmdline_value",
                          side_effect=lambda name, default: default), \
             contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            self.assertEqual(guest.lifecycle(["gp100", "gp104"], SHA, result), 0)

    def test_the_result_directory_is_kept_aside_before_a_second_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / "pascal-smoke"
            result.mkdir()
            (result / "model.out").write_text("first")
            with patch.object(guest, "RESULT", result):
                guest.clear_result_dir()
                self.assertFalse(result.exists())
                self.assertEqual(
                    (result.with_name("pascal-smoke-first") / "model.out").read_text(),
                    "first")
                # A second call must not fail on the copy that is already kept.
                result.mkdir()
                (result / "second").write_text("y")
                guest.clear_result_dir()
                self.assertTrue(
                    (result.with_name("pascal-smoke-first") / "second").exists())


if __name__ == "__main__":
    unittest.main()
