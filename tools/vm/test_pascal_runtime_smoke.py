"""Offline regression fixtures for the Pascal guest smoke criteria."""

import json
import os
import subprocess
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import pascal_runtime_smoke as smoke


BDF = "0000:03:00.0"
DEVICE = f"llama_prepare_model_devices: using device CUDA0 (NVIDIA P104-100) ({BDF})"
LOG = f"""{DEVICE}
load_tensors: offloaded 7/7 layers to GPU
load_tensors: CUDA0 model buffer size = 0,00 MiB
{DEVICE}
load_tensors: offloaded 7/7 layers to GPU
load_tensors: CUDA0 model buffer size = 12,56 MiB
sampler seed: 4294967295
    top_k = 40, temp = 0,000
generate: n_ctx = 256, n_batch = 16, n_predict = 8, n_keep = 1
common_perf_print: eval time = 12,87 ms / 7 runs
"""


class SmokeTests(unittest.TestCase):
    def test_command_matches_stock_flags_and_selects_cuda0(self):
        self.assertEqual(
            smoke.model_command("llama-completion", "test.gguf"),
            [
                "llama-completion", "-m", "test.gguf", "-p", "Once upon a time",
                "-n", "8", "-c", "64", "-b", "16", "-ub", "16", "-t", "2",
                "-fa", "off", "-ngl", "all", "--no-warmup", "-no-cnv",
                "--no-display-prompt", "--seed", "42", "--temp", "0",
                "--verbose", "--device", "CUDA0",
            ],
        )

    def test_sizing_pass_is_not_final_allocation(self):
        result = smoke.check_model(0, smoke.EXPECTED_COMPLETION + "\n", LOG, BDF)
        self.assertEqual(result["cuda_model_mib"], "12,56")
        self.assertEqual(result["generated_tokens"], 8)

    def test_model_rejects_ambiguous_evidence(self):
        cases = [
            (1, smoke.EXPECTED_COMPLETION, LOG, BDF),
            (0, "", LOG, BDF),
            (0, smoke.EXPECTED_COMPLETION, LOG, "0000:01:00.0"),
            (0, smoke.EXPECTED_COMPLETION, LOG.replace("12,56", "0,00"), BDF),
            (0, smoke.EXPECTED_COMPLETION, LOG.replace("7/7", "6/7"), BDF),
            (0, smoke.EXPECTED_COMPLETION, LOG.replace("7 runs", "6 runs"), BDF),
            (0, smoke.EXPECTED_COMPLETION, LOG.replace("temp = 0,000", "temp = 0,800"), BDF),
            (0, smoke.EXPECTED_COMPLETION, LOG.replace("n_predict = 8", "n_predict = 9"), BDF),
            (0, smoke.EXPECTED_COMPLETION, LOG + "0.00.012.345 E runtime error\n", BDF),
            (0, smoke.EXPECTED_COMPLETION, LOG.replace("CUDA0", "CUDA1", 1), BDF),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(smoke.Refused):
                smoke.check_model(*case)

    def test_cuda_requires_cleanup_and_verified_copy(self):
        events = [{"call": name, "status": 0} for name in smoke.CUDA_CALLS]
        as_json = lambda: "\n".join(map(json.dumps, events))
        smoke.check_cuda(0, as_json())
        events[-1]["status"] = 1
        with self.assertRaises(smoke.Refused):
            smoke.check_cuda(0, as_json())
        events.pop()
        with self.assertRaises(smoke.Refused):
            smoke.check_cuda(0, as_json())

    def test_partial_cuda_trace_records_exact_call_or_timeout(self):
        prefix = "\n".join(json.dumps({"call": name, "status": 0})
                           for name in smoke.CUDA_CALLS[:2])
        failure = json.dumps({"call": "cuDevicePrimaryCtxRetain", "status": 801})
        self.assertIn("cuDevicePrimaryCtxRetain returned 801", smoke.cuda_progress(prefix + "\n" + failure))
        self.assertIn("awaiting cuDevicePrimaryCtxRetain", smoke.cuda_progress(prefix))
        self.assertEqual(smoke.cuda_progress('{"call":"cuDeviceGet","status":0}'),
                         "CUDA last successful call none")

        def time_out(*_args, stdout, **_kwargs):
            stdout.write(prefix.encode())
            stdout.flush()
            raise subprocess.TimeoutExpired("cuda", 15)

        with tempfile.TemporaryDirectory() as tmp, patch.object(smoke.subprocess, "run", side_effect=time_out):
            with self.assertRaisesRegex(smoke.Refused, "timed out.*awaiting cuDevicePrimaryCtxRetain"):
                smoke.run_capture(["cuda"], {}, 15, Path(tmp), "cuda")

    @unittest.skipUnless(os.environ.get("PASCAL_STOCK_SMOKE"), "no stock log directory")
    def test_stock_captures_offline(self):
        root = Path(os.environ["PASCAL_STOCK_SMOKE"])
        for index, bdf in enumerate(("0000:02:00.0", "0000:03:00.0")):
            with self.subTest(bdf=bdf):
                # The fixture directory stores stdout/stderr. The reported
                # successful exit code is supplied by the test.
                output = (root / f"gpu-{index}.out").read_text()
                log = (root / f"gpu-{index}.log").read_text()
                smoke.check_model(0, output, log, bdf)
                # Any other guest address must be refused, and the same log passes
                # once it states that address. The card table has no address to
                # borrow for this, so the fixture names one explicitly.
                guest_bdf = ("0000:01:00.0", "0000:03:00.0")[index]
                if guest_bdf != bdf:
                    with self.assertRaises(smoke.Refused):
                        smoke.check_model(0, output, log, guest_bdf)
                    smoke.check_model(0, output, log.replace(bdf, guest_bdf), guest_bdf)


if __name__ == "__main__":
    unittest.main()
