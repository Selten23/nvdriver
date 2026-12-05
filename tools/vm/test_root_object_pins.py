"""Unit gate for the root-object pins (`tools/check_root_object_pins.py`).

The kernel and guest ld lines keep C-called Rust symbols alive with an explicit
`-u <symbol>`; a rename that leaves a stale pin, or a resolution that drops a
pin, has reached modpost twice in this repository.  The checker reads the pins
and the sources, so it runs before any build.  The first test proves the tree is
clean, the second proves the checker actually fails on a stale pin.
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "tools" / "check_root_object_pins.py"


class RootObjectPinsTest(unittest.TestCase):
    def test_every_pinned_symbol_is_defined(self):
        proc = subprocess.run(
            [sys.executable, str(CHECKER), "--root", str(ROOT)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS:", proc.stdout)

    def test_a_stale_pin_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src/nvidia").mkdir(parents=True)
            (root / "src/nvidia/Makefile").write_text(
                "$(LD) -r $(foreach name,real no_such_symbol,-u nv_rs_$(name)) -o $@\n",
                encoding="utf-8",
            )
            (root / "src/nvidia/real.rs").write_text(
                'pub extern "C" fn nv_rs_real() {}\n', encoding="utf-8"
            )
            proc = subprocess.run(
                [sys.executable, str(CHECKER), "--root", str(root)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("MISSING DEFINITION: nv_rs_no_such_symbol", proc.stderr)
            self.assertNotIn("nv_rs_real", proc.stderr)


if __name__ == "__main__":
    unittest.main()
