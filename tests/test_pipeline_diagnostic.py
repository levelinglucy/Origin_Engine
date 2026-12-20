"""Malformed pipeline strings must remain readable diagnostics."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ENTRY = Path(__file__).resolve().parents[1] / "origin_engine_monolith.py"


class PipelineDiagnosticTests(unittest.TestCase):
    def test_invalid_pipeline_diagnostics_are_two_lines(self):
        for value in ("\ud800", "\udfff", "bad\nline", "bad\rline",
                      "\x1b[31m", "bad\u2028line", ["P", "Ψ"],
                      ["\ud800"], {"x": "\udfff"}, None, True, 1):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                spec = root / "spec.json"
                spec.write_text(json.dumps({"pipeline": value}), encoding="utf-8")
                run = subprocess.run(
                    [sys.executable, str(ENTRY), "--spec", str(spec),
                     "--cycles", "1", "--seed", "42"],
                    cwd=root, capture_output=True, encoding="utf-8",
                    env={**os.environ, "PYTHONIOENCODING": "utf-8:strict"},
                    timeout=45, check=False,
                )
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertEqual(run.stderr, "")
                self.assertEqual(run.stdout.splitlines(), [
                    "Spec validation errors:",
                    f"- Pipeline mismatch: {value!r} != {['P', 'S', 'U', 'Σ', 'C', 'Ψ']}",
                ])
                self.assertEqual(set(root.iterdir()), {spec})


if __name__ == "__main__":
    unittest.main()
