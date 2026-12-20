"""CLI regression: external JSON decoder depth exhaustion is a usage error."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import origin_engine_monolith as engine


class ExternalJsonDepthTests(unittest.TestCase):
    def test_depth_error_is_option_specific_and_precedes_generation(self):
        # Do not rely on a particular Python version's C-stack depth limit.
        # Inject precisely the exception actually raised by exhausted decoders.
        for option, loader in (("--spec", "load_spec"), ("--prompts", "read_jsonl")):
            with self.subTest(option=option):
                stdout, stderr = io.StringIO(), io.StringIO()
                with (
                    patch.object(sys, "argv", ["origin_engine_monolith.py", option, "synthetic.json", "--cycles", "1"]),
                    patch.object(engine, loader, side_effect=RecursionError("decoder depth exhausted")) as decode,
                    patch.object(engine, "OriginEngine") as constructor,
                    contextlib.redirect_stdout(stdout),
                    contextlib.redirect_stderr(stderr),
                ):
                    with self.assertRaises(SystemExit) as stopped:
                        engine.main()
                    self.assertEqual(stopped.exception.code, 2)
                    decode.assert_called_once_with("synthetic.json")
                    constructor.assert_not_called()
                self.assertEqual(stdout.getvalue(), "")
                self.assertIn(option + " could not be loaded", stderr.getvalue())
                self.assertIn("decoder depth exhausted", stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
