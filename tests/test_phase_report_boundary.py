"""Phase-shift divergence must include the last pre-transition emission."""
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "origin_engine_monolith.py"
spec = importlib.util.spec_from_file_location("oe_phase_boundary", SOURCE)
assert spec is not None and spec.loader is not None
oe = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = oe
spec.loader.exec_module(oe)


def record(payload, grammar, fired=False):
    return {"payload": payload, "meta": {
        "phase_fired": fired, "grammar_mode": grammar,
        "target_d": 0.4, "alphabet_len": 25,
        "alphabet_hash": "synthetic", "alphabet_sample": "ABCDE",
    }}


class PhaseBoundaryTests(unittest.TestCase):
    def test_later_first_fire_includes_its_old_grammar_payload(self):
        outputs = [
            record("aaaa", "grammar_phase0"),
            record("bbbb", "grammar_phase0", True),
            record("aaaa", "grammar_phase1"),
        ]
        report = oe.test_phase_shift(outputs)
        self.assertEqual(report.details["first_fire_at"], 2)
        self.assertEqual(report.details["cross_divergence"], 0.5)

    def test_first_cycle_fire_already_includes_its_payload(self):
        outputs = [
            record("bbbb", "grammar_phase0", True),
            record("aaaa", "grammar_phase1"),
        ]
        self.assertEqual(oe.test_phase_shift(outputs).details["cross_divergence"], 1.0)

    def test_final_cycle_fire_has_no_post_sample(self):
        outputs = [
            record("aaaa", "grammar_phase0"),
            record("bbbb", "grammar_phase0", True),
        ]
        with patch.object(oe, "norm_dist", wraps=oe.norm_dist) as distance:
            report = oe.test_phase_shift(outputs)
        self.assertEqual(report.details["cross_divergence"], 0.0)
        distance.assert_not_called()

    def test_real_seeded_transition_uses_both_old_grammar_emissions(self):
        engine = oe.OriginEngine(seed=42)
        engine.phase.crit = float("inf")
        first = engine.cycle()
        engine.phase.crit = 0.0
        transition = engine.cycle()
        engine.phase.crit = float("inf")
        after = engine.cycle()
        self.assertFalse(first.meta["phase_fired"])
        self.assertTrue(transition.meta["phase_fired"])
        self.assertEqual(first.meta["grammar_mode"], transition.meta["grammar_mode"])
        self.assertNotEqual(transition.meta["grammar_mode"], after.meta["grammar_mode"])
        outputs = [{"payload": item.payload, "meta": item.meta}
                   for item in (first, transition, after)]
        with patch.object(oe, "norm_dist", wraps=oe.norm_dist) as distance:
            oe.test_phase_shift(outputs)
        self.assertEqual([call.args for call in distance.call_args_list],
                         [(first.payload, after.payload),
                          (transition.payload, after.payload)])


if __name__ == "__main__":
    unittest.main()
