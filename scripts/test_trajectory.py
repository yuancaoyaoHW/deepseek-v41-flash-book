"""Chapter 19E, no model or third-party packages required."""
import json
from pathlib import Path
import unittest

from compare_trajectory import compare


def demo():
    return json.loads((Path(__file__).parent / "examples/trajectory.json").read_text(encoding="utf-8"))


class TrajectoryTest(unittest.TestCase):
    def test_first_bad_and_signed_cancellation(self):
        out = compare(demo(), .005)
        self.assertEqual((out["total"], out["active"]), (6, 3))
        self.assertEqual(out["matched"], dict(atol=.005, exceeded=2, first_position=4))
        self.assertAlmostEqual(out["RM"]["mean_abs"], .02/3)
        self.assertAlmostEqual(out["RM"]["mean_signed"], 0)
        self.assertAlmostEqual(out["RM"]["p95_abs"], .01)
        self.assertAlmostEqual(out["MF"]["max_abs"], .05)
        self.assertAlmostEqual(out["FC"]["max_abs"], .14)
        self.assertAlmostEqual(out["RC"]["max_abs"], .20)

    def test_at_boundary_and_masked_out(self):
        data = demo()
        data["R"]["logp"][0] = -100
        self.assertIsNone(compare(data, .01)["matched"]["first_position"])
        self.assertEqual(compare(data, .001)["matched"]["exceeded"], 2)
        self.assertEqual(compare(data, 0)["matched"]["exceeded"], 3)

    def test_incomparable(self):
        for key, value in (("tokens", 0), ("routes", "7,9"), ("versions", "v38"),
                           ("state", "unknown"), ("positions", 7), ("mask", 0),
                           ("logp", float("-inf")), ("logp", float("nan")), ("logp", 1)):
            data = demo()
            data["M"][key][3] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                compare(data, .1)
        for key in ("input_id", "score", "tokenizer", "sample"):
            data = demo()
            data["R"][key] = "another capture"
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(data, .1)

    def test_gaps_empty_and_invalid_fresh_state(self):
        for key, value in (("positions", [1, 2, 3, 5, 6, 7]), ("mask", [0]*6),
                           ("state", ["mixed"]*6), ("versions", ["v40"])):
            data = demo()
            for row in data.values():
                row[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(data, 1)


if __name__ == "__main__":
    unittest.main()
