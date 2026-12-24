"""Test the examples. Optionally compare to pinned DeepInfer functions with synthetic times."""
from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from performance import ROOT, plan, residuals, select, serve, sweep

EXAMPLES = Path(__file__).parent / "examples"
REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else None


def example(name):
    return [json.loads(line) for line in (EXAMPLES / name).read_text().splitlines()]


class Calculations(unittest.TestCase):
    def test_frontier(self):
        rows = list(residuals())
        self.assertEqual(len(rows), 34)
        self.assertEqual(max(rows, key=lambda r: r[3])[:3], ("ascend", "decode", 256))
        self.assertAlmostEqual(max(r[3] for r in rows), 39.3 * 256 / 9933 - 1)
        self.assertEqual(select("sm100", 150)[1][0], 128)
        self.assertEqual(select("ascend", 150)[1][0], 32)
        self.assertEqual(select("ascend", 360, 50), (None, None))

    def test_capacity(self):
        for h, expect in [("sm100", (64, 12, 64)), ("ascend", (32, 40, 64))]:
            case = plan(h, 200, 51200, 256, .9375, .8)
            self.assertEqual(tuple(case[k] for k in ("d_batch", "p_cards", "d_cards")), expect)
        for ceiling, ratio in [(1200, 2.64), (600, 2.69)]:
            case = plan("ascend", 0, 100000, 10, 0, .8, ceiling, batch=64)
            self.assertEqual(round(case["continuous"], 2), ratio)
        self.assertIsNone(plan("ascend", 200, 100000, 10, 0, .8, batch=64))
        self.assertEqual(plan("sm100", 0, 1000, 4, 1, .8)["p_cards"], 0)

    def test_events(self):
        rows = example("stream.jsonl")
        result = serve(rows, 1000, 150, 50)
        self.assertEqual((result["success_tokens_s"], result["good_tokens_s"]), (8, 5))
        self.assertEqual((result["timeouts"], result["good_requests_s"]), (1, 1))
        self.assertEqual(result["ttft_ms"], dict(p50=120, p95=220, p99=220))
        self.assertEqual((result["tpot_ms"]["p50"], result["itl_ms"]["p50"]), (20, 40))
        self.assertIsNone(serve(rows[2:], 1000, 150, 50)["tpot_ms"])
        for bad in [dict(end_ms=1001), dict(events=[[10, 0]]), dict(events=[[30, 1], [20, 1]])]:
            with self.assertRaises(ValueError):
                serve([dict(rows[0], **bad)], 1000, 150, 50)

    def test_fixed_only(self):
        row, = example("decode.jsonl")
        result = sweep(row, .75)
        self.assertEqual(round(result["d_tokens_s_device"]), 18003)
        self.assertEqual(round(result["full_acceptance"]), 22158)
        for bad in [dict(mtp_varlen=True), dict(cp=0), dict(decode_avg_sps=math.nan)]:
            with self.assertRaises(ValueError):
                sweep(dict(row, **bad), .75)
        with self.assertRaises(ValueError):
            sweep(dict(cp=1), .75)

    @unittest.skipUnless(REPO, "supply the DeepInfer Git directory for upstream checks")
    def test_upstream(self):
        sha = json.loads((ROOT / "sources/commits.json").read_text())["DeepInfer"]["commit"]
        self.assertEqual(sha, "cdd32f0ce5827ccdb817745d961d27c5353ec61e")
        env = {"pairwise": lambda values: zip(values, values[1:])}
        for path, names in [("benchmark.py", ["measure_prefill", "measure_decode"]),
                            ("sweep/plot_pareto.py", ["prefill_axes", "decode_axes", "decode_tau"])]:
            src = subprocess.check_output(["git", "--no-replace-objects", "-C", str(REPO),
                                           "cat-file", "blob", f"{sha}:examples/{path}"])
            funcs = [f for f in ast.walk(ast.parse(src)) if isinstance(f, ast.FunctionDef) and f.name in names]
            self.assertEqual(len(funcs), len(names))
            exec(compile(ast.Module(body=funcs, type_ignores=[]), path, "exec"), env)
        times = [0, .010, .021, .046, .058]
        env.update(stable_decode=[(t, i == 3) for i, t in enumerate(times)],
                   stable_prefill=[(4096, t, i == 3) for i, t in enumerate(times)])
        for cp in (1, 2):
            for batch in (8, 16, 32, 64, 128, 256):
                for nextn in (0, 3, 5):
                    env.update(cp_size=cp, args=SimpleNamespace(decode_num_requests=batch),
                               envs=SimpleNamespace(DEEPINFER_USE_NEXTN_DECODE=nextn))
                    row = dict(cp=cp, mtp_varlen=False, nextn=nextn, decode_num_requests=batch, prefill_batch_size=4096,
                               **env["measure_decode"](), **env["measure_prefill"]())
                    self.assertEqual(row["decode_window_steps"], 3)
                    self.assertEqual(row["prefill_window_tokens"], 12288)
                    for acceptance in (0, .5, .75, 1):
                        r = sweep(row, acceptance)
                        px, py, _ = env["prefill_axes"]([row])
                        dx, dy, _ = env["decode_axes"]([row], env["decode_tau"]([row], acceptance))
                        self.assertAlmostEqual(r["p_step_ms"], px[0])
                        self.assertAlmostEqual(r["p_tokens_s_device"], py[0])
                        self.assertAlmostEqual(r["user_tokens_s"], dx[0])
                        self.assertAlmostEqual(r["d_tokens_s_device"], dy[0])
                        self.assertAlmostEqual(r["full_acceptance"], row["decode_tokens_per_s_per_gpu"])
        env.update(stable_decode=[(0, False), (.01, True)], stable_prefill=[(0, 0, False), (1, .01, True)])
        self.assertEqual(env["measure_decode"](), {})
        self.assertEqual(env["measure_prefill"](), {})


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1], verbosity=2)
