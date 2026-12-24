"""Check appendices B–F on CPU. Optional argument: parent of DeepInfer and DeepEP-Ascend.
Only named expressions/definitions from the pinned Git objects run. Directory I/O in
the decode-curve exercise is replaced by an in-memory list and a recording callback.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import Future
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

from environment import reviewed_environment
from practice import analyze, paired, throughput

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "sources/commits.json").read_text(encoding="utf-8"))
CFG = json.loads((ROOT / "sources/hf_v41_flash/config.json").read_text(encoding="utf-8"))["text_config"]
ROWS = reviewed_environment(json.loads((ROOT / "sources/deepinfer_environ.json").read_text(encoding="utf-8")),
                            PINS["DeepInfer"]["blob_base"])


def reject(fn, arg):
    try:
        fn(arg)
    except ValueError:
        return
    raise AssertionError(f"accepted invalid input in {fn.__name__}")


def offline():
    assert len(ROWS) == 62 and len({x["category"] for x in ROWS}) == 16
    md = next((ROOT / "textbook").glob("附录C_*")).read_text(encoding="utf-8")
    for r in ROWS:
        line, = [l for l in md.splitlines() if l.startswith(f'| `{r["name"]}` |')]
        assert all(r[key] and r[key] in line for key in ("type", "default", "doc", "url", "usage"))
    capture = json.loads((ROOT / "scripts/examples/practice.json").read_text(encoding="utf-8"))
    data = analyze(capture)
    all_tasks, short, tools = data["quality"]
    assert all_tasks["passed"] == [150, 154] and all_tasks["delivered"] == [140, 136]
    assert all_tasks["cost"] == [10, 11] and all_tasks["deltaPP"] == 2
    assert [round(x, 2) for x in all_tasks["approx95PP"]] == [-1.92, 5.92]
    assert short["delivered"] == [92, 98] and tools["deltaPP"] == -5 and tools["approx95PP"] is None
    windows = data["windows"]
    assert [w["tokensPerSecond"] for w in windows] == [18000, 14000, 14000, 14000]
    assert [w["tokensPerRow"] for w in windows] == [2.8125, 2.8125, 2.1875, 2.625]
    bad = deepcopy(capture["quality"])
    bad[0]["late"][0] = 98
    reject(paired, bad)
    reject(paired, [])
    for key, value in (("steps", 0), ("seconds", 0), ("width", -1), ("rows", 0), ("committed", 10**9)):
        reject(throughput, dict(capture["windows"][0], **{key: value}))
    print("OK · 62 declarations, 16 groups, paired outcomes, costs and four throughput windows")


def pinned(repos):
    def source(file, name="DeepInfer"):
        sha = PINS[name]["commit"]
        content = subprocess.check_output(["git", "--no-replace-objects", "--no-lazy-fetch",
                                           "-C", str(repos / name), "cat-file", "blob", f"{sha}:{file}"])
        return ast.parse(content, filename=file)

    def definition(file, name, repo="DeepInfer", **env):
        tree = source(file, repo)
        item, = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name]
        item.decorator_list = []
        exec(compile(ast.Module(body=[item], type_ignores=[]), file, "exec"), env)
        return env[name]

    envsrc = source("deepinfer/environ.py")
    cls = next(n for n in envsrc.body if isinstance(n, ast.ClassDef) and n.name == "envs")
    names = {n.targets[0].id if isinstance(n, ast.Assign) else n.name: n.lineno
             for n in cls.body if isinstance(n, (ast.Assign, ast.FunctionDef))}
    assert names == {r["name"]: r["line"] for r in ROWS}
    for r in ROWS:
        path, loc = r["usage"].split("/" + PINS["DeepInfer"]["commit"] + "/")[1].split("#L")
        raw = subprocess.check_output(["git", "--no-replace-objects", "--no-lazy-fetch", "-C",
                                       str(repos / "DeepInfer"), "cat-file", "blob", PINS["DeepInfer"]["commit"]+":"+path])
        bounds = list(map(int, loc.split("-L")))
        assert 1 <= bounds[0] <= bounds[-1] <= len(raw.splitlines()), path
    envs = NS(DEEPINFER_MAX_BACKTRACKING_TOKENS=0, DEEPINFER_USE_NEXTN_DECODE=3)
    maximum = definition("deepinfer/model_config_loader.py", "get_max_nextn")
    reserve = definition("deepinfer/environ.py", "get_runtime_backtracking_tokens", envs=envs)
    ring = definition("deepinfer/worker/cache_engine.py", "get_inference_swa_block_size",
                      get_max_nextn=maximum, get_runtime_backtracking_tokens=reserve)
    test_cfg = dict(window_size=(CFG["sliding_window"], 0), dflash_cfg=dict(dspark_block_size=CFG["dspark_block_size"]))
    ast_check, = [n for n in ast.walk(source("deepinfer/worker/model_runner.py"))
                  if isinstance(n, ast.Assert) and n.lineno == 117]
    for width, expected in ((3, 144), (5, 144), (0, 129)):
        envs.DEEPINFER_USE_NEXTN_DECODE = width
        assert ring(test_cfg) == expected
        for back, keep, expected_check in ((0, 127, False), (0, 128, True), (13, 140, False), (13, 141, True)):
            envs.DEEPINFER_MAX_BACKTRACKING_TOKENS = back
            envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS = keep
            assert eval(compile(ast.Expression(ast_check.test), "model_runner.py", "eval"),
                        dict(envs=envs, self=NS(window_size=128))) == expected_check
        envs.DEEPINFER_MAX_BACKTRACKING_TOKENS = 0
    extra = definition("deepinfer/model_executor/eplb/__init__.py", "resolve_num_extra_experts")
    assert [extra(CFG["n_routed_experts"], v, 64) for v in (0, 8, 64, 65)] == [0, 64, 64, 128]
    dtype = NS(itemsize=1)
    asc = definition("deep_ep/buffers/engram.py", "get_storage_size_hint", repo="DeepEP-Ascend",
                     torch=NS(float8_e4m3fn=dtype, bfloat16=None, int16=NS(itemsize=2)),
                     _C=NS(get_num_allocation_alignment=lambda: 1), align=lambda x, a: x)
    for enp, expected in ((1, 188.83), (8, 23.60), (64, 2.95)):
        a = math.lcm(256, enp)
        shards = [math.ceil(n/a)*a//enp for n in CFG["engram_num_embeddings"]]
        sf_and_recv, table = asc(None, shards, 256, 1, 24, dtype, 4)
        assert round((sf_and_recv + table - 2*24*256)/2**30, 2) == expected
    print("OK · pinned source locations, prefill check, decode ring, EP padding and Ascend ENP payload")

    class Matcher:
        @staticmethod
        def aborted_matcher(message):
            return NS(is_aborted=lambda: True, aborted_msg=message)

    clock = NS(monotonic=lambda: 0)
    wrapper = definition("deepinfer/structure_output/matcher.py", "XGrammarMatcherFuture",
                         DEEPINFER_XGRAMMAR_TIMEOUT=20, time=clock, XGrammarMatcher=Matcher,
                         logger=NS(debug=lambda s: None))
    work = Future()
    work.set_running_or_notify_cancel()
    f = wrapper(work)
    clock.monotonic = lambda: 21
    assert f.try_result().is_aborted() and work.running()
    f.release()
    assert work.running()

    deleted = []
    names = ["a"*64 + "." + "b"*32 + "." + str(t) for t in (14000, 6000, 100)]
    # No real directory is listed, opened or modified.
    mock = NS(listdir=lambda _: names + ["trace.json"], path=os.path, remove=deleted.append)
    cache_type = definition("deepinfer/worker/decode_perf_cache.py", "DecodePerfCache", os=mock,
                            _is_hex=definition("deepinfer/worker/decode_perf_cache.py", "_is_hex"))
    instance = cache_type.__new__(cache_type)
    instance.cache_dir = "virtual"
    instance._cleanup(15000, 3600 + 7200)
    assert [os.path.basename(p) for p in deleted] == [names[-1], "trace.json"]
    print("OK · simulated Future timeout and directory cleanup with intercepted removals")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repos", nargs="?", type=Path)
    args = cli.parse_args()
    if not __debug__:
        cli.error("enable assertions")
    offline()
    if args.repos:
        if sys.version_info < (3, 12):
            cli.error("upstream source requires Python 3.12+ syntax")
        pinned(args.repos)
