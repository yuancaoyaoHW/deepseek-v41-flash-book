"""Chapter 16 part 7. Exercise selected CPU decisions, not end-to-end inference.

Run with Python 3.12 and the four upstream git repositories:
    python3.12 -IB scripts/check_engine_rules.py /path/to/DeepInfer /path/to/vllm /path/to/sglang /path/to/TensorRT-LLM
Reads only pinned git objects. Does not import GPU libraries or change any checkout.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import dataclasses
import logging
import subprocess
from types import SimpleNamespace as NS

SOURCES = Path(__file__).resolve().parents[1] / "sources"
ENGINES = json.loads((SOURCES / "engine_commits.json").read_text())
DEEPINFER = json.loads((SOURCES / "commits.json").read_text())["DeepInfer"]["commit"]
VLLM = ENGINES["vllm"]["commit"]
SGLANG = ENGINES["sglang"]["commit"]
TRTLLM = ENGINES["TensorRT-LLM"]["commit"]
PREFIX, LENGTH = 120 * 1024, 128 * 1024


def functions(repo, sha, path, names, **bindings):
    """Compile only the named definitions, supplying tiny stand-ins for callers.

    Annotations are postponed. Resolve the local ced_replay import from the
    pinned classes/functions passed in bindings, without importing the package.
    """
    src = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", repo, "cat-file", "blob", f"{sha}:{path}"]
    )
    tree = ast.parse(src, filename=path)
    defs = []
    for name in names.split():
        owner, _, attr = name.rpartition(".")
        parent = next(n for n in tree.body if getattr(n, "name", None) == owner) if owner else tree
        node = next(n for n in parent.body if getattr(n, "name", None) == attr)
        if isinstance(node, ast.FunctionDef):
            for child in node.body[:]:
                if isinstance(child, ast.ImportFrom) and child.module == "pyexecutor.ced_replay":
                    assert all(item.name in bindings for item in child.names)
                    node.body.remove(child)
        defs.append(node)
    # No top-level imports or initializers from the full engines are run.
    exec(compile(ast.Module(body=defs, type_ignores=[]), path, "exec"), bindings)
    return {node.name: bindings[node.name] for node in defs}


def check_deepinfer(repo):
    # The production prefix directory is not in this repository.
    env = NS(DEEPINFER_USE_NEXTN_DECODE=3, DEEPINFER_ZERO_OVERHEAD_SCHEDULING=True)
    size = functions(repo, DEEPINFER, "deepinfer/config.py", "_get_runtime_max_model_len",
                     envs=env)["_get_runtime_max_model_len"]
    reserve = functions(repo, DEEPINFER, "deepinfer/environ.py", "get_runtime_backtracking_tokens",
                        envs=env)["get_runtime_backtracking_tokens"]
    env.DEEPINFER_MAX_BACKTRACKING_TOKENS = 0
    assert (size(LENGTH) - LENGTH, reserve(5)) == (10, 16)
    env.DEEPINFER_ZERO_OVERHEAD_SCHEDULING = False
    assert (size(LENGTH) - LENGTH, reserve(5)) == (6, 16)
    print("DeepInfer: position allowance on/off = 10/6, ring reserve = 16")


def check_vllm(repo):
    mark = functions(repo, VLLM, "vllm/v1/core/sched/scheduler.py",
                     "Scheduler._mark_prefix_replay")["_mark_prefix_replay"]
    scheduler = NS(prefix_replay_tokens=128)
    request = NS()
    for hit, restored, expected in [(PREFIX, False, 128), (PREFIX, True, 0), (0, False, 0)]:
        assert mark(scheduler, request, hit, restored) == expected
        assert request.replay_start == (0 if restored else hit - expected)
    print("vLLM: replay with missing/restored window = 128/0")


def check_sglang(repo):
    features = NS(enable_encoder_swa_bounded_replay=True)
    helpers = functions(repo, SGLANG, "python/sglang/srt/model_executor/encoder_swa_replay.py",
                        "resets_swa_window replay_len prefill_replay_len",
                        get_exec=lambda: NS(features=features))
    replay = helpers["prefill_replay_len"]
    for slot, retracted, expected in [(None, False, 128), (5, False, 0), (5, True, 128)]:
        req = NS(kv=NS(req_pool_idx=slot), is_retracted=retracted)
        assert replay(req, PREFIX) == expected
    features.enable_encoder_swa_bounded_replay = False
    assert replay(req, PREFIX) == 0
    print("SGLang: replay on new slot/continuation/retraction = 128/0/128")


def check_trt(repo):
    base = "tensorrt_llm/_torch/"
    ced = functions(repo, TRTLLM, base + "pyexecutor/ced_replay.py",
                    "EncoderReplay EncoderCheckpoint encoder_replay_tokens requires_full_decoder_prefill",
                    dataclass=dataclasses.dataclass)
    helpers = functions(repo, TRTLLM, base + "attention/backends/sparse/csa2/cache_manager.py",
                        "_validate_encoder_replay_window CSA2CacheManager._resume_context_cache",
                        logger=logging.getLogger("ch16"), **ced)
    assert not ced["requires_full_decoder_prefill"](NS())
    assert ced["requires_full_decoder_prefill"](NS(py_return_context_logits=True))
    assert ced["requires_full_decoder_prefill"](NS(py_multimodal_data={}))
    validate = helpers["_validate_encoder_replay_window"]
    validate(True, 140, 128)
    try:
        validate(True, 140, 256)
    except ValueError as err:
        assert "tokens_per_block" in str(err)
    else:
        raise AssertionError("140 replay rows cannot cover 256-token blocks")
    # Two optional groups, even prefix. The physical allocator always succeeds.
    mgr = NS(_encoder_replay_enabled=True, _decoder_replay_window=140,
             _encoder_optional_groups=(0, 1), tokens_per_block=128,
             _resume_and_restore=lambda *args, **kw: True, layout=NS(window_size=128))
    ends = [(PREFIX, PREFIX, 0), (PREFIX, PREFIX-64, 64), (None, None, 140)]
    for a, b, expected in ends:
        req = NS(is_disagg_generation_init_state=False, is_dummy=False, is_first_context_chunk=True,
                 py_ced_replay=None, py_request_id=1, prompt_len=LENGTH)
        cache = NS(num_committed_tokens=PREFIX, reuse_status=[
            NS(endpoint_ranges=[] if x is None else [(PREFIX-128, x+1)]) for x in (a, b)
        ])
        assert helpers["_resume_context_cache"](mgr, req, cache)
        assert ced["encoder_replay_tokens"](req) == expected
    print("TensorRT-LLM: replay at endpoint/common earlier endpoint/no checkpoint = 0/64/140")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for project in ("deepinfer", "vllm", "sglang", "trtllm"):
        parser.add_argument(project)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required. Run without -O.")
    check_deepinfer(args.deepinfer)
    check_vllm(args.vllm)
    check_sglang(args.sglang)
    check_trt(args.trtllm)
