"""Replay pinned Python control flow on CPU. No torch, model, compiler or device."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, deque
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "scripts/examples/training.json"
PINS = json.loads((ROOT / "sources/commits.json").read_text(encoding="utf-8"))


def source(repos, name, file):
    sha = PINS[name]["commit"]
    # Read the exact tracked file, even when the checkout has local modifications.
    return ast.parse(subprocess.check_output(
        ["git", "--no-replace-objects", "-C", str(repos / name), "cat-file", "blob", f"{sha}:{file}"]), filename=file)


def definitions(tree, names, **env):
    nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert sorted(n.name for n in nodes) == sorted(names)
    for n in nodes:
        n.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<pinned functions>", "exec"), env)
    return env


def image_cases(repos):
    tree = source(repos, "DeepInfer", "deepinfer/ve/processor/image_processor.py")
    layout = definitions(tree, ["ImageLayout", "expanded_image_token_len", "_layout_from_pixels",
                                "solve_resize_ratio", "safe_resize", "compute_image_layout"],
                         math=math, NamedTuple=NamedTuple)["compute_image_layout"]
    sizes = [(1344, 1344), (3024, 588), (800, 800), (512, 512), (588, 3024)]
    results = [dict(w=w, h=h, **layout(w, h, 14, 3, 1024, 544 * 544)._asdict()) for w, h in sizes]
    assert [r["num_tokens"] for r in results[:4]] == [994, 1024, 422, 184]
    return results


class Rows(list):
    """The test's single 4-row slice is a writable view, as in torch."""
    def __getitem__(self, key):
        if key == slice(None, len(self)):
            return self
        return super().__getitem__(key)


def mask_cases(repos):
    tree = source(repos, "DeepInfer", "deepinfer/structure_output/mask.py")
    prepare = definitions(tree, ["prepare_so_masks"],
                          prepare_so_rows=lambda seqs: (list(enumerate(seqs)), [2]))["prepare_so_masks"]
    results = []
    for reject in (8, 7, 9, None):
        history, events = [], []

        def accept(token):
            events.append(f"try {token}")
            if token == reject:
                return False
            history.append(token)
            return True

        def fill(mask, row):
            events.append(f"fill {row}")
            mask[row] = history.copy()
            return True

        def rollback(n):
            events.append(f"rollback {n}")
            del history[len(history) - n:]

        matcher = NS(accept_token=accept, is_aborted=lambda: False, constrained=lambda: True,
                     fill_vocab_mask=fill, rollback=rollback)
        seq = NS(seqlen_q=4, last_accepted_token=[5], last_output_token=6,
                 last_next_n_token=[7, 8, 9], so_matcher=matcher)
        buf = NS(capacity=4, bitmask=Rows([None] * 4), row_mask=Rows([False] * 4),
                 wait_for_read=lambda: None, reset=lambda: None)
        status = prepare(buf, NS(selected_token_indices=NS(numel=lambda: 4)), [seq], is_prompt=False)
        assert status == [2] and history == [5, 6]
        assert buf.row_mask == [i < ((reject or 10) - 6) for i in range(4)]
        results.append(dict(reject=reject, rows=buf.bitmask, events=events))
    return results


class Recorder:
    """Record chunk calls in local order. No simulated device time."""
    def __init__(self, rank, num_ranks):
        self.rank, self.num_ranks = rank, num_ranks
        self.is_last_rank = rank == self.num_ranks - 1
        self.events, self.waiting = [], deque()
        self.index = Counter()

    def record(self, op, phase):
        idx = self.index[op, phase]
        self.index[op, phase] += 1
        return f"{op}{phase}.{idx}"

    def _forward_chunk(self, phase, **options):
        self.events.append(self.record("F", phase))

    def _backward_chunk(self, phase, enable_zb=False, **options):
        event = self.record("B", phase)
        if enable_zb:
            self.waiting.append("W" + event[1:])
            event = "D" + event[1:]
        self.events.append(event)

    def _forward_backward_chunk(self, first, second, **options):
        self.events.append(self.record("F", first) + "+" + self.record("B", second))

    def _weight_chunk(self):
        self.events.append(self.waiting.popleft())

    def _ignore_p2p(self, phase):
        pass

    _recv_forward = _send_forward = _send_backward = _ignore_p2p


def schedule(repos, num_ranks=4, num_chunks=10):
    tree = source(repos, "DualPipe", "dualpipe/dualpipev.py")
    step = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "step")
    # Keep rank setup, original chunk-count assertion and all eight loops. Stub tensor work.
    nodes = [n for n in step.body if 316 <= n.lineno <= 318 or 330 <= n.lineno <= 395]
    code = compile(ast.Module(body=nodes, type_ignores=[]), "dualpipev.py", "exec")

    def trace(rank, chunks):
        rec = Recorder(rank, num_ranks)
        exec(code, dict(self=rec, num_chunks=chunks))
        assert not rec.waiting
        assert all(rec.index[op, p] == chunks for op in "FB" for p in (0, 1))
        return rec.events

    try:
        trace(0, num_ranks * 2 - 1)
    except AssertionError as exc:
        assert f"num_chunks={num_ranks * 2 - 1}" in str(exc)
    else:
        raise AssertionError("expected chunk-count check")
    for rank in range(num_ranks):
        trace(rank, num_ranks * 2)
    return [trace(rank, num_chunks) for rank in range(num_ranks)]


def check_gates(repos):
    def expr(path, pred):
        n, = [n for n in ast.walk(source(repos, "DeepInfer", "deepinfer/model_executor/" + path))
              if pred(n)]
        return compile(ast.Expression(n.value), path, "eval")

    fusion = expr("models/v4_modules/attn.py", lambda n: isinstance(n, ast.Assign) and
                  getattr(n.targets[0], "attr", "") == "use_fused_norm_rope_attn_rope_cast")
    reduction = expr("parallel_utils/userbuffer.py",
                     lambda n: isinstance(n, ast.keyword) and n.arg == "allow_multiple_reduction")
    envs = NS(DEEPINFER_BATCH_INVARIANT=True)
    for sparse in (False, True):
        state = NS(is_sparse=sparse, has_packed_kv=True, num_heads=64)
        assert eval(fusion, dict(envs=envs, self=state)) == sparse
    for interval in (0, 10):
        envs.DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL = interval
        assert eval(reduction, dict(envs=envs)) == (interval == 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repos", type=Path, help="parent of the DeepInfer and DualPipe git repositories")
    parser.add_argument("--write", action="store_true", help="regenerate reader examples")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O to keep source assertions")
    data = dict(images=image_cases(args.repos), masks=mask_cases(args.repos), ranks=schedule(args.repos))
    check_gates(args.repos)
    if args.write:
        FIXTURES.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    assert json.loads(FIXTURES.read_text(encoding="utf-8")) == data
    print("Image positions", [row["num_tokens"] for row in data["images"]])
    print("Mask events", data["masks"][0]["events"])
    for rank, calls in enumerate(data["ranks"]):
        print(f"R{rank}:", " ".join(calls))
    print("PASS · image geometry, matcher control, schedule, fusion and EP predicates")


if __name__ == "__main__":
    main()
