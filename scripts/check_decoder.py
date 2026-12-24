"""10B: replay pinned dispatch decisions with shape-only stand-ins, never GPU kernels.

python3.12 -IB scripts/check_decoder.py /path/to/DeepInfer
Run without a repository for just the layout, arithmetic and attention examples.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from functools import partial
from math import exp, isclose
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "sources/hf_v41_flash/config.json").read_text())["text_config"]
LAYERS = (20, 24, 25)


def check_numbers():
    """Independent, deterministic examples. Not performance or quality measurements."""
    assert CFG["kv_source_layer_ids"] == [2, 8, 14, 20]
    assert CFG["index_source_layer_ids"] == [2, 8, 14, 20, 24, 28, 32, 36]
    assert CFG["compress_ratios"][20:40] == [1] * 20
    assert (CFG["index_topk"], CFG["sliding_window"]) == (512, 128)
    main = CFG["num_attention_heads"] * CFG["head_dim"]
    extra = CFG["index_n_heads"] * CFG["index_head_dim"]
    assert (main, main + extra) == (32768, 36864)
    assert CFG["candidate_block_size"] * CFG["candidate_topk_blocks"] == 16384
    assert (128 * 528 + 512 * 288) == 210 * 1024
    assert (256 * 356, 256 * 528) == (91136, 135168)
    assert 256 * 2048 * 4 == 2**21
    assert 256 * 512 * 4 == 2**19
    assert 256 * (131072 + 4 * 16384) == 50331648

    # The final (partial) block is retained for each of the four causal rows.
    def per_query(n):
        return n + 4 * (2047 * 8 + (n - 1) % 8 + 1)

    assert 64 * sum(map(per_query, range(131069, 131073))) == 50329728
    assert [256 * 2 * width // 1024 for width in (5120, 1792, main + extra, main, 8192)] == [
        2560,
        896,
        18432,
        16384,
        4096,
    ]
    assert 256 * CFG["num_experts_per_tok"] * 64 == 98304
    scores = [2, 1, 1, 1, 1, 1]
    weights = [CFG["routed_scaling_factor"] * s / sum(scores) for s in scores]
    assert isclose(sum(weights), 1.5)
    assert isclose(7 * weights[0] + 2, 5)
    assert isclose(7 * weights[0] ** 2 + 2, 23 / 7)
    for compact, expected in [(13, 69), (-1, -1)]:
        block, offset = divmod(compact, 8)
        logical = [2, 8][block] * 8 + offset if compact >= 0 else -1
        assert logical == expected
        joined = 4096 + logical + 384 if logical >= 0 else -1
        assert joined == (4549 if compact == 13 else -1)
        if logical >= 0:
            for size, pages, physical in [(64, [7, 3], 197), (128, [3], 453)]:
                page, slot = divmod(logical, size)
                assert pages[page] * size + slot == physical
    # A single coordinate of two global V rows. Omit the window and sink here.
    weighted = lambda a, b: (2 * exp(a) + 6 * exp(b)) / (exp(a) + exp(b))
    assert isclose(weighted(0, 0), 4)
    assert isclose(weighted(0, 1.0986122886681098), 5)
    print("PASS · layout, 128K score counts, slot mapping, weighted values")


class Attr(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class Tensor:
    """Only row counts and object identity are meaningful in this replay."""

    def __init__(self, *shape):
        self.shape = shape
        self.device = "stub"
        self.dtype = "stub"

    def __getitem__(self, key):
        return self

    def unsqueeze(self, dim):
        return self

    def size(self, dim):
        return self.shape[dim]


class Movable:
    def __init__(self, obj):
        self.obj = obj

    def move(self):
        return self.obj


def replay(repo, prompt, fused_proj, mega):
    # Same definition-only loader as the four-engine CPU exercise. Git cat-file
    # reads the exact SHA. No import of torch, CUDA, vendor libraries or remote code.
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_engine_rules import DEEPINFER, functions

    sys.path.pop(0)
    load = partial(functions, repo, DEEPINFER)
    models = "deepinfer/model_executor/models/"
    v4 = models + "v4_modules/"
    cfg = load(
        "deepinfer/hugging_face/config.py", "_source_map _shared_layer_cfg _n_prefill_layer", AttrDict=Attr
    )
    src = cfg["_shared_layer_cfg"](CFG)
    start = cfg["_n_prefill_layer"](CFG)
    assert start == 20
    n = CFG["num_hidden_layers"]
    attn_specs = [
        NS(cfg=Attr(kv_compress_ratio=r, index_topk=512 if r else 0)) for r in CFG["compress_ratios"][:n]
    ]
    native = Attr(
        num_hidden_layers=n,
        n_prefill_layer=start,
        attn_module_list=attn_specs,
        share_attn=Attr(layers=sorted(src.layer_kv_map), **src),
    )
    topology = load(v4 + "cross_layer.py", "SharedLayerTopology", AttrDict=Attr)["SharedLayerTopology"](
        native, n
    )
    q = 140 if prompt else 256
    full = 8192 if prompt else q
    group = NS(context_parallel_group=lambda: NS(size=lambda: 1))
    timer = NS(record=lambda *a, **kw: nullcontext())
    bindings = {
        "PG": group,
        "cuda_timer": timer,
        "cuda_graph_timer": timer,
        "get_enable_timer_layer": lambda i: (0, 0, [i]),
    }
    runtime = NS(
        shared_hidden=None,
        prefill_kv_index=None,
        topk_indices=None,
        consumer_full_hidden=None,
        candidate_mqa_schedule_metadata={},
        candidate_mqa_lens=None,
        consumer_full_metadata=NS(is_prompt=True, total_q=full, compute_attn_info=lambda *a, **kw: None)
        if prompt
        else None,
    )
    meta = NS(
        is_prompt=prompt,
        total_q=q,
        positions=Tensor(q),
        total_k_swa=128,
        total_k_compressed={"1": 131072},
        ks={"1": Tensor(q)},
        ke={"1": Tensor(q)},
        klen={"1": Tensor(q)},
        block_tables=Tensor(1),
        compute_attn_info=lambda *a, **kw: None,
        slot_mapping_store_swa=Tensor(q),
        cu_seqlens_q=Tensor(2),
        query_indices=Tensor(q),
        kv_swa_index=Tensor(q, 128),
        kv_swa_full_index=Tensor(q, 128),
        load_segments_ca={"1": None},
        load_segments_swa=None,
        flash_mla_sched_meta_dict={"1": None},
    )
    events = []

    def record(name, result=None):
        events.append(name)
        return result

    def score(kind):
        return lambda *a, **kw: record(kind, Tensor(q, 16384 if kind == "pool" else 131072))

    gemm = NS(
        fp8_fp4_paged_mqa_logits=score("full"),
        fp8_fp4_paged_sparse_mqa_logits=score("pool"),
        fp8_fp4_mqa_logits=score("full"),
        fp8_fp4_sparse_mqa_logits=score("pool"),
    )

    def topk(values, k, **kw):
        record("select" + str(k))
        assert kw["end"] is not None and kw["idx_oob_fill_value"] == -1
        return None, Tensor(q, k)

    for context in (meta, runtime.consumer_full_metadata):
        if context is not None:
            context.positions_c = {"1": Tensor(context.total_q)}
            context.slot_mapping_store_ca = {"1": Tensor(context.total_q)}

    def store_index(index_k, *, out_args, **kwargs):
        assert out_args.cache is ica
        assert out_args.slots.shape[0] == index_k.shape[0]
        record("writeK" + str(index_k.shape[0]))

    class Index:
        index_k_module = NS(
            forward_pre_norm=lambda x: Tensor(x.shape[0], 128), norm=NS(weight=None, variance_epsilon=0)
        )
        rotary_emb = NS(cos_sin_cache=None, rotary_dim=64, is_neox_style=False)
        cache_format = "stub"

        def _quantize_q(self, x, metadata):
            return x, Tensor(q)

        def _load_prefill_kv(self, *a):
            return Tensor(1), Tensor(1)

        def _get_decode_metadata(self, *a):
            return None

        def _get_sparse_prefill_metadata(self, *a):
            return None

    torch = NS(
        empty=lambda *a, **kw: Tensor(*a if len(a) > 1 else a[0]),
        full=lambda shape, *a, **kw: Tensor(*shape),
        bfloat16=object(),
        int32=object(),
        cuda=NS(current_stream=lambda: None),
    )
    env = NS(DEEPINFER_BATCH_INVARIANT=False, DEEPINFER_USERBUFFER_COMM_SMS=0)
    im = load(
        v4 + "index_attn.py",
        " ".join(
            "MQA." + name
            for name in (
                "forward",
                "store_index_kv",
                "_get_candidate_inputs",
                "_compute_decode_p_sum",
                "_compute_prefill_p_sum",
                "_topk_prefill",
                "_topk_decode",
                "_topk_candidate_block",
            )
        ),
        **bindings,
        torch=torch,
        deep_gemm=gemm,
        NormArgs=lambda *a: None,
        RopeArgs=lambda *a, **kw: None,
        CastArgs=NS(from_cache_format=lambda fmt: None),
        KVCacheOutArgs=lambda cache, slots, **kw: NS(cache=cache, slots=slots),
        fused_norm_rope_cast_store_kvcache=store_index,
        PLATFORM=NS(is_gpu=True, is_npu=False),
        _align_mqa_weights=lambda x: x,
        topk=topk,
        candidate_block_max=lambda *a: (Tensor(q), Tensor(q)),
        get_candidate_compact_lens=lambda *a: Tensor(q),
        restore_candidate_indices_inplace=lambda *a: record("restore"),
        convert_kv_index=lambda *a: record("page"),
    )
    for name, fn in im.items():
        setattr(Index, "__call__" if name == "forward" else name, fn)

    class Attention:
        has_packed_kv = use_swa = use_shared_kv = is_sparse = True
        window_size, max_model_len = 128, 1048576
        qk_head_dim, kv_compress_ratio, ratio_key = 512, 1, "1"
        kv_stream = q_a_kv_swa_proj = kv_swa_norm = attn_sink_params = None
        sched_meta_key, softmax_scale = "1", 512**-0.5
        PackedWkv = NS(prepare_pre_norm=lambda *a, **kw: lambda: Tensor(full))

        def _resolve_shared_hidden(self, x, shared):
            return x if self.is_kv_source else None

        def _project_current_hidden_inputs(self, x):
            return None, Tensor(q, 32) if self.has_local_index else None

        def shared_hidden_kv_proj(self, x):
            return x

        def _store_main_kv(self, wait, kv, metadata):
            assert wait().shape[0] == metadata.total_q
            return record("writeKV" + str(metadata.total_q), Tensor(metadata.total_q, 512))

        def _project_q_and_swa(self, *a):
            return Tensor(q, 1280), Tensor(q, 512)

        def _prepare_swa_kv(self, *a, **kw):
            return record("window", (Tensor(q, 512), None))

        def _project_q_b(self, *a):
            return Tensor(q, 64, 512), Tensor(q, 4096) if self.has_local_index else None

        def _fused_norm_rope_cast_kwargs(self, *a):
            return {}

        def _wv_and_o_proj(self, *a, **kw):
            return record("out", Tensor(q, 5120))

    def proj(layer, *args):
        return record("window", layer._project_q_b())

    attn = load(
        v4 + "attn.py",
        " ".join(
            "V4Attention." + name
            for name in (
                "forward",
                "_compute_kv_ca_index",
                "_store_yoco_full_kv",
                "_prepare_prefill_kv",
                "_get_prefill_kv_index",
                "_prefill_attention",
                "_decode_attention",
            )
        ),
        **bindings,
        envs=env,
        torch=torch,
        nullcontext=nullcontext,
        userbuffer=NS(cp_session=lambda **kw: nullcontext()),
        can_use_v41f_qkv_lora=lambda *a, **kw: fused_proj,
        v41f_qkv_lora_decode=proj,
        PrefillKVIndexCache=lambda *args: NS(
            swa_indices=args[0], main_indices=args[1], main_kv_offset=args[2], indices=args[3]
        ),
        kv_index_cat=lambda *a: record("cat", Tensor(q, 640)),
        load_paged_kv_cache=lambda *a, **kw: record("loadMain" if a[0] is ca else "loadWindow"),
        store_kv_cache=lambda *a, **kw: record("storeWindow"),
        prefill_attn_varlen_sparse=lambda *a, **kw: record("attend", (Tensor(q), None)),
        decode_mla_mqa_sparse=lambda *a, **kw: record("attend", (Tensor(q), None)),
    )
    for name, fn in attn.items():
        setattr(Attention, "__call__" if name == "forward" else name, fn)

    def compact(x, r, m, cross_layer_runtime, **kw):
        assert x.shape[0] == full
        return (Tensor(q, 5120), r), (x, r)

    layer_forward = load(
        models + "decoder_layer.py",
        "DeepseekDecoderLayer.forward",
        **bindings,
        Movable=Movable,
        YocoMetadataMixin=NS,
        compact_yoco_boundary=compact,
        V4Attention=Attention,
    )["forward"]
    moe = load(
        v4 + "mlp.py",
        "DeepseekMoE.forward",
        **bindings,
        envs=env,
        PLATFORM=NS(is_gpu=True),
        eplb=NS(current=lambda: NS(num_moe_layers=40)),
        limit_num_sms=lambda *a, **kw: nullcontext(),
    )["forward"]
    mlp = NS(
        use_mega_moe=mega,
        layer_idx=20,
        gate_forward=lambda *a: (None, None),
        dispatch=lambda *a: record(
            "dispatch",
            NS(current_stream_wait=lambda: (None, None, None, NS(psum_num_recv_tokens_per_expert=None))),
        ),
        routed_experts_forward=lambda *a, **kw: record("grouped"),
        ep_buffer=NS(capture=lambda: None),
        shared_forward=lambda x: record("shared"),
        _finish_decode_step=lambda x: None,
        combine=lambda *a: record("combine", NS(current_stream_wait=lambda: (Tensor(q, 5120), None))),
        mega_moe_forward=lambda *a: record("mega", Tensor(q, 5120)),
    )

    def norm(x, r, *args):
        return record("norm" + str(x.shape[0]), (x, x, r))

    x, residual = Tensor(full, 5120), object()
    ca, ica = Tensor(128, 128), Tensor(128, 128)
    saved = {}
    for i in range(start, n):
        events.clear()
        a = Attention()
        a.layer_idx = i
        a.has_local_index = topology.is_index_source_layer(i)
        a.is_kv_source = topology.is_kv_source_layer(i)
        a.is_index_k_source = topology.is_index_k_source_layer(i)
        a.is_candidate_topk_source = topology.is_candidate_source_layer(i)
        if not a.is_kv_source:
            a.shared_hidden_kv_proj = None
        idx = Index()
        idx.__dict__.update(vars(a))
        idx.store_index_k = a.is_index_k_source
        idx.compute_chunk_size = 8192
        idx.kv_compress_ratio = 1
        idx.topk_tokens = 512
        idx.ratio_key = "1"
        idx.max_kv_len = 1048576
        idx.use_candidate_topk = i in topology.layer_candidate_source_map and not a.is_candidate_topk_source
        candidate = topology.candidate_source_cfg.get(i)
        idx.candidate_topk_cfg = (
            NS(topk_block=candidate.candidate_topk_blocks, block_size=candidate.candidate_block_size)
            if candidate
            else None
        )
        a.index_attn = idx if a.has_local_index else None
        mlp.layer_idx = i
        cache = NS(ca_cache=ca, ica_cache=ica, swa_cache=Tensor(1, 144), ca_state=None, ica_state=None)
        layer = NS(
            layer_idx=i,
            engram=None,
            self_attn=a,
            hc_enabled=True,
            yoco_captures_shared_hidden=False,
            dflash_input_index=None,
            attn_norm_forward=norm,
            ffn_norm_forward=norm,
            mlp=partial(moe, mlp),
            num_mlp_layers=40,
            num_prefill_mlp_layers=40,
        )
        x, residual = layer_forward(layer, x, cache, meta, residual, cross_layer_runtime=runtime)
        if i % 4 == 0:
            saved[i] = runtime.topk_indices
        assert runtime.topk_indices is saved[4 * (i // 4)]
        assert [j for j in events if j.startswith("write")] == (
            ["writeKV" + str(full), "writeK" + str(full)] if i == 20 else []
        )
        assert events.count("window") == events.count("attend") == events.count("out") == 1
        assert events.count("full") == int(i == 20)
        assert events.count("pool") == int(i > 20 and i % 4 == 0)
        assert events.count("select2048") == int(i == 20), (i, events, idx.__dict__)
        assert events.count("select512") == int(i % 4 == 0)
        assert events.count("restore") == int(i > 20 and i % 4 == 0)
        assert events.count("page") == int(not prompt and i % 4 == 0)
        assert events.count("cat") == int(prompt and i % 4 == 0)
        assert events.count("loadMain") == int(prompt and i == 20)
        if prompt:
            assert events.index("loadWindow") < events.index("storeWindow") < events.index("attend")
        assert (
            events[-1:] == ["mega"] if mega else events[-4:] == ["dispatch", "grouped", "shared", "combine"]
        )
        if i in LAYERS:
            print("L" + str(i), " → ".join(events))
    assert len({id(v) for v in saved.values()}) == 5


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Keep assertions enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", nargs="?", type=Path)
    repo = cli.parse_args().repo
    check_numbers()
    if repo:
        for prompt, fused in [(True, False), (False, False), (False, True)]:
            for mega in (False, True):
                print("compact" if prompt else "decode", "projection shortcut", fused, "Mega-MoE", mega)
                replay(repo, prompt, fused, mega)
        print("PASS · 6 paths × 20 layers, control flow only")
