#!/usr/bin/env python3
"""Deterministic builder for the offline DeepSeek-V4.1-Flash AI Infra Reader Portal.

Reads single-source-of-truth files:
  - textbook/*.md
  - sources/commits.json
  - sources/hf_v41_flash/config.json
  - repos/DeepInfer/deepinfer/environ.py

Outputs:
  - site/data/book_data.js  (window.DEEPSEEK_BOOK_DATA, zero CORS for file:// & http://)
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import shutil
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEXTBOOK = ROOT / "textbook"
SOURCES = ROOT / "sources"
DOCS_DIR = ROOT / "docs"
DOCS_DATA = DOCS_DIR / "data"
SITE_DIR = ROOT / "site"
ENVIRON_PY = ROOT / "repos" / "DeepInfer" / "deepinfer" / "environ.py"
ENVIRON_SNAPSHOT = SOURCES / "deepinfer_environ.json"
CONFIG_JSON = SOURCES / "hf_v41_flash" / "config.json"
COMMITS_JSON = SOURCES / "commits.json"

PART_DEFS = [
    ("overview", "总览", ["00_总览与技术地图.md"]),
    ("part1", "第一篇 · 模型架构篇", [
        "01_DeepSeek模型架构.md",
        "02_CED与Attention.md",
        "03_MoE与专家路由.md",
        "04_Engram与mHC.md",
        "05_DSpark推测解码.md",
    ]),
    ("part2", "第二篇 · 底层算子库源码篇", [
        "06_FlashMLA源码.md",
        "07_DeepGEMM源码.md",
        "08_DeepEP源码.md",
        "09_TileLang与TileKernels.md",
        "10_DeepSelect源码.md",
    ]),
    ("part3", "第三篇 · 引擎、存储、硬件与分布式", [
        "11_DeepInfer推理引擎.md",
        "12_KVCache与存储系统.md",
        "13_GPU硬件执行原理.md",
        "14_分布式推理与通信.md",
    ]),
    ("part4", "第四篇 · 性能、演进与全栈索引", [
        "15_性能分析与Benchmark.md",
        "16_技术演进与横向比较.md",
        "17_源码索引与参考资料.md",
    ]),
    ("appendix", "附录 · 工程实战手册", [
        "附录_AI_Infra工程实战手册.md",
    ]),
]

PTX_AND_KERNEL_TOKENS = [
    "tcgen05", "wgmma", "tma_gather4", "tma_load", "tma_store",
    "mbarrier", "setmaxnreg", "dp4a", "prmt", "lop3", "red.shared",
    "ATOMS.INC", "UTCCP", "SW128", "cvt.rn.bf16x2", "griddepcontrol",
    "cudaGridDependencySynchronize", "st.async.weak.shared::cluster",
    "ncclGin", "GDAKI", "STABLE_TORCH_LIBRARY", "V41_FP4_FORMAT",
    "FP4_INDEX_KV_FORMAT", "V41_FORMAT", "sqrtsoftplus", "noaux_tc",
    "Mega-mHC", "Mega-MoE", "Mega-Gate", "SWA Bounded Replay",
    "SpillCheckBuildExtension", "COMPACT_PER_JOB_CODE",
    "sm100_fp8_fp4_mega_moe_inference", "sm100_mega_mhc_inference",
    "sm100_bf16_mega_gate", "engram_fetch", "hybrid_dispatch",
    "per_block_cast_cuda", "pre_big_fuse_cuda", "prepare_cp_mirror",
    "shm_broadcast", "copy_streams", "MTPInfoPool", "BlockManager",
    "StateBlock", "ChunkEngine", "ReadQuorum", "zos.cpp",
]

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)
EVIDENCE_RE = re.compile(r"\[([ABCDU])\]")
GITHUB_RE = re.compile(r"https://(?:github\.com|huggingface\.co)/[^\s\)\]>\"']+")
ENV_RE = re.compile(r"\b(DEEPINFER_[A-Z0-9_]+|NCCL_GIN_[A-Z0-9_]+|DG_[A-Z0-9_]+|EP_[A-Z0-9_]+|TL_[A-Z0-9_]+)\b")


def extract_title(md: str, fallback: str) -> str:
    for line in md.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()
    return fallback.replace(".md", "")


def short_label(filename: str) -> str:
    if filename.startswith("附录"):
        return "附录 · AI Infra 实战手册"
    base = filename.replace(".md", "")
    parts = base.split("_", 1)
    if len(parts) == 2 and parts[0].isdigit():
        return f"{parts[0]} {parts[1]}"
    return base


def extract_environ_vars(deepinfer_commit: str) -> list[dict]:
    """Parse repos/DeepInfer/deepinfer/environ.py precisely via AST + line comments."""
    src = ENVIRON_PY.read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src)
    base_url = f"https://github.com/deepseek-ai/DeepInfer/blob/{deepinfer_commit}/deepinfer/environ.py"

    # Build line -> category map from `# -- Category --`
    line_cat = {}
    cur_cat = "General"
    for idx, line in enumerate(lines, 1):
        m = re.match(r"\s*#\s*--\s*(.+?)\s*--\s*$", line)
        if m:
            cur_cat = m.group(1).strip()
        line_cat[idx] = cur_cat

    out = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "envs":
            body = node.body
            i = 0
            while i < len(body):
                stmt = body[i]
                name = None
                kind = ""
                default = ""
                start_l = stmt.lineno
                end_l = getattr(stmt, "end_lineno", start_l)
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    name = stmt.targets[0].id
                    val_src = ast.get_source_segment(src, stmt.value) or ""
                    if val_src.startswith("EnvVar."):
                        m = re.match(r"EnvVar\.(\w+)\((.*)\)$", val_src, re.DOTALL)
                        if m:
                            kind = m.group(1)
                            args_s = m.group(2).strip()
                            if "default=" in args_s:
                                dm = re.search(r"default=([^,)]+)", args_s)
                                default = dm.group(1).strip() if dm else args_s
                            else:
                                default = {"int": "0", "float": "0.0", "bool": "False", "str": '""', "str_or_none": "None", "choice": "None"}.get(kind, "")
                            if kind == "choice":
                                cm = re.search(r"choices=(\([^)]+\))", args_s)
                                if cm:
                                    kind = f"choice {cm.group(1)}"
                        else:
                            kind = "custom"
                            default = val_src[:60]
                    else:
                        kind = "custom"
                        default = val_src.replace("\n", " ")[:90]
                elif isinstance(stmt, ast.FunctionDef) and stmt.decorator_list:
                    name = stmt.name
                    kind = "dynamic (@EnvVar)"
                    doc = ast.get_docstring(stmt) or ""
                    if name == "DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE":
                        default = "1.0"
                    elif name == "DEEPINFER_MAX_TOP_LOGPROBS":
                        default = "1024 (ceil8)"
                    else:
                        default = "see code"

                if name and name.startswith("DEEPINFER_"):
                    doc = ""
                    if isinstance(stmt, ast.FunctionDef):
                        doc = (ast.get_docstring(stmt) or "").replace("\n", " ")
                    elif i + 1 < len(body) and isinstance(body[i + 1], ast.Expr) and isinstance(body[i + 1].value, ast.Constant) and isinstance(body[i + 1].value.value, str):
                        doc = re.sub(r"\s+", " ", body[i + 1].value.value.strip())
                    out.append({
                        "name": name,
                        "category": line_cat.get(start_l, "General"),
                        "type": kind,
                        "default": default,
                        "doc": doc,
                        "line": start_l,
                        "end_line": end_l,
                        "url": f"{base_url}#L{start_l}" + (f"-L{end_l}" if end_l > start_l else ""),
                    })
                i += 1
    return out


def build_layer_architecture(cfg: dict) -> list[dict]:
    tc = cfg["text_config"]
    n_enc = tc["num_hidden_layers"] // 2
    n_total = tc["num_hidden_layers"]
    n_draft = tc["num_nextn_predict_layers"]
    cr = tc["compress_ratios"]
    kv_src = set(tc["kv_source_layer_ids"])
    idx_src = set(tc["index_source_layer_ids"])
    cand_src = tc["candidate_source_layer_id"]
    engram_layers = set(tc["engram_layer_ids"])
    dspark_targets = set(tc["dspark_target_layer_ids"])

    layers = []
    for l in range(len(cr)):
        ratio = cr[l]
        if l < n_enc:
            stage = "Causal Encoder"
        elif l < n_total:
            stage = "Decoder"
        else:
            stage = "DSpark Draft"

        if l >= n_total:
            csa_mode = "SWA-Only (Draft)"
            kv_from = l
            idx_from = None
            global_bytes = 0.0
        elif ratio == 0:
            csa_mode = "SWA-Only (Dense)"
            kv_from = l
            idx_from = None
            global_bytes = 0.0
        elif l in kv_src:
            csa_mode = "Full"
            kv_from = l
            idx_from = l
            global_bytes = (288.0 + 68.0) / ratio
        elif l in idx_src:
            csa_mode = "Reindex"
            # latest kv_source <= l
            kv_from = max(k for k in kv_src if k <= l)
            idx_from = l
            global_bytes = 0.0
        else:
            csa_mode = "Reuse"
            kv_from = max(k for k in kv_src if k <= l)
            idx_from = max(k for k in idx_src if k <= l)
            global_bytes = 0.0

        is_engram = l in engram_layers
        # Per Chapter 04: L1/L14 have hc_post_intervention -> bypass Mega-mHC
        mega_mhc = (l < n_total) and (not is_engram)
        layers.append({
            "id": l,
            "stage": stage,
            "compress_ratio": ratio,
            "csa_mode": csa_mode,
            "is_kv_source": l in kv_src,
            "is_index_source": l in idx_src,
            "is_candidate_source": l == cand_src,
            "kv_source": kv_from,
            "index_source": idx_from,
            "uses_candidate_pool": (l > cand_src and l < n_total and l in idx_src),
            "global_kv_bytes_per_tok": global_bytes,
            "engram": is_engram,
            "mega_mhc": mega_mhc,
            "dspark_target": l in dspark_targets,
            "experts": tc["dspark_n_routed_experts"] if l >= n_total else tc["n_routed_experts"],
            "topk": tc["dspark_num_experts_per_tok"] if l >= n_total else tc["num_experts_per_tok"],
            "shared_experts": tc["n_shared_experts"] if l < n_total else 0,
            "swa_window": tc["sliding_window"],
        })
    return layers


def main() -> int:
    commits = json.loads(COMMITS_JSON.read_text(encoding="utf-8"))
    cfg = json.loads(CONFIG_JSON.read_text(encoding="utf-8"))
    env_vars = extract_environ_vars(commits["DeepInfer"]["commit"]) if ENVIRON_PY.exists() else json.loads(ENVIRON_SNAPSHOT.read_text(encoding="utf-8"))
    if ENVIRON_PY.exists():
        ENVIRON_SNAPSHOT.write_text(json.dumps(env_vars, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    layers = build_layer_architecture(cfg)

    chapters = []
    search_index = []
    env_chapter_map: dict[str, set[str]] = {}
    ptx_chapter_map: dict[str, set[str]] = {}

    parts_out = []
    for part_id, part_title, fnames in PART_DEFS:
        ch_ids = []
        for fname in fnames:
            fpath = TEXTBOOK / fname
            if not fpath.exists():
                continue
            md = fpath.read_text(encoding="utf-8")
            cid = fname.replace(".md", "")
            title = extract_title(md, fname)
            headings = []
            for hm in HEADING_RE.finditer(md):
                lvl = len(hm.group(1))
                htext = hm.group(2).strip()
                if lvl >= 2:
                    headings.append({"level": lvl, "text": htext})
            ev = {k: 0 for k in "ABCDU"}
            for e in EVIDENCE_RE.findall(md):
                ev[e] += 1
            n_mermaid = len(re.findall(r"```mermaid\b", md))
            n_links = len(GITHUB_RE.findall(md))
            n_lines = len(md.splitlines())
            n_bytes = len(md.encode("utf-8"))

            # Map env vars & PTX tokens
            found_envs = sorted(set(ENV_RE.findall(md)))
            for evn in found_envs:
                env_chapter_map.setdefault(evn, set()).add(cid)
            found_ptx = [tok for tok in PTX_AND_KERNEL_TOKENS if tok in md]
            for tok in found_ptx:
                ptx_chapter_map.setdefault(tok, set()).add(cid)

            chapters.append({
                "id": cid,
                "filename": fname,
                "label": short_label(fname),
                "title": title,
                "partId": part_id,
                "partTitle": part_title,
                "lines": n_lines,
                "kb": round(n_bytes / 1024, 1),
                "mermaidCount": n_mermaid,
                "linkCount": n_links,
                "evidence": ev,
                "headings": headings[:80],
                "envs": found_envs,
                "symbols": found_ptx,
                "markdown": md,
            })
            # Compact search entry (headings + plain excerpt)
            plain_snip = re.sub(r"```[\s\S]*?```", " ", md)
            plain_snip = re.sub(r"[#>*|`_\[\]()]", " ", plain_snip)
            plain_snip = re.sub(r"\s+", " ", plain_snip).strip()
            search_index.append({
                "id": cid,
                "label": short_label(fname),
                "title": title,
                "partTitle": part_title,
                "headings": " | ".join(h["text"] for h in headings[:40]),
                "symbols": " ".join(found_ptx + found_envs),
                "body": plain_snip[:6000],
            })
            ch_ids.append(cid)
        if ch_ids:
            parts_out.append({"id": part_id, "title": part_title, "chapters": ch_ids})

    # Attach chapter mentions to env vars
    for item in env_vars:
        item["chapters"] = sorted(env_chapter_map.get(item["name"], set()))

    # Build kernel/PTX catalog for Lab 4
    symbol_catalog = []
    for tok in PTX_AND_KERNEL_TOKENS:
        chs = sorted(ptx_chapter_map.get(tok, set()))
        if chs:
            cat = "PTX / Hardware"
            if tok.startswith(("tcgen", "wgmma", "tma_", "mbarrier", "setmaxnreg", "dp4a", "prmt", "lop3", "red.", "ATOMS", "UTCCP", "SW128", "cvt.", "griddep", "cudaGrid", "st.async")):
                cat = "PTX / ISA / Sync"
            elif tok.startswith(("sm100_", "engram_fetch", "hybrid_", "per_block", "pre_big", "prepare_cp", "shm_", "copy_streams", "zos")):
                cat = "Core Source File"
            elif tok.startswith(("V41", "FP4", "STABLE", "ncclGin", "GDAKI", "Spill", "COMPACT")):
                cat = "Format / ABI / Gate"
            else:
                cat = "Module / Algorithm"
            symbol_catalog.append({"token": tok, "category": cat, "chapters": chs})

    # Extra env vars mentioned in textbook (NCCL_GIN_*, DG_*, EP_*, TL_*)
    extra_envs = []
    for evn, chs in sorted(env_chapter_map.items()):
        if not evn.startswith("DEEPINFER_"):
            extra_envs.append({"name": evn, "chapters": sorted(chs)})

    payload = {
        "generatedAt": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "version": "v4.1",
        "stats": {
            "chapterCount": len(chapters),
            "totalLines": sum(c["lines"] for c in chapters),
            "totalKB": round(sum(c["kb"] for c in chapters), 1),
            "totalMermaid": sum(c["mermaidCount"] for c in chapters),
            "totalLinks": sum(c["linkCount"] for c in chapters),
            "envCount": len(env_vars),
            "repoCount": len(commits),
        },
        "parts": parts_out,
        "chapters": chapters,
        "searchIndex": search_index,
        "commits": commits,
        "config": cfg["text_config"],
        "visionConfig": cfg.get("vision_config", {}),
        "quantConfig": cfg.get("quantization_config", {}),
        "layers": layers,
        "environVars": env_vars,
        "extraEnvs": extra_envs,
        "symbolCatalog": symbol_catalog,
    }

    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    out_file = DOCS_DATA / "book_data.js"
    js_content = "window.DEEPSEEK_BOOK_DATA = " + json.dumps(payload, ensure_ascii=False) + ";\n"
    out_file.write_text(js_content, encoding="utf-8")
    print(f"Built {out_file} ({out_file.stat().st_size / 1024 / 1024:.2f} MiB)")
    if SITE_DIR.exists():
        (SITE_DIR / "data").mkdir(parents=True, exist_ok=True)
        for rel in ("index.html", "app.css", "app.js"):
            src = DOCS_DIR / rel
            if src.exists():
                shutil.copy2(src, SITE_DIR / rel)
        shutil.copy2(out_file, SITE_DIR / "data" / "book_data.js")
        print(f"Mirrored to {SITE_DIR} for local legacy compatibility.")
    print(f"Stats: {payload['stats']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
