#!/usr/bin/env python3
"""Automated quality & factual-consistency auditor for DeepSeek-V4.1-Flash textbook.

Usage:
    python3 sources/audit_textbook.py --version v1.0 --out reports/audit_v1.0.md
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import subprocess
from functools import lru_cache
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
LEGACY_ROOT = pathlib.Path("/Users/ycy/Downloads/deepseek_all")
TEXTBOOK = ROOT / "textbook"
SOURCES = ROOT / "sources"
REPOS = ROOT / "repos" if (ROOT / "repos").exists() else (LEGACY_ROOT / "repos")
HF_V41 = SOURCES / "hf_v41_flash"
LEGACY_HF_V41 = LEGACY_ROOT / "sources" / "hf_v41_flash"
HF_CMP = (SOURCES / "hf_compare") if (SOURCES / "hf_compare").exists() else (LEGACY_ROOT / "sources" / "hf_compare")

GITHUB_LINK_RE = re.compile(
    r"https://github\.com/([^/\s\)]+)/([^/\s\)]+)/blob/([0-9a-f]{7,40})/([^\s\)\]#>\"']+)(?:#L(\d+)(?:-L(\d+))?)?"
)
HF_LINK_RE = re.compile(
    r"https://huggingface\.co/([^/\s\)]+)/([^/\s\)]+)/blob/([0-9a-f]{7,40})/([^\s\)\]#>\"']+)(?:#L(\d+)(?:-L(\d+))?)?"
)
REL_MD_RE = re.compile(r"\]\((\./[^\s\)#]+)(?:#[^)]*)?\)")
EVIDENCE_RE = re.compile(r"\[([ABCDU])\]")
MERMAID_BLOCK_RE = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL)
FENCE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

REQUIRED_MERMAID_TYPES = (
    "flowchart",
    "graph",
    "sequenceDiagram",
    "stateDiagram-v2",
    "stateDiagram",
    "classDiagram",
    "erDiagram",
    "xychart-beta",
)

EXPECTED_CHAPTERS = [
    "00_总览与技术地图.md",
    "00B_全栈因果地图与单请求解剖标本.md",
    "01_DeepSeek模型架构.md",
    "02_CED与Attention.md",
    "03_MoE与专家路由.md",
    "04_Engram与mHC.md",
    "04B_mHC与Mega-mHC.md",
    "05_DSpark推测解码.md",
    "05B_DSpark运行时与调度.md",
    "06_FlashMLA源码.md",
    "07_DeepGEMM源码.md",
    "08_DeepEP源码.md",
    "09_TileLang与TileKernels.md",
    "10_DeepSelect源码.md",
    "10B_Decoder层的完整执行.md",
    "11_DeepInfer推理引擎.md",
    "12_KVCache与存储系统.md",
    "12B_3FS分布式存储系统.md",
    "13_GPU硬件执行原理.md",
    "14_分布式推理与通信.md",
    "15_性能分析与Benchmark.md",
    "15B_基准测试与复现.md",
    "15C_容量规划与部署优化.md",
    "16_技术演进与横向比较.md",
    "16B_推理引擎横向比较.md",
    "17_源码索引与参考资料.md",
    "18_协议层多模态与约束解码全链路.md",
    "18B_多模态推理与视觉服务.md",
    "18C_结构化输出与约束解码.md",
    "19_训练架构与异步后训练基础设施.md",
    "19B_分布式训练基础设施.md",
    "19C_Agent强化学习与DSec.md",
    "19D_异步后训练与多教师OPD.md",
    "19E_训推一致性与数值验收.md",
    "附录_AI_Infra工程实战手册.md",
    "附录B_模型能力与评测条件.md",
    "附录C_DeepInfer配置与运行时行为.md",
    "附录D_AI_Infra故障诊断手册.md",
    "附录E_系统设计与工程推演题库.md",
    "附录F_生产部署验收与回退.md",
]

REQUIRED_FIG_MARKERS = [
    ("图 1", "DeepSeek-V4.1-Flash 整体架构图"),
    ("图 2", "CED 数据流图"),
    ("图 3", "MoE 路由与专家通信图"),
    ("图 4", "DSA / CSA2 Attention 计算图"),
    ("图 5", "FlashMLA Kernel 执行图"),
    ("图 6", "DeepGEMM Tensor Core 计算图"),
    ("图 7", "DeepEP 通信图"),
    ("图 8", "Engram 数据读取图"),
    ("图 9", "mHC 数据流图"),
    ("图 10", "DSpark 执行图"),
    ("图 11", "DeepInfer 软件架构图"),
    ("图 12", "Prefill/Decode 分离部署图"),
    ("图 13", "KV Cache 生命周期图"),
    ("图 14", "GPU Kernel 执行时序图"),
    ("图 15", "端到端请求时序图"),
]

SECTION_KEYWORDS = [
    ("目标", r"技术目标|本章目标|定位"),
    ("架构图", r"```mermaid"),
    ("原理", r"原理解释|核心原理|设计原理|机制"),
    ("公式/维度", r"数学公式|张量维度|定量|解析模型"),
    ("源码定位", r"源码定位|真实源码|配置定位|代码定位"),
    ("逐行注释", r"逐行|代码导读|源码注释|源码解剖"),
    ("执行/内存", r"执行流程|内存布局|生命周期|横向推理引擎|硬件执行"),
    ("性能", r"性能数据|瓶颈分析|Benchmark|成本效益"),
    ("关键结论", r"关键结论|总结"),
    ("参考/索引", r"参考文献|跨章索引|参考资料"),
]

# Known cross-chapter empirical checks (warnings if suspicious stale claims appear)
STALE_PATTERNS = [
    ("FlashMLA误称pybind11绑定", re.compile(r"FlashMLA.{0,40}pybind11(?!.*(?:而非|不是|非|取代|替代))", re.IGNORECASE)),
    ("DeepEP V2.6误称使用NVSHMEM(未注明移除)", re.compile(r"DeepEP.{0,50}(?<!移除 )(?<!取消 )(?<!替代 )(?<!非 )使用\s*NVSHMEM")),
    ("V4.1-Flash误称256路由专家(未注明V3)", re.compile(r"V4\.1(?:-Flash)?.{0,30}(?:256\s*(?:个)?(?:路由)?专家|Top-?8\s*sigmoid)")),
]


def load_commits() -> dict:
    return json.loads((SOURCES / "commits.json").read_text(encoding="utf-8"))


def load_hf_compare_shas() -> dict:
    out = {}
    if HF_CMP.exists():
        for d in HF_CMP.iterdir():
            meta = d / "hf_meta.json"
            if meta.exists():
                j = json.loads(meta.read_text(encoding="utf-8"))
                out[f"deepseek-ai/{d.name}"] = (j.get("sha", ""), d)
    return out


def count_lines(path: pathlib.Path, cache: dict) -> int:
    if path not in cache:
        try:
            cache[path] = sum(1 for _ in path.open("rb"))
        except Exception:
            cache[path] = -1
    return cache[path]


def check_mermaid_blocks(text: str) -> tuple[int, list[str]]:
    issues = []
    blocks = MERMAID_BLOCK_RE.findall(text)
    for idx, block in enumerate(blocks, 1):
        lines = [l.strip() for l in block.splitlines() if l.strip() and not l.strip().startswith("%%")]
        if not lines:
            issues.append(f"Mermaid#{idx}: 空代码块")
            continue
        first = lines[0]
        if not any(first.startswith(t) for t in REQUIRED_MERMAID_TYPES):
            issues.append(f"Mermaid#{idx}: 疑似不支持的图类型 `{first[:40]}`")
        # Check unquoted node labels containing () or [] in flowchart/graph
        if first.startswith("flowchart") or first.startswith("graph"):
            for ln in lines[1:]:
                if ln.startswith(("subgraph ", "end", "style ", "classDef ", "class ", "linkStyle ", "click ")):
                    continue
                # Find id[label] where label is not quoted and contains ( or )
                for m in re.finditer(r'\b([A-Za-z0-9_]+)\[([^"\]\n]+)\]', ln):
                    lbl = m.group(2)
                    if "(" in lbl or ")" in lbl or "{" in lbl or "}" in lbl:
                        # ignore stadium shape ([...]) or subroutine [[...]]
                        if lbl.startswith("(") and lbl.endswith(")"):
                            continue
                        if lbl.startswith("[") and lbl.endswith("]"):
                            continue
                        issues.append(f"Mermaid#{idx}: 未加双引号的特殊字符标签 `{m.group(0)[:60]}`")
                        break
    return len(blocks), issues


def check_latex_sanity(text: str) -> list[str]:
    issues = []
    # Strip fenced code blocks and inline code
    cleaned = FENCE_BLOCK_RE.sub("", text)
    cleaned = INLINE_CODE_RE.sub("", cleaned)
    dd_count = cleaned.count("$$")
    if dd_count % 2 != 0:
        issues.append(f"LaTeX: `$$` 数量为奇数 ({dd_count})，存在未闭合块级公式")
    # Strip display math blocks, check unescaped lone `$` per paragraph
    no_disp = re.sub(r"\$\$[\s\S]*?\$\$", "", cleaned)
    # Remove escaped \$
    no_disp = no_disp.replace(r"\$", "")
    odd_lines = 0
    for i, ln in enumerate(no_disp.splitlines(), 1):
        if ln.count("$") % 2 != 0:
            odd_lines += 1
    if odd_lines > 0:
        issues.append(f"LaTeX: 有 {odd_lines} 行存在奇数个未转义 `$`（可能是跨行公式或裸货币/Shell变量）")
    return issues


def iter_fenced_blocks(text: str):
    """Proper line-by-line fenced code block parser."""
    in_block = False
    lang = ""
    buf = []
    for line in text.splitlines():
        s = line.strip()
        if not in_block:
            if s.startswith("```"):
                in_block = True
                lang = s[3:].strip().lower()
                buf = []
        else:
            if s == "```":
                yield lang, "\n".join(buf)
                in_block = False
                lang = ""
                buf = []
            else:
                buf.append(line)


def check_v2_modules(text: str, fname: str) -> dict:
    has_cheat = bool(re.search(r"60\s*秒速查|速查卡|Cheat\s*Sheet", text, re.IGNORECASE))
    has_playbook = bool(re.search(r"排障|Playbook|故障|精读路线", text))
    ascii_layout_count = 0
    for lang, body in iter_fenced_blocks(text):
        if lang == "mermaid":
            continue
        if any(ch in body for ch in ("┌", "└", "│", "├", "┼", "═")) or re.search(r"\+\-{3,}\+", body):
            if re.search(r"(?:byte|bit|B\b|offset|偏移|KiB|MiB|GiB|TB|SMEM|TMEM|col|列|slot|槽|word|header|stride|行步长|Page|Block|帧|包|WQE|0x[0-9a-fA-F]+|\[0\.\.)", body, re.IGNORECASE):
                ascii_layout_count += 1
    return {
        "cheat_sheet": has_cheat,
        "playbook": has_playbook,
        "ascii_layout_diagrams": ascii_layout_count,
    }


@lru_cache(maxsize=None)
def git_line_count(repo: pathlib.Path, revision: str, path: str) -> int:
    # Read the pinned object, not a possibly modified checkout or moving tip.
    command = ["git", "--no-replace-objects", "--no-lazy-fetch", "-C", str(repo),
               "cat-file", "blob", f"{revision}:{path}"]
    result = subprocess.run(command, capture_output=True)
    return len(result.stdout.splitlines()) if result.returncode == 0 else -1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1.0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--engine-repos", type=pathlib.Path, default=REPOS,
                    help="Git mirrors of the three engines in sources/engine_commits.json")
    ap.add_argument("--strict", action="store_true", help="Exit nonzero on source, link or syntax errors")
    args = ap.parse_args()
    engines = json.loads((SOURCES / "engine_commits.json").read_text(encoding="utf-8"))
    engine_checked = 0

    commits = load_commits()
    hf_cmp_shas = load_hf_compare_shas()
    lc_cache: dict[pathlib.Path, int] = {}

    md_files = sorted(TEXTBOOK.glob("*.md"))
    non_appendix_count = sum(1 for f in md_files if not f.name.startswith("附录"))
    all_targets = list(md_files)
    readme = ROOT / "README.md"
    if readme.exists():
        all_targets.append(readme)

    total_lines = 0
    total_chars = 0
    total_bytes = 0
    total_links = 0
    link_errors = []
    sha_warnings = []
    rel_errors = []
    mermaid_total = 0
    mermaid_issues = []
    latex_issues = []
    stale_hits = []
    evidence_totals = Counter()
    chapter_rows = []
    all_text_for_figs = ""
    missing_chapters = [c for c in EXPECTED_CHAPTERS if not (TEXTBOOK / c).exists()]
    missing_v2_cheat = []
    missing_v2_playbook = []
    ascii_layout_total = 0

    for f in all_targets:
        text = f.read_text(encoding="utf-8")
        rel_name = str(f.relative_to(ROOT))
        lines = text.splitlines()
        n_lines = len(lines)
        n_chars = len(text)
        n_bytes = len(text.encode("utf-8"))
        if f.parent == TEXTBOOK:
            total_lines += n_lines
            total_chars += n_chars
            total_bytes += n_bytes
            all_text_for_figs += "\n" + text

        # GitHub links
        ch_links = 0
        ch_link_err = 0
        for m in GITHUB_LINK_RE.finditer(text):
            org, repo, sha, path_str, l1, l2 = m.groups()
            total_links += 1
            ch_links += 1
            key = repo
            if key in engines:
                pin = engines[key]
                if org != pin["org"] or sha != pin["commit"]:
                    sha_warnings.append(f"{rel_name}: {org}/{repo} does not match the comparison manifest")
                    continue
                size = git_line_count(args.engine_repos / repo, sha, path_str)
                if size < 0 or (l1 and not (1 <= int(l1) <= int(l2 or l1) <= size)):
                    link_errors.append(f"{rel_name}: 缺少比较仓镜像、文件或行号越界 `{repo}@{sha[:10]}/{path_str}`")
                    ch_link_err += 1
                else:
                    engine_checked += 1
                continue
            if key not in commits:
                sha_warnings.append(f"{rel_name}: 未知仓库 `{org}/{repo}`")
                continue
            expected_sha = commits[key]["commit"]
            if not expected_sha.startswith(sha) and sha != expected_sha:
                sha_warnings.append(f"{rel_name}: `{repo}` SHA `{sha[:10]}` != `{expected_sha[:10]}` ({path_str})")
            local_path = REPOS / repo / path_str
            if not local_path.exists():
                link_errors.append(f"{rel_name}: 路径不存在 `repos/{repo}/{path_str}`")
                ch_link_err += 1
                continue
            if local_path.is_file() and l1:
                max_l = count_lines(local_path, lc_cache)
                s_i = int(l1)
                e_i = int(l2) if l2 else s_i
                if max_l >= 0 and (s_i < 1 or e_i < s_i or e_i > max_l):
                    link_errors.append(f"{rel_name}: 行号越界 `{repo}/{path_str}#L{s_i}-L{e_i}` (实际 {max_l} 行)")
                    ch_link_err += 1

        # HF links
        for m in HF_LINK_RE.finditer(text):
            org, repo, sha, path_str, l1, l2 = m.groups()
            total_links += 1
            ch_links += 1
            full_id = f"{org}/{repo}"
            local_path = None
            expected_sha = None
            if full_id == "deepseek-ai/DeepSeek-V4.1-Flash":
                expected_sha = commits.get("HF:DeepSeek-V4.1-Flash", {}).get("commit")
                local_path = HF_V41 / path_str
                if not local_path.exists() and (LEGACY_HF_V41 / path_str).exists():
                    local_path = LEGACY_HF_V41 / path_str
            elif full_id in hf_cmp_shas:
                expected_sha, cmp_dir = hf_cmp_shas[full_id]
                local_path = cmp_dir / path_str
            else:
                continue  # external HF repo not mirrored locally
            if expected_sha and not expected_sha.startswith(sha) and sha != expected_sha:
                sha_warnings.append(f"{rel_name}: HF `{full_id}` SHA `{sha[:10]}` != `{expected_sha[:10]}`")
            if local_path and local_path.exists() and local_path.is_file() and l1:
                max_l = count_lines(local_path, lc_cache)
                s_i = int(l1)
                e_i = int(l2) if l2 else s_i
                if max_l >= 0 and (s_i < 1 or e_i < s_i or e_i > max_l):
                    link_errors.append(f"{rel_name}: HF行号越界 `{full_id}/{path_str}#L{s_i}-L{e_i}` (实际 {max_l} 行)")
                    ch_link_err += 1
            elif local_path and not local_path.exists():
                # Only flag for files we intended to mirror (config/README/inference/encoding)
                if path_str in {"README.md", "config.json"} or path_str.startswith(("inference/", "encoding/")):
                    link_errors.append(f"{rel_name}: HF路径不存在 `{full_id}/{path_str}`")
                    ch_link_err += 1

        # Relative markdown links
        for m in REL_MD_RE.finditer(text):
            target_rel = m.group(1)
            target_abs = (f.parent / target_rel).resolve()
            if not target_abs.exists():
                rel_errors.append(f"{rel_name}: 相对链接失效 `{target_rel}`")

        # Mermaid
        m_cnt, m_iss = check_mermaid_blocks(text)
        mermaid_total += m_cnt
        for it in m_iss:
            mermaid_issues.append(f"{rel_name}: {it}")

        # LaTeX
        for it in check_latex_sanity(text):
            latex_issues.append(f"{rel_name}: {it}")

        # Evidence tags
        ev = Counter(EVIDENCE_RE.findall(text))
        evidence_totals.update(ev)

        # Sections (for textbook chapters 00..17)
        missing_sec = []
        if f.parent == TEXTBOOK and not f.name.startswith("附录"):
            for name, pat in SECTION_KEYWORDS:
                if not re.search(pat, text):
                    missing_sec.append(name)

        # Stale empirical claim check
        for label, pat in STALE_PATTERNS:
            for hit in pat.finditer(text):
                snippet = hit.group(0).replace("\n", " ")[:90]
                stale_hits.append(f"{rel_name}: [{label}] `{snippet}`")

        # V2 module checks
        v2 = check_v2_modules(text, f.name)
        if f.parent == TEXTBOOK:
            ascii_layout_total += v2["ascii_layout_diagrams"]
            if not f.name.startswith("附录"):
                if not v2["cheat_sheet"]:
                    missing_v2_cheat.append(f.name)
                if not v2["playbook"]:
                    missing_v2_playbook.append(f.name)

        chapter_rows.append({
            "file": rel_name,
            "lines": n_lines,
            "kb": n_bytes / 1024,
            "links": ch_links,
            "link_err": ch_link_err,
            "mermaid": m_cnt,
            "ascii": v2["ascii_layout_diagrams"],
            "ev": f"A:{ev['A']} B:{ev['B']} C:{ev['C']} D:{ev['D']} U:{ev['U']}",
            "missing_sec": ",".join(missing_sec) if missing_sec else "✓",
            "cheat": "✓" if v2["cheat_sheet"] else "—",
            "playbook": "✓" if v2["playbook"] else "—",
        })

    # Figures coverage check
    fig_status = []
    for code, title in REQUIRED_FIG_MARKERS:
        pat = re.compile(code.replace(" ", r"\s*"))
        found = bool(pat.search(all_text_for_figs))
        fig_status.append((code, title, found))

    # Build report markdown
    out_lines = [
        f"# 教材全量自动化审计报告（{args.version}）",
        "",
        "## 1. 总览指标",
        "",
        f"- 收录 `textbook/*.md` 文件数：**{len(md_files)}**（预期 {len(EXPECTED_CHAPTERS)} 篇中缺失：**{len(missing_chapters)}**）",
        f"- 正文总行数：**{total_lines:,}**",
        f"- 正文总字符数：**{total_chars:,}**",
        f"- 正文总大小：**{total_bytes / 1024 / 1024:.2f} MiB**",
        f"- 比较引擎 Git 对象核验通过次数：**{engine_checked}**",
        f"- GitHub/HF 永久链接总数：**{total_links}**",
        f"- 永久链接错误（死链/越界行号）：**{len(link_errors)}**",
        f"- SHA 不一致/未知仓库告警：**{len(sha_warnings)}**",
        f"- 相对跨章链接错误：**{len(rel_errors)}**",
        f"- Mermaid 图块总数：**{mermaid_total}**（静态初筛隐患：**{len(mermaid_issues)}**）",
        f"- LaTeX 闭合/裸 `$` 隐患：**{len(latex_issues)}**",
        f"- 跨章疑似旧口径命中：**{len(stale_hits)}**",
        f"- 字节/位级 ASCII 内存布局图：**{ascii_layout_total}**",
        f"- v2.0 速查卡覆盖：**{non_appendix_count - len(missing_v2_cheat)}/{non_appendix_count}**",
        f"- v2.0 排障/精读手册覆盖：**{non_appendix_count - len(missing_v2_playbook)}/{non_appendix_count}**",
        f"- 证据标签汇总：`[A]={evidence_totals['A']}`, `[B]={evidence_totals['B']}`, `[C]={evidence_totals['C']}`, `[D]={evidence_totals['D']}`, `[U]={evidence_totals['U']}`",
        "",
        "## 2. 分章明细表",
        "",
        "| 文件 | 行数 | KB | 链接 | 链错 | Mermaid | 布局图 | 证据标签 | 10节检查 | 速查卡 | 排障手册 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :---: | :---: |",
    ]
    for r in chapter_rows:
        out_lines.append(
            f"| `{r['file']}` | {r['lines']} | {r['kb']:.1f} | {r['links']} | {r['link_err']} | {r['mermaid']} | {r['ascii']} | {r['ev']} | {r['missing_sec']} | {r['cheat']} | {r['playbook']} |"
        )

    out_lines += ["", "## 3. 15 张核心架构图覆盖", ""]
    for code, title, ok in fig_status:
        out_lines.append(f"- {'✓' if ok else '✗'} **{code}**：{title}")

    if missing_chapters:
        out_lines += ["", "## 4. 缺失章节", ""] + [f"- `{c}`" for c in missing_chapters]

    if link_errors:
        out_lines += ["", f"## 5. 永久链接错误（共 {len(link_errors)} 条）", ""] + [f"- {e}" for e in link_errors]
    else:
        out_lines += ["", "## 5. 永久链接错误", "", "- 无（0 条）。"]

    if sha_warnings:
        out_lines += ["", f"## 6. SHA 告警（共 {len(sha_warnings)} 条）", ""] + [f"- {e}" for e in sha_warnings]
    else:
        out_lines += ["", "## 6. SHA 告警", "", "- 无（0 条）。"]

    if rel_errors:
        out_lines += ["", f"## 7. 相对链接错误（共 {len(rel_errors)} 条）", ""] + [f"- {e}" for e in rel_errors]
    else:
        out_lines += ["", "## 7. 相对链接错误", "", "- 无（0 条）。"]

    if mermaid_issues:
        out_lines += ["", f"## 8. Mermaid 静态语法隐患（共 {len(mermaid_issues)} 条）", ""] + [f"- {e}" for e in mermaid_issues[:100]]
    else:
        out_lines += ["", "## 8. Mermaid 静态语法隐患", "", "- 无（0 条）。"]

    if latex_issues:
        out_lines += ["", f"## 9. LaTeX 公式隐患（共 {len(latex_issues)} 条）", ""] + [f"- {e}" for e in latex_issues[:100]]
    else:
        out_lines += ["", "## 9. LaTeX 公式隐患", "", "- 无（0 条）。"]

    if stale_hits:
        out_lines += ["", f"## 10. 疑似跨章旧口径/串代命中（共 {len(stale_hits)} 条，需人工复核）", ""] + [f"- {e}" for e in stale_hits]
    else:
        out_lines += ["", "## 10. 疑似跨章旧口径/串代命中", "", "- 无（0 条）。"]

    report_text = "\n".join(out_lines) + "\n"
    if args.out:
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report_text, encoding="utf-8")
        print(f"Wrote audit report to {out_path}")
    print(f"SUMMARY [{args.version}]: files={len(md_files)} lines={total_lines} links={total_links} link_err={len(link_errors)} sha_warn={len(sha_warnings)} rel_err={len(rel_errors)} mermaid={mermaid_total} mermaid_iss={len(mermaid_issues)} latex_iss={len(latex_issues)} stale={len(stale_hits)} ascii={ascii_layout_total} cheat_miss={len(missing_v2_cheat)} play_miss={len(missing_v2_playbook)}")
    if args.strict and any((link_errors, sha_warnings, rel_errors, mermaid_issues, latex_issues, missing_chapters, stale_hits)):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
