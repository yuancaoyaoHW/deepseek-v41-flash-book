"""Generate the marked tables in the Markdown edition and check for missing markers."""
from __future__ import annotations

import json
import re
from collections import Counter

from environment import environment_tables
from performance import PLATFORMS, POINTS, plan, select


def table(columns, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(columns), line(["---"] * len(columns)), *map(line, rows)])


def update_section(text, key, content):
    head, tail = f"<!-- auto:{key} -->", f"<!-- end:{key} -->"
    if text.count(head) != 1 or text.count(tail) != 1:
        raise ValueError(f"expected exactly one pair of markers for {key}")
    a, b = text.index(head), text.index(tail)
    if a >= b:
        raise ValueError(f"invalid marker order: {key}")
    return text[:a] + head + "\n\n" + content + "\n\n" + text[b:]


def perf_tables():
    out = {}
    for phase, labels in [
        ("prefill", ["步预算", "SM100 ms", "SM100 位置/s", "950DT ms", "950DT 位置/s"]),
        ("decode", ["每卡并发", "SM100 每用户", "SM100 每卡", "950DT 每用户", "950DT 每卡"]),
    ]:
        lookup = {hw: {b: [f"{x:,.1f}", f"{y:,}"] for b, x, y in POINTS[hw][phase]} for hw in PLATFORMS}
        batches = sorted(set().union(*(p.keys() for p in lookup.values())))
        out[phase] = table(labels, [[f"{b:,}"] + [v for hw in PLATFORMS for v in lookup[hw].get(b, ["—", "—"])]
                                    for b in batches])
    out["wide"] = table(["每卡并发", "EP8 每用户", "EP8 每卡", "EP64 每用户", "EP64 每卡", "每卡增益"],
                        [[b, x, f"{y:,}", x2, f"{y2:,}", f"{y2/y-1:+.1%}"] for b, x, y, x2, y2 in POINTS["wide"]])
    rows = []
    for limit in (100, 150, 200, 250, 300, 360):
        selected = [select(hw, limit)[1] for hw in PLATFORMS]
        row = [limit]
        for d in selected:
            row.append(f"B={d[0]} · {d[2]:,}" if d else "无达标点")
        row.append(f"{selected[0][2]/selected[1][2]:.2f} 倍" if all(selected) else "—")
        rows.append(row)
    out["selection"] = table(["速度下限 tok/s", "SM100 并发与每卡 tok/s", "950DT 并发与每卡 tok/s", "吞吐比"], rows)
    rows = []
    for ratio in (10, 4, 1):
        for hit in (0, .5, .8):
            row = [f"{ratio}∶1", f"{hit:.0%}"]
            for hw in PLATFORMS:
                r = plan(hw, 0, 1, ratio, hit, 1, batch=64)
                row.append(f"{r['continuous']:.2f}∶1")
            rows.append(row)
    out["ratios"] = table(["输入∶输出", "命中率", "SM100", "950DT"], rows)
    return out


def sync_tables(textbook, parts, commits, short_label, env_vars):
    names = [name for _, _, group in parts for name in group]
    texts = {name: (textbook / name).read_text(encoding="utf-8") for name in names}
    cfg = next(f for f in names if f.startswith("附录C_"))
    texts[cfg] = update_section(texts[cfg], "environment", environment_tables(env_vars, table))
    for key, value in perf_tables().items():
        prefix = "15C_" if key in ("ratios", "selection") else "15B_"
        name = next(f for f in names if f.startswith(prefix))
        texts[name] = update_section(texts[name], key, value)

    engines = json.loads((textbook.parent / "sources/engine_commits.json").read_text())
    ref = "17_源码索引与参考资料.md"
    ch = texts[ref]
    module_index = ch.split("\n## 5. ")[1].split("\n## 6. ")[0]
    links = re.findall(r"^\| \[`([^/`]+)/", module_index, re.M)
    counts = Counter("HF:DeepSeek-V4.1-Flash" if k == "HF:V4.1-Flash" else k for k in links)
    if set(counts) - set(commits):
        raise ValueError(f"unknown index source(s): {set(counts)-set(commits)}")
    terms = len(re.findall(r"^\| \d+ \|", ch.split("\n## 7. ")[1].split("\n## 8. ")[0], re.M))
    ch = update_section(ch, "summary", f"主清单共 **{len(commits)}** 项，另列 **{len(engines)}** 个比较引擎和 5 个 HF 对照版本。第 5 节按模块选取 **{len(links)}** 条源码与资料入口，第 7 节收录 **{terms}** 个术语。")
    ch = update_section(ch, "versions", table(
        ["主清单", "分支", "固定提交，点击查看完整 SHA", "第 5 节条目"],
        [[f"`{k}`", v["branch"], f"[`{v['commit']}`]({v['remote_url']}/tree/{v['commit']})", counts[k]]
         for k, v in commits.items()]))
    engine_chapter = next(s for f, s in texts.items() if f.startswith("16B_"))
    ch = update_section(ch, "engines", table(
        ["比较引擎", "第 16B 章所用快照", "源码引用次数"],
        [[name, f"[`{v['commit']}`](https://github.com/{v['org']}/{name}/tree/{v['commit']})",
          engine_chapter.count(f"https://github.com/{v['org']}/{name}/blob/{v['commit']}/")] for name, v in engines.items()]))
    metrics = []
    for hw, label in [("sm100", "SM100"), ("ascend", "950DT")]:
        for batch, speed, output in POINTS[hw]["decode"]:
            metrics.append([f"{label} · Decode", f"{output:,} tok/s/卡", f"{batch} 条/卡，每用户 {speed} tok/s",
                            "[B][D]", "[15B](./15B_基准测试与复现.md)"])
        for batch, ms, output in POINTS[hw]["prefill"]:
            metrics.append([f"{label} · Prefill", f"{output:,} 位置/s/卡", f"步预算 {batch:,}，平均 {ms} ms",
                            "[B][D]", "[15B](./15B_基准测试与复现.md)"])
    for batch, x8, y8, x64, y64 in POINTS["wide"]:
        for ep, speed, output in ((8,x8,y8),(64,x64,y64)):
            metrics.append([f"Wide-EP 图 · EP{ep}", f"{output:,} tok/s/卡", f"{batch} 条/卡，每用户 {speed} tok/s",
                            "[B][D]", "[15B](./15B_基准测试与复现.md)"])
    ch = update_section(ch, "metric-points", table(
        ["图与阶段", "每卡纵轴", "横轴和工作量", "来源", "详见"], metrics))
    ch = update_section(ch, "coverage", table(
        ["来源", "条目数", "占索引比例"],
        [[k, count, f"{count/len(links):.1%}"] for k, count in counts.most_common()]))
    rows = []
    for key, source in commits.items():
        chapters = [f"[{short_label(f).split()[0]}](./{f})" for f in names if f != ref and source["blob_base"] + "/" in texts[f]]
        rows.append([f"[{key}]({source['remote_url']})", " · ".join(chapters) or "未直接引用"])
    ch = update_section(ch, "xref", table(["仓库或模型", "直接引用该快照文件的章节"], rows))
    nav = []
    for _, title, group in parts:
        items = [f"[{short_label(f)}](./{f})" for f in group]
        nav.append(f"- **{title}**　" + " · ".join(items))
    texts[ref] = update_section(ch, "nav", "\n".join(nav))
    for name, text in texts.items():
        path = textbook / name
        if text != path.read_text(encoding="utf-8"):
            path.write_text(text, encoding="utf-8")
