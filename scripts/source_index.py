"""Build a reverse index for the offline reader. Only pinned file links count."""

from __future__ import annotations

import re

TITLE = re.compile(r"^(#{2,4})[ \t]+(.+?)\s*$")
BLOB = re.compile(
    r"\]\((https://(?:github\.com|huggingface\.co)/[^/\s]+/[^/\s]+/blob/[0-9a-f]{40})/"
    r"([^#\s)]+)(?:#([^\s)]+))?\)"
)
HF_ROW = re.compile(r"^\| \d+ \| `(deepseek-ai/[^`]+)` \| `([a-f0-9]{40})` \|", re.MULTILINE)


def prose_lines(text):
    fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        elif not fence:
            yield line


def headings(text):
    return [{"level": len(m[1]), "text": m[2]} for line in prose_lines(text) if (m := TITLE.match(line))]


def collect(chapters, commits, engines):
    versions = {name: {"kind": "主清单", "base": item["blob_base"]} for name, item in commits.items()}
    for name, engine in engines.items():
        base = f"https://github.com/{engine['org']}/{name}/blob/{engine['commit']}"
        versions[name] = {"kind": "比较引擎", "base": base}
    catalog = next(c["markdown"] for c in chapters if c["id"].startswith("17_"))
    for repo, rev in HF_ROW.findall(catalog):
        versions["HF:" + repo.split("/")[1]] = {
            "kind": "对照模型",
            "base": f"https://huggingface.co/{repo}/blob/{rev}",
        }
    names = {item["base"]: name for name, item in versions.items()}
    if len(names) != len(commits) + len(engines) + 5:
        raise ValueError("Snapshot list incomplete or duplicated")
    files = {}
    for chapter in chapters:
        section = -1
        for line in prose_lines(chapter["markdown"]):
            if TITLE.match(line):
                section += 1
            for match in BLOB.finditer(line):
                base, path, fragment = match.groups()
                if base not in names:
                    raise ValueError(f"Missing fixed version in chapter 17: {base}")
                repo = names[base]
                label = line[: match.start()].rsplit("[", 1)[-1].replace("`", "").strip()
                if label.startswith(repo + "/") or len(label) > 90:
                    label = ""
                files.setdefault((repo, path), []).append(
                    [chapter["id"].split("_")[0], section, fragment or "", label]
                )
        if section + 1 != len(chapter["headings"]):
            raise ValueError("Section order drifted: " + chapter["id"])
    return {
        "versions": versions,
        "files": [[name, path, refs] for (name, path), refs in sorted(files.items())],
        "citations": sum(map(len, files.values())),
    }
