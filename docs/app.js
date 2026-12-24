/* DeepSeek-V4.1-Flash AI Infra Interactive Reader Portal (100% offline, zero CORS) */
(function () {
  "use strict";

  const DATA = window.DEEPSEEK_BOOK_DATA;
  if (!DATA) {
    document.body.innerHTML = "<p style='padding:2rem;color:#f85149'>Missing site/data/book_data.js. Run python3 scripts/build_site.py first.</p>";
    return;
  }

  const REPO_URL = "https://github.com/yuancaoyaoHW/deepseek-v41-flash-book";
  const BASE_TITLE = "DeepSeek-V4.1-Flash · 在线电子书";
  const STORAGE_READ = "dsv41_read_chapters";
  const STORAGE_MINIMAP = "dsv41_minimap_collapsed";
  const LAB_TITLES=Object.fromEntries(window.Labs.keys.map((id,i)=>[id,`Lab ${i+1} · ${window.Labs.titles[id]}`]));
  const chapterMap = new Map(DATA.chapters.map((c) => [c.id, c]));
  const filenameToId = new Map(DATA.chapters.map((c) => [c.filename, c.id]));
  const glossaryMap = new Map();
  (DATA.glossary || []).forEach((g) => {
    glossaryMap.set(g.term.toLowerCase(), g);
    (g.aliases || []).forEach((a) => {
      if (a && a.length >= 2) glossaryMap.set(a.toLowerCase(), g);
    });
  });

  const loadPref=(key,fallback)=>{try{return localStorage.getItem(key) ?? fallback;}catch{return fallback;}};
  function setPref(key,value){
    try{localStorage.setItem(key,value);}catch{showToast("浏览器限制存储，本次设置仅在本页有效");}
  }
  let readSet = new Set();
  try {
    const saved = JSON.parse(loadPref(STORAGE_READ,"[]"));
    if(Array.isArray(saved))readSet = new Set(saved.filter(cid=>chapterMap.has(cid)));
  } catch {}

  let activeView = { type: "chapter", id: DATA.chapters[0]?.id };
  const activeEv = new Set(Object.keys(DATA.evidenceRules));
  let dimUnmatchedEv = false;
  let minimapCollapsed = loadPref(STORAGE_MINIMAP,"0") === "1";
  let sectionIndexCache = null;
  let disposeLab = null;
  let disposeTables;
  let focusedChainId = null;
  let lbState = { scale: 1, tx: 0, ty: 0, w: 0, h: 0, svgText: "" };
  let renderSeq = 0;
  let toastTimer = null;
  let scrollRafPending = false;
  let reading, chromeUI;
  let renderedChapter=null;
  let tocHeadings=[];
  const chapterLink=(cid,section)=>"#ch:"+encodeURIComponent(cid)+(section?"@"+section:"");
  function decode(value){
    try{return decodeURIComponent(value);}catch{return value;}
  }
  function copyChapter(cid,section=null) {
    const url=new URL(location.href);
    url.hash=chapterLink(cid,section);
    const manual=()=>window.prompt("复制阅读链接",url.href);
    if(navigator.clipboard?.writeText){
      navigator.clipboard.writeText(url.href).then(()=>showToast(section?"已复制本节链接":"已复制章首链接"),manual);
    }else manual();
  }

  function leaveCurrentView() {
    disposeTables?.();
    disposeTables=null;
    disposeLab?.();
    disposeLab = null;
    hideGlossaryPopover();
  }

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function showToast(msg) {
    const el = $("#copy-toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 1800);
  }

  function setChapterRead(cid, isRead) {
    if (isRead) readSet.add(cid);
    else readSet.delete(cid);
    setPref(STORAGE_READ, JSON.stringify(Array.from(readSet)));
    updateProgress();
    const chk = document.querySelector(`.nav-ch-item[data-cid="${CSS.escape ? CSS.escape(cid) : cid}"] .read-chk`);
    if (chk) chk.checked = isRead;
    const btn = $("#btn-mark-read");
    if (btn && activeView.type === "chapter" && activeView.id === cid) {
      btn.classList.toggle("is-read", isRead);
      btn.textContent = isRead ? "已读 ✓" : "标记本章已读";
    }
  }

  function updateScrollState() {
    const pane = $("#main-pane");
    if (!pane) return;
    const maxScroll = Math.max(0, pane.scrollHeight - pane.clientHeight);
    const pct = maxScroll > 0 ? Math.min(100, Math.max(0, (pane.scrollTop / maxScroll) * 100)) : 0;
    const bar = $("#scroll-progress");
    if (bar) bar.style.width = `${pct.toFixed(1)}%`;
    const backBtn = $("#btn-back-top");
    if (backBtn) backBtn.classList.toggle("hidden", pane.scrollTop <= 400);

    if (activeView.type !== "chapter") return;
    const top=pane.getBoundingClientRect().top+70;
    const last=tocHeadings.findLast(h=>h.getBoundingClientRect().top<=top&&h.offsetHeight);
    const activeId=pct>99.95?tocHeadings.at(-1)?.id:last?.id;
    chromeUI.highlight(activeId||"",Math.round(pct)+"%");
  }

  // ---------- Theme ----------
  function applyTheme(theme) {
    if (window.mermaid) {
      mermaid.initialize({
        startOnLoad: false,
        theme: "base",
        securityLevel: "loose",
        flowchart: { htmlLabels: true, curve: "basis", nodeSpacing: 36, rankSpacing: 48, padding: 12, useMaxWidth: false },
        sequence: { useMaxWidth: false, mirrorActors: false, width: 112, actorMargin: 28, boxMargin: 8, messageMargin: 32, noteMargin: 10 },
        xyChart: { useMaxWidth: false },
        themeVariables: MERMAID_THEME_VARS[theme === "light" ? "light" : "dark"],
      });
    }
  }

  // Mermaid measures label text with this font list, so it must be literal (no CSS var()).
  const MERMAID_FONT = '-apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Segoe UI", sans-serif';
  const MERMAID_THEME_VARS = {
    dark: {
      darkMode: true,
      fontFamily: MERMAID_FONT,
      fontSize: "14px",
      background: "#131922",
      primaryColor: "#1b2636",
      primaryBorderColor: "#3d5a80",
      primaryTextColor: "#e6edf3",
      secondaryColor: "#1a2230",
      tertiaryColor: "#161d27",
      textColor: "#c9d4e2",
      nodeTextColor: "#e6edf3",
      lineColor: "#6e819b",
      clusterBkg: "#161e2a",
      clusterBorder: "#2c3b50",
      titleColor: "#9fb3cc",
      edgeLabelBackground: "#131922",
      actorBkg: "#1b2636",
      actorBorder: "#3d5a80",
      actorTextColor: "#e6edf3",
      actorLineColor: "#3a4a60",
      signalColor: "#9fb3cc",
      signalTextColor: "#e6edf3",
      labelBoxBkgColor: "#1b2636",
      labelBoxBorderColor: "#3d5a80",
      labelTextColor: "#e6edf3",
      loopTextColor: "#c9d4e2",
      noteBkgColor: "#2a2616",
      noteBorderColor: "#7a6a2f",
      noteTextColor: "#e6dcb8",
      activationBkgColor: "#22324a",
      activationBorderColor: "#58a6ff",
      xyChart: { backgroundColor: "#131922", titleColor: "#e6edf3", xAxisLabelColor: "#c9d4e2", yAxisLabelColor: "#c9d4e2", xAxisTitleColor: "#c9d4e2", yAxisTitleColor: "#c9d4e2", xAxisLineColor: "#3a4a60", yAxisLineColor: "#3a4a60", xAxisTickColor: "#3a4a60", yAxisTickColor: "#3a4a60", plotColorPalette: "#58a6ff, #f0883e, #3fb950, #d2a8ff" },
    },
    light: {
      darkMode: false,
      fontFamily: MERMAID_FONT,
      fontSize: "14px",
      background: "#ffffff",
      primaryColor: "#eef4fb",
      primaryBorderColor: "#8aa6c8",
      primaryTextColor: "#1f2328",
      secondaryColor: "#f3f6f9",
      tertiaryColor: "#ffffff",
      textColor: "#1f2328",
      nodeTextColor: "#1f2328",
      lineColor: "#8c959f",
      clusterBkg: "#f6f8fa",
      clusterBorder: "#d0d7de",
      titleColor: "#57606a",
      edgeLabelBackground: "#ffffff",
      actorBkg: "#eef4fb",
      actorBorder: "#8aa6c8",
      actorTextColor: "#1f2328",
      actorLineColor: "#c4ccd5",
      signalColor: "#57606a",
      signalTextColor: "#1f2328",
      labelBoxBkgColor: "#eef4fb",
      labelBoxBorderColor: "#8aa6c8",
      labelTextColor: "#1f2328",
      loopTextColor: "#57606a",
      noteBkgColor: "#fff8c5",
      noteBorderColor: "#d4a72c",
      noteTextColor: "#3b2e00",
      activationBkgColor: "#ddeaf8",
      activationBorderColor: "#0969da",
      xyChart: { backgroundColor: "#ffffff", plotColorPalette: "#0969da, #bc4c00, #1a7f37, #8250df" },
    },
  };

  // ---------- Fixed-Grid Vector SVG Renderer for ASCII/Unicode Box Diagrams ----------
  function isWideEastAsian(cp) {
    return (
      (cp >= 0x1100 && cp <= 0x115f) ||
      (cp >= 0x2329 && cp <= 0x232a) ||
      (cp >= 0x2e80 && cp <= 0x303e) ||
      (cp >= 0x3040 && cp <= 0xa4cf) ||
      (cp >= 0xac00 && cp <= 0xd7a3) ||
      (cp >= 0xf900 && cp <= 0xfaff) ||
      (cp >= 0xfe10 && cp <= 0xfe19) ||
      (cp >= 0xfe30 && cp <= 0xfe6f) ||
      (cp >= 0xff01 && cp <= 0xff60) ||
      (cp >= 0xffe0 && cp <= 0xffe6) ||
      (cp >= 0x20000 && cp <= 0x3fffd)
    );
  }

  function isCombiningMark(cp) {
    return (cp >= 0x0300 && cp <= 0x036f) || (cp >= 0xfe00 && cp <= 0xfe0f) || (cp >= 0x20d0 && cp <= 0x20ff);
  }

  function splitGraphemesWithWidth(line) {
    const out = [];
    for (const ch of line) {
      const cp = ch.codePointAt(0);
      if (isCombiningMark(cp) && out.length > 0) {
        out[out.length - 1].ch += ch;
        continue;
      }
      out.push({ ch, w: isWideEastAsian(cp) ? 2 : 1 });
    }
    return out;
  }

  const SINGLE_BOX_ARMS = {
    "─": "LR", "│": "UD", "┌": "RD", "┐": "LD", "└": "RU", "┘": "LU",
    "├": "RUD", "┤": "LUD", "┬": "LRD", "┴": "LRU", "┼": "LRUD",
  };
  const BLOCK_KINDS = {
    "█": "full", "▌": "half", "▏": "thin", "▓": "dark", "▒": "med", "░": "light",
  };
  const ARROW_CHARS = new Set(["▲", "▼", "◄", "►", "◀", "▸", "◂"]);

  function fmtN(v) {
    return Number.isInteger(v) ? String(v) : v.toFixed(1).replace(/\.0$/, "");
  }

  function renderAsciiBoxSvg(rawText) {
    const lines = rawText.replace(/\r\n?/g, "\n").split("\n");
    while (lines.length > 1 && lines[lines.length - 1].trim() === "") lines.pop();
    const rows = lines.map((ln) => splitGraphemesWithWidth(ln.replace(/\s+$/, "")));
    let maxCols = 1;
    for (const r of rows) {
      let c = 0;
      for (const g of r) c += g.w;
      if (c > maxCols) maxCols = c;
    }

    const CELL_W = 8.4;
    const CELL_H = 19;
    const PAD_X = 14;
    const PAD_Y = 12;
    const o = 1.7;
    const svgW = Math.ceil(PAD_X * 2 + maxCols * CELL_W);
    const svgH = Math.ceil(PAD_Y * 2 + rows.length * CELL_H);

    const dSingle = [];
    const dDouble = [];
    const dDash = [];
    const dDiag = [];
    const rects = [];
    const polys = [];
    const textRows = [];

    const seg = (arr, x1, y1, x2, y2) => arr.push(`M${fmtN(x1)},${fmtN(y1)}L${fmtN(x2)},${fmtN(y2)}`);

    rows.forEach((row, r) => {
      const y0 = PAD_Y + r * CELL_H;
      const y1 = y0 + CELL_H;
      const cy = y0 + CELL_H / 2;
      const ty = y0 + CELL_H * 0.72;
      const spans = [];
      let col = 0;

      for (let i = 0; i < row.length; i++) {
        const g = row[i];
        const ch = g.ch;
        const x0 = PAD_X + col * CELL_W;
        const x1 = x0 + g.w * CELL_W;
        const cx = x0 + (g.w * CELL_W) / 2;

        if (ch === " ") {
          col += g.w;
          continue;
        }
        const arms = SINGLE_BOX_ARMS[ch];
        if (arms) {
          if (arms.includes("L")) seg(dSingle, x0, cy, cx, cy);
          if (arms.includes("R")) seg(dSingle, cx, cy, x1, cy);
          if (arms.includes("U")) seg(dSingle, cx, y0, cx, cy);
          if (arms.includes("D")) seg(dSingle, cx, cy, cx, y1);
          col += g.w;
          continue;
        }
        if (ch === "╱") {
          seg(dDiag, x0, y1, x1, y0);
          col += g.w;
          continue;
        }
        if (ch === "┆" || ch === "┊") {
          seg(dDash, cx, y0, cx, y1);
          col += g.w;
          continue;
        }
        if (ch === "═") {
          seg(dDouble, x0, cy - o, x1, cy - o);
          seg(dDouble, x0, cy + o, x1, cy + o);
          col += g.w;
          continue;
        }
        if (ch === "║") {
          seg(dDouble, cx - o, y0, cx - o, y1);
          seg(dDouble, cx + o, y0, cx + o, y1);
          col += g.w;
          continue;
        }
        if (ch === "╔") {
          dDouble.push(`M${fmtN(cx - o)},${fmtN(y1)}L${fmtN(cx - o)},${fmtN(cy - o)}L${fmtN(x1)},${fmtN(cy - o)}`);
          dDouble.push(`M${fmtN(cx + o)},${fmtN(y1)}L${fmtN(cx + o)},${fmtN(cy + o)}L${fmtN(x1)},${fmtN(cy + o)}`);
          col += g.w;
          continue;
        }
        if (ch === "╗") {
          dDouble.push(`M${fmtN(x0)},${fmtN(cy - o)}L${fmtN(cx + o)},${fmtN(cy - o)}L${fmtN(cx + o)},${fmtN(y1)}`);
          dDouble.push(`M${fmtN(x0)},${fmtN(cy + o)}L${fmtN(cx - o)},${fmtN(cy + o)}L${fmtN(cx - o)},${fmtN(y1)}`);
          col += g.w;
          continue;
        }
        if (ch === "╚") {
          dDouble.push(`M${fmtN(cx - o)},${fmtN(y0)}L${fmtN(cx - o)},${fmtN(cy + o)}L${fmtN(x1)},${fmtN(cy + o)}`);
          dDouble.push(`M${fmtN(cx + o)},${fmtN(y0)}L${fmtN(cx + o)},${fmtN(cy - o)}L${fmtN(x1)},${fmtN(cy - o)}`);
          col += g.w;
          continue;
        }
        if (ch === "╝") {
          dDouble.push(`M${fmtN(x0)},${fmtN(cy + o)}L${fmtN(cx + o)},${fmtN(cy + o)}L${fmtN(cx + o)},${fmtN(y0)}`);
          dDouble.push(`M${fmtN(x0)},${fmtN(cy - o)}L${fmtN(cx - o)},${fmtN(cy - o)}L${fmtN(cx - o)},${fmtN(y0)}`);
          col += g.w;
          continue;
        }
        if (ch === "╠") {
          seg(dDouble, cx - o, y0, cx - o, y1);
          dDouble.push(`M${fmtN(cx + o)},${fmtN(y0)}L${fmtN(cx + o)},${fmtN(cy - o)}L${fmtN(x1)},${fmtN(cy - o)}`);
          dDouble.push(`M${fmtN(cx + o)},${fmtN(y1)}L${fmtN(cx + o)},${fmtN(cy + o)}L${fmtN(x1)},${fmtN(cy + o)}`);
          col += g.w;
          continue;
        }
        if (ch === "╣") {
          seg(dDouble, cx + o, y0, cx + o, y1);
          dDouble.push(`M${fmtN(cx - o)},${fmtN(y0)}L${fmtN(cx - o)},${fmtN(cy - o)}L${fmtN(x0)},${fmtN(cy - o)}`);
          dDouble.push(`M${fmtN(cx - o)},${fmtN(y1)}L${fmtN(cx - o)},${fmtN(cy + o)}L${fmtN(x0)},${fmtN(cy + o)}`);
          col += g.w;
          continue;
        }
        if (ch === "╦") {
          seg(dDouble, x0, cy - o, x1, cy - o);
          dDouble.push(`M${fmtN(x0)},${fmtN(cy + o)}L${fmtN(cx - o)},${fmtN(cy + o)}L${fmtN(cx - o)},${fmtN(y1)}`);
          dDouble.push(`M${fmtN(x1)},${fmtN(cy + o)}L${fmtN(cx + o)},${fmtN(cy + o)}L${fmtN(cx + o)},${fmtN(y1)}`);
          col += g.w;
          continue;
        }
        if (ch === "╩") {
          seg(dDouble, x0, cy + o, x1, cy + o);
          dDouble.push(`M${fmtN(x0)},${fmtN(cy - o)}L${fmtN(cx - o)},${fmtN(cy - o)}L${fmtN(cx - o)},${fmtN(y0)}`);
          dDouble.push(`M${fmtN(x1)},${fmtN(cy - o)}L${fmtN(cx + o)},${fmtN(cy - o)}L${fmtN(cx + o)},${fmtN(y0)}`);
          col += g.w;
          continue;
        }
        if (ch === "╬") {
          dDouble.push(`M${fmtN(x0)},${fmtN(cy - o)}L${fmtN(cx - o)},${fmtN(cy - o)}L${fmtN(cx - o)},${fmtN(y0)}`);
          dDouble.push(`M${fmtN(x1)},${fmtN(cy - o)}L${fmtN(cx + o)},${fmtN(cy - o)}L${fmtN(cx + o)},${fmtN(y0)}`);
          dDouble.push(`M${fmtN(x0)},${fmtN(cy + o)}L${fmtN(cx - o)},${fmtN(cy + o)}L${fmtN(cx - o)},${fmtN(y1)}`);
          dDouble.push(`M${fmtN(x1)},${fmtN(cy + o)}L${fmtN(cx + o)},${fmtN(cy + o)}L${fmtN(cx + o)},${fmtN(y1)}`);
          col += g.w;
          continue;
        }
        if (ch === "╞") {
          seg(dSingle, cx, y0, cx, y1);
          seg(dDouble, cx, cy - o, x1, cy - o);
          seg(dDouble, cx, cy + o, x1, cy + o);
          col += g.w;
          continue;
        }
        if (ch === "╡") {
          seg(dSingle, cx, y0, cx, y1);
          seg(dDouble, x0, cy - o, cx, cy - o);
          seg(dDouble, x0, cy + o, cx, cy + o);
          col += g.w;
          continue;
        }
        if (ch === "╪") {
          seg(dSingle, cx, y0, cx, y1);
          seg(dDouble, x0, cy - o, x1, cy - o);
          seg(dDouble, x0, cy + o, x1, cy + o);
          col += g.w;
          continue;
        }
        if (ch === "╤") {
          seg(dDouble, x0, cy - o, x1, cy - o);
          seg(dDouble, x0, cy + o, x1, cy + o);
          seg(dSingle, cx, cy + o, cx, y1);
          col += g.w;
          continue;
        }
        if (ch === "╧") {
          seg(dDouble, x0, cy - o, x1, cy - o);
          seg(dDouble, x0, cy + o, x1, cy + o);
          seg(dSingle, cx, y0, cx, cy - o);
          col += g.w;
          continue;
        }
        if (ch === "╟") {
          seg(dDouble, cx - o, y0, cx - o, y1);
          seg(dDouble, cx + o, y0, cx + o, y1);
          seg(dSingle, cx + o, cy, x1, cy);
          col += g.w;
          continue;
        }
        if (ch === "╢") {
          seg(dDouble, cx - o, y0, cx - o, y1);
          seg(dDouble, cx + o, y0, cx + o, y1);
          seg(dSingle, x0, cy, cx - o, cy);
          col += g.w;
          continue;
        }

        const blk = BLOCK_KINDS[ch];
        if (blk) {
          let run = 1;
          if (blk !== "half" && blk !== "thin") {
            while (i + run < row.length && row[i + run].ch === ch) run++;
          }
          const rw = blk === "half" ? CELL_W * 0.52 : blk === "thin" ? 2.2 : run * CELL_W;
          rects.push(`<rect class="ascii-blk ascii-blk-${blk}" x="${fmtN(x0)}" y="${fmtN(y0 + 2.5)}" width="${fmtN(rw)}" height="${fmtN(CELL_H - 5)}" rx="1"/>`);
          col += run * g.w;
          i += run - 1;
          continue;
        }

        if (ARROW_CHARS.has(ch)) {
          let pts = "";
          if (ch === "▲") pts = `${fmtN(cx)},${fmtN(y0 + 4.5)} ${fmtN(cx - 4)},${fmtN(y1 - 4.5)} ${fmtN(cx + 4)},${fmtN(y1 - 4.5)}`;
          else if (ch === "▼") pts = `${fmtN(cx)},${fmtN(y1 - 4.5)} ${fmtN(cx - 4)},${fmtN(y0 + 4.5)} ${fmtN(cx + 4)},${fmtN(y0 + 4.5)}`;
          else if (ch === "►" || ch === "▶") pts = `${fmtN(x1 - 0.8)},${fmtN(cy)} ${fmtN(x0 + 1.2)},${fmtN(cy - 4)} ${fmtN(x0 + 1.2)},${fmtN(cy + 4)}`;
          else if (ch === "◄" || ch === "◀") pts = `${fmtN(x0 + 0.8)},${fmtN(cy)} ${fmtN(x1 - 1.2)},${fmtN(cy - 4)} ${fmtN(x1 - 1.2)},${fmtN(cy + 4)}`;
          else if (ch === "▸") pts = `${fmtN(x1 - 1.2)},${fmtN(cy)} ${fmtN(x0 + 2.2)},${fmtN(cy - 3.4)} ${fmtN(x0 + 2.2)},${fmtN(cy + 3.4)}`;
          else if (ch === "◂") pts = `${fmtN(x0 + 1.2)},${fmtN(cy)} ${fmtN(x1 - 2.2)},${fmtN(cy - 3.4)} ${fmtN(x1 - 2.2)},${fmtN(cy + 3.4)}`;
          polys.push(`<polygon class="ascii-arrow" points="${pts}"/>`);
          col += g.w;
          continue;
        }

        spans.push(`<tspan x="${fmtN(cx)}" class="${g.w === 2 ? "ascii-cjk" : "ascii-ch"}">${escapeHtml(ch)}</tspan>`);
        col += g.w;
      }

      if (spans.length) {
        textRows.push(`<text class="ascii-txt" y="${fmtN(ty)}" text-anchor="middle">${spans.join("")}</text>`);
      }
    });

    const parts = [
      `<svg class="ascii-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${svgW} ${svgH}" width="${svgW}" height="${svgH}" role="img" aria-label="Architecture layout diagram">`,
      `<style>`,
      `.ascii-line,.ascii-line-double{fill:none;stroke:var(--text-muted,#8b9ab0);stroke-width:1.25;shape-rendering:crispEdges}`,
      `.ascii-diag{fill:none;stroke:var(--text-muted,#8b9ab0);stroke-width:1.25}`,
      `.ascii-line-dashed{fill:none;stroke:var(--text-dim,#627086);stroke-width:1.15;stroke-dasharray:3,2.5}`,
      `.ascii-arrow{fill:var(--accent,#58a6ff)}`,
      `.ascii-blk-full,.ascii-blk-half,.ascii-blk-thin{fill:var(--accent,#58a6ff);opacity:0.88}`,
      `.ascii-blk-dark{fill:var(--ev-a,#3fb950);opacity:0.62}`,
      `.ascii-blk-med{fill:var(--ev-b,#58a6ff);opacity:0.4}`,
      `.ascii-blk-light{fill:var(--text-dim,#627086);opacity:0.24}`,
      `.ascii-ch{font-family:var(--font-mono,"SF Mono",Menlo,Consolas,monospace);font-size:12px;fill:var(--text,#e6edf3)}`,
      `.ascii-cjk{font-family:var(--font-sans,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif);font-size:12px;fill:var(--text,#e6edf3)}`,
      `</style>`,
    ];
    if (dSingle.length) parts.push(`<path class="ascii-line" d="${dSingle.join("")}"/>`);
    if (dDouble.length) parts.push(`<path class="ascii-line-double" d="${dDouble.join("")}"/>`);
    if (dDash.length) parts.push(`<path class="ascii-line-dashed" d="${dDash.join("")}"/>`);
    if (dDiag.length) parts.push(`<path class="ascii-diag" d="${dDiag.join("")}"/>`);
    if (rects.length) parts.push(rects.join(""));
    if (polys.length) parts.push(polys.join(""));
    if (textRows.length) parts.push(textRows.join(""));
    parts.push(`</svg>`);
    return { svg: parts.join(""), maxCols, lineCount: rows.length };
  }

  // ---------- Markdown + Safe Math Protection ----------
  function protectMathAndRenderMarkdown(md) {
    const mathBlocks = [];
    const codePlaceholders = [];

    // 1. Protect fenced code blocks first so `$` inside bash/awk/code is never treated as math
    // Include widget:name so its closing fence cannot capture the next diagram.
    let work = md.replace(/```([\w+:\-]*)\n([\s\S]*?)```/g, (full, lang, body) => {
      const idx = codePlaceholders.length;
      codePlaceholders.push({ lang: (lang || "").trim(), body });
      return `\n\n@@CODEBLOCK_${idx}@@\n\n`;
    });

    // 2. Protect inline code
    const inlineCodes = [];
    work = work.replace(/`([^`\n]+)`/g, (full) => {
      const idx = inlineCodes.length;
      inlineCodes.push(full);
      return `@@INLINECODE_${idx}@@`;
    });

    // 3. Protect display math $$...$$
    work = work.replace(/\$\$([\s\S]*?)\$\$/g, (full, tex) => {
      const idx = mathBlocks.length;
      mathBlocks.push({ display: true, tex: tex.trim() });
      return `@@MATH_${idx}@@`;
    });

    // 4. Protect inline math $...$ (ignoring escaped \$)
    work = work.replace(/(^|[^\\])\$([^\$\n]+?)\$/g, (full, pre, tex) => {
      // avoid matching currency like "$47.5 / $17.6" if tex starts/ends with space or looks like bare number
      if (/^\s|\s$/.test(tex)) return full;
      const idx = mathBlocks.length;
      mathBlocks.push({ display: false, tex });
      return `${pre}@@MATH_${idx}@@`;
    });

    // 5. Restore inline code & escaped dollar
    work = work.replace(/@@INLINECODE_(\d+)@@/g, (_, i) => inlineCodes[Number(i)]);

    // 6. Restore code blocks
    work = work.replace(/@@CODEBLOCK_(\d+)@@/g, (_, i) => {
      const { lang, body } = codePlaceholders[Number(i)];
      return "```" + lang + "\n" + body + (body.endsWith("\n") ? "" : "\n") + "```";
    });

    // Configure marked renderer
    const renderer = new marked.Renderer();
    let mermaidCounter = 0;
    const mermaidSources = [];

    renderer.code = function (codeArg, infostring) {
      // marked v12+ passes object { text, lang }
      let text = "";
      let lang = "";
      if (typeof codeArg === "object" && codeArg !== null) {
        text = codeArg.text || "";
        lang = (codeArg.lang || "").trim().toLowerCase();
      } else {
        text = String(codeArg || "");
        lang = (infostring || "").trim().toLowerCase();
      }
      if (lang === "mermaid") {
        const mid = `mmd-${mermaidCounter++}`;
        const archMatch = text.match(/^\s*%%\s*arch:\s*([a-z0-9_-]+)/m);
        const archId = archMatch ? archMatch[1] : null;
        const archApi = window.DEEPSEEK_ARCH_DIAGRAMS;
        if (archId && archApi && archApi.has(archId)) {
          const meta = archApi.meta(archId);
          mermaidSources.push({ id: mid, src: text, lazy: true });
          return `<div class="mermaid-card has-arch" data-mid="${mid}">
            <div class="mermaid-toolbar">
              <span class="arch-head-wrap"><span class="arch-badge">原理蓝图</span><span class="arch-card-title">${escapeHtml(meta.title)}</span><span class="mermaid-hint"></span></span>
              <div class="code-actions">
                ${meta.tabs[0].detail ? '<button class="code-btn" data-open-detail>工程详图</button>' : ""}
                <button class="code-btn" data-toggle-arch-mmd="${mid}">Mermaid 原图</button>
                <button class="code-btn" data-open-arch-lb="${mid}">⤢ 全屏查看</button>
              </div>
            </div>
            <div class="arch-svg-host" data-arch-id="${escapeHtml(archId)}"></div>
            <div class="mermaid-container hidden" id="${mid}"></div>
          </div>`;
        }
        mermaidSources.push({ id: mid, src: text });
        return `<div class="mermaid-card" data-mid="${mid}">
          <div class="mermaid-toolbar">
            <span>架构图 #${mermaidCounter}<span class="mermaid-hint"></span></span>
            <div class="code-actions">
              <button class="code-btn" data-mermaid-fold="${mid}" hidden>展开全图</button>
              <button class="code-btn" data-open-lb="${mid}">⤢ 全屏查看</button>
            </div>
          </div>
          <div class="mermaid-container" id="${mid}"></div>
          <button class="mermaid-expand" data-mermaid-fold="${mid}" hidden>展开全图 ↓</button>
        </div>`;
      }
      if (lang.startsWith("widget:")) {
        const wname = lang.slice(7).trim();
        return `<div class="widget-card" data-widget="${escapeHtml(wname)}"></div>`;
      }
      const layout = lang.match(/^layout:([a-z0-9-]+)$/)?.[1];
      const isAsciiBox =
        Boolean(layout) || (
          (!lang || ["text","txt","ascii","plaintext"].includes(lang)) &&
          (/[┌└│├┼═╔╚║╠]/.test(text) || /\+-{3,}\+/.test(text))
        );
      const lineCount = text.split("\n").length;
      const rawEncoded = encodeURIComponent(text);
      if (isAsciiBox) {
        const { svg, maxCols, lineCount: rowsCount } = renderAsciiBoxSvg(text);
        const guide = layout && window.DEEPSEEK_ARCH_DIAGRAMS?.meta(layout);
        const caption = guide ? guide.title : `布局图 · ${rowsCount} 行 · ${maxCols} 列`;
        return `<div class="code-card ascii-box chapter-guide">
          <div class="mermaid-toolbar">
            <span class="arch-card-title">${escapeHtml(caption)}</span>
            <div class="code-actions">
              ${guide ? '<button class="code-btn" data-toggle-layout aria-expanded="false">布局明细</button>' : ""}
              <button class="code-btn" data-toggle-ascii-raw="1">原文本</button>
              <button class="code-btn" data-open-ascii-lb="1">⤢ 全屏查看</button>
              <button class="code-btn" data-copy="${rawEncoded}">复制原文</button>
            </div>
          </div>
          ${guide ? `<div class="arch-svg-host" data-arch-id="${escapeHtml(layout)}"></div>` : ""}
          <div class="ascii-svg-wrap${guide ? " hidden" : ""}">${svg}</div>
          <div class="code-body ascii-raw-pre hidden"><pre><code class="language-layout">${escapeHtml(text)}</code></pre></div>
        </div>`;
      }
      const isLong = lineCount > 45;
      let highlighted = escapeHtml(text);
      if (window.hljs && lang && hljs.getLanguage(lang)) {
        try {
          highlighted = hljs.highlight(text, { language: lang }).value;
        } catch (_) {}
      }
      const cls = `code-card${isLong ? " collapsed" : ""}`;
      const langBadge = lang || "text";
      return `<div class="${cls}">
        <div class="code-toolbar">
          <span>${escapeHtml(langBadge)} · ${lineCount} 行</span>
          <div class="code-actions">
            ${isLong ? `<button class="code-btn" data-toggle-fold="1">展开全部</button>` : ""}
            <button class="code-btn" data-copy="${rawEncoded}">复制</button>
          </div>
        </div>
        <div class="code-body"><pre><code class="language-${escapeHtml(langBadge)}">${highlighted}</code></pre></div>
      </div>`;
    };

    const html = marked.parse(work, { renderer, gfm: true, breaks: false });

    // Restore math via KaTeX directly
    const finalHtml = html.replace(/@@MATH_(\d+)@@/g, (_, i) => {
      const { display, tex } = mathBlocks[Number(i)];
      if (!window.katex) return escapeHtml(display ? `$$${tex}$$` : `$${tex}$`);
      try {
        return katex.renderToString(tex, { displayMode: display, throwOnError: true, strict: false });
      } catch (err) {
        return `<span class="katex-err" title="${escapeHtml(String(err))}" style="color:var(--danger);font-family:var(--font-mono)">[KaTeX ERR: ${escapeHtml(tex)}]</span>`;
      }
    });

    return { html: finalHtml, mermaidSources };
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  // ---------- Post-process DOM (links, badges, tables, headings, mermaid) ----------
  async function enhanceRenderedChapter(container, mermaidSources, chapter) {
    // Wrap tables for horizontal scrolling
    container.querySelectorAll("table").forEach((tbl) => {
      if (tbl.parentElement?.classList.contains("table-scroll")) return;
      const wrap = document.createElement("div");
      wrap.className = "table-scroll";
      const first = tbl.tHead?.rows[0]?.cells[0]?.textContent;
      if(chapter.id.startsWith("17_")){
        if(first?.startsWith("源码永久链接"))tbl.classList.add("source-list");
        const second=tbl.tHead?.rows[0]?.cells[1]?.textContent.trim();
        if(second==="定量指标")tbl.dataset.index="quantity";
        if(second==="官方数值 / 实测锚点")tbl.dataset.index="reported";
      }
      if (["part4","part5","appendix"].includes(chapter.partId)) {
        const cols = tbl.tHead?.rows[0]?.cells.length || 0;
        const prose = [...tbl.querySelectorAll("td")].some(cell => cell.textContent.length > 32);
        if (cols >= 6 || (cols >= 4 && prose)) wrap.classList.add("wide-reference");
        if (cols >= 6 && prose) wrap.classList.add("long-reference");
      }
      tbl.parentNode.insertBefore(wrap, tbl);
      wrap.appendChild(tbl);
    });

    window.Handbook.prepareTables(container,chapter);

    // Assign heading IDs, hover anchor buttons & collect TOC
    const tocList = $("#toc-list");
    tocList.innerHTML = `<a href="${chapterLink(chapter.id)}" class="toc-link toc-start" data-target="">章首</a>`;
    tocHeadings=[];
    const headings = Array.from(container.querySelectorAll("h2, h3, h4"));
    headings.forEach((h, idx) => {
      const id = headingId(chapter.id, idx);
      h.id = id;
      const lvl = Number(h.tagName.slice(1));
      const label=h.cloneNode(true);
      label.querySelectorAll(".katex").forEach(el=>el.replaceWith(el.querySelector("annotation")?.textContent||el.textContent));
      const cleanText=label.textContent.replace(/(?:\s*\[[ABCDU]\])+$/,"").trim();
      h.dataset.sectionTitle=cleanText;
      if (lvl <= 3) {
        tocHeadings.push(h);
        const a = document.createElement("a");
        a.href=chapterLink(chapter.id,id);
        a.className = `toc-link lvl-${lvl}`;
        a.textContent = cleanText;
        a.dataset.target = id;
        tocList.appendChild(a);

        const anchor = document.createElement("button");
        anchor.type = "button";
        anchor.className = "heading-anchor";
        anchor.title = "复制本节链接";
        anchor.textContent = "#";
        anchor.setAttribute("aria-label","复制小节链接 · "+cleanText);
        anchor.onclick=()=>copyChapter(chapter.id,id);
        h.appendChild(anchor);
      }
    });

    // Rewrite relative chapter links & mark external GitHub/HF links
    container.querySelectorAll("a[href]").forEach((a) => {
      const href = a.getAttribute("href");
      if (!href) return;
      if (href.startsWith("http://") || href.startsWith("https://")) {
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.classList.add("ext-link");
      } else if (/^\.\.\/(?:sources\/[\w.-]+|README\.md)$/.test(href)) {
        a.href = REPO_URL + "/blob/main/" + href.slice(3);
        a.target = "_blank";
        a.rel = "noopener noreferrer";
      } else if (href.endsWith(".md") || href.includes(".md#")) {
        const filePart = href.split("#")[0].replace(/^\.\//, "").replace(/^textbook\//, "");
        const targetId = filenameToId.get(decode(filePart));
        // A real fragment also works with middle-click, context menus and copied links.
        if(targetId)a.setAttribute("href",chapterLink(targetId,href.split("#")[1]));
      }
    });

    // Count exactly the badges readers can filter, including adjacent inline codes.
    const matcher=/\[([ABCDU])\]/g;
    const counts=Object.fromEntries(Object.keys(DATA.evidenceRules).map(k=>[k,0]));
    const decorate=node=>{
      const raw=node.textContent, fragment=document.createDocumentFragment();
      let end=0;
      for(const match of raw.matchAll(matcher)){
        const k=match[1], badge=document.createElement("span");
        fragment.append(raw.slice(end,match.index));
        badge.className="ev-badge ev-"+k;
        badge.dataset.ev=k;
        badge.title=DATA.evidenceRules[k][1];
        badge.textContent=match[0];
        counts[k]++;
        fragment.append(badge);
        end=match.index+match[0].length;
      }
      if(end){fragment.append(raw.slice(end));node.replaceWith(fragment);}
    };
    for(const code of container.querySelectorAll("code")){
      if(!code.closest("pre,.katex,.mermaid-card,.ascii-box")&&/^(?:\[[ABCDU]\][\s/、·]*)+$/.test(code.textContent))decorate(code);
    }
    const walker=document.createTreeWalker(container,NodeFilter.SHOW_TEXT);
    const candidates=[];
    while(walker.nextNode()){
      const node=walker.currentNode;
      if(!node.parentElement.closest("pre,code,.katex,.mermaid-card,.ascii-box,.ev-badge,svg")&&/\[[ABCDU]\]/.test(node.nodeValue))candidates.push(node);
    }
    candidates.forEach(decorate);
    $("#chapter-evidence").textContent=Object.entries(counts).map(([k,n])=>k+":"+n).join(" ");
    const targets=new Map();
    for(const badge of container.querySelectorAll(".ev-badge")){
      const el=badge.closest("p,li,tr,h2,h3,h4,summary");
      if(!el)continue;
      if(!targets.has(el))targets.set(el,new Set());
      targets.get(el).add(badge.dataset.ev);
    }
    for(const [el,keys] of targets)el.dataset.evs=[...keys].join(",");
    applyEvidenceFilter();

    // Decorate matching glossary inline <code> tokens for click popover
    decorateGlossaryTerms(container);

    // Mount precision SVG architecture blueprints & offline interactive widgets
    window.DEEPSEEK_ARCH_DIAGRAMS?.mountAll(container);
    window.DEEPSEEK_WIDGETS?.mountAll(container,{headingId});
    disposeTables = window.ReaderTables?.mount(container, chapter);

    // Wire code copy & fold buttons
    container.querySelectorAll("[data-copy]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const txt = decodeURIComponent(btn.dataset.copy);
        navigator.clipboard?.writeText(txt).catch(() => {});
        const old = btn.textContent;
        btn.textContent = "已复制 ✓";
        setTimeout(() => (btn.textContent = old), 1200);
      });
    });
    container.querySelectorAll("[data-toggle-fold]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const card = btn.closest(".code-card");
        const collapsed = card.classList.toggle("collapsed");
        btn.textContent = collapsed ? "展开全部" : "收起代码";
      });
    });
    container.querySelectorAll(".ascii-box").forEach(card => {
      const guide = card.querySelector(".arch-svg-host");
      const diagram = card.querySelector(".ascii-svg-wrap");
      const raw = card.querySelector(".ascii-raw-pre");
      const detailsBtn = card.querySelector("[data-toggle-layout]");
      const rawBtn = card.querySelector("[data-toggle-ascii-raw]");
      const fullscreen = card.querySelector("[data-open-ascii-lb]");
      let details = !guide, source = false;
      function show() {
        guide?.classList.toggle("hidden", source || details);
        diagram.classList.toggle("hidden", source || !details);
        raw.classList.toggle("hidden", !source);
        if (detailsBtn) {
          detailsBtn.textContent = details ? "返回图解" : "布局明细";
          detailsBtn.setAttribute("aria-expanded", String(details && !source));
        }
        rawBtn.textContent = source ? "返回图形" : "原文本";
        fullscreen.hidden = source;
      }
      detailsBtn?.addEventListener("click", () => { details = !details; source = false; show(); });
      rawBtn.addEventListener("click", () => { source = !source; show(); });
      fullscreen.addEventListener("click", () => {
        const svg = (details ? diagram : guide).querySelector("svg");
        if (svg) openLightbox(svg.outerHTML, card.querySelector(".arch-card-title").textContent);
      });
    });

    container.querySelectorAll("[data-open-detail]").forEach(btn => {
      btn.addEventListener("click", () => {
        const host = btn.closest(".mermaid-card").querySelector("[data-arch-id]");
        const id = host.dataset.archId;
        const active = host.querySelector(".arch-tab.active")?.dataset.archTab;
        const def = window.DEEPSEEK_ARCH_DIAGRAMS.meta(id);
        const tab = def.tabs.find(t => t.id === active) || def.tabs[0];
        openLightbox(tab.detail(id + "-detail"), def.title + " · " + tab.label);
      });
    });

    // Render Mermaid diagrams (skip lazy ones that have a precision SVG blueprint)
    if (window.mermaid && mermaidSources.length > 0) {
      const seq = renderSeq;
      const mmdById = new Map(mermaidSources.map((it) => [it.id, it]));
      const renderOneMermaid = async (item) => {
        const el = document.getElementById(item.id);
        if (!el || el.dataset.rendered === "1") return;
        try {
          const renderId = `svg-${item.id}-${Date.now()}`;
          const { svg } = await mermaid.render(renderId, item.src);
          if (seq !== renderSeq) return;
          el.innerHTML = svg;
          el.dataset.svg = svg;
          el.dataset.rendered = "1";
          fitMermaid(el);
        } catch (err) {
          el.innerHTML = `<div class="mermaid-error">Mermaid 渲染失败:\n${escapeHtml(String(err))}\n\n${escapeHtml(item.src)}</div>`;
        }
      };
      for (const item of mermaidSources) {
        if (seq !== renderSeq) return;
        if (item.lazy) continue;
        await renderOneMermaid(item);
      }
      container.querySelectorAll("[data-toggle-arch-mmd]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const mid = btn.dataset.toggleArchMmd;
          const card = btn.closest(".mermaid-card");
          const archHost = card?.querySelector(".arch-svg-host");
          const mmdEl = document.getElementById(mid);
          if (!archHost || !mmdEl) return;
          const showMmd = mmdEl.classList.contains("hidden");
          mmdEl.classList.toggle("hidden", !showMmd);
          archHost.classList.toggle("hidden", showMmd);
          btn.textContent = showMmd ? "返回图解" : "Mermaid 原图";
          if (showMmd) {
            const item = mmdById.get(mid);
            if (item && mmdEl.dataset.rendered !== "1") {
              await renderOneMermaid(item);
            } else if (mmdEl.dataset.svg) {
              fitMermaid(mmdEl);
            }
          }
        });
      });
      container.querySelectorAll("[data-open-arch-lb]").forEach((trigger) => {
        trigger.addEventListener("click", () => {
          const card = trigger.closest(".mermaid-card");
          const archHost = card?.querySelector(".arch-svg-host");
          const mmdEl = document.getElementById(trigger.dataset.openArchLb);
          const title = card?.querySelector(".arch-card-title")?.textContent || `${chapter.label} · 原理蓝图`;
          if (archHost && !archHost.classList.contains("hidden")) {
            const svg = archHost.querySelector("svg.arch-svg");
            if (svg) openLightbox(svg.outerHTML, title);
          } else if (mmdEl && mmdEl.dataset.svg) {
            openLightbox(mmdEl.dataset.svg, `${title}（Mermaid 原图）`);
          }
        });
      });
      container.querySelectorAll("[data-open-lb]").forEach((trigger) => {
        trigger.addEventListener("click", () => {
          const el = document.getElementById(trigger.dataset.openLb);
          if (el && el.dataset.svg) {
            openLightbox(el.dataset.svg, `${chapter.label} · 架构图`);
          }
        });
      });
      container.querySelectorAll("[data-mermaid-fold]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const card = btn.closest(".mermaid-card");
          const collapsed = card.classList.toggle("collapsed");
          card.querySelectorAll("[data-mermaid-fold]").forEach((b) => {
            b.textContent = collapsed ? (b.classList.contains("mermaid-expand") ? "展开全图 ↓" : "展开全图") : "收起";
          });
          card.querySelector(".mermaid-expand").hidden = !collapsed;
          if (collapsed) card.scrollIntoView({ block: "nearest" });
        });
      });
    }
  }

  // Keep diagram text legible: never shrink below MERMAID_MIN_SCALE (scroll horizontally instead),
  // and fold diagrams taller than MERMAID_FOLD_HEIGHT behind an expand button.
  const MERMAID_MIN_SCALE = 0.85;
  const MERMAID_FOLD_HEIGHT = 1500;

  function fitMermaid(el) {
    const svg = el.querySelector("svg");
    const vb = svg?.viewBox?.baseVal;
    if (!vb || !vb.width) return;
    const style = getComputedStyle(el);
    const avail = el.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    if (avail <= 0) return;
    const scale = Math.min(1, Math.max(MERMAID_MIN_SCALE, avail / vb.width));
    svg.removeAttribute("width");
    svg.removeAttribute("height");
    svg.style.maxWidth = "none";
    svg.style.width = `${Math.round(vb.width * scale)}px`;
    svg.style.height = `${Math.round(vb.height * scale)}px`;
    const wide = vb.width * scale > avail + 1;
    el.classList.toggle("is-wide", wide);

    const card = el.closest(".mermaid-card");
    const hint = card.querySelector(".mermaid-hint");
    if (hint) hint.textContent = wide ? " · 可左右滑动" : "";
    if (!card.dataset.foldInit) {
      card.dataset.foldInit = "1";
      const tall = vb.height * scale > MERMAID_FOLD_HEIGHT;
      card.classList.toggle("collapsed", tall);
      card.querySelectorAll("[data-mermaid-fold]").forEach((b) => { b.hidden = !tall; });
    }
  }

  function refitAllMermaid() {
    $$("#markdown-body .mermaid-container").forEach(fitMermaid);
  }

  function applyEvidenceFilter() {
    const body = $("#markdown-body");
    body.classList.toggle("ev-dim-mode", dimUnmatchedEv);
    body.querySelectorAll(".ev-badge").forEach((b) => {
      b.style.opacity = activeEv.has(b.dataset.ev) ? "1" : "0.2";
    });
    body.querySelectorAll("[data-evs]").forEach((el) => {
      const evs = el.dataset.evs ? el.dataset.evs.split(",").filter(Boolean) : [];
      if (evs.length === 0) {
        el.classList.remove("ev-unmatched");
      } else {
        const match = evs.some((e) => activeEv.has(e));
        el.classList.toggle("ev-unmatched", !match);
      }
    });
  }

  // ---------- Navigation ----------
  function renderSidebar() {
    const tree = $("#nav-tree");
    tree.innerHTML = "";
    DATA.parts.forEach((part) => {
      const wrap = document.createElement("div");
      wrap.className = "nav-part";
      const header = document.createElement("button");
      header.type="button";
      header.className = "nav-part-title";
      header.setAttribute("aria-expanded","true");
      header.setAttribute("aria-controls","list-"+part.id);
      header.innerHTML = `<span>${escapeHtml(part.title)}</span><span>▾</span>`;
      const list = document.createElement("div");
      list.className = "nav-ch-list";
      list.id="list-"+part.id;
      header.addEventListener("click", () => {
        header.setAttribute("aria-expanded",String(!list.classList.toggle("hidden")));
      });
      part.chapters.forEach((cid) => {
        const ch = chapterMap.get(cid);
        if (!ch) return;
        const item = document.createElement("div");
        item.className = "nav-ch-item" + (activeView.type === "chapter" && activeView.id === cid ? " active" : "");
        item.dataset.cid = cid;
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.className = "read-chk";
        chk.checked = readSet.has(cid);
        chk.title = "标记已读";
        chk.setAttribute("aria-label","标记已读 · "+ch.label);
        chk.addEventListener("click", (e) => {
          e.stopPropagation();
          setChapterRead(cid, chk.checked);
        });
        const link=document.createElement("a");
        link.href=chapterLink(cid);
        link.title=ch.label;
        link.className="ch-lbl";
        link.dataset.continue=cid;
        const [number,...title]=ch.label.split(" ");
        link.innerHTML=`<b>${escapeHtml(number)}</b><span>${escapeHtml(title.join(" "))}</span><small class="ch-position"></small>`;
        item.append(link,chk);
        item.addEventListener("click",e=>{if(e.target===item)link.click();});
        list.appendChild(item);
      });
      wrap.append(header, list);
      tree.appendChild(wrap);
    });
    updateProgress();
  }

  function updateProgress() {
    const btn=$("#reading-progress");
    btn.textContent=`${readSet.size} / ${DATA.chapters.length}`;
    btn.setAttribute("aria-label",`阅读记录，已读 ${readSet.size} 章，共 ${DATA.chapters.length} 章`);
  }

  function updateActiveNav() {
    $$(".nav-ch-item").forEach((el) => {
      const on=activeView.type==="chapter"&&el.dataset.cid===activeView.id;
      el.classList.toggle("active",on);
      if(on)el.querySelector("a").setAttribute("aria-current","page");
      else el.querySelector("a").removeAttribute("aria-current");
    });
    $$(".nav-lab-btn").forEach((el) => {
      el.classList.toggle("active", activeView.type === "lab" && el.dataset.lab === activeView.id);
    });
    chromeUI.current();
  }

  // ---------- Right-Rail System Minimap ----------
  function renderSystemMinimap(ch) {
    const box = $("#system-minimap-box");
    const host = $("#system-minimap");
    const toggleBtn = $("#btn-minimap-toggle");
    if (!box || !host) return;
    toggleBtn?.setAttribute("aria-expanded", String(!minimapCollapsed));
    host.classList.toggle("hidden", minimapCollapsed);
    const meta = ch.systemMeta || {};
    const layers = DATA.systemLayers || [];
    const shortId = (cid) => {
      const c = chapterMap.get(cid);
      return c ? c.label.split(" ")[0] : cid.split("_")[0];
    };
    const references = (name, links) => links
      ? `<div class="mm-ref"><span>${name}</span><div class="mm-chip-row">${links}</div></div>`
      : "";
    const chapters = ids => (ids || []).map(cid => {
      const label = escapeHtml(chapterMap.get(cid)?.label || cid);
      return `<a class="mm-chip" href="${chapterLink(cid)}" data-mm-go="${escapeHtml(cid)}" aria-label="${label}" title="${label}">${escapeHtml(shortId(cid))}</a>`;
    }).join("");
    const chains = (meta.causalChains || []).map(id =>
      `<button type="button" class="mm-chip" data-mm-chain="${escapeHtml(id)}" title="在 Lab 6 查看 ${escapeHtml(id)}">${escapeHtml(id)}</button>`
    ).join("");
    const trace = (meta.traceSteps || []).map(step =>
      `<button type="button" class="mm-chip" data-mm-trace="${escapeHtml(step)}" aria-label="在 Lab 5 追踪 ${escapeHtml(step)}">${escapeHtml(step)}</button>`
    ).join("");
    host.innerHTML = `
      <div class="mm-layers">
        ${layers.map(layer => {
          const current = layer.id === meta.layerId;
          const name = layer.short.slice(layer.id.length).trim().replace("/", "与");
          return `<div class="mm-layer${current ? " active" : ""}" ${current ? 'aria-current="location"' : ""} title="${escapeHtml(layer.title)}"><span class="mm-level">${escapeHtml(layer.id)}</span>${escapeHtml(name)}</div>`;
        }).join("")}
      </div>
      ${references("上游", chapters(meta.upstream))}
      ${references("下游", chapters(meta.downstream))}
      ${references("因果链", chains)}
      ${references("Lab 5", trace)}
    `;
    host.querySelectorAll("[data-mm-chain]").forEach((btn) => btn.addEventListener("click", () => {
      focusedChainId = btn.dataset.mmChain;
      openLab("whatif");
    }));
    host.querySelectorAll("[data-mm-trace]").forEach(btn => {
      btn.addEventListener("click", () => openLab("tracer", true, btn.dataset.mmTrace));
    });
  }

  // ---------- Inline Glossary Popover ----------
  function hideGlossaryPopover() {
    $("#glossary-popover")?.classList.add("hidden");
  }

  function decorateGlossaryTerms(container) {
    if (!glossaryMap.size) return;
    container.querySelectorAll("code").forEach((codeEl) => {
      if (codeEl.closest("pre, .katex, .mermaid-card, a, h1, h2, h3, h4, .ev-badge")) return;
      const raw = codeEl.textContent.trim();
      if (!raw || raw.length > 48) return;
      const entry = glossaryMap.get(raw.toLowerCase());
      if (entry) {
        codeEl.classList.add("glossary-term");
        codeEl.dataset.gkey = entry.key;
        codeEl.title = `点击查看「${entry.term}」系统定义`;
      }
    });
  }

  function showGlossaryPopover(targetEl, g) {
    const pop = $("#glossary-popover");
    if (!pop || !g) return;
    const chLinks = (g.chapters || []).slice(0, 5).map((cid) => {
      const c = chapterMap.get(cid);
      const lbl = c ? c.label.split(" ")[0] : cid.split("_")[0];
      return `<button type="button" class="gp-link-btn" data-gp-go="${escapeHtml(cid)}">${escapeHtml(lbl)}</button>`;
    }).join("");
    pop.innerHTML = `
      <div class="gp-head">
        <span class="gp-term">${escapeHtml(g.term)}</span>
        <span class="gp-cat">${escapeHtml(g.category || "术语")}</span>
      </div>
      ${g.fullName ? `<div class="gp-full">${escapeHtml(g.fullName)}</div>` : ""}
      <div class="gp-def">${escapeHtml(g.definition || "")}</div>
      ${g.formula ? `<div class="gp-formula">${escapeHtml(g.formula)}</div>` : ""}
      <div class="gp-links">
        ${chLinks}
        ${g.url ? `<a class="ext-link" style="font-size:11px;margin-left:auto" href="${escapeHtml(g.url)}" target="_blank" rel="noopener">源码</a>` : ""}
      </div>
    `;
    pop.classList.remove("hidden");
    const rect = targetEl.getBoundingClientRect();
    const popW = Math.min(360, window.innerWidth * 0.92);
    const popH = pop.offsetHeight || 170;
    let left = Math.min(window.innerWidth - popW - 12, Math.max(12, rect.left));
    let top = rect.bottom + 8;
    if (top + popH > window.innerHeight - 12) {
      top = Math.max(12, rect.top - popH - 8);
    }
    pop.style.left = `${Math.round(left)}px`;
    pop.style.top = `${Math.round(top)}px`;
    pop.querySelectorAll("[data-gp-go]").forEach((btn) => {
      btn.addEventListener("click", () => {
        hideGlossaryPopover();
        navigateToChapter(btn.dataset.gpGo);
      });
    });
  }

  function finishNavigation(ch,sectionId,point,remount,pushHash) {
    const article=$("#markdown-body");
    const target=sectionId?document.getElementById(sectionId):null;
    const found=target&&article.contains(target)?target:null;
    if(sectionId&&!found)showToast("原小节已变更，已打开章首");
    for(const flash of article.querySelectorAll(".sec-flash"))flash.classList.remove("sec-flash");
    if(found){
      found.classList.add("sec-flash");
      // Keep the handbook case selector synchronized on same-chapter jumps.
      const match=found.textContent.match(/^(?:\d+\. )?(D|Q)(\d+)\./)||
                  found.textContent.match(/^\d+\. (D)(\d+) /);
      if(match&&/^附录[DE]_/.test(ch.id)){
        const select=article.querySelector(match[1]==="D"?'[data-ops="symptom"]':'[data-ops="question"]');
        if(select){select.selectedIndex=Number(match[2])-1;select.dispatchEvent(new Event("change"));}
      }
    }
    reading.arrive(ch.id,point,found,remount,pushHash);
    updateScrollState();
    if(!document.activeElement?.closest(".modal:not(.hidden),dialog[open]")){
      const focus=found||$("#main-pane");
      if(!focus.hasAttribute("tabindex"))focus.tabIndex=-1;
      focus.focus({preventScroll:true});
    }
  }

  async function navigateToChapter(cid,pushHash=true,sectionId=null,{point=null}={}) {
    const ch=chapterMap.get(cid);
    if(!ch)return;
    reading.departed();
    const remount=renderedChapter!==cid;
    if(remount)leaveCurrentView();
    activeView={type:"chapter",id:cid};
    document.title=`${ch.label} · ${BASE_TITLE}`;
    if(pushHash){
      const hash=chapterLink(cid,sectionId);
      if(location.hash!==hash)history.pushState(null,"",hash);
      else history.replaceState(null,"",hash);
    }
    updateActiveNav();
    $("#lab-view").classList.add("hidden");
    $("#chapter-view").classList.remove("hidden");
    $("#right-rail").style.visibility="visible";
    if(!remount){
      finishNavigation(ch,sectionId,point,false,pushHash);
      return;
    }
    const seq=++renderSeq;
    renderedChapter=cid;
    renderSystemMinimap(ch);
    const isRead=readSet.has(cid);
    const source=`${REPO_URL}/blob/main/textbook/${encodeURIComponent(ch.filename)}`;
    $("#chapter-meta").innerHTML=`
      <span class="meta-part">${escapeHtml(ch.partTitle)}</span>
      <div class="meta-actions">
        <button type="button" id="btn-copy-chapter" title="复制章首链接">复制链接</button>
        <button type="button" id="btn-mark-read" class="mark-read-btn${isRead?" is-read":""}">${isRead?"已读 ✓":"标记本章已读"}</button>
        <details class="chapter-info">
          <summary aria-label="章节信息与源码" title="章节信息与源码">···</summary>
          <div>
            <span>${ch.lines} 行 · ${ch.kb} KB</span>
            <span>Mermaid 图 ${ch.mermaidCount} · 永久链接 ${ch.linkCount}</span>
            <span id="chapter-evidence" title="正文和表格的可筛选证据标记"></span>
            <a href="${escapeHtml(source)}" target="_blank" rel="noopener noreferrer">在 GitHub 查看本章 ↗</a>
          </div>
        </details>
      </div>`;
    $("#btn-copy-chapter").onclick=()=>copyChapter(cid);
    $("#btn-mark-read").onclick=()=>setChapterRead(cid,!readSet.has(cid));
    const {html,mermaidSources}=protectMathAndRenderMarkdown(ch.markdown);
    const body=$("#markdown-body");
    body.dataset.part=ch.partId;
    body.innerHTML=html;
    $("#main-pane").scrollTo({top:0,behavior:"instant"});
    const idx=DATA.chapters.indexOf(ch);
    const pager=(other,dir,label)=>other?
      `<a class="pager-btn ${dir}" data-go="${escapeHtml(other.id)}" href="${chapterLink(other.id)}">
         <span class="pager-dir">${label}</span><span class="pager-name">${escapeHtml(other.label)}</span></a>`:"";
    $("#chapter-pager").innerHTML=pager(DATA.chapters[idx-1],"prev","← 上一章")+pager(DATA.chapters[idx+1],"next","下一章 →");
    await enhanceRenderedChapter(body,mermaidSources,ch);
    if(seq===renderSeq)finishNavigation(ch,sectionId,point,true,pushHash);
  }

  // ---------- Lightbox ----------
  const LB_MIN_SCALE = 0.1;
  const LB_MAX_SCALE = 6;

  function openLightbox(svgText, title) {
    $("#lightbox-title").textContent = title;
    const stage = $("#lightbox-stage");
    stage.innerHTML = svgText;
    const svg = stage.querySelector("svg");
    const vb = svg?.viewBox?.baseVal;
    lbState = { scale: 1, tx: 0, ty: 0, w: vb?.width || 800, h: vb?.height || 600, svgText };
    if (svg) {
      svg.removeAttribute("width");
      svg.removeAttribute("height");
      svg.style.maxWidth = "none";
      svg.style.maxHeight = "none";
      svg.style.width = `${lbState.w}px`;
      svg.style.height = `${lbState.h}px`;
    }
    $("#lightbox-modal").classList.remove("hidden");
    fitLightbox();
  }

  // Fit the whole diagram when that keeps text readable; otherwise fit width and start from the top.
  function fitLightbox() {
    const canvas = $("#lightbox-canvas");
    const cw = canvas.clientWidth, ch = canvas.clientHeight, pad = 24;
    const fitAll = Math.min((cw - pad * 2) / lbState.w, (ch - pad * 2) / lbState.h);
    const fitWidth = Math.min(1.5, (cw - pad * 2) / lbState.w);
    const s = fitAll >= 0.6 ? Math.min(1.5, fitAll) : fitWidth;
    lbState.scale = Math.max(LB_MIN_SCALE, s);
    lbState.tx = (cw - lbState.w * lbState.scale) / 2;
    const contentH = lbState.h * lbState.scale;
    lbState.ty = contentH <= ch - pad * 2 ? (ch - contentH) / 2 : pad;
    updateLbTransform();
  }

  function updateLbTransform() {
    $("#lightbox-stage").style.transform = `translate(${lbState.tx}px, ${lbState.ty}px) scale(${lbState.scale})`;
  }

  function zoomLightboxAt(factor, cx, cy) {
    const next = Math.max(LB_MIN_SCALE, Math.min(LB_MAX_SCALE, lbState.scale * factor));
    const k = next / lbState.scale;
    lbState.tx = cx - (cx - lbState.tx) * k;
    lbState.ty = cy - (cy - lbState.ty) * k;
    lbState.scale = next;
    updateLbTransform();
  }

  function zoomLightboxCenter(factor) {
    const canvas = $("#lightbox-canvas");
    zoomLightboxAt(factor, canvas.clientWidth / 2, canvas.clientHeight / 2);
  }

  function exportLightboxSvg() {
    const svg = $("#lightbox-stage svg");
    if (!svg) return;
    const clone = svg.cloneNode(true);
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", String(Math.ceil(lbState.w)));
    clone.setAttribute("height", String(Math.ceil(lbState.h)));
    clone.style.width = "";
    clone.style.height = "";
    clone.style.backgroundColor = getComputedStyle($("#lightbox-canvas")).backgroundColor;
    // The exported SVG no longer inherits theme variables from the reader.
    const theme = getComputedStyle(svg);
    const variables = new Set(Array.from(svg.outerHTML.matchAll(/var\((--[\w-]+)/g), m => m[1]));
    for (const name of variables) {
      const value = theme.getPropertyValue(name);
      if (value) clone.style.setProperty(name, value);
    }
    const blob = new Blob([new XMLSerializer().serializeToString(clone)], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "deepseek-v41-diagram.svg"; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function wireLightbox() {
    const canvas = $("#lightbox-canvas");
    const close = () => $("#lightbox-modal").classList.add("hidden");
    $("#lb-close").addEventListener("click", close);
    $("#lightbox-backdrop").addEventListener("click", close);
    $("#lb-zoom-in").addEventListener("click", () => zoomLightboxCenter(1.25));
    $("#lb-zoom-out").addEventListener("click", () => zoomLightboxCenter(1 / 1.25));
    $("#lb-reset").addEventListener("click", fitLightbox);
    $("#lb-export").addEventListener("click", exportLightboxSvg);
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const r = canvas.getBoundingClientRect();
      zoomLightboxAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });

    // Pointer events cover mouse drag, one-finger pan and two-finger pinch.
    const pointers = new Map();
    let pinchDist = 0;
    canvas.addEventListener("pointerdown", (e) => {
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        pinchDist = Math.hypot(a.x - b.x, a.y - b.y);
      }
    });
    canvas.addEventListener("pointermove", (e) => {
      const prev = pointers.get(e.pointerId);
      if (!prev) return;
      const cur = { x: e.clientX, y: e.clientY };
      pointers.set(e.pointerId, cur);
      if (pointers.size === 1) {
        lbState.tx += cur.x - prev.x;
        lbState.ty += cur.y - prev.y;
        updateLbTransform();
      } else if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        const dist = Math.hypot(a.x - b.x, a.y - b.y);
        const r = canvas.getBoundingClientRect();
        if (pinchDist > 0) zoomLightboxAt(dist / pinchDist, (a.x + b.x) / 2 - r.left, (a.y + b.y) / 2 - r.top);
        pinchDist = dist;
      }
    });
    const release = (e) => {
      pointers.delete(e.pointerId);
      if (pointers.size < 2) pinchDist = 0;
    };
    canvas.addEventListener("pointerup", release);
    canvas.addEventListener("pointercancel", release);
  }

  // ---------- Full-Text Section-Level Search (fixes 6KB truncation bug) ----------
  function buildFullSectionIndex() {
    if (sectionIndexCache) return sectionIndexCache;
    const entries = [];
    DATA.chapters.forEach((ch) => {
      const lines = (ch.markdown || "").split("\n");
      let inFence = false;
      let secIdx = -1;
      let cur = {
        chId: ch.id,
        chLabel: ch.label,
        chTitle: ch.title,
        partTitle: ch.partTitle,
        secId: null,
        heading: ch.title,
        buf: [],
      };
      const flush = () => {
        const text = cur.buf.join(" ").replace(/\s+/g, " ").trim();
        entries.push({
          chId: cur.chId,
          chLabel: cur.chLabel,
          chTitle: cur.chTitle,
          partTitle: cur.partTitle,
          secId: cur.secId,
          heading: cur.heading,
          text,
          lower: (cur.chLabel + " " + cur.chTitle + " " + cur.heading + " " + text).toLowerCase(),
        });
      };
      for (const raw of lines) {
        const s = raw.trim();
        if (s.startsWith("```")) {
          inFence = !inFence;
          continue;
        }
        if (!inFence) {
          const hm = raw.match(/^(#{2,4})\s+(.+?)\s*$/);
          if (hm) {
            flush();
            secIdx++;
            const cleanHeading = hm[2].replace(/`/g, "").replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").trim();
            cur = {
              chId: ch.id,
              chLabel: ch.label,
              chTitle: ch.title,
              partTitle: ch.partTitle,
              secId: headingId(ch.id, secIdx),
              heading: cleanHeading,
              buf: [],
            };
            continue;
          }
        }
        cur.buf.push(s.replace(/[#>*]/g, " "));
      }
      flush();
    });
    sectionIndexCache = entries;
    return entries;
  }

  function highlightMatches(text, tokens) {
    let html = escapeHtml(text);
    const uniq = Array.from(new Set(tokens.filter(Boolean))).sort((a, b) => b.length - a.length);
    for (const tok of uniq) {
      const esc = tok.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      try {
        html = html.replace(new RegExp(`(${esc})`, "ig"), "<mark>$1</mark>");
      } catch (_) {}
    }
    return html;
  }

  function openSearch() {
    chromeUI.close();
    $("#search-modal").classList.remove("hidden");
    const inp = $("#search-input");
    inp.focus();
    inp.select();
    runSearch(inp.value);
  }
  function closeSearch() { $("#search-modal").classList.add("hidden"); }

  function runSearch(query) {
    const q = query.trim().toLowerCase();
    const res = $("#search-results");
    res.scrollTop=0;
    $("#search-input").removeAttribute("aria-activedescendant");
    if (!q) {
      const secs = buildFullSectionIndex();
      $("#search-stats").textContent = `全量小节检索：${DATA.chapters.length} 章 · ${secs.length} 个小节 · ${DATA.environVars.length} 个 DEEPINFER_* 变量 · ${(DATA.glossary || []).length} 条术语`;
      res.innerHTML=window.Labs.keys.map(id=>`<button type="button" class="search-hit" data-lab-go="${id}"><span class="search-hit-title">${escapeHtml(LAB_TITLES[id])}</span></button>`).join("");
      res.querySelectorAll("[data-lab-go]").forEach((el) => el.addEventListener("click", () => { closeSearch(); openLab(el.dataset.labGo); }));
      return;
    }
    const tokens = q.split(/\s+/).filter(Boolean);
    const hits = [];
    for (const lab of window.Labs.keys) {
      const title=LAB_TITLES[lab];
      if(tokens.every(t=>(title+" "+lab).toLowerCase().includes(t)))hits.push({kind:"lab",lab,score:27,title,sub:"打开交互实验",snip:""});
    }

    // 1. Env vars
    DATA.environVars.forEach((ev) => {
      if (window.Handbook.matches(ev,q)) {
        hits.push({ kind: "env", score: 25, title: ev.name, sub: `环境变量 [${ev.category}] · 默认 ${ev.default}`, snip: ev.doc || "", ch: window.Handbook.reference, secId: window.Handbook.envId(ev.name), url: ev.url });
      }
    });

    // 2. Glossary terms
    (DATA.glossary || []).forEach((g) => {
      if (g.kind === "env") return;
      const hay = (g.term + " " + (g.aliases || []).join(" ") + " " + g.fullName + " " + g.definition).toLowerCase();
      if (tokens.every((t) => hay.includes(t))) {
        hits.push({ kind: "glossary", score: g.term.toLowerCase() === q ? 30 : 20, title: `术语 · ${g.term}`, sub: `${g.category}${g.fullName ? " · " + g.fullName : ""}`, snip: g.definition, ch: g.chapters[0], secId: null });
      }
    });

    // 3. Full-text section index (100% body coverage, direct sectionId jump)
    const secEntries = buildFullSectionIndex();
    secEntries.forEach((sec) => {
      if (!tokens.every((t) => sec.lower.includes(t))) return;
      const hLow = sec.heading.toLowerCase();
      const tLow = sec.text.toLowerCase();
      let score = 5;
      if (hLow.includes(q)) score += 12;
      else if (tokens.every((t) => hLow.includes(t))) score += 8;
      if (sec.chTitle.toLowerCase().includes(q)) score += 4;
      const firstPos = tLow.indexOf(tokens[0]);
      const snip = firstPos >= 0
        ? (firstPos > 45 ? "…" : "") + sec.text.slice(Math.max(0, firstPos - 45), firstPos + 130) + (firstPos + 130 < sec.text.length ? "…" : "")
        : sec.heading;
      hits.push({
        kind: "sec",
        score,
        title: `${sec.chLabel} · ${sec.heading}`,
        sub: sec.partTitle,
        snip,
        ch: sec.chId,
        secId: sec.secId,
      });
    });

    hits.sort((a, b) => b.score - a.score);
    const shown = hits.slice(0, 40);
    $("#search-stats").textContent = `全文小节检索：找到 ${hits.length} 条匹配（显示前 ${shown.length} 条）`;
    res.innerHTML = shown.map((h, i) => `
      <a class="search-hit" data-idx="${i}" href="${escapeHtml(h.lab?window.Labs.route(h.lab):h.ch?chapterLink(h.ch,h.secId):h.url||"#")}">
        <div class="search-hit-title">${highlightMatches(h.title, tokens)}</div>
        <div class="search-hit-sub">${escapeHtml(h.sub)}</div>
        <div class="search-hit-snip">${highlightMatches(h.snip || "", tokens)}</div>
      </a>
    `).join("") || `<div style="padding:18px;color:var(--text-muted)">未找到匹配结果</div>`;
    res.querySelectorAll(".search-hit").forEach((el) => {
      el.addEventListener("click", e => {
        if(e.metaKey||e.ctrlKey||e.shiftKey||e.altKey||e.button!==0)return;
        const h=shown[Number(el.dataset.idx)];
        closeSearch();
        if(h.lab){e.preventDefault();openLab(h.lab);}
        else if(h.url&&!h.ch){e.preventDefault();window.open(h.url,"_blank","noopener");}
      });
    });
  }

  // ---------- Offline experiment workbench ----------
  function openLab(labId, pushHash = true, initialStepId = null) {
    if (!window.Labs.keys.includes(labId)) return navigateToChapter(DATA.chapters[0].id,false);
    reading.departed();
    renderSeq++;
    renderedChapter=null;
    leaveCurrentView();
    activeView = { type: "lab", id: labId };
    document.title = `${LAB_TITLES[labId]} · ${BASE_TITLE}`;
    if (pushHash) {
      const next = window.Labs.route(labId);
      if (location.hash !== next) history.pushState(null,"",next);
    }
    updateActiveNav();
    $("#chapter-view").classList.add("hidden");
    const lv = $("#lab-view");
    lv.classList.remove("hidden");
    $("#right-rail").style.visibility="hidden";
    $("#main-pane").scrollTo({top:0,behavior:"instant"});
    disposeLab = window.Labs.mount(lv,labId,{
      readHash:!pushHash,initialStep:initialStepId,go:id=>openLab(id),chapterGo:navigateToChapter,
      toast:showToast,chain:focusedChainId,envLab:renderLabEnvPtx,perfLab:renderLabRoofline
    });
    focusedChainId=null;
    updateScrollState();
  }

  function renderLabRoofline(root) {
    root.innerHTML = `
      <div class="lab-header">
        <h1>Lab 3 · 从工作点到设备组</h1>
        <p>先筛满足单用户速度的测点，把下限带入容量推演，再独立检验访存假设。表格与图共用第 15B 章的数据。</p>
      </div>
      <div class="widget-card" data-widget="perf-pareto"></div>
      <button type="button" class="btn-primary" data-transfer-speed>用这条速度下限算设备组数 ↓</button>
      <div class="widget-card" data-widget="perf-plan"></div>
      <div class="widget-card" data-widget="perf-roof"></div>
      <div class="w-ctrl-inline">
        <a class="btn-sm" href="#ch:15_性能分析与Benchmark">性能分析</a>
        <a class="btn-sm" href="#ch:15B_基准测试与复现">基准复现</a>
        <a class="btn-sm" href="#ch:15C_容量规划与部署优化">容量规划</a>
      </div>`;
    window.DEEPSEEK_WIDGETS.mountAll(root);
    root.querySelector("[data-transfer-speed]").onclick = () => {
      const plan = root.querySelector('[data-widget="perf-plan"]');
      const target = plan.querySelector('[data-field="rf-min"]');
      plan.querySelector('[data-field="rf-bd"]').value = "0";
      target.value = root.querySelector('[data-field="floor"]').value;
      target.dispatchEvent(new Event("input", {bubbles:true}));
      plan.scrollIntoView({block:"start",behavior:"instant"});
      target.focus({preventScroll:true});
    };
  }

  function renderLabEnvPtx(root) {
    const cats = ["全部", ...Array.from(new Set(DATA.environVars.map((e) => e.category)))];
    let curCat = "全部";
    let q = "";
    root.innerHTML = `
      <div class="lab-header">
        <h1>Lab 4 · 全栈环境变量 &amp; PTX / Kernel 符号速查工作台</h1>
        <p>与附录 C 共用 <strong>${DATA.environVars.length}</strong> 个配置项和调用位置。可按名称、数值、中文含义、类型或文件名筛选。下方另有 <strong>${DATA.symbolCatalog.length}</strong> 个 PTX 与内核符号。</p>
      </div>
      <div class="lab-card">
        <div style="display:flex;gap:10px;align-items:center;margin-bottom:10px;flex-wrap:wrap">
          <input aria-label="过滤环境变量和符号" id="ep-q" class="ctrl-input" style="flex:1;min-width:220px" placeholder="过滤变量名、默认值、含义或 PTX 指令…" />
        </div>
        <div class="chip-bar" id="ep-cats"></div>
        <div id="ep-count" aria-live="polite"></div>
        <details class="ops-lab-config"><summary>打开配置组合检查器</summary><div class="widget-card" data-widget="ops-config"></div></details>
        <div class="table-scroll ops-list"><table class="ops-env"><thead><tr><th>环境变量</th><th>分组与类型</th><th>默认值</th><th>说明与源码</th></tr></thead><tbody id="ep-tbody"></tbody></table></div>
      </div>
      <div class="lab-card">
        <h3 style="margin-top:0">PTX 指令 / Kernel / 核心模块速查索引</h3>
        <div class="table-scroll"><table><thead><tr><th>符号 / 文件</th><th>类别</th><th>出现章节（点击跳转）</th></tr></thead><tbody id="sym-tbody"></tbody></table></div>
      </div>
    `;
    window.DEEPSEEK_WIDGETS.mountAll(root);
    const catsEl = $("#ep-cats");
    cats.forEach((c) => {
      const b = document.createElement("button");
      b.className = "filter-pill" + (c === curCat ? " active" : "");
      b.textContent = c;
      b.setAttribute("aria-pressed",String(c===curCat));
      b.addEventListener("click", () => {
        curCat = c;
        catsEl.querySelectorAll("button").forEach(x=>x.setAttribute("aria-pressed",String(x===b)));
        catsEl.querySelectorAll(".filter-pill").forEach((x) => x.classList.toggle("active", x.textContent === c));
        render();
      });
      catsEl.appendChild(b);
    });
    function render() {
      const ql = q.trim().toLowerCase();
      const rows = DATA.environVars.filter(e=>(curCat==="全部" || e.category===curCat) && window.Handbook.matches(e,ql));
      $("#ep-count").textContent=`${rows.length} / ${DATA.environVars.length} 项配置 · ${curCat}`;
      $("#ep-tbody").innerHTML=rows.map(e=>`
        <tr>
          <td><code>${escapeHtml(e.name)}</code></td>
          <td data-head="分组与类型">${escapeHtml(e.category)} · ${escapeHtml(e.type)}</td>
          <td data-head="默认值">${escapeHtml(e.default)}</td>
          <td>${escapeHtml(e.doc)}<div class="ops-refs">
            <a href="${window.Handbook.envHref(e.name)}">附录 C</a>
            <a class="ext-link" href="${escapeHtml(e.url)}" target="_blank" rel="noopener">定义 L${e.line}</a>
            <a class="ext-link" href="${escapeHtml(e.usage)}" target="_blank" rel="noopener">调用</a>
          </div></td>
        </tr>`).join("");
      const syms = DATA.symbolCatalog.filter((s) => !ql || s.token.toLowerCase().includes(ql) || s.category.toLowerCase().includes(ql));
      $("#sym-tbody").innerHTML = syms.map((s) => `
        <tr>
          <td><code>${escapeHtml(s.token)}</code></td>
          <td>${escapeHtml(s.category)}</td>
          <td>${s.chapters.slice(0, 6).map((cid) => `<a href="#ch:${encodeURIComponent(cid)}" data-sym-go="${escapeHtml(cid)}" style="margin-right:8px">${escapeHtml(cid.split("_")[0])}</a>`).join("")}</td>
        </tr>
      `).join("");
      root.querySelectorAll("[data-sym-go]").forEach((a) => a.addEventListener("click", (ev) => {
        ev.preventDefault();
        navigateToChapter(a.dataset.symGo);
      }));
    }
    $("#ep-q").addEventListener("input", (e) => { q = e.target.value; render(); });
    render();
  }

  // 15 was split into three chapters and a reference appendix. Keep the original
  // sec-N URLs; new anchors on 15 itself use perf-N so the two maps cannot collide.
  const legacy15 = [
    "a0","b13","a1","b2","a12","b18","a15","a16","c7","a0","c2","a14","a14","a17",
    "a7","a8","a13","a10","a17","a14","b21","c7","b13","b12","b7","b14","b10",
    "a19","a10","a18","a23","b16","q0","q0","q1","q2","q3","a23","a24","a25",
    "a26","b11","b16","b17","b18","b19","a16","a16","a23","c0","a19","a20",
    "b12","a27","a27","a27"
  ];
  const original15 = "15_性能分析与Benchmark";
  // The 18 and 19 filenames are public links. Their old section numbers
  // point into eight chapters now. Use distinct anchors for the new headings.
  const original18 = "18_协议层多模态与约束解码全链路";
  const original19 = "19_训练架构与异步后训练基础设施";
  const originalAppendix = "附录_AI_Infra工程实战手册";
  const splitSections = new Map([
    // Public section numbers before chapter 16 split, in the original heading order.
    ["16_技术演进与横向比较", {prefix:"evo-", sections:[
      "a0","a1","a2","a3","b1","a4","a6","a7","a8","a9","a10","a11","a12","a13","a14","a15","a16","a18","a19","a20","a21",
      "b0","b0","b2","b3","b4","b5","b6","b7","b8","b9","b10","b11","b12","b13","b14","b15","b16","b17","b18","b19","b20","b21","b22","b23","b24",
      "a22","b26","b27","b28","b29","a24","a24","a25","a26","a26","a27"
    ], destinations:{a:"16_技术演进与横向比较", b:"16B_推理引擎横向比较"}}],
    // Original handbook bookmarks: orientation, three roles, settings, Q1–18, gates.
    [originalAppendix, {prefix:"road-", sections:[
      "a0","a1","a1","a0","a1","a3","a3","a3","a3","a4","a4","a4","a4","a5","a5","a6","a6",
      "c2","c3","c4","c5","c6","c7","c8","e0",
      ...Array.from({length:18},(_,i)=>"e"+(i+1)), "f0","f3","a9"
    ], destinations:{
      a:originalAppendix, c:"附录C_DeepInfer配置与运行时行为",
      e:"附录E_系统设计与工程推演题库", f:"附录F_生产部署验收与回退"
    }}],
    [original15, {prefix:"perf-", sections:legacy15, destinations:{
      a:original15, b:"15B_基准测试与复现", c:"15C_容量规划与部署优化", q:"附录B_模型能力与评测条件"
    }}],
    [original18, {prefix:"api-", sections:[
      "a0","a1","a3","b11","a0","a0","a0","a11","a1","a8","b5","c3",
      "b1","a0","a6","a7","c4","c13","c12","b12","c14","c14","a13","a13"
    ], destinations:{
      a:original18, b:"18B_多模态推理与视觉服务", c:"18C_结构化输出与约束解码"
    }}],
    [original19, {prefix:"pretrain-", sections:[
      "a0","a4","a4","a3","a4","d0","a3","a4","a6","b17","b3","b13",
      "a7","a8","b19","a3","c9","a10","a10","a11","b6","d0","c3","d7",
      "d9","c14","a3","e16","e23","e20","d18","e18","e23"
    ], destinations:{
      a:original19, b:"19B_分布式训练基础设施", c:"19C_Agent强化学习与DSec",
      d:"19D_异步后训练与多教师OPD", e:"19E_训推一致性与数值验收"
    }}]
  ]);
  // The original chapter IDs remain public. New section IDs use model-N.
  for(const [number,items] of Object.entries(DATA.modelBookmarks)){
    const idFor=n=>DATA.chapters.find(c=>c.id.split("_")[0]===n).id;
    splitSections.set(idFor(number),{prefix:"model-",modelTargets:items.map(item=>{
      const [n,section]=item.split(":");
      return {chapter:idFor(n),section:Number(section)};
    })});
  }
  const headingId = (cid, i) => (splitSections.get(cid)?.prefix || "sec-") + i;
  function legacySection(cid,section){
    const split=splitSections.get(cid);
    if(!split||!/^sec-\d+$/.test(section||""))return null;
    const index=Number(section.slice(4));
    const mapped=split.modelTargets?.[index];
    const target=split.sections?.[index];
    if(!mapped&&!target)return null;
    const id=mapped?mapped.chapter:split.destinations[target[0]];
    const n=mapped?mapped.section:Number(target.slice(1));
    return {id,section:headingId(id,n),title:chapterMap.get(id).headings[n].text};
  }

  // Keep the public hash syntax. Only an intentional chapter choice is allowed
  // to use another chapter's saved place. External section URLs always win.
  function route(hash,source="browser",resume=false){
    const pushed=source==="link";
    const h=hash.slice(1);
    if(h.startsWith("lab:")){
      const [lab,step]=h.slice(4).split("?")[0].split("@");
      if(pushed){
        reading.flush();
        if(location.hash!==hash)history.pushState(null,"",hash);
      }
      return openLab(lab,false,lab==="tracer"?step:null);
    }
    let section=null,cid=DATA.chapters[0].id;
    if(h.startsWith("ch:")){
      const [name,anchor]=h.slice(3).split("@");
      const id=decode(name);
      if(chapterMap.has(id)){
        cid=id;
        section=anchor?decode(anchor):null;
        const legacy=legacySection(cid,section);
        if(legacy)({id:cid,section}=legacy);
      }else showToast("未找到此章节，已打开总览");
    }
    let point=pushed?(resume?reading.pointFor(cid):null):reading.entry(cid);
    if(!h&&source==="start"&&!point&&reading.auto){
      point=reading.ordered()[0];
      if(point){
        cid=point.id;
        history.replaceState(null,"",chapterLink(cid));
      }
    }
    if(point?.relocated&&point.id!==cid){
      cid=point.id;
      history.replaceState(history.state,"",chapterLink(cid));
    }
    return navigateToChapter(cid,pushed,section,{point});
  }

  function interceptLinks(e){
    if(e.defaultPrevented||e.button!==0||e.metaKey||e.ctrlKey||e.shiftKey||e.altKey)return;
    const a=e.target.closest("a[href]");
    if(!a||a.target||a.hasAttribute("download"))return;
    const href=a.getAttribute("href");
    if(!/^#(?:lab|ch):/.test(href))return;
    e.preventDefault();
    route(href,"link",!!a.dataset.continue);
  }
  // ---------- Init ----------
  function init() {
    window.ReaderTheme.mount(applyTheme, MERMAID_THEME_VARS);
    renderSidebar();
    wireLightbox();
    reading=window.createReadingState({
      chapters:DATA.chapters,pane:$("#main-pane"),article:$("#markdown-body"),legacySection,onChange:()=>chromeUI?.refresh()
    });
    chromeUI=window.createReaderChrome({
      chapters:DATA.chapters,positions:reading,view:()=>activeView,progress:()=>readSet.size,
      go:navigateToChapter,link:chapterLink,refit:refitAllMermaid
    });
    document.addEventListener("click",interceptLinks);
    document.addEventListener("click",e=>{
      if(!e.target.closest(".chapter-info"))$(".chapter-info")?.removeAttribute("open");
    });
    $("#btn-minimap-toggle")?.addEventListener("click", () => {
      minimapCollapsed = !minimapCollapsed;
      setPref(STORAGE_MINIMAP, minimapCollapsed ? "1" : "0");
      if (activeView.type === "chapter") {
        const ch = chapterMap.get(activeView.id);
        if (ch) renderSystemMinimap(ch);
      }
    });
    $("#markdown-body")?.addEventListener("click", (e) => {
      const termEl = e.target.closest?.(".glossary-term");
      if (!termEl) return;
      e.stopPropagation();
      const g = glossaryMap.get(termEl.dataset.gkey);
      if (g) showGlossaryPopover(termEl, g);
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest?.("#glossary-popover") && !e.target.closest?.(".glossary-term")) {
        hideGlossaryPopover();
      }
    });
    $("#btn-back-top")?.addEventListener("click", () => {
      $("#main-pane")?.scrollTo({ top: 0, behavior: "smooth" });
    });
    $("#main-pane")?.addEventListener("scroll", () => {
      hideGlossaryPopover();
      reading.scroll();
      if (scrollRafPending) return;
      scrollRafPending = true;
      requestAnimationFrame(() => {
        scrollRafPending = false;
        updateScrollState();
      });
    }, { passive: true });
    $$(".nav-lab-btn").forEach((b) => b.addEventListener("click", () => openLab(b.dataset.lab)));

    // Render the same legend used by the chapter statistics and filters.
    $("#ev-filters").innerHTML=Object.entries(DATA.evidenceRules).map(([k,[name,meaning]])=>
      `<button class="ev-chip ev-${k} active" data-ev="${k}" title="${escapeHtml(meaning)}" aria-label="${k} ${escapeHtml(name)}" aria-pressed="true">${escapeHtml(name)}</button>`).join("");
    // Evidence chips
    $$(".ev-chip").forEach((c) => {
      c.addEventListener("click", () => {
        const k = c.dataset.ev;
        if (activeEv.has(k)) activeEv.delete(k);
        else activeEv.add(k);
        c.classList.toggle("active", activeEv.has(k));
        c.setAttribute("aria-pressed", String(activeEv.has(k)));
        applyEvidenceFilter();
      });
    });
    $("#chk-focus-evidence").addEventListener("change", (e) => {
      dimUnmatchedEv = e.target.checked;
      applyEvidenceFilter();
    });

    // Search
    $("#btn-search-open").addEventListener("click", openSearch);
    $("#btn-search-close").addEventListener("click", closeSearch);
    $("#search-backdrop").addEventListener("click", closeSearch);
    $("#search-input").addEventListener("input", (e) => runSearch(e.target.value));
    $("#search-input").addEventListener("keydown",e=>{
      if(e.isComposing||e.keyCode===229||!["ArrowDown","ArrowUp","Enter"].includes(e.key))return;
      const results=$$("#search-results .search-hit");
      if(!results.length)return;
      e.preventDefault();
      const selected=results.findIndex(el=>el.classList.contains("keyboard-hit"));
      if(e.key==="Enter"){results[Math.max(0,selected)].click();return;}
      const next=e.key==="ArrowDown"?(selected+1)%results.length:
        selected<=0?results.length-1:selected-1;
      const hit=results[next];
      results[selected]?.classList.remove("keyboard-hit");
      hit.classList.add("keyboard-hit");
      hit.id="search-match-"+next;
      e.target.setAttribute("aria-activedescendant",hit.id);
      hit.scrollIntoView({block:"nearest",behavior:"instant"});
    });

    window.addEventListener("keydown", (e) => {
      if($("#reading-history").open || e.isComposing)return;
      const tag = (document.activeElement?.tagName || "").toUpperCase();
      const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || document.activeElement?.isContentEditable;
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        openSearch();
      } else if (e.key === "Escape") {
        if(!$("#search-modal").classList.contains("hidden"))$("#btn-search-open").focus({preventScroll:true});
        closeSearch();
        hideGlossaryPopover();
        $("#lightbox-modal").classList.add("hidden");
        chromeUI.close();
        $(".chapter-info")?.removeAttribute("open");
      } else if (!inInput && !e.metaKey && !e.ctrlKey && !e.altKey && e.key === "/") {
        e.preventDefault();
        openSearch();
      } else if (!inInput && !e.metaKey && !e.ctrlKey && !e.altKey && e.key === "[") {
        e.preventDefault();
        chromeUI.toggle();
      } else if (!inInput && e.altKey && e.shiftKey && (e.key === "ArrowLeft" || e.key === "ArrowRight") && activeView.type === "chapter") {
        const idx = DATA.chapters.findIndex((c) => c.id === activeView.id);
        const target = e.key === "ArrowLeft" ? DATA.chapters[idx - 1] : DATA.chapters[idx + 1];
        if (target) {
          e.preventDefault();
          navigateToChapter(target.id);
        }
      }
    });

    // Popstate also fires for browser traversal between pushState entries.
    // Fragment navigation may deliver both events for the same traversal.
    let popped=null;
    window.addEventListener("popstate",()=>{popped=location.href;route(location.hash);});
    window.addEventListener("hashchange",e=>{
      if(popped!==e.newURL&&location.href===e.newURL)route(location.hash);
      popped=null;
    });
    let refitTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(refitTimer);
      refitTimer = setTimeout(refitAllMermaid, 150);
    });

    route(location.hash,"start");
  }

  init();
})();
