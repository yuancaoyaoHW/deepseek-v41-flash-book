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
  const STORAGE_THEME = "dsv41_theme";
  const STORAGE_READ = "dsv41_read_chapters";
  const STORAGE_MINIMAP = "dsv41_minimap_collapsed";
  const LAB_TITLES = {
    layers: "Lab 1 · 40+3 层架构解剖器",
    kvcalc: "Lab 2 · KV / 显存预算计算器",
    roofline: "Lab 3 · Roofline & P:D 配比",
    envptx: "Lab 4 · 环境变量 & PTX 速查",
    tracer: "Lab 5 · 单请求步进追踪器",
    whatif: "Lab 6 · 因果反事实沙盘",
  };
  const chapterMap = new Map(DATA.chapters.map((c) => [c.id, c]));
  const filenameToId = new Map(DATA.chapters.map((c) => [c.filename, c.id]));
  const glossaryMap = new Map();
  (DATA.glossary || []).forEach((g) => {
    glossaryMap.set(g.term.toLowerCase(), g);
    (g.aliases || []).forEach((a) => {
      if (a && a.length >= 2) glossaryMap.set(a.toLowerCase(), g);
    });
  });

  let readSet = new Set(JSON.parse(localStorage.getItem(STORAGE_READ) || "[]"));
  let activeView = { type: "chapter", id: DATA.chapters[0]?.id };
  let activeEv = new Set(["A", "B", "C", "D", "U"]);
  let dimUnmatchedEv = false;
  let minimapCollapsed = localStorage.getItem(STORAGE_MINIMAP) === "1";
  let sectionIndexCache = null;
  let tracerTimer = null;
  let focusedChainId = null;
  let lbState = { scale: 1, tx: 0, ty: 0, w: 0, h: 0, svgText: "" };
  let renderSeq = 0;
  let toastTimer = null;
  let scrollRafPending = false;

  function stopTracerPlay() {
    if (tracerTimer) {
      clearInterval(tracerTimer);
      tracerTimer = null;
    }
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

  function isMobileViewport() {
    return window.innerWidth <= 820;
  }

  function closeMobileSidebar() {
    $("#workspace")?.classList.remove("sidebar-open");
    $("#sidebar-backdrop")?.classList.add("hidden");
  }

  function toggleSidebar() {
    const ws = $("#workspace");
    if (!ws) return;
    if (isMobileViewport()) {
      const opening = ws.classList.toggle("sidebar-open");
      $("#sidebar-backdrop")?.classList.toggle("hidden", !opening);
    } else {
      ws.classList.toggle("sidebar-collapsed");
      setTimeout(refitAllMermaid, 250);
    }
  }

  function setChapterRead(cid, isRead) {
    if (isRead) readSet.add(cid);
    else readSet.delete(cid);
    localStorage.setItem(STORAGE_READ, JSON.stringify(Array.from(readSet)));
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
    const headings = Array.from(document.querySelectorAll("#markdown-body h2, #markdown-body h3"));
    if (!headings.length) return;
    const paneTop = pane.getBoundingClientRect().top;
    let activeId = headings[0].id;
    for (const h of headings) {
      if (h.getBoundingClientRect().top - paneTop <= 120) {
        activeId = h.id;
      } else {
        break;
      }
    }
    $$("#toc-list .toc-link").forEach((link) => {
      link.classList.toggle("active", link.dataset.target === activeId);
    });
  }

  // ---------- Theme ----------
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(STORAGE_THEME, theme);
    const hljsLink = $("#hljs-theme");
    if (hljsLink) {
      hljsLink.href = theme === "light" ? "./vendor/hljs/styles/github.min.css" : "./vendor/hljs/styles/github-dark.min.css";
    }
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
    let work = md.replace(/```([\w+\-]*)\n([\s\S]*?)```/g, (full, lang, body) => {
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
                <button class="code-btn" data-toggle-arch-mmd="${mid}">Mermaid 简图</button>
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
      const isAsciiBox =
        (!lang || lang === "text" || lang === "txt" || lang === "ascii" || lang === "plaintext") &&
        (/[┌└│├┼═╔╚║╠]/.test(text) || /\+-{3,}\+/.test(text));
      const lineCount = text.split("\n").length;
      const rawEncoded = encodeURIComponent(text);
      if (isAsciiBox) {
        const { svg, maxCols, lineCount: rowsCount } = renderAsciiBoxSvg(text);
        return `<div class="code-card ascii-box">
          <div class="code-toolbar">
            <span>layout · ${rowsCount} 行 · ${maxCols} 列 · 矢量网格</span>
            <div class="code-actions">
              <button class="code-btn" data-toggle-ascii-raw="1">原文本</button>
              <button class="code-btn" data-open-ascii-lb="1">⤢ 全屏查看</button>
              <button class="code-btn" data-copy="${rawEncoded}">复制</button>
            </div>
          </div>
          <div class="ascii-svg-wrap">${svg}</div>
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
      tbl.parentNode.insertBefore(wrap, tbl);
      wrap.appendChild(tbl);
    });

    // Assign heading IDs, hover anchor buttons & collect TOC
    const tocList = $("#toc-list");
    tocList.innerHTML = "";
    const headings = Array.from(container.querySelectorAll("h2, h3, h4"));
    headings.forEach((h, idx) => {
      const id = `sec-${idx}`;
      h.id = id;
      const lvl = Number(h.tagName.slice(1));
      const cleanText = h.textContent.trim();
      if (lvl <= 3) {
        const a = document.createElement("div");
        a.className = `toc-link lvl-${lvl}`;
        a.textContent = cleanText;
        a.dataset.target = id;
        a.addEventListener("click", () => h.scrollIntoView({ behavior: "smooth", block: "start" }));
        tocList.appendChild(a);

        const anchor = document.createElement("button");
        anchor.type = "button";
        anchor.className = "heading-anchor";
        anchor.title = "复制本节链接";
        anchor.textContent = "#";
        anchor.addEventListener("click", (e) => {
          e.stopPropagation();
          const newHash = `ch:${encodeURIComponent(chapter.id)}@${id}`;
          location.hash = newHash;
          const shareUrl = `${location.origin}${location.pathname}#${newHash}`;
          if (navigator.clipboard?.writeText) {
            navigator.clipboard.writeText(shareUrl).then(
              () => showToast("已复制本节链接 ✓"),
              () => showToast("已定位至本节锚点")
            );
          } else {
            showToast("已定位至本节锚点");
          }
        });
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
      } else if (href.endsWith(".md") || href.includes(".md#")) {
        const filePart = href.split("#")[0].replace(/^\.\//, "").replace(/^textbook\//, "");
        const targetId = filenameToId.get(decodeURIComponent(filePart)) || filenameToId.get(filePart);
        if (targetId) {
          a.addEventListener("click", (e) => {
            e.preventDefault();
            navigateToChapter(targetId);
          });
        }
      }
    });

    // Decorate [A]/[B]/[C]/[D]/[U] evidence tags (both inline `<code>[A]</code>` and plain text nodes, skipping `<pre>`)
    container.querySelectorAll("code").forEach((codeEl) => {
      if (codeEl.closest("pre, .katex, .mermaid-card")) return;
      const t = codeEl.textContent.trim();
      const m = t.match(/^\[([ABCDU])\]$/);
      if (m) {
        const sp = document.createElement("span");
        sp.className = `ev-badge ev-${m[1]}`;
        sp.textContent = t;
        sp.dataset.ev = m[1];
        codeEl.replaceWith(sp);
      }
    });
    const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT, {
      acceptNode(node) {
        const p = node.parentElement;
        if (!p || p.closest("pre, code, .katex, .mermaid-card, .ev-badge")) return NodeFilter.FILTER_REJECT;
        return /\[[ABCDU]\]/.test(node.nodeValue) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP;
      },
    });
    const textNodes = [];
    let cur;
    while ((cur = walker.nextNode())) textNodes.push(cur);
    textNodes.forEach((tn) => {
      const frag = document.createDocumentFragment();
      const parts = tn.nodeValue.split(/(\[[ABCDU]\])/g);
      parts.forEach((part) => {
        const m = part.match(/^\[([ABCDU])\]$/);
        if (m) {
          const sp = document.createElement("span");
          sp.className = `ev-badge ev-${m[1]}`;
          sp.textContent = part;
          sp.dataset.ev = m[1];
          frag.appendChild(sp);
        } else if (part) {
          frag.appendChild(document.createTextNode(part));
        }
      });
      tn.parentNode.replaceChild(frag, tn);
    });

    // Tag paragraphs/list items with evidence classes for dimming filter
    container.querySelectorAll("p, li").forEach((el) => {
      const found = new Set();
      el.querySelectorAll(".ev-badge").forEach((b) => found.add(b.dataset.ev));
      el.dataset.evs = Array.from(found).join(",");
    });
    applyEvidenceFilter();

    // Decorate matching glossary inline <code> tokens for click popover
    decorateGlossaryTerms(container);

    // Mount precision SVG architecture blueprints & offline interactive widgets
    window.DEEPSEEK_ARCH_DIAGRAMS?.mountAll(container);
    window.DEEPSEEK_WIDGETS?.mountAll(container);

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
    container.querySelectorAll("[data-toggle-ascii-raw]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const card = btn.closest(".ascii-box");
        const svgWrap = card?.querySelector(".ascii-svg-wrap");
        const rawPre = card?.querySelector(".ascii-raw-pre");
        if (!svgWrap || !rawPre) return;
        const showRaw = rawPre.classList.contains("hidden");
        rawPre.classList.toggle("hidden", !showRaw);
        svgWrap.classList.toggle("hidden", showRaw);
        btn.textContent = showRaw ? "矢量图" : "原文本";
      });
    });
    container.querySelectorAll("[data-open-ascii-lb]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const svg = btn.closest(".ascii-box")?.querySelector(".ascii-svg");
        if (svg) openLightbox(svg.outerHTML, `${chapter.label} · 字节/架构布局图`);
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
          btn.textContent = showMmd ? "精绘蓝图" : "Mermaid 简图";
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
            openLightbox(mmdEl.dataset.svg, `${title}（Mermaid 简图）`);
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
    body.querySelectorAll("p, li").forEach((el) => {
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
      const header = document.createElement("div");
      header.className = "nav-part-title";
      header.innerHTML = `<span>${escapeHtml(part.title)}</span><span>▾</span>`;
      const list = document.createElement("div");
      list.className = "nav-ch-list";
      header.addEventListener("click", () => {
        list.classList.toggle("hidden");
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
        chk.addEventListener("click", (e) => {
          e.stopPropagation();
          setChapterRead(cid, chk.checked);
        });
        const lbl = document.createElement("span");
        lbl.className = "ch-lbl";
        lbl.textContent = ch.label;
        lbl.title = ch.title;
        const ln = document.createElement("span");
        ln.className = "ch-lines";
        ln.textContent = `${ch.lines}L`;
        item.append(chk, lbl, ln);
        item.addEventListener("click", () => navigateToChapter(cid));
        list.appendChild(item);
      });
      wrap.append(header, list);
      tree.appendChild(wrap);
    });
    updateProgress();
  }

  function updateProgress() {
    $("#reading-progress").textContent = `${readSet.size} / ${DATA.chapters.length}`;
  }

  function updateActiveNav() {
    $$(".nav-ch-item").forEach((el) => {
      el.classList.toggle("active", activeView.type === "chapter" && el.dataset.cid === activeView.id);
    });
    $$(".nav-lab-btn").forEach((el) => {
      el.classList.toggle("active", activeView.type === "lab" && el.dataset.lab === activeView.id);
    });
  }

  // ---------- Right-Rail System Minimap ----------
  function renderSystemMinimap(ch) {
    const box = $("#system-minimap-box");
    const host = $("#system-minimap");
    const toggleBtn = $("#btn-minimap-toggle");
    if (!box || !host) return;
    if (toggleBtn) toggleBtn.textContent = minimapCollapsed ? "▸" : "▾";
    host.classList.toggle("hidden", minimapCollapsed);
    const meta = ch.systemMeta || {};
    const layers = DATA.systemLayers || [];
    const shortId = (cid) => {
      const c = chapterMap.get(cid);
      return c ? c.label.split(" ")[0] : cid.split("_")[0];
    };
    const up = (meta.upstream || []).map((cid) => `<button type="button" class="mm-chip" data-mm-go="${escapeHtml(cid)}" title="${escapeHtml(chapterMap.get(cid)?.label || cid)}">↑ ${escapeHtml(shortId(cid))}</button>`).join("");
    const down = (meta.downstream || []).map((cid) => `<button type="button" class="mm-chip" data-mm-go="${escapeHtml(cid)}" title="${escapeHtml(chapterMap.get(cid)?.label || cid)}">↓ ${escapeHtml(shortId(cid))}</button>`).join("");
    const chains = (meta.causalChains || []).map((id) => `<button type="button" class="mm-chip chain" data-mm-chain="${escapeHtml(id)}" title="在因果沙盘中查看 ${escapeHtml(id)}">${escapeHtml(id)}</button>`).join("");
    const traceSteps = meta.traceSteps || [];
    host.innerHTML = `
      <div class="mm-layers">
        ${layers.map((l) => `<div class="mm-layer${l.id === meta.layerId ? " active" : ""}" title="${escapeHtml(l.title)}"><span class="mm-layer-name"><span class="mm-dot" style="background:${escapeHtml(l.color)}"></span>${escapeHtml(l.short)}</span><span>${l.id === meta.layerId ? "●" : ""}</span></div>`).join("")}
      </div>
      ${(up || down) ? `<div class="mm-sub-label">上下游穿梭</div><div class="mm-chip-row">${up}${down}</div>` : ""}
      ${chains ? `<div class="mm-sub-label">关联因果链</div><div class="mm-chip-row">${chains}</div>` : ""}
      ${traceSteps.length ? `<button type="button" class="mm-trace-btn" data-mm-trace="${escapeHtml(traceSteps[0])}">▸ 在 Lab 5 追踪 (${escapeHtml(traceSteps.slice(0, 3).join(","))}${traceSteps.length > 3 ? "…" : ""})</button>` : ""}
    `;
    host.querySelectorAll("[data-mm-go]").forEach((btn) => btn.addEventListener("click", () => navigateToChapter(btn.dataset.mmGo)));
    host.querySelectorAll("[data-mm-chain]").forEach((btn) => btn.addEventListener("click", () => {
      focusedChainId = btn.dataset.mmChain;
      openLab("whatif");
    }));
    host.querySelector("[data-mm-trace]")?.addEventListener("click", (e) => {
      const firstStep = e.currentTarget.dataset.mmTrace;
      openLab("tracer", true, firstStep);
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

  async function navigateToChapter(cid, pushHash = true, sectionId = null) {
    const ch = chapterMap.get(cid);
    if (!ch) return;
    stopTracerPlay();
    hideGlossaryPopover();
    activeView = { type: "chapter", id: cid };
    document.title = `${ch.label} · ${BASE_TITLE}`;
    closeMobileSidebar();
    if (pushHash) {
      const nextHash = `ch:${encodeURIComponent(cid)}${sectionId ? `@${sectionId}` : ""}`;
      if (location.hash.slice(1) !== nextHash) {
        if (history.pushState) history.pushState(null, "", `#${nextHash}`);
        else location.hash = nextHash;
      }
    }
    updateActiveNav();
    $("#lab-view").classList.add("hidden");
    $("#chapter-view").classList.remove("hidden");
    $("#right-rail").style.visibility = "visible";
    renderSystemMinimap(ch);

    // Meta bar
    const ev = ch.evidence;
    const isRead = readSet.has(cid);
    const ghChapterUrl = `${REPO_URL}/blob/main/textbook/${encodeURIComponent(ch.filename)}`;
    $("#chapter-meta").innerHTML = `
      <span class="meta-part">${escapeHtml(ch.partTitle)}</span>
      <span class="meta-pill">${ch.lines} 行 · ${ch.kb} KB</span>
      <span class="meta-pill">Mermaid: ${ch.mermaidCount}</span>
      <span class="meta-pill">永久链接: ${ch.linkCount}</span>
      <span class="meta-pill">A:${ev.A} B:${ev.B} C:${ev.C} D:${ev.D} U:${ev.U}</span>
      <span class="meta-actions">
        <a class="meta-gh-link" href="${escapeHtml(ghChapterUrl)}" target="_blank" rel="noopener noreferrer">在 GitHub 查看本章节 ↗</a>
        <button type="button" id="btn-mark-read" class="mark-read-btn${isRead ? " is-read" : ""}">${isRead ? "已读 ✓" : "标记本章已读"}</button>
      </span>
    `;
    $("#btn-mark-read")?.addEventListener("click", () => {
      setChapterRead(cid, !readSet.has(cid));
    });

    renderSeq++;
    const { html, mermaidSources } = protectMathAndRenderMarkdown(ch.markdown);
    const body = $("#markdown-body");
    body.innerHTML = html;
    $("#main-pane").scrollTop = 0;

    // Pager
    const idx = DATA.chapters.findIndex((c) => c.id === cid);
    const prev = idx > 0 ? DATA.chapters[idx - 1] : null;
    const next = idx < DATA.chapters.length - 1 ? DATA.chapters[idx + 1] : null;
    $("#chapter-pager").innerHTML = `
      ${prev ? `<button class="pager-btn" data-go="${escapeHtml(prev.id)}"><div class="pager-dir">← 上一章</div><div class="pager-name">${escapeHtml(prev.label)}</div></button>` : `<div style="flex:1"></div>`}
      ${next ? `<button class="pager-btn next" data-go="${escapeHtml(next.id)}"><div class="pager-dir">下一章 →</div><div class="pager-name">${escapeHtml(next.label)}</div></button>` : `<div style="flex:1"></div>`}
    `;
    $$("#chapter-pager [data-go]").forEach((btn) => btn.addEventListener("click", () => navigateToChapter(btn.dataset.go)));

    await enhanceRenderedChapter(body, mermaidSources, ch);

    if (sectionId) {
      const targetEl = document.getElementById(sectionId);
      const pane = $("#main-pane");
      if (targetEl && pane) {
        const scrollToTarget = () => {
          const paneTop = pane.getBoundingClientRect().top;
          const elTop = targetEl.getBoundingClientRect().top;
          const nextTop = Math.max(0, pane.scrollTop + (elTop - paneTop) - 18);
          pane.scrollTo({ top: nextTop, behavior: "auto" });
        };
        scrollToTarget();
        requestAnimationFrame(scrollToTarget);
        targetEl.classList.remove("sec-flash");
        void targetEl.offsetWidth;
        targetEl.classList.add("sec-flash");
      }
    }
    updateScrollState();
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
              secId: `sec-${secIdx}`,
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
    if (!q) {
      const secs = buildFullSectionIndex();
      $("#search-stats").textContent = `全量小节检索：${DATA.chapters.length} 章 · ${secs.length} 个小节 · ${DATA.environVars.length} 个 DEEPINFER_* 变量 · ${(DATA.glossary || []).length} 条术语`;
      res.innerHTML = `
        <div class="search-hit" data-lab-go="tracer"><div class="search-hit-title">▸ 打开 Lab 5「单请求步进追踪器」</div><div class="search-hit-sub">逐阶段追踪 128K Prefill 与 EP64 Decode 的张量、带宽与源码</div></div>
        <div class="search-hit" data-lab-go="whatif"><div class="search-hit-title">⇄ 打开 Lab 6「因果反事实沙盘」</div><div class="search-hit-sub">拨动 8 个架构开关，实时模拟 KV/3FS/HBM/吞吐连锁雪崩</div></div>
        <div class="search-hit" data-lab-go="envptx"><div class="search-hit-title">⌘ 打开 Lab 4「环境变量 &amp; PTX 速查工作台」</div><div class="search-hit-sub">浏览全部 ${DATA.environVars.length} 个 DEEPINFER_* 配置与 ${DATA.symbolCatalog.length} 个 Kernel/PTX 符号</div></div>
      `;
      res.querySelectorAll("[data-lab-go]").forEach((el) => el.addEventListener("click", () => { closeSearch(); openLab(el.dataset.labGo); }));
      return;
    }
    const tokens = q.split(/\s+/).filter(Boolean);
    const hits = [];

    // 1. Env vars
    DATA.environVars.forEach((ev) => {
      const hay = (ev.name + " " + ev.category + " " + (ev.doc || "")).toLowerCase();
      if (tokens.every((t) => hay.includes(t))) {
        hits.push({ kind: "env", score: 25, title: ev.name, sub: `环境变量 [${ev.category}] · 默认 ${ev.default}`, snip: ev.doc || "", ch: ev.chapters[0], secId: null, url: ev.url });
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
      <div class="search-hit" data-idx="${i}">
        <div class="search-hit-title">${highlightMatches(h.title, tokens)}</div>
        <div class="search-hit-sub">${escapeHtml(h.sub)}</div>
        <div class="search-hit-snip">${highlightMatches(h.snip || "", tokens)}</div>
      </div>
    `).join("") || `<div style="padding:18px;color:var(--text-muted)">未找到匹配结果</div>`;
    res.querySelectorAll(".search-hit").forEach((el) => {
      el.addEventListener("click", () => {
        const h = shown[Number(el.dataset.idx)];
        closeSearch();
        if (h.ch) navigateToChapter(h.ch, true, h.secId || null);
        else if (h.url) window.open(h.url, "_blank");
      });
    });
  }

  // ---------- 6 Interactive AI Infra Labs ----------
  function openLab(labId, pushHash = true, initialStepId = null) {
    stopTracerPlay();
    hideGlossaryPopover();
    activeView = { type: "lab", id: labId };
    document.title = `${LAB_TITLES[labId] || labId} · ${BASE_TITLE}`;
    closeMobileSidebar();
    if (pushHash) {
      const nextHash = `lab:${labId}`;
      if (location.hash.slice(1) !== nextHash) {
        if (history.pushState) history.pushState(null, "", `#${nextHash}`);
        else location.hash = nextHash;
      }
    }
    updateActiveNav();
    $("#chapter-view").classList.add("hidden");
    const lv = $("#lab-view");
    lv.classList.remove("hidden");
    $("#right-rail").style.visibility = "hidden";
    $("#main-pane").scrollTop = 0;

    if (labId === "layers") renderLabLayers(lv);
    else if (labId === "kvcalc") renderLabKvCalc(lv);
    else if (labId === "roofline") renderLabRoofline(lv);
    else if (labId === "envptx") renderLabEnvPtx(lv);
    else if (labId === "tracer") renderLabTracer(lv, initialStepId);
    else if (labId === "whatif") renderLabWhatIf(lv);
    updateScrollState();
  }

  function renderLabLayers(root) {
    const layers = DATA.layers;
    const totalGlobalB = layers.reduce((s, l) => s + l.global_kv_bytes_per_tok, 0);
    root.innerHTML = `
      <div class="lab-header">
        <h1>Lab 1 · DeepSeek-V4.1-Flash 40+3 层交互式解剖器</h1>
        <p>数据严格源自 <code>sources/hf_v41_flash/config.json</code>（<code>num_hidden_layers=40</code> + <code>num_nextn_predict_layers=3</code>）。点击任意层查看其 CSA2 模式、KV 源与 Index 源连线、Engram 注入及 Mega-mHC 资格。</p>
      </div>
      <div class="lab-grid-4" style="margin-bottom:16px">
        <div class="kpi-card"><div class="kpi-label">Global KV 总计</div><div class="kpi-value">${totalGlobalB.toFixed(0)} B/tok</div><div class="kpi-sub">2.5 slots × (288B + 68B)</div></div>
        <div class="kpi-card"><div class="kpi-label">Full / Reindex / Reuse</div><div class="kpi-value">4 / 4 / 32</div><div class="kpi-sub">另 3 层 DSpark 纯 SWA</div></div>
        <div class="kpi-card"><div class="kpi-label">Engram 注入层</div><div class="kpi-value">L1, L14</div><div class="kpi-sub">196.61B 表 + 0.31B 投影</div></div>
        <div class="kpi-card"><div class="kpi-label">Mega-mHC 资格层</div><div class="kpi-value">${layers.filter(l => l.mega_mhc).length} / 40</div><div class="kpi-sub">L1/L14 因干预绕过</div></div>
      </div>
      <div class="lab-card">
        <div style="display:flex;gap:14px;flex-wrap:wrap;font-size:12px;margin-bottom:10px;color:var(--text-muted)">
          <span>🟩 左绿条: Full (产 KV+Index)</span>
          <span>🟦 左蓝条: Reindex (复用 KV)</span>
          <span>⬜ 左灰条: Reuse (双复用)</span>
          <span>🟪 左紫条: DSpark SWA-Only</span>
          <span>🟢 绿框: 当前层 KV 源</span>
          <span>🟡 黄框: 当前层 Index 源</span>
        </div>
        <div class="layer-grid" id="layer-grid"></div>
      </div>
      <div class="lab-card" id="layer-detail"></div>
    `;
    const grid = $("#layer-grid");
    const detail = $("#layer-detail");

    function selectLayer(id) {
      const l = layers[id];
      grid.querySelectorAll(".layer-cell").forEach((c) => {
        const cid = Number(c.dataset.id);
        c.classList.toggle("selected", cid === id);
        c.classList.toggle("rel-kv", cid === l.kv_source && cid !== id);
        c.classList.toggle("rel-idx", l.index_source !== null && cid === l.index_source && cid !== id);
      });
      detail.innerHTML = `
        <h3 style="margin-top:0">Layer L${l.id} · ${l.stage} <span class="meta-pill" style="margin-left:8px">${l.csa_mode}</span></h3>
        <div class="table-scroll">
          <table>
            <tbody>
              <tr><th>所属阶段</th><td>${l.stage}</td><th>compress_ratio</th><td><code>${l.compress_ratio}</code></td></tr>
              <tr><th>KV 来源层</th><td><code>L${l.kv_source}</code> ${l.is_kv_source ? "（本层生成并落盘）" : "（跨层复用）"}</td><th>Indexer 来源层</th><td>${l.index_source !== null ? `<code>L${l.index_source}</code>` : "无（纯 SWA）"} ${l.uses_candidate_pool ? " · 受限 L20 候选池 (2048×8)" : ""}</td></tr>
              <tr><th>Global KV 增量</th><td><code>${l.global_kv_bytes_per_tok.toFixed(0)} B/tok</code></td><th>SWA 窗口</th><td><code>${l.swa_window} tok</code>（FP8 528 B/tok/layer）</td></tr>
              <tr><th>MoE 专家</th><td>${l.experts} 路由 + ${l.shared_experts} 共享，Top-${l.topk}</td><th>Engram / Mega-mHC</th><td>${l.engram ? "✦ Engram 注入（绕过 Mega-mHC）" : "无 Engram"} · Mega-mHC: ${l.mega_mhc ? "✓ 启用" : "✗ 绕过"}</td></tr>
              <tr><th>DSpark 特征抓取</th><td>${l.dspark_target ? "✓ target_layer_id（拼入 Draft 输入）" : "否"}</td><th>相关精读章节</th><td><a href="#ch:02_CED与Attention" id="go-l-ch02">02 CED 与 Attention</a> · <a href="#ch:04_Engram与mHC" id="go-l-ch04">04 Engram 与 mHC</a></td></tr>
            </tbody>
          </table>
        </div>
      `;
      $("#go-l-ch02")?.addEventListener("click", (e) => { e.preventDefault(); navigateToChapter("02_CED与Attention"); });
      $("#go-l-ch04")?.addEventListener("click", (e) => { e.preventDefault(); navigateToChapter("04_Engram与mHC"); });
    }

    layers.forEach((l) => {
      const cell = document.createElement("div");
      const modeCls = l.csa_mode.startsWith("Full") ? "Full" : l.csa_mode.startsWith("Reindex") ? "Reindex" : l.csa_mode.startsWith("Reuse") ? "Reuse" : "SWA";
      cell.className = `layer-cell mode-${modeCls}`;
      cell.dataset.id = l.id;
      const badges = [l.engram ? "E" : "", l.is_candidate_source ? "C" : "", l.dspark_target ? "T" : ""].filter(Boolean).join("");
      cell.innerHTML = `<strong>L${l.id}</strong><div class="layer-tags">r=${l.compress_ratio} ${badges}</div>`;
      cell.addEventListener("click", () => selectLayer(l.id));
      grid.appendChild(cell);
    });
    selectLayer(20);
  }

  function renderLabKvCalc(root) {
    root.innerHTML = `
      <div class="lab-header">
        <h1>Lab 2 · KV Cache 与 HBM / Host DRAM / SSD 预算计算器</h1>
        <p>严格依据教材第 02、04、12、16 章核验公式：<code>V4.1-Flash = 890 B/tok</code>（Main FP4 288B + Index MXFP4 68B，<code>2.5 entry/tok</code>），SWA 持久化 <code>1,415,040 B/seq</code>，路由权重 MXFP4 EP 分片 + Engram <code>183.11 GiB</code> DRAM / <code>5.72 GiB</code> HBM SF。</p>
      </div>
      <div class="lab-card lab-grid-2">
        <div>
          <div class="ctrl-row"><label><span>Context Length（tokens）</span><strong id="kv-ctx-lbl">131,072</strong></label><input type="range" id="kv-ctx" min="2" max="10" step="1" value="7" /></div>
          <div class="ctrl-row"><label><span>并发请求数 Batch Size</span><strong id="kv-bs-lbl">64</strong></label><input type="range" id="kv-bs" min="1" max="512" step="1" value="64" /></div>
        </div>
        <div>
          <div class="ctrl-row"><label><span>EP 并行规模</span><strong id="kv-ep-lbl">EP64</strong></label>
            <select id="kv-ep"><option value="4">EP4 (SM100 Prefill)</option><option value="8">EP8 (Ascend Prefill)</option><option value="16">EP16</option><option value="32">EP32</option><option value="64" selected>EP64 (Decode)</option></select>
          </div>
          <div class="ctrl-row"><label><span>SWA 持久化模式</span><strong>对比参考</strong></label>
            <select id="kv-swa"><option value="replay" selected>V4.1 Bounded Replay（不存 SSD，仅 1.35 MiB DRAM/seq）</option><option value="ssd">传统全量持久化（参考对比）</option></select>
          </div>
        </div>
      </div>
      <div class="lab-grid-4" id="kv-kpis" style="margin-bottom:16px"></div>
      <div class="lab-card">
        <h3 style="margin-top:0">跨代 Global KV Cache 对比（当前 Context × Batch）</h3>
        <div id="kv-bars"></div>
      </div>
    `;
    const ctxValues = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
    function update() {
      const ctx = ctxValues[Number($("#kv-ctx").value) - 2];
      const bs = Number($("#kv-bs").value);
      const ep = Number($("#kv-ep").value);
      const swaMode = $("#kv-swa").value;
      $("#kv-ctx-lbl").textContent = ctx.toLocaleString();
      $("#kv-bs-lbl").textContent = String(bs);
      $("#kv-ep-lbl").textContent = `EP${ep}`;

      const v41GlobalGiB = (ctx * bs * 890) / 1024 ** 3;
      const v41BlockAlignedGiB = (Math.ceil(ctx / 128) * bs * 114048) / 1024 ** 3;
      const swaHostBytes = bs * 1415040;
      const swaHostMiB = swaHostBytes / 1024 ** 2;
      const swaFullBytes = 40 * 528 * ctx * bs;
      const swaFullGiB = swaFullBytes / 1024 ** 3;
      const swaRatio = swaHostBytes > 0 ? swaFullBytes / swaHostBytes : 0;
      const swaKpiTitle = swaMode === "replay" ? "Enc 20L SWA 短期池" : "40L 全量 SWA 持久化对比";
      const swaKpiValue = swaMode === "replay"
        ? `${swaHostMiB.toFixed(1)} MiB`
        : `${swaFullGiB >= 1024 ? (swaFullGiB / 1024).toFixed(2) + " TiB" : swaFullGiB.toFixed(2) + " GiB"}`;
      const swaKpiSub = swaMode === "replay"
        ? "Host DRAM 1.35 MiB/seq · SSD 写 0 B"
        : `40×528 B/tok · Replay 省 ${swaRatio.toFixed(0)}×`;

      const routedPerGpuGiB = 268.95 / ep; // 543.58B * 0.53125 B / 1024^3 ≈ 268.95 GiB
      const sharedAndAttnGiB = 15.0; // approx FP8 shared + attn + dense/norm/head
      const engramSfHbmGiB = 5.72 / ep; // LSA sharded across EP
      const totalV41HbmPerGpu = routedPerGpuGiB + sharedAndAttnGiB + engramSfHbmGiB + v41BlockAlignedGiB / ep;

      $("#kv-kpis").innerHTML = `
        <div class="kpi-card"><div class="kpi-label">Global KV（集群净载荷）</div><div class="kpi-value">${v41GlobalGiB.toFixed(2)} GiB</div><div class="kpi-sub">128-tok 对齐后 ${v41BlockAlignedGiB.toFixed(2)} GiB</div></div>
        <div class="kpi-card"><div class="kpi-label">${swaKpiTitle}</div><div class="kpi-value">${swaKpiValue}</div><div class="kpi-sub">${swaKpiSub}</div></div>
        <div class="kpi-card"><div class="kpi-label">Engram 分层（全量）</div><div class="kpi-value">183.11 GiB</div><div class="kpi-sub">FP8 Host DRAM + 5.72 GiB HBM SF</div></div>
        <div class="kpi-card"><div class="kpi-label">单卡粗估 HBM 占用</div><div class="kpi-value">${totalV41HbmPerGpu.toFixed(1)} GiB</div><div class="kpi-sub">路由 ${routedPerGpuGiB.toFixed(1)} + 非路由 ~${sharedAndAttnGiB} + KV/EP</div></div>
      `;

      const gens = [
        { name: "DeepSeek-V1 (389 KB)", b: 389120, color: "#f85149" },
        { name: "DeepSeek-V3 (70.3 KB)", b: 70272, color: "#d29922" },
        { name: "DeepSeek-V3.2 (~47.2 KB)", b: 47200, color: "#bc8cff" },
        { name: "V4-Pro (~4.86 KB)", b: 4862, color: "#58a6ff" },
        { name: "V4-Flash (~3.40 KB)", b: 3395, color: "#38bdf8" },
        { name: "V4.1-Flash (890 B)", b: 890, color: "#3fb950" },
      ];
      const maxVal = (ctx * bs * gens[0].b) / 1024 ** 3;
      $("#kv-bars").innerHTML = gens.map((g) => {
        const gib = (ctx * bs * g.b) / 1024 ** 3;
        const pct = Math.max(0.8, (Math.log10(Math.max(1, gib * 100)) / Math.log10(Math.max(10, maxVal * 100))) * 100);
        return `<div class="bar-row"><div class="bar-label">${g.name}</div><div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${g.color}"></div></div><div class="bar-val">${gib >= 1024 ? (gib/1024).toFixed(2) + " TiB" : gib.toFixed(2) + " GiB"}</div></div>`;
      }).join("");
    }
    $("#kv-ctx").addEventListener("input", update);
    $("#kv-bs").addEventListener("input", update);
    $("#kv-ep").addEventListener("change", update);
    $("#kv-swa").addEventListener("change", update);
    update();
  }

  function renderLabRoofline(root) {
    root.innerHTML = `
      <div class="lab-header">
        <h1>Lab 3 · Roofline 与 Prefill / Decode 最优配比推演器</h1>
        <p>数据严格对齐第 15 章像素标定官方 Pareto 曲线与硬件 Ridge Point（SM100 <code>562.5 FLOP/B</code> vs Ascend 950DT <code>216.3 FLOP/B</code>）。</p>
      </div>
      <div class="lab-card lab-grid-2">
        <div>
          <div class="ctrl-row"><label><span>硬件平台</span><strong id="rf-hw-lbl">NVIDIA SM100 (B200)</strong></label>
            <select id="rf-hw"><option value="sm100" selected>NVIDIA SM100 (B200 SXM · P4/D64)</option><option value="ascend">Huawei Ascend 950DT (P8/D64)</option></select>
          </div>
          <div class="ctrl-row"><label><span>Input / Output Token 比</span><strong id="rf-io-lbl">10 : 1</strong></label><input type="range" id="rf-io" min="1" max="30" step="1" value="10" /></div>
        </div>
        <div>
          <div class="ctrl-row"><label><span>前缀 KV Cache 命中率</span><strong id="rf-hit-lbl">50%</strong></label><input type="range" id="rf-hit" min="0" max="90" step="5" value="50" /></div>
          <div class="ctrl-row"><label><span>Decode 目标单卡并发 (B_d)</span><strong id="rf-bd-lbl">64 (甜点)</strong></label>
            <select id="rf-bd"><option value="8">B_d=8（极低延迟）</option><option value="64" selected>B_d=64（吞吐/延迟甜点）</option><option value="256">B_d=256（峰值吞吐）</option></select>
          </div>
        </div>
      </div>
      <div class="lab-grid-4" id="rf-kpis" style="margin-bottom:16px"></div>
      <div class="lab-card">
        <h3 style="margin-top:0">官方 Pareto 实测锚点（第 15 章标定值，误差 ±1.5%）</h3>
        <div id="rf-bars"></div>
      </div>
    `;
    const HW = {
      sm100: { name: "NVIDIA SM100 (B200)", ridge: 562.5, pPeak: 87851, dRates: { 8: 2802, 64: 18003, 256: 27621 }, price: 47.5 },
      ascend: { name: "Huawei Ascend 950DT", ridge: 216.3, pPeak: 31726, dRates: { 8: 2649, 64: 8383, 256: 9933 }, price: 17.6 },
    };
    function update() {
      const h = HW[$("#rf-hw").value];
      const io = Number($("#rf-io").value);
      const hit = Number($("#rf-hit").value) / 100;
      const bd = Number($("#rf-bd").value);
      $("#rf-hw-lbl").textContent = h.name;
      $("#rf-io-lbl").textContent = `${io} : 1`;
      $("#rf-hit-lbl").textContent = `${Math.round(hit * 100)}%`;
      $("#rf-bd-lbl").textContent = `B_d=${bd}`;

      const nonCachedIn = io * (1 - hit);
      const dTps = h.dRates[bd];
      // Optimal GPU ratio P : D = (nonCachedIn / pPeak) : (1 / dTps)
      const pdRatio = (nonCachedIn / h.pPeak) / (1 / dTps);
      const pSharePct = (pdRatio / (1 + pdRatio)) * 100;
      const boundLabel = bd === 8 ? "Memory / Latency Bound" : bd === 64 ? "均衡过渡区" : "接近算力/通信拐点";

      $("#rf-kpis").innerHTML = `
        <div class="kpi-card"><div class="kpi-label">FP8 Ridge Point</div><div class="kpi-value">${h.ridge} FLOP/B</div><div class="kpi-sub">Prefill 131K ≈ 2,044 FLOP/B</div></div>
        <div class="kpi-card"><div class="kpi-label">最优 P : D 卡数比</div><div class="kpi-value">${pdRatio.toFixed(2)} : 1</div><div class="kpi-sub">Prefill 占比 ${pSharePct.toFixed(1)}%</div></div>
        <div class="kpi-card"><div class="kpi-label">Prefill / Decode 吞吐</div><div class="kpi-value">${(h.pPeak/1000).toFixed(1)}k / ${(dTps/1000).toFixed(1)}k</div><div class="kpi-sub">tok/s per chip（官方标定）</div></div>
        <div class="kpi-card"><div class="kpi-label">Decode 主瓶颈状态</div><div class="kpi-value" style="font-size:15px">${boundLabel}</div><div class="kpi-sub">参考低谷营收 US$${h.price}/chip·h</div></div>
      `;
      $("#rf-bars").innerHTML = `
        <div class="bar-row"><div class="bar-label">SM100 Prefill</div><div class="bar-track"><div class="bar-fill" style="width:100%;background:#3fb950"></div></div><div class="bar-val">87,851 tok/s/GPU</div></div>
        <div class="bar-row"><div class="bar-label">Ascend 950 Prefill</div><div class="bar-track"><div class="bar-fill" style="width:${(31726/87851*100).toFixed(1)}%;background:#58a6ff"></div></div><div class="bar-val">31,726 tok/s/NPU</div></div>
        <div class="bar-row"><div class="bar-label">SM100 Dec B_d=${bd}</div><div class="bar-track"><div class="bar-fill" style="width:${(HW.sm100.dRates[bd]/27621*100).toFixed(1)}%;background:#3fb950"></div></div><div class="bar-val">${HW.sm100.dRates[bd].toLocaleString()} tok/s/GPU</div></div>
        <div class="bar-row"><div class="bar-label">Ascend Dec B_d=${bd}</div><div class="bar-track"><div class="bar-fill" style="width:${(HW.ascend.dRates[bd]/27621*100).toFixed(1)}%;background:#58a6ff"></div></div><div class="bar-val">${HW.ascend.dRates[bd].toLocaleString()} tok/s/NPU</div></div>
      `;
    }
    ["rf-hw", "rf-io", "rf-hit", "rf-bd"].forEach((id) => {
      const el = $("#" + id);
      el.addEventListener("input", update);
      el.addEventListener("change", update);
    });
    update();
  }

  function renderLabEnvPtx(root) {
    const cats = ["全部", ...Array.from(new Set(DATA.environVars.map((e) => e.category)))];
    let curCat = "全部";
    let q = "";
    root.innerHTML = `
      <div class="lab-header">
        <h1>Lab 4 · 全栈环境变量 &amp; PTX / Kernel 符号速查工作台</h1>
        <p>自动解析自 <code>repos/DeepInfer/deepinfer/environ.py</code>（共 <strong>${DATA.environVars.length}</strong> 个 <code>DEEPINFER_*</code> 开关）以及全书 <strong>${DATA.symbolCatalog.length}</strong> 个关键 PTX / Kernel 符号。</p>
      </div>
      <div class="lab-card">
        <div style="display:flex;gap:10px;align-items:center;margin-bottom:10px;flex-wrap:wrap">
          <input id="ep-q" class="ctrl-input" style="flex:1;min-width:220px" placeholder="过滤变量名、默认值、含义或 PTX 指令…" />
        </div>
        <div class="chip-bar" id="ep-cats"></div>
        <div class="table-scroll"><table><thead><tr><th>环境变量</th><th>分类</th><th>类型</th><th>默认值</th><th>说明 / 源码</th></tr></thead><tbody id="ep-tbody"></tbody></table></div>
      </div>
      <div class="lab-card">
        <h3 style="margin-top:0">PTX 指令 / Kernel / 核心模块速查索引</h3>
        <div class="table-scroll"><table><thead><tr><th>符号 / 文件</th><th>类别</th><th>出现章节（点击跳转）</th></tr></thead><tbody id="sym-tbody"></tbody></table></div>
      </div>
    `;
    const catsEl = $("#ep-cats");
    cats.forEach((c) => {
      const b = document.createElement("button");
      b.className = "filter-pill" + (c === curCat ? " active" : "");
      b.textContent = c;
      b.addEventListener("click", () => {
        curCat = c;
        catsEl.querySelectorAll(".filter-pill").forEach((x) => x.classList.toggle("active", x.textContent === c));
        render();
      });
      catsEl.appendChild(b);
    });
    function render() {
      const ql = q.trim().toLowerCase();
      const rows = DATA.environVars.filter((e) => (curCat === "全部" || e.category === curCat) && (!ql || e.name.toLowerCase().includes(ql) || (e.doc || "").toLowerCase().includes(ql)));
      $("#ep-tbody").innerHTML = rows.map((e) => `
        <tr>
          <td><code>${escapeHtml(e.name)}</code></td>
          <td>${escapeHtml(e.category)}</td>
          <td><code>${escapeHtml(e.type)}</code></td>
          <td><code>${escapeHtml(e.default)}</code></td>
          <td>${escapeHtml(e.doc || "—")} <a class="ext-link" href="${escapeHtml(e.url)}" target="_blank" rel="noopener">L${e.line}</a></td>
        </tr>
      `).join("");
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

  // ---------- Lab 5: End-to-End Request Stepper ----------
  function renderLabTracer(root, initialStepId = null) {
    const traces = DATA.requestTraces || {};
    let scenarioKey = "decode_ep64";
    if (initialStepId && traces.prefill_128k?.steps?.some((s) => s.id === initialStepId)) {
      scenarioKey = "prefill_128k";
    }
    let stepIdx = 0;
    if (initialStepId && traces[scenarioKey]) {
      const found = traces[scenarioKey].steps.findIndex((s) => s.id === initialStepId);
      if (found >= 0) stepIdx = found;
    }

    root.innerHTML = `
      <div class="lab-header">
        <h1>Lab 5 · 单请求 / 单 Token 全栈步进追踪器</h1>
        <p>把全书统一的 <strong>128K 多模态 Agent 标本（S1–S16）</strong>拆成可单步调试的物理阶段：随时看清微观张量与源码锚点，同时不丢失它在整体系统中的位置与耗时权重。</p>
      </div>
      <div class="lab-card">
        <div class="tracer-bar">
          <div class="chip-bar" style="margin-bottom:0">
            <button type="button" class="filter-pill" data-sc="prefill_128k">${escapeHtml(traces.prefill_128k?.label || "Prefill 128K")}</button>
            <button type="button" class="filter-pill" data-sc="decode_ep64">${escapeHtml(traces.decode_ep64?.label || "Decode EP64")}</button>
          </div>
          <div class="tracer-controls">
            <button type="button" class="btn-sm" id="tr-prev">← 上一步</button>
            <button type="button" class="btn-sm" id="tr-play">▶ 自动播放</button>
            <button type="button" class="btn-sm" id="tr-next">下一步 →</button>
            <button type="button" class="btn-sm" id="tr-reset">⟲ 重置</button>
          </div>
        </div>
        <div id="tr-subtitle" style="font-size:12px;color:var(--text-muted);margin-top:8px"></div>
        <div id="tr-steps" class="tracer-steps"></div>
      </div>
      <div class="lab-card" id="tr-detail"></div>
    `;

    function draw() {
      const sc = traces[scenarioKey];
      if (!sc || !sc.steps?.length) return;
      root.querySelectorAll("[data-sc]").forEach((b) => b.classList.toggle("active", b.dataset.sc === scenarioKey));
      $("#tr-subtitle").textContent = sc.subtitle || "";
      $("#tr-steps").innerHTML = sc.steps.map((st, i) => `
        <button type="button" class="tracer-step-pill${i === stepIdx ? " active" : ""}" data-st="${i}">
          <strong>${escapeHtml(st.id)} · ${escapeHtml(st.layerId)}</strong>
          <span>${escapeHtml(st.title)}</span>
        </button>
      `).join("");
      $("#tr-steps").querySelectorAll("[data-st]").forEach((b) => b.addEventListener("click", () => {
        stopTracerPlay();
        $("#tr-play").textContent = "▶ 自动播放";
        stepIdx = Number(b.dataset.st);
        draw();
      }));

      const st = sc.steps[stepIdx];
      const layers = DATA.systemLayers || [];
      const radar = layers.map((l) => `<span class="tracer-layer-badge${l.id === st.layerId ? " active" : ""}">${escapeHtml(l.short)}</span>`).join("");
      const chLabel = chapterMap.get(st.chapterId)?.label || st.chapterId;
      $("#tr-detail").innerHTML = `
        <div class="tracer-radar">${radar}</div>
        <h2 style="margin:0 0 12px;font-size:19px">${escapeHtml(st.id)} · ${escapeHtml(st.title)} <span class="meta-pill" style="margin-left:6px">${escapeHtml(st.phase)}</span></h2>
        <div class="lab-grid-4" style="margin-bottom:14px">
          <div class="kpi-card"><div class="kpi-label">张量 Shape / 数据格式</div><div class="kpi-value" style="font-size:14.5px">${escapeHtml(st.tensorShape)}</div><div class="kpi-sub">${escapeHtml(st.dtype)}</div></div>
          <div class="kpi-card"><div class="kpi-label">显存 / 通信流量</div><div class="kpi-value" style="font-size:14.5px">${escapeHtml(st.memoryIo)}</div><div class="kpi-sub">统一 128K 标本账本</div></div>
          <div class="kpi-card"><div class="kpi-label">耗时占比 / 瓶颈</div><div class="kpi-value" style="font-size:14.5px">${escapeHtml(st.latencyShare)}</div><div class="kpi-sub">官方 Pareto + 量级推导</div></div>
          <div class="kpi-card"><div class="kpi-label">执行硬件单元</div><div class="kpi-value" style="font-size:14.5px">${escapeHtml(st.hardwareUnit)}</div><div class="kpi-sub">${escapeHtml(st.sourceRepo)}</div></div>
        </div>
        <div class="lab-grid-2">
          <div class="kpi-card"><div class="kpi-label" style="color:var(--ev-c);font-weight:700">微观执行细节（Micro）</div><p style="margin:6px 0 0;font-size:13px">${escapeHtml(st.microDetail)}</p></div>
          <div class="kpi-card"><div class="kpi-label" style="color:var(--ev-a);font-weight:700">在整体系统中的作用（Macro）</div><p style="margin:6px 0 0;font-size:13px">${escapeHtml(st.macroRole)}</p></div>
        </div>
        <div class="tracer-footer">
          <button type="button" class="btn-primary" id="tr-go-ch">深入精读：${escapeHtml(chLabel)} →</button>
          ${st.sourceUrl ? `<a class="btn-sm ext-link" href="${escapeHtml(st.sourceUrl)}" target="_blank" rel="noopener">查看真实源码：${escapeHtml(st.sourceRepo)}/${escapeHtml(st.sourcePath)}</a>` : ""}
          <button type="button" class="btn-sm" id="tr-go-00b" style="margin-left:auto">查看 00B 全栈瀑布总账</button>
        </div>
      `;
      $("#tr-go-ch")?.addEventListener("click", () => navigateToChapter(st.chapterId));
      $("#tr-go-00b")?.addEventListener("click", () => navigateToChapter("00B_全栈因果地图与单请求解剖标本"));
      $("#tr-prev").disabled = stepIdx === 0;
      $("#tr-next").disabled = stepIdx >= sc.steps.length - 1;
    }

    root.querySelectorAll("[data-sc]").forEach((b) => b.addEventListener("click", () => {
      stopTracerPlay();
      $("#tr-play").textContent = "▶ 自动播放";
      scenarioKey = b.dataset.sc;
      stepIdx = 0;
      draw();
    }));
    $("#tr-prev").addEventListener("click", () => { if (stepIdx > 0) { stepIdx--; draw(); } });
    $("#tr-next").addEventListener("click", () => {
      const len = traces[scenarioKey]?.steps?.length || 0;
      if (stepIdx < len - 1) { stepIdx++; draw(); }
    });
    $("#tr-reset").addEventListener("click", () => {
      stopTracerPlay();
      $("#tr-play").textContent = "▶ 自动播放";
      stepIdx = 0;
      draw();
    });
    $("#tr-play").addEventListener("click", () => {
      if (tracerTimer) {
        stopTracerPlay();
        $("#tr-play").textContent = "▶ 自动播放";
        return;
      }
      $("#tr-play").textContent = "⏸ 暂停";
      tracerTimer = setInterval(() => {
        const len = traces[scenarioKey]?.steps?.length || 1;
        stepIdx = (stepIdx + 1) % len;
        draw();
      }, 2400);
    });
    draw();
  }

  // ---------- Lab 6: Causal DAG & What-If Simulator ----------
  function renderLabWhatIf(root) {
    const SWITCHES = [
      { id: "ced", label: "启用 CED 20+20 Prefill 截断", def: true, desc: "关闭 → Prefill 全量穿透 40L（激活 8B→16B，TTFT 近乎 2×）", ch: "02_CED与Attention", chain: "C1", ripple: "L20–L39 被迫处理全部 Prompt token，Prefill 算力与 TTFT 飙升约 2×，打破 8B/16B 非对称设计。" },
      { id: "csa2_reuse", label: "启用 CSA2 跨层 KV 复用", def: true, desc: "关闭 → 40 层各自存独立 Global KV（槽位 2.5→40，~16× 膨胀）", ch: "02_CED与Attention", chain: "C1", ripple: "Global KV 暴涨至 16×，3FS 集群容量与 HBM 并发上限彻底击穿。" },
      { id: "fp4_kv", label: "启用 FP4 E2M1 Main KV Cache", def: true, desc: "关闭 → 回退 FP8 Main KV（288B→576B，890→1,610 B/tok）", ch: "06_FlashMLA源码", chain: "C1", ripple: "FlashMLA 需切回 FP8 反量化路径，Global KV 与 3FS 读写流量同比增 +80.9%。" },
      { id: "swa_replay", label: "启用 SWA Bounded Replay", def: true, desc: "关闭 → 全量 40L SWA 持久化落盘 3FS（1.35 MiB→2.58 GiB/seq）", ch: "12_KVCache与存储系统", chain: "C2", ripple: "SSD 写入从 0 B 飙升至每请求 2.58 GiB (128K)，3FS 写带宽与盘寿瞬间耗尽。" },
      { id: "engram_dram", label: "Engram 183.11 GiB 驻留 CPU DRAM", def: true, desc: "关闭 → 迁入 GPU HBM（EP4 每卡 +45.78 GiB，EP64 每卡 +2.86 GiB）", ch: "04_Engram与mHC", chain: "C3", ripple: "相当于误开 DEEPINFER_ENGRAM_FORCE_GPU_STORAGE；EP4 单卡权重逼近/突破 180 GB HBM OOM。" },
      { id: "dspark", label: "启用 DSpark 3L 投机解码 (τ≈3.25)", def: true, desc: "关闭 → 单步仅产 1 token，Decode 吞吐下跌 ~55%–65% [D]", ch: "05_DSpark推测解码", chain: "C7", ripple: "失去 Markov 草稿头与变长校验，每步 14.27 GB 权重带宽只换 1 token，TPOT 恶化 2×+。" },
      { id: "wide_ep", label: "启用 Wide-EP64 (而非 EP8/TP)", def: true, desc: "关闭 → 退回 EP8 基线（官方消融：B=64 -19.5%，B=8 -27.9% [B]）", ch: "08_DeepEP源码", chain: "C6", ripple: "单卡路由权重从 4.20 GiB 涨至 33.62 GiB，Decode 低批算力/带宽严重受限。" },
      { id: "batch_inv", label: "开启 DEEPINFER_BATCH_INVARIANT=1", def: false, desc: "开启 → 强互斥禁用 MTP_VARLEN，吞吐约 -10% [D]，换取 RL 确定性", ch: "11_DeepInfer推理引擎", chain: "C9", ripple: "5 处核路径强制固定归约序并禁用变长 MTP，适合异步 RL Rollout 与回归测试。" },
    ];
    const state = {};
    SWITCHES.forEach((sw) => { state[sw.id] = sw.def; });

    root.innerHTML = `
      <div class="lab-header">
        <h1>Lab 6 · 因果约束图谱 &amp; 反事实沙盘（What-If Simulator）</h1>
        <p>拨动 DeepSeek-V4.1-Flash 的 <strong>8 个核心架构开关</strong>，实时计算对 <code>Global KV</code>、<code>3FS 持久化</code>、<code>单卡 HBM</code>、<code>Prefill/Decode 相对吞吐</code> 与 <code>RL 确定性</code> 的跨层连锁雪崩（对齐第 00B / 02 / 04 / 12 / 15 章公式）。</p>
      </div>
      <div class="lab-card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:8px;flex-wrap:wrap">
          <h3 style="margin:0">架构开关矩阵（默认 = V4.1-Flash 生产基线）</h3>
          <button type="button" class="btn-sm" id="wi-reset">⟲ 恢复全部基线</button>
        </div>
        <div class="whatif-grid" id="wi-switches"></div>
      </div>
      <div class="lab-grid-4" id="wi-kpis" style="margin-bottom:16px"></div>
      <div class="lab-card">
        <h3 style="margin-top:0">连锁冲击分析（受波及的底层模块与章节）</h3>
        <div id="wi-ripples"></div>
      </div>
      <div class="lab-card">
        <h3 style="margin-top:0">全栈十条因果传导链速查表（C1–C10）</h3>
        <div class="table-scroll">
          <table>
            <thead><tr><th>链号</th><th>顶层约束 → 底层实现</th><th>破坏后果</th><th>关联章节</th></tr></thead>
            <tbody id="wi-chains"></tbody>
          </table>
        </div>
      </div>
    `;

    function compute() {
      // Base: Global KV 890 B/tok (2.5 * (288+68))
      const mainKvBytes = state.fp4_kv ? 288 : 576;
      const idxBytes = 68;
      const slotsPerTok = state.csa2_reuse ? 2.5 : 40.0;
      const kvBpt = slotsPerTok * (mainKvBytes + idxBytes);
      const ctx = 131072;
      const kvBatchGiB = (kvBpt * ctx * 64) / 1024 ** 3;
      const swaPersistMiB = state.swa_replay ? (1415040 / 1024 ** 2) : (40 * 528 * ctx / 1024 ** 2);
      const persistPerReqMiB = (kvBpt * ctx) / 1024 ** 2 + (state.swa_replay ? 0 : swaPersistMiB);
      const routedEp64 = state.wide_ep ? (268.95 / 64) : (268.95 / 8);
      const engramEp64 = state.engram_dram ? 0 : (183.11 / 64);
      const engramEp4 = state.engram_dram ? 0 : (183.11 / 4);
      const hbmEp64 = routedEp64 + 15.0 + (5.72 / 64) + engramEp64 + (kvBatchGiB / 64);
      const hbmEp4 = (268.95 / 4) + 15.0 + (5.72 / 4) + engramEp4 + ((kvBpt * ctx) / 1024 ** 3);
      const prefillMult = state.ced ? 1.0 : 0.52;
      const decodeMult = (state.dspark ? 1.0 : 0.38) * (state.wide_ep ? 1.0 : 0.805) * (state.batch_inv ? 0.90 : 1.0) * (state.fp4_kv ? 1.0 : 0.86) * (state.csa2_reuse ? 1.0 : 0.45);
      const baseKvBatch = (890 * ctx * 64) / 1024 ** 3;
      const basePersist = (890 * ctx) / 1024 ** 2;
      return { kvBpt, kvBatchGiB, swaPersistMiB, persistPerReqMiB, hbmEp64, hbmEp4, prefillMult, decodeMult, baseKvBatch, basePersist };
    }

    function draw() {
      const m = compute();
      const swBox = $("#wi-switches");
      swBox.innerHTML = SWITCHES.map((sw) => {
        const changed = state[sw.id] !== sw.def;
        return `
          <label class="whatif-item${changed ? " changed" : ""}">
            <input type="checkbox" class="whatif-switch" data-sw="${sw.id}" ${state[sw.id] ? "checked" : ""} />
            <div>
              <div class="whatif-title">${escapeHtml(sw.label)}${changed ? `<span class="delta-tag warn">已偏离基线</span>` : ""}</div>
              <div class="whatif-desc">${escapeHtml(sw.desc)}</div>
            </div>
          </label>
        `;
      }).join("");
      swBox.querySelectorAll("[data-sw]").forEach((inp) => {
        inp.addEventListener("change", () => {
          state[inp.dataset.sw] = inp.checked;
          draw();
        });
      });

      const kvRatio = m.kvBpt / 890;
      const pRatio = m.persistPerReqMiB / m.basePersist;
      $("#wi-kpis").innerHTML = `
        <div class="kpi-card"><div class="kpi-label">Global KV / token</div><div class="kpi-value">${m.kvBpt.toFixed(0)} B${kvRatio > 1.01 ? `<span class="delta-tag warn">${kvRatio.toFixed(1)}×</span>` : `<span class="delta-tag ok">基线</span>`}</div><div class="kpi-sub">128K×B64 合计 ${m.kvBatchGiB.toFixed(1)} GiB (基线 ${m.baseKvBatch.toFixed(1)})</div></div>
        <div class="kpi-card"><div class="kpi-label">3FS 单请求落盘 (128K)</div><div class="kpi-value">${m.persistPerReqMiB >= 1024 ? (m.persistPerReqMiB / 1024).toFixed(2) + " GiB" : m.persistPerReqMiB.toFixed(1) + " MiB"}${pRatio > 1.05 ? `<span class="delta-tag warn">${pRatio.toFixed(1)}×</span>` : `<span class="delta-tag ok">SWA=0</span>`}</div><div class="kpi-sub">${state.swa_replay ? "Enc SWA 仅 1.35 MiB DRAM" : "含 2.58 GiB 全量 40L SWA!"}</div></div>
        <div class="kpi-card"><div class="kpi-label">单卡粗估 HBM (EP64 / EP4)</div><div class="kpi-value" style="font-size:16.5px">${m.hbmEp64.toFixed(1)} / ${m.hbmEp4.toFixed(1)} GiB</div><div class="kpi-sub">${m.hbmEp4 > 140 ? "⚠ EP4 逼近/超出 B200 180GB 余量" : "静态权重+KV 粗估"}</div></div>
        <div class="kpi-card"><div class="kpi-label">相对吞吐倍数 (P / D)</div><div class="kpi-value" style="font-size:16.5px">${m.prefillMult.toFixed(2)}× / ${m.decodeMult.toFixed(2)}×</div><div class="kpi-sub">RL 批不变性：${state.batch_inv ? "✓ 已开启 (禁用变长 MTP)" : "默认吞吐模式"}</div></div>
      `;

      const changedSw = SWITCHES.filter((sw) => state[sw.id] !== sw.def);
      const rip = $("#wi-ripples");
      if (!changedSw.length) {
        rip.innerHTML = `<div style="color:var(--ok);font-size:13px">✓ 当前处于 DeepSeek-V4.1-Flash 生产最优基线。试着关闭任意开关（如取消 <strong>FP4 Main KV</strong> 或 <strong>Engram 放 CPU DRAM</strong>）观察跨层雪崩。</div>`;
      } else {
        rip.innerHTML = changedSw.map((sw) => `
          <div class="ripple-card">
            <strong>[${escapeHtml(sw.chain)}] ${escapeHtml(sw.label)} → ${state[sw.id] ? "已开启" : "已关闭"}：</strong>
            ${escapeHtml(sw.ripple)}
            <a href="#ch:${encodeURIComponent(sw.ch)}" data-wi-go="${escapeHtml(sw.ch)}" style="margin-left:8px">直达章节 →</a>
          </div>
        `).join("");
        rip.querySelectorAll("[data-wi-go]").forEach((a) => a.addEventListener("click", (ev) => {
          ev.preventDefault();
          navigateToChapter(a.dataset.wiGo);
        }));
      }

      const chains = DATA.causalChains || [];
      $("#wi-chains").innerHTML = chains.map((c) => `
        <tr class="chain-row${focusedChainId === c.id ? " highlight" : ""}">
          <td><code>${escapeHtml(c.id)}</code></td>
          <td><strong>${escapeHtml(c.title)}</strong><div style="font-size:11.5px;color:var(--text-muted)">${escapeHtml(c.modelMechanism)} → ${escapeHtml(c.kernelPtx)}</div></td>
          <td style="font-size:12px">${escapeHtml(c.rippleFailure)}</td>
          <td>${(c.chapters || []).map((cid) => `<a href="#ch:${encodeURIComponent(cid)}" data-wc-go="${escapeHtml(cid)}" style="margin-right:6px;white-space:nowrap">${escapeHtml(cid.split("_")[0])}</a>`).join("")}</td>
        </tr>
      `).join("");
      $("#wi-chains").querySelectorAll("[data-wc-go]").forEach((a) => a.addEventListener("click", (ev) => {
        ev.preventDefault();
        navigateToChapter(a.dataset.wcGo);
      }));
    }

    $("#wi-reset").addEventListener("click", () => {
      SWITCHES.forEach((sw) => { state[sw.id] = sw.def; });
      focusedChainId = null;
      draw();
    });
    draw();
  }

  function handleRouteFromHash() {
    const h = location.hash.slice(1);
    if (h.startsWith("lab:")) {
      openLab(h.slice(4), false);
    } else if (h.startsWith("ch:")) {
      const raw = h.slice(3);
      const atIdx = raw.indexOf("@");
      const cid = decodeURIComponent(atIdx >= 0 ? raw.slice(0, atIdx) : raw);
      const secId = atIdx >= 0 ? raw.slice(atIdx + 1) : null;
      navigateToChapter(chapterMap.has(cid) ? cid : DATA.chapters[0].id, false, secId);
    } else {
      navigateToChapter(DATA.chapters[0].id, false);
    }
  }

  // ---------- Init ----------
  function init() {
    applyTheme(localStorage.getItem(STORAGE_THEME) || "dark");
    renderSidebar();
    wireLightbox();

    $("#btn-theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      if (activeView.type === "chapter") navigateToChapter(activeView.id, false);
    });
    $("#btn-sidebar-toggle").addEventListener("click", toggleSidebar);
    $("#btn-minimap-toggle")?.addEventListener("click", () => {
      minimapCollapsed = !minimapCollapsed;
      localStorage.setItem(STORAGE_MINIMAP, minimapCollapsed ? "1" : "0");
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
    $("#sidebar-backdrop")?.addEventListener("click", closeMobileSidebar);
    $("#btn-back-top")?.addEventListener("click", () => {
      $("#main-pane")?.scrollTo({ top: 0, behavior: "smooth" });
    });
    $("#main-pane")?.addEventListener("scroll", () => {
      hideGlossaryPopover();
      if (scrollRafPending) return;
      scrollRafPending = true;
      requestAnimationFrame(() => {
        scrollRafPending = false;
        updateScrollState();
      });
    }, { passive: true });
    $("#brand-home").addEventListener("click", () => navigateToChapter(DATA.chapters[0].id));
    $$(".nav-lab-btn").forEach((b) => b.addEventListener("click", () => openLab(b.dataset.lab)));

    // Evidence chips
    $$(".ev-chip").forEach((c) => {
      c.addEventListener("click", () => {
        const k = c.dataset.ev;
        if (activeEv.has(k)) activeEv.delete(k);
        else activeEv.add(k);
        c.classList.toggle("active", activeEv.has(k));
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

    window.addEventListener("keydown", (e) => {
      const tag = (document.activeElement?.tagName || "").toUpperCase();
      const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || document.activeElement?.isContentEditable;
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        openSearch();
      } else if (e.key === "Escape") {
        closeSearch();
        hideGlossaryPopover();
        $("#lightbox-modal").classList.add("hidden");
        closeMobileSidebar();
      } else if (!inInput && !e.metaKey && !e.ctrlKey && !e.altKey && e.key === "/") {
        e.preventDefault();
        openSearch();
      } else if (!inInput && !e.metaKey && !e.ctrlKey && !e.altKey && e.key === "[") {
        e.preventDefault();
        toggleSidebar();
      } else if (!inInput && e.altKey && (e.key === "ArrowLeft" || e.key === "ArrowRight") && activeView.type === "chapter") {
        const idx = DATA.chapters.findIndex((c) => c.id === activeView.id);
        const target = e.key === "ArrowLeft" ? DATA.chapters[idx - 1] : DATA.chapters[idx + 1];
        if (target) {
          e.preventDefault();
          navigateToChapter(target.id);
        }
      }
    });

    window.addEventListener("hashchange", handleRouteFromHash);
    let refitTimer = null;
    window.addEventListener("resize", () => {
      if (!isMobileViewport()) closeMobileSidebar();
      clearTimeout(refitTimer);
      refitTimer = setTimeout(refitAllMermaid, 150);
    });

    handleRouteFromHash();
  }

  init();
})();
