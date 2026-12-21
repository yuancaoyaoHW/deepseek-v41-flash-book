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
  const LAB_TITLES = {
    layers: "Lab 1 · 40+3 层架构解剖器",
    kvcalc: "Lab 2 · KV / 显存预算计算器",
    roofline: "Lab 3 · Roofline & P:D 配比",
    envptx: "Lab 4 · 环境变量 & PTX 速查",
  };
  const chapterMap = new Map(DATA.chapters.map((c) => [c.id, c]));
  const filenameToId = new Map(DATA.chapters.map((c) => [c.filename, c.id]));

  let readSet = new Set(JSON.parse(localStorage.getItem(STORAGE_READ) || "[]"));
  let activeView = { type: "chapter", id: DATA.chapters[0]?.id };
  let activeEv = new Set(["A", "B", "C", "D", "U"]);
  let dimUnmatchedEv = false;
  let lbState = { scale: 1, tx: 0, ty: 0, w: 0, h: 0, svgText: "" };
  let renderSeq = 0;
  let toastTimer = null;
  let scrollRafPending = false;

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
      const isAsciiBox = /[┌└│├┼═]/.test(text) || /\+-{3,}\+/.test(text);
      const lineCount = text.split("\n").length;
      const isLong = lineCount > 45 && !isAsciiBox;
      let highlighted = escapeHtml(text);
      if (window.hljs && lang && hljs.getLanguage(lang)) {
        try {
          highlighted = hljs.highlight(text, { language: lang }).value;
        } catch (_) {}
      } else if (window.hljs && !isAsciiBox && !lang) {
        // leave plain
      }
      const cls = `code-card${isAsciiBox ? " ascii-box" : ""}${isLong ? " collapsed" : ""}`;
      const langBadge = lang || (isAsciiBox ? "layout" : "text");
      const rawEncoded = encodeURIComponent(text);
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

    // Render Mermaid diagrams
    if (window.mermaid && mermaidSources.length > 0) {
      const seq = renderSeq;
      for (const item of mermaidSources) {
        if (seq !== renderSeq) return;
        const el = document.getElementById(item.id);
        if (!el) continue;
        try {
          const renderId = `svg-${item.id}-${Date.now()}`;
          const { svg } = await mermaid.render(renderId, item.src);
          if (seq !== renderSeq) return;
          el.innerHTML = svg;
          el.dataset.svg = svg;
          fitMermaid(el);
        } catch (err) {
          el.innerHTML = `<div class="mermaid-error">Mermaid 渲染失败:\n${escapeHtml(String(err))}\n\n${escapeHtml(item.src)}</div>`;
        }
      }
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

  async function navigateToChapter(cid, pushHash = true, sectionId = null) {
    const ch = chapterMap.get(cid);
    if (!ch) return;
    activeView = { type: "chapter", id: cid };
    document.title = `${ch.label} · ${BASE_TITLE}`;
    closeMobileSidebar();
    if (pushHash) {
      const nextHash = `ch:${encodeURIComponent(cid)}${sectionId ? `@${sectionId}` : ""}`;
      if (location.hash.slice(1) !== nextHash) location.hash = nextHash;
    }
    updateActiveNav();
    $("#lab-view").classList.add("hidden");
    $("#chapter-view").classList.remove("hidden");
    $("#right-rail").style.visibility = "visible";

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
      if (targetEl) targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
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

  // ---------- Search Modal ----------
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
      $("#search-stats").textContent = `全栈索引：${DATA.chapters.length} 章 · ${DATA.environVars.length} 个 DEEPINFER_* 变量 · ${DATA.symbolCatalog.length} 个 PTX/核心符号`;
      res.innerHTML = `<div class="search-hit" data-lab-go="envptx"><div class="search-hit-title">⌘ 打开「环境变量 &amp; PTX 速查工作台」</div><div class="search-hit-sub">浏览全部 ${DATA.environVars.length} 个 DEEPINFER_* 配置与 ${DATA.symbolCatalog.length} 个 Kernel/PTX 符号</div></div>`;
      res.querySelector("[data-lab-go]")?.addEventListener("click", () => { closeSearch(); openLab("envptx"); });
      return;
    }
    const hits = [];
    // Search env vars first
    DATA.environVars.forEach((ev) => {
      if (ev.name.toLowerCase().includes(q) || (ev.doc || "").toLowerCase().includes(q)) {
        hits.push({ kind: "env", title: ev.name, sub: `环境变量 [${ev.category}] · 默认 ${ev.default}`, snip: ev.doc, ch: ev.chapters[0], url: ev.url });
      }
    });
    // Search chapters
    DATA.searchIndex.forEach((idx) => {
      const hay = (idx.title + " " + idx.headings + " " + idx.symbols + " " + idx.body).toLowerCase();
      const pos = hay.indexOf(q);
      if (pos >= 0) {
        const bodyPos = idx.body.toLowerCase().indexOf(q);
        const snip = bodyPos >= 0 ? idx.body.slice(Math.max(0, bodyPos - 50), bodyPos + 120) : idx.headings.slice(0, 140);
        const score = (idx.title.toLowerCase().includes(q) ? 10 : 0) + (idx.symbols.toLowerCase().includes(q) ? 6 : 0) + (idx.headings.toLowerCase().includes(q) ? 4 : 0);
        hits.push({ kind: "ch", score, title: `${idx.label} — ${idx.title}`, sub: idx.partTitle, snip, ch: idx.id });
      }
    });
    hits.sort((a, b) => (b.score || 8) - (a.score || 8));
    $("#search-stats").textContent = `找到 ${hits.length} 条匹配（显示前 30 条）`;
    res.innerHTML = hits.slice(0, 30).map((h, i) => `
      <div class="search-hit" data-idx="${i}">
        <div class="search-hit-title">${escapeHtml(h.title)}</div>
        <div class="search-hit-sub">${escapeHtml(h.sub)}</div>
        <div class="search-hit-snip">${escapeHtml(h.snip || "")}</div>
      </div>
    `).join("") || `<div style="padding:18px;color:var(--text-muted)">未找到匹配结果</div>`;
    res.querySelectorAll(".search-hit").forEach((el) => {
      el.addEventListener("click", () => {
        const h = hits[Number(el.dataset.idx)];
        closeSearch();
        if (h.ch) navigateToChapter(h.ch);
        else if (h.url) window.open(h.url, "_blank");
      });
    });
  }

  // ---------- 4 Interactive AI Infra Labs ----------
  function openLab(labId, pushHash = true) {
    activeView = { type: "lab", id: labId };
    document.title = `${LAB_TITLES[labId] || labId} · ${BASE_TITLE}`;
    closeMobileSidebar();
    if (pushHash) {
      const nextHash = `lab:${labId}`;
      if (location.hash.slice(1) !== nextHash) location.hash = nextHash;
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
    $("#sidebar-backdrop")?.addEventListener("click", closeMobileSidebar);
    $("#btn-back-top")?.addEventListener("click", () => {
      $("#main-pane")?.scrollTo({ top: 0, behavior: "smooth" });
    });
    $("#main-pane")?.addEventListener("scroll", () => {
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
