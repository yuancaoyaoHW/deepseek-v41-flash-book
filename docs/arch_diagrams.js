/* DeepSeek-V4.1-Flash Precision Interactive Architecture Blueprints
 * 100% offline, zero external deps, pure CSS-variable dark/light theming.
 * Exposes window.DEEPSEEK_ARCH_DIAGRAMS = { has, meta, mount, mountAll }.
 */
(function () {
  "use strict";

  const esc = (s) =>
    String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  // Shared SVG helper primitives (all IDs prefixed with diagram id)
  function defsBlock(id) {
    const mk = (sfx, color) =>
      `<marker id="${id}-arr-${sfx}" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">` +
      `<path d="M 1 1.4 L 8.8 5 L 1 8.6 z" fill="${color}"/></marker>`;
    return `<defs>
      ${mk("n", "var(--text-muted)")}
      ${mk("a", "var(--ev-a)")}
      ${mk("b", "var(--ev-b)")}
      ${mk("c", "var(--ev-c)")}
      ${mk("d", "var(--ev-d)")}
      ${mk("r", "var(--danger)")}
      ${mk("ac", "var(--accent)")}
      <pattern id="${id}-hatch" width="8" height="8" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">
        <line x1="0" y1="0" x2="0" y2="8" stroke="var(--text-dim)" stroke-width="1.4" stroke-opacity="0.34"/>
      </pattern>
      <pattern id="${id}-hatch-r" width="8" height="8" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">
        <line x1="0" y1="0" x2="0" y2="8" stroke="var(--danger)" stroke-width="1.4" stroke-opacity="0.28"/>
      </pattern>
    </defs>`;
  }

  function svgOpen(id, w, h, label) {
    return `<svg class="arch-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(label)}">
      ${defsBlock(id)}
      <rect x="0.5" y="0.5" width="${w - 1}" height="${h - 1}" rx="10" fill="var(--bg-code)" stroke="var(--border-soft)"/>`;
  }

  function box(x, y, w, h, opts = {}) {
    const {
      fill = "var(--bg-panel)",
      stroke = "var(--border)",
      sw = 1.2,
      rx = 7,
      dash = "",
      opacity = 1,
    } = opts;
    return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"${dash ? ` stroke-dasharray="${dash}"` : ""}${opacity !== 1 ? ` opacity="${opacity}"` : ""}/>`;
  }

  function txt(x, y, text, opts = {}) {
    const {
      size = 11.5,
      weight = 400,
      fill = "var(--text)",
      anchor = "start",
      mono = false,
      opacity = 1,
    } = opts;
    const fam = mono ? "var(--font-mono)" : "var(--font-sans)";
    return `<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${fill}" text-anchor="${anchor}" style="font-family:${fam}"${opacity !== 1 ? ` opacity="${opacity}"` : ""}>${text}</text>`;
  }

  function line(x1, y1, x2, y2, opts = {}) {
    const {
      stroke = "var(--text-muted)",
      sw = 1.4,
      dash = "",
      arrow = "",
      arrowStart = "",
      opacity = 1,
    } = opts;
    return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${sw}"${dash ? ` stroke-dasharray="${dash}"` : ""}${arrow ? ` marker-end="url(#${arrow})"` : ""}${arrowStart ? ` marker-start="url(#${arrowStart})"` : ""}${opacity !== 1 ? ` opacity="${opacity}"` : ""}/>`;
  }

  function path(d, opts = {}) {
    const {
      stroke = "var(--text-muted)",
      fill = "none",
      sw = 1.4,
      dash = "",
      arrow = "",
      opacity = 1,
    } = opts;
    return `<path d="${d}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" stroke-linejoin="round" stroke-linecap="round"${dash ? ` stroke-dasharray="${dash}"` : ""}${arrow ? ` marker-end="url(#${arrow})"` : ""}${opacity !== 1 ? ` opacity="${opacity}"` : ""}/>`;
  }

  function pill(x, y, w, h, label, opts = {}) {
    const {
      fill = "var(--accent-bg)",
      stroke = "var(--accent)",
      color = "var(--accent)",
      size = 10,
      mono = true,
    } = opts;
    return (
      `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${h / 2}" fill="${fill}" stroke="${stroke}" stroke-width="1"/>` +
      txt(x + w / 2, y + h / 2 + size * 0.36, label, { size, weight: 700, fill: color, anchor: "middle", mono })
    );
  }

  // Generic stateful blueprint renderer with tabs + SVG host + takeaway strip
  function createInteractiveBlueprint(host, def, id) {
    let activeTab = def.tabs[0].id;
    host.innerHTML = `
      ${def.tabs.length > 1
        ? `<div class="arch-tabs" role="tablist">${def.tabs
            .map(
              (t, i) =>
                `<button type="button" class="arch-tab${i === 0 ? " active" : ""}" data-arch-tab="${esc(t.id)}" role="tab">${esc(t.label)}</button>`
            )
            .join("")}</div>`
        : ""}
      <div class="arch-canvas"></div>
      <div class="arch-takeaway"></div>
    `;
    const canvas = host.querySelector(".arch-canvas");
    const takeaway = host.querySelector(".arch-takeaway");

    const draw = () => {
      const tab = def.tabs.find((t) => t.id === activeTab) || def.tabs[0];
      canvas.innerHTML = tab.render(id);
      takeaway.innerHTML = tab.takeaway;
      host.querySelectorAll("[data-arch-tab]").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.archTab === activeTab);
      });
    };

    host.querySelectorAll("[data-arch-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTab = btn.dataset.archTab;
        draw();
      });
    });
    draw();
  }

  // =========================================================================
  // 1. Ch 02 · 图 2 — CED 2D 时空截断与两处 SWA Bounded Replay
  // =========================================================================
  function renderCh02Ced(id, mode) {
    const H = 470;
    const isPrefill = mode === "prefill";
    const isDecode = mode === "decode";
    const isHit = mode === "hit";

    let s = svgOpen(id, 920, H, "CED 2D 时空截断与两处 SWA Bounded Replay");

    // Title
    const modeSub = isPrefill
      ? "新算 8,192 tok：L20 以上前 98.3% 直接截断跳过，Prefill 仅激活 ~8B"
      : isDecode
      ? "单步生成（含 nextn 验证窗）：垂直贯通全部 40+3 层，Decode 激活 ~16B"
      : "3FS 命中 122,880 tok 但 DRAM SWA 过期：仅回退重放末尾 128 tok 重建状态";
    s += txt(24, 30, "图 2 · CED 2D 时空执行矩阵（Layer × Token）与两处 SWA Bounded Replay", { size: 13.5, weight: 700 });
    s += txt(24, 49, modeSub, { size: 11, fill: "var(--text-muted)" });

    // Grid coordinates: token axis [110..668], layer axis y=[82..392]
    const gx = 110, gw = 556, rx = 688, rw = 208;
    // Right storage panel header
    s += box(rx, 66, rw, 336, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 8 });
    s += txt(rx + rw / 2, 86, "缓存去向与驻留层级", { size: 11.5, weight: 700, anchor: "middle", fill: "var(--text-muted)" });
    s += line(rx + 12, 95, rx + rw - 12, 95, { stroke: "var(--border-soft)", sw: 1 });

    // Layer axis labels (top to bottom: DSpark -> Dec -> L20 -> Enc -> SWA)
    const yDS = 76, hDS = 34;     // L40-L42
    const yDec = 120, hDec = 104; // L21-L39
    const yL20 = 232, hL20 = 28;  // L20 Full KV + Indexer K
    const yEnc = 282, hEnc = 82;  // L2-L19 (m=2)
    const ySwa = 370, hSwa = 32;  // L0-L1 Pure SWA

    s += txt(gx - 10, yDS + 15, "L40–L42", { size: 10.5, weight: 700, anchor: "end", mono: true, fill: "var(--ev-c)" });
    s += txt(gx - 10, yDS + 28, "DSpark (3L)", { size: 9.5, anchor: "end", fill: "var(--text-dim)" });
    s += txt(gx - 10, yDec + 46, "L21–L39", { size: 10.5, weight: 700, anchor: "end", mono: true, fill: "var(--ev-b)" });
    s += txt(gx - 10, yDec + 60, "Decoder (m=1)", { size: 9.5, anchor: "end", fill: "var(--text-dim)" });
    s += txt(gx - 10, yL20 + 18, "L20 投影", { size: 10.5, weight: 700, anchor: "end", fill: "var(--ev-a)" });
    s += txt(gx - 10, yEnc + 36, "L2–L19", { size: 10.5, weight: 700, anchor: "end", mono: true, fill: "var(--ev-b)" });
    s += txt(gx - 10, yEnc + 50, "Encoder (m=2)", { size: 9.5, anchor: "end", fill: "var(--text-dim)" });
    s += txt(gx - 10, ySwa + 20, "L0–L1 SWA", { size: 10.5, weight: 700, anchor: "end", mono: true, fill: "var(--ev-d)" });

    // Column splits depend on mode
    if (isPrefill) {
      const wSkip = 434; // ~98.3% visually compressed
      const wKeep = gw - wSkip - 6; // 140 tok replay tower
      const xKeep = gx + wSkip + 6;

      // DSpark (only at end)
      s += box(xKeep, yDS, wKeep, hDS, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.3 });
      s += txt(xKeep + wKeep / 2, yDS + 21, "草稿生成 (3L)", { size: 10.2, weight: 600, anchor: "middle", fill: "var(--ev-c)" });
      s += box(gx, yDS, wSkip, hDS, { fill: `url(#${id}-hatch)`, stroke: "var(--border-soft)", dash: "4 3" });
      s += txt(gx + wSkip / 2, yDS + 21, "不执行（仅首 Token 产生后启动）", { size: 10, anchor: "middle", fill: "var(--text-dim)" });

      // Decoder L21-L39: huge skipped cliff vs 140-tok replay tower
      s += box(gx, yDec, wSkip, hDec, { fill: `url(#${id}-hatch-r)`, stroke: "var(--danger)", dash: "5 3", sw: 1.2 });
      s += txt(gx + wSkip / 2, yDec + 38, "✂ YoCo 截断跳过：前 8,052 / 8,192 Token（98.29%）", { size: 12, weight: 700, anchor: "middle", fill: "var(--danger)" });
      s += txt(gx + wSkip / 2, yDec + 58, "零 Decoder Attn · 零 Decoder MoE · 仅靠 L20 产出全部 Global KV", { size: 10.5, anchor: "middle", fill: "var(--text-muted)" });
      s += pill(gx + wSkip / 2 - 96, yDec + 70, 192, 20, "省下 ~98.3% Decoder FLOPs", { fill: "var(--bg-panel)", stroke: "var(--danger)", color: "var(--danger)" });

      s += box(xKeep, yDec, wKeep, hDec, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 2 });
      s += txt(xKeep + wKeep / 2, yDec + 28, "末尾 140 tok", { size: 11, weight: 700, anchor: "middle", fill: "var(--ev-a)" });
      s += txt(xKeep + wKeep / 2, yDec + 45, "SWA Replay", { size: 10, anchor: "middle", fill: "var(--text)" });
      s += txt(xKeep + wKeep / 2, yDec + 63, "128 窗 + 12 回溯", { size: 9.5, anchor: "middle", fill: "var(--text-muted)", mono: true });
      s += txt(xKeep + wKeep / 2, yDec + 82, "→ LM Head", { size: 10.2, weight: 700, anchor: "middle", fill: "var(--ev-a)", mono: true });

      // L20 full-span KV & Indexer projection
      s += box(gx, yL20, gw, hL20, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.5 });
      s += txt(gx + gw / 2, yL20 + 18, "L20 全长投影（100% Token）：写入 m=1 Global Main KV (288B) + Indexer K (68B) = 356 B/tok", { size: 10.5, weight: 600, anchor: "middle", fill: "var(--ev-a)" });

      // Encoder L2-L19 + L0-L1
      s += box(gx, yEnc, gw, hEnc, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.5 });
      s += txt(gx + gw / 2, yEnc + 28, "Encoder 全长前向（m=2 压缩，Prefill 仅激活此半边 ≈ 8B 参数）", { size: 12, weight: 700, anchor: "middle", fill: "var(--text)" });
      s += txt(gx + gw / 2, yEnc + 49, "KV 源层：L2 / L8 / L14（3 × 0.5 槽/tok × 356B = 534 B/tok）· 其余 15 层 Reuse", { size: 10.3, anchor: "middle", fill: "var(--text-muted)", mono: true });
      s += txt(gx + gw / 2, yEnc + 68, "输出隐藏态 H₁₉（shared_hidden_bf16）同时喂给 L20 全长投影 与 末尾 140 tok Decoder", { size: 10, anchor: "middle", fill: "var(--ev-b)" });

      s += box(gx, ySwa, gw, hSwa, { fill: "var(--ev-d-bg)", stroke: "var(--ev-d)", sw: 1.2 });
      s += txt(gx + gw / 2, ySwa + 20, "Embedding + Engram(L1/L14 异步) + L0–L1 纯 SWA（W=128, FP8 528 B/tok）", { size: 10.4, anchor: "middle", fill: "var(--text)" });

      // Token ruler
      s += line(gx, 416, gx + gw, 416, { stroke: "var(--border)", sw: 1.4 });
      s += line(gx, 411, gx, 421, { stroke: "var(--border)", sw: 1.4 });
      s += line(xKeep, 411, xKeep, 421, { stroke: "var(--ev-a)", sw: 1.8 });
      s += line(gx + gw, 411, gx + gw, 421, { stroke: "var(--ev-a)", sw: 1.8 });
      s += txt(gx + 6, 434, "Token 0", { size: 10, mono: true, fill: "var(--text-dim)" });
      s += txt(gx + wSkip / 2, 434, "0 … N−141（仅走 Encoder + L20 投影）", { size: 10, anchor: "middle", fill: "var(--text-muted)" });
      s += txt(xKeep + wKeep / 2, 434, "N−140…N−1", { size: 10, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-a)" });

      // Arrows to storage panel
      s += line(gx + gw, yL20 + 14, rx, yL20 + 14, { stroke: "var(--ev-a)", sw: 1.5, arrow: `${id}-arr-a` });
      s += line(gx + gw, yEnc + 40, rx, yL20 + 22, { stroke: "var(--ev-a)", sw: 1.3, dash: "4 3", arrow: `${id}-arr-a` });
    } else if (isDecode) {
      const wHist = 456;
      const wCur = gw - wHist - 10;
      const xCur = gx + wHist + 10;

      // Historical KV cache regions (read-only)
      s += box(gx, yDec, wHist, hDec, { fill: "var(--bg-panel)", stroke: "var(--border)", dash: "4 3" });
      s += txt(gx + wHist / 2, yDec + 34, "Decoder 不保存历史 SWA（只保留本地 128-tok 环形窗）", { size: 10.6, anchor: "middle", fill: "var(--text-muted)" });
      s += txt(gx + wHist / 2, yDec + 56, "L24/28/32/36 在 L20 候选池 (16,384) 内重选 Top-512", { size: 10.3, anchor: "middle", fill: "var(--ev-b)" });
      s += txt(gx + wHist / 2, yDec + 76, "← 通过 FlashMLA 稀疏拉取历史 Global KV (Top-512)", { size: 10.2, anchor: "middle", fill: "var(--ev-a)" });

      s += box(gx, yL20, wHist, hL20, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.4 });
      s += txt(gx + wHist / 2, yL20 + 18, "已驻留 HBM 的 L20 Global KV (m=1, 356 B/tok) + 候选池 2048×8", { size: 10.2, weight: 600, anchor: "middle", fill: "var(--ev-a)" });

      s += box(gx, yEnc, wHist, hEnc, { fill: "var(--bg-panel)", stroke: "var(--ev-b)", dash: "4 3" });
      s += txt(gx + wHist / 2, yEnc + 34, "已驻留 HBM 的 Encoder L2/L8/L14 Global KV (m=2, 534 B/tok)", { size: 10.6, weight: 600, anchor: "middle", fill: "var(--ev-b)" });
      s += txt(gx + wHist / 2, yEnc + 56, "每生成 2 个新 token 触发 1 次 m=2 压缩写入（ca_state 缓冲）", { size: 10.2, anchor: "middle", fill: "var(--text-muted)" });

      s += box(gx, ySwa, wHist, hSwa, { fill: "var(--ev-d-bg)", stroke: "var(--ev-d)", dash: "4 3" });
      s += txt(gx + wHist / 2, ySwa + 20, "本地 128-tok SWA 环形槽位（StateBlock, 每步就地覆盖）", { size: 10.2, anchor: "middle", fill: "var(--ev-d)" });

      // Active Decode vertical tower spanning ALL 40+3 layers!
      s += box(xCur, yDS, wCur, hDS, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.8 });
      s += txt(xCur + wCur / 2, yDS + 21, "DSpark ×5", { size: 10.2, weight: 700, anchor: "middle", fill: "var(--ev-c)" });
      s += box(xCur, yDec, wCur, ySwa + hSwa - yDec, { fill: "var(--ev-b-bg)", stroke: "var(--accent)", sw: 2.2 });
      s += txt(xCur + wCur / 2, yDec + 42, "当前步", { size: 11.2, weight: 700, anchor: "middle", fill: "var(--accent)" });
      s += txt(xCur + wCur / 2, yDec + 60, "Decode", { size: 10.5, weight: 700, anchor: "middle", fill: "var(--text)", mono: true });
      s += txt(xCur + wCur / 2, yDec + 82, "全 40 层", { size: 10, anchor: "middle", fill: "var(--text-muted)" });
      s += txt(xCur + wCur / 2, yL20 + 18, "新 L20 KV", { size: 10, weight: 700, anchor: "middle", fill: "var(--ev-a)" });
      s += txt(xCur + wCur / 2, yEnc + 34, "激活", { size: 10.5, anchor: "middle", fill: "var(--text)" });
      s += txt(xCur + wCur / 2, yEnc + 54, "~16B", { size: 14, weight: 700, anchor: "middle", fill: "var(--accent)", mono: true });
      s += txt(xCur + wCur / 2, ySwa + 20, "nextn 验证", { size: 9.8, anchor: "middle", fill: "var(--ev-d)" });

      // Backward sparse arrows
      s += line(xCur, yDec + 50, gx + wHist - 6, yL20 + 14, { stroke: "var(--ev-a)", sw: 1.4, arrow: `${id}-arr-a` });
      s += line(xCur, yEnc + 40, gx + wHist - 6, yEnc + 40, { stroke: "var(--ev-b)", sw: 1.4, arrow: `${id}-arr-b` });

      s += txt(gx + wHist / 2, 434, "历史前缀：0 重算，仅按 Top-512 索引稀疏读取 HBM", { size: 10.2, anchor: "middle", fill: "var(--text-muted)" });
      s += txt(xCur + wCur / 2, 434, "Step t (1–5 tok)", { size: 10, weight: 700, anchor: "middle", mono: true, fill: "var(--accent)" });
    } else {
      // 3FS hit + SWA miss bounded replay
      const wZero = 250, wEncR = 110, wNew = 104, wDecR = 74;
      const xEncR = gx + wZero + 6, xNew = xEncR + wEncR + 6, xDecR = xNew + wNew + 6;

      // DSpark
      s += box(xDecR, yDS, wDecR, hDS, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.3 });
      s += txt(xDecR + wDecR / 2, yDS + 21, "DSpark", { size: 10, weight: 700, anchor: "middle", fill: "var(--ev-c)" });

      // Decoder skipped except last 140 tok
      s += box(gx, yDec, wZero + wEncR + wNew + 12, hDec, { fill: `url(#${id}-hatch)`, stroke: "var(--border-soft)", dash: "4 3" });
      s += txt(gx + (wZero + wEncR + wNew + 12) / 2, yDec + 46, "✂ Decoder 全跳过（0 FLOPs）", { size: 11.5, weight: 600, anchor: "middle", fill: "var(--text-dim)" });
      s += txt(gx + (wZero + wEncR + wNew + 12) / 2, yDec + 66, "仅凭 3FS 拉回 + 新算 L20 KV 即可服务全局 Attention", { size: 10, anchor: "middle", fill: "var(--text-muted)" });

      s += box(xDecR, yDec, wDecR, hDec, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 2 });
      s += txt(xDecR + wDecR / 2, yDec + 36, "Dec 重放", { size: 10.2, weight: 700, anchor: "middle", fill: "var(--ev-a)" });
      s += txt(xDecR + wDecR / 2, yDec + 54, "140 tok", { size: 10.2, anchor: "middle", mono: true, fill: "var(--text)" });
      s += txt(xDecR + wDecR / 2, yDec + 74, "不落盘", { size: 9.5, anchor: "middle", fill: "var(--text-muted)" });

      // L20
      s += box(gx, yL20, wZero + wEncR + 6, hL20, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.3 });
      s += txt(gx + (wZero + wEncR + 6) / 2, yL20 + 18, "3FS 命中：GDR 异步拉回 L20 Global KV (0 重算)", { size: 10, weight: 600, anchor: "middle", fill: "var(--ev-c)" });
      s += box(xNew, yL20, wNew + wDecR + 6, hL20, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.5 });
      s += txt(xNew + (wNew + wDecR + 6) / 2, yL20 + 18, "新算后缀 L20 KV", { size: 10, weight: 700, anchor: "middle", fill: "var(--ev-a)" });

      // Encoder row: 122,752 zero compute | 128-tok SWA replay | new suffix
      s += box(gx, yEnc, wZero, hEnc + hSwa + 6, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.3, opacity: 0.9 });
      s += txt(gx + wZero / 2, yEnc + 40, "3FS 命中前缀 122,752 tok", { size: 11.2, weight: 700, anchor: "middle", fill: "var(--ev-c)" });
      s += txt(gx + wZero / 2, yEnc + 60, "Enc Global KV 直接 GDR 换入", { size: 10, anchor: "middle", fill: "var(--text-muted)" });
      s += pill(gx + wZero / 2 - 58, yEnc + 74, 116, 20, "0 FLOPs 重算", { fill: "var(--bg-panel)", stroke: "var(--ev-c)", color: "var(--ev-c)" });

      s += box(xEncR, yEnc, wEncR, hEnc + hSwa + 6, { fill: "var(--ev-d-bg)", stroke: "var(--danger)", sw: 2 });
      s += txt(xEncR + wEncR / 2, yEnc + 34, "① Enc 重放", { size: 10.6, weight: 700, anchor: "middle", fill: "var(--danger)" });
      s += txt(xEncR + wEncR / 2, yEnc + 52, "回退 128 tok", { size: 10.5, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-d)" });
      s += txt(xEncR + wEncR / 2, yEnc + 72, "重建 L0–L19", { size: 9.6, anchor: "middle", fill: "var(--text-muted)" });
      s += txt(xEncR + wEncR / 2, yEnc + 88, "SWA 窗口", { size: 9.6, anchor: "middle", fill: "var(--text-muted)" });
      s += txt(xEncR + wEncR / 2, yEnc + 104, "(仅 0.1% 成本)", { size: 9.2, anchor: "middle", fill: "var(--ok)" });

      s += box(xNew, yEnc, wNew + wDecR + 6, hEnc + hSwa + 6, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.5 });
      s += txt(xNew + (wNew + wDecR + 6) / 2, yEnc + 44, "新后缀", { size: 11.2, weight: 700, anchor: "middle", fill: "var(--ev-b)" });
      s += txt(xNew + (wNew + wDecR + 6) / 2, yEnc + 64, "Enc 增量 Prefill", { size: 10, anchor: "middle", fill: "var(--text-muted)" });
      s += txt(xNew + (wNew + wDecR + 6) / 2, yEnc + 84, "写回新 Global KV", { size: 9.6, anchor: "middle", fill: "var(--ev-b)" });

      s += txt(gx + wZero / 2, 434, "0 … H−129 (跳过)", { size: 10, anchor: "middle", mono: true, fill: "var(--ev-c)" });
      s += txt(xEncR + wEncR / 2, 434, "H−128…H−1", { size: 10, weight: 700, anchor: "middle", mono: true, fill: "var(--danger)" });
      s += txt(xNew + (wNew + wDecR + 6) / 2, 434, "H … N−1", { size: 10, anchor: "middle", mono: true, fill: "var(--ev-b)" });
    }

    // Horizontal YoCo cliff line across L19/L20 boundary
    s += line(gx - 2, 270, gx + gw + 8, 270, { stroke: "var(--danger)", sw: 1.8, dash: "6 4" });
    s += pill(gx + 10, 260, 268, 20, "⚡ YoCo 悬崖线：H₁₉ → L20 唯一跨半区通道", { fill: "var(--bg-code)", stroke: "var(--danger)", color: "var(--danger)", size: 9.8, mono: false });

    // Storage destination cards (right rail)
    s += box(rx + 12, 110, rw - 24, 92, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.3 });
    s += txt(rx + 22, 130, "Global KV Cache", { size: 11.5, weight: 700, fill: "var(--ev-a)" });
    s += txt(rx + 22, 148, "890 B/tok (含 Indexer K)", { size: 10.2, mono: true, fill: "var(--text)" });
    s += txt(rx + 22, 166, "随 N 线性增长 · 跨请求复用", { size: 10, fill: "var(--text-muted)" });
    s += txt(rx + 22, 186, "→ GPU HBM + 3FS 10+2 EC", { size: 10, weight: 600, fill: "var(--ev-a)" });

    s += box(rx + 12, 214, rw - 24, 88, { fill: "var(--ev-d-bg)", stroke: "var(--ev-d)", sw: 1.3 });
    s += txt(rx + 22, 234, "Encoder SWA 状态", { size: 11.5, weight: 700, fill: "var(--ev-d)" });
    s += txt(rx + 22, 252, "134 tok/seq ≈ 1.35 MiB", { size: 10.2, mono: true, fill: "var(--text)" });
    s += txt(rx + 22, 270, "O(1) 定长 · 仅本机短期池", { size: 10, fill: "var(--text-muted)" });
    s += txt(rx + 22, 288, "→ Host DRAM（🚫 不落 3FS）", { size: 10, weight: 600, fill: "var(--ev-d)" });

    s += box(rx + 12, 314, rw - 24, 74, { fill: "var(--bg-code)", stroke: "var(--border)", dash: "4 3" });
    s += txt(rx + 22, 334, "Decoder SWA 状态", { size: 11.5, weight: 700, fill: "var(--text-muted)" });
    s += txt(rx + 22, 352, "L20–L39 + ca/ica_state", { size: 10, mono: true, fill: "var(--text-dim)" });
    s += txt(rx + 22, 372, "→ 仅 Decode 用，用完即弃", { size: 10, fill: "var(--text-dim)" });

    s += txt(24, 456, "注：KEEP_TOKENS ≥ window_size(128) + get_runtime_backtracking_tokens(max_nextn)；生产默认 KEEP_TOKENS=140。", { size: 10, fill: "var(--text-dim)", mono: true });
    s += "</svg>";
    return s;
  }

  // =========================================================================
  // 2. Ch 02 · 图 4 — CSA2 40 层复用脊柱 + Pre-RoPE 分叉 + 两级稀疏漏斗
  // =========================================================================
  function renderCh02Csa2(id, ctxMode) {
    const H = 486;
    const is1M = ctxMode === "1m";
    const totalCtx = is1M ? "1,048,576 tok (1M)" : "131,072 tok (128K)";
    const ratioTxt = is1M ? "缩减 64×" : "缩减 8×";
    const kvSize = is1M ? "933.2 MB" : "116.7 MB";
    const candRatio = is1M ? "1.56%" : "12.5%";
    const topRatio = is1M ? "0.049%" : "0.39%";

    let s = svgOpen(id, 920, H, "CSA2 40层复用拓扑、Pre-RoPE分叉与两级稀疏漏斗");
    s += txt(24, 30, "图 4 · CSA2 三大核心机制：40 层跨层复用脊柱 · Pre-RoPE 分叉双量化 · 两级稀疏漏斗", { size: 13.5, weight: 700 });
    s += txt(24, 49, `当前视角：${totalCtx} · Global KV 占 HBM ${kvSize} · L20 候选池把后 4 个 Reindex 层从 O(N) 降为 O(1)`, { size: 11, fill: "var(--text-muted)" });

    // LEFT COLUMN: 40-layer spine (x=24..372, y=68..452)
    s += box(24, 68, 352, 392, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 9 });
    s += txt(40, 90, "① 40 层复用脊柱（36 层零 KV · 30 层零 Indexer）", { size: 11.5, weight: 700, fill: "var(--text)" });

    const groups = [
      { y: 106, h: 36, lbl: "L0–L1 (2L)", tag: "Pure SWA", sub: "仅 128 窗 · 无 Global KV", color: "var(--ev-d)", bg: "var(--ev-d-bg)", m: "—" },
      { y: 150, h: 46, lbl: "L2 → L3–L7", tag: "Full + 5 Reuse", sub: "m=2 压缩 · 0.5 slot/tok (178 B/tok)", color: "var(--ev-a)", bg: "var(--ev-a-bg)", m: "m=2" },
      { y: 204, h: 46, lbl: "L8 → L9–L13", tag: "Full + 5 Reuse", sub: "m=2 压缩 · 0.5 slot/tok (178 B/tok)", color: "var(--ev-a)", bg: "var(--ev-a-bg)", m: "m=2" },
      { y: 258, h: 46, lbl: "L14 → L15–L19", tag: "Full + 5 Reuse", sub: "m=2 压缩 · 0.5 slot/tok (178 B/tok)", color: "var(--ev-a)", bg: "var(--ev-a-bg)", m: "m=2" },
      { y: 314, h: 40, lbl: "L20 (KV 源)", tag: "Full + 产候选池", sub: "m=1 无压缩 · 1.0 slot/tok (356 B/tok)", color: "var(--ev-a)", bg: "var(--ev-a-bg)", m: "m=1", bold: true },
      { y: 362, h: 52, lbl: "L24/28/32/36", tag: "4 Reindex + 15 Reuse", sub: "复用 L20 KV/IndexK · 仅在 16K 池重选 Top-512", color: "var(--ev-b)", bg: "var(--ev-b-bg)", m: "O(1)" },
    ];

    groups.forEach((g) => {
      s += box(40, g.y, 320, g.h, { fill: g.bg, stroke: g.color, sw: g.bold ? 2 : 1.2, rx: 6 });
      s += txt(52, g.y + 18, g.lbl, { size: 11, weight: 700, fill: g.color, mono: true });
      s += txt(166, g.y + 18, g.tag, { size: 10.6, weight: 700, fill: "var(--text)" });
      s += txt(52, g.y + (g.h > 42 ? 35 : 31), g.sub, { size: 9.7, fill: "var(--text-muted)", mono: true });
    });

    // Fan-out arrow from L20 down to L24/28/32/36
    s += path("M 358 334 L 368 334 L 368 388 L 360 388", { stroke: "var(--ev-a)", sw: 1.6, arrow: `${id}-arr-a` });
    // Mini ledger at bottom of spine
    s += box(40, 422, 320, 26, { fill: "var(--bg-code)", stroke: "var(--accent)", sw: 1.1, rx: 5 });
    s += txt(200, 439, "3×0.5 + 1×1.0 = 2.5 slot/tok × 356 B = 890 B/tok", { size: 10.1, weight: 700, anchor: "middle", mono: true, fill: "var(--accent)" });

    // RIGHT TOP: Pre-RoPE fork & dual quantization (x=392..896, y=68..228)
    s += box(392, 68, 504, 156, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 9 });
    s += txt(410, 90, "② 关键不变量：先分叉，后各自 RoPE + 差异化量化（绝不可倒置）", { size: 11.5, weight: 700, fill: "var(--text)" });

    s += box(410, 118, 128, 66, { fill: "var(--bg-code)", stroke: "var(--border-soft)", sw: 1.3 });
    s += txt(474, 142, "Compressor", { size: 11.2, weight: 700, anchor: "middle", mono: true });
    s += txt(474, 159, "512d Pre-RoPE", { size: 10, anchor: "middle", fill: "var(--ev-c)", mono: true });
    s += txt(474, 174, "latent 向量", { size: 9.8, anchor: "middle", fill: "var(--text-muted)" });

    // Upper branch: Main KV
    s += path("M 538 136 L 570 136 L 570 128 L 588 128", { stroke: "var(--ev-a)", sw: 1.6, arrow: `${id}-arr-a` });
    s += box(590, 104, 288, 48, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.3 });
    s += txt(604, 124, "Main KV · V41_FP4 (288 B / entry)", { size: 10.8, weight: 700, fill: "var(--ev-a)", mono: true });
    s += txt(604, 141, "448 NoPE + 64 RoPE · g=16 · 32×E4M3 SF", { size: 9.8, fill: "var(--text-muted)", mono: true });

    // Lower branch: Indexer K
    s += path("M 538 166 L 570 166 L 570 184 L 588 184", { stroke: "var(--ev-b)", sw: 1.6, arrow: `${id}-arr-b` });
    s += box(590, 160, 288, 48, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.3 });
    s += txt(604, 180, "Indexer K · FP4_INDEX (68 B / entry)", { size: 10.8, weight: 700, fill: "var(--ev-b)", mono: true });
    s += txt(604, 197, "128d + 独立 RoPE(pⱼ=j·m) · g=32 · 4×UE8M0", { size: 9.8, fill: "var(--text-muted)", mono: true });

    // Note pill
    s += txt(410, 214, "⚠ 必须从 Pre-RoPE latent 分叉：若已旋转再投影，Indexer Q·K 相对位置内积会被破坏。", { size: 9.8, fill: "var(--ev-d)" });

    // RIGHT BOTTOM: Two-stage sparse funnel (x=392..896, y=238..460)
    s += box(392, 238, 504, 222, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 9 });
    s += txt(410, 260, "③ 两级分层稀疏漏斗（L20 建池 → L24/28/32/36 池内重选）", { size: 11.5, weight: 700, fill: "var(--text)" });

    // Funnel trapezoids (cx = 560)
    const cx = 576;
    // Stage 1: full context
    s += path(`M ${cx - 160} 274 L ${cx + 160} 274 L ${cx + 114} 312 L ${cx - 114} 312 Z`, { fill: "var(--bg-code)", stroke: "var(--text-muted)", sw: 1.2 });
    s += txt(cx, 297, `全部历史位置 · ${totalCtx} · O(N)`, { size: 10.8, weight: 700, anchor: "middle", mono: true });

    // Stage 2: L20 candidate pool 2048x8
    s += path(`M ${cx - 114} 320 L ${cx + 114} 320 L ${cx + 68} 364 L ${cx - 68} 364 Z`, { fill: "var(--ev-d-bg)", stroke: "var(--ev-d)", sw: 1.6 });
    s += txt(cx, 339, "L20 候选池：2048 块 × 8 = 16,384", { size: 10.6, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-d)" });
    s += txt(cx, 355, `${ratioTxt}（占 ${candRatio}）`, { size: 9.8, anchor: "middle", fill: "var(--text-muted)" });

    // Tail block warning callout on right of pool
    s += line(cx + 92, 342, 718, 342, { stroke: "var(--danger)", sw: 1.3, arrow: `${id}-arr-r` });
    s += box(720, 314, 162, 56, { fill: "var(--bg-code)", stroke: "var(--danger)", sw: 1.2, rx: 6 });
    s += txt(730, 332, "⚠ 末块防丢尾不变量", { size: 9.8, weight: 700, fill: "var(--danger)" });
    s += txt(730, 347, "b = ⌊(clen−1)/8⌋ 强制保留", { size: 9.1, mono: true, fill: "var(--text-muted)" });
    s += txt(730, 361, "保护未满 8 的最新 token", { size: 9.1, fill: "var(--text-muted)" });

    // Stage 3: Top-512 selected by Reindex
    s += path(`M ${cx - 68} 372 L ${cx + 68} 372 L ${cx + 56} 412 L ${cx - 56} 412 Z`, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.6 });
    s += txt(cx, 389, "Top-512", { size: 11, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-b)" });
    s += txt(cx, 404, `Reindex O(1) · ${topRatio}`, { size: 9, anchor: "middle", fill: "var(--text-muted)" });

    // Plus Local SWA 128 -> FlashMLA
    s += txt(680, 396, "⊕", { size: 18, weight: 700, anchor: "middle", fill: "var(--accent)" });
    s += box(720, 378, 162, 34, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.2, rx: 6 });
    s += txt(801, 399, "Local SWA 128 (FP8)", { size: 10.2, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-c)" });

    // Final output bar
    s += line(cx, 410, cx, 424, { stroke: "var(--ev-a)", sw: 1.5, arrow: `${id}-arr-a` });
    s += path("M 801 412 L 801 436 L 758 436", { stroke: "var(--ev-c)", sw: 1.4, arrow: `${id}-arr-c` });
    s += box(426, 425, 330, 24, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.3, rx: 5 });
    s += txt(591, 441, "FlashMLA Sparse Attention → 最多读 512 全局 + 128 局部", { size: 10.1, weight: 700, anchor: "middle", fill: "var(--ev-a)" });

    s += "</svg>";
    return s;
  }

  // =========================================================================
  // 3. Ch 03 · 图 3 — MoE 双模态选权解耦、非对称精度与 EP64 重叠
  // =========================================================================
  function renderCh03Moe(id, mode) {
    const H = 470;
    let s = svgOpen(id, 920, H, "MoE 双模态选权解耦、非对称精度与 EP64 通信重叠");

    if (mode === "flow") {
      s += txt(24, 30, "图 3 · MoE 核心设计：noaux_tc 选权解耦 · 非对称精度双路 · Shared Expert ∥ Combine", { size: 13.5, weight: 700 });
      s += txt(24, 49, "384 路由专家（MXFP4，占 ~98.5% 参数）+ 1 共享专家（FP8，常驻本卡）· Top-6 全局竞争（无 V3 8 组选 4 限制）", { size: 11, fill: "var(--text-muted)" });

      // Input x
      s += box(24, 178, 108, 114, { fill: "var(--bg-panel)", stroke: "var(--border)", sw: 1.4 });
      s += txt(78, 212, "残差流输入", { size: 10.8, weight: 700, anchor: "middle" });
      s += txt(78, 232, "4 × 5120", { size: 11, anchor: "middle", mono: true, fill: "var(--accent)" });
      s += txt(78, 252, "hc_pre +", { size: 9.8, anchor: "middle", mono: true, fill: "var(--text-muted)" });
      s += txt(78, 267, "RMSNorm → x", { size: 9.8, anchor: "middle", mono: true, fill: "var(--text-muted)" });

      // Router decoupling mega-card (TOP: y=68..224)
      s += box(158, 68, 608, 152, { fill: "var(--bg-panel)", stroke: "var(--ev-d)", sw: 1.6, rx: 9 });
      s += txt(174, 89, "① Router 选权解耦（noaux_tc）：bias 只管“选谁”，绝不污染“加权系数”", { size: 11.4, weight: 700, fill: "var(--ev-d)" });

      // W_gate + sqrtsoftplus
      s += box(174, 108, 146, 62, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.3 });
      s += txt(247, 129, "W_gate (BF16→FP32)", { size: 10.4, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-b)" });
      s += txt(247, 146, "⚠ 绝不参与 FP8/FP4", { size: 9.6, anchor: "middle", fill: "var(--danger)" });
      s += txt(247, 161, "sᵢ = √softplus(zᵢ)", { size: 10, anchor: "middle", mono: true, fill: "var(--text)" });

      // Upper amber path: s_i + bias -> Top-6 -> EPLB
      s += path("M 320 128 L 354 128", { stroke: "var(--ev-d)", sw: 1.8, arrow: `${id}-arr-d` });
      s += box(356, 102, 186, 52, { fill: "var(--ev-d-bg)", stroke: "var(--ev-d)", sw: 1.4 });
      s += txt(449, 121, "选专家：sᵢ + bias / bias_vl", { size: 10.2, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-d)" });
      s += txt(449, 139, "双模态独立偏置 · 全局 384 选 6", { size: 9.5, anchor: "middle", fill: "var(--text-muted)" });

      s += path("M 542 128 L 574 128", { stroke: "var(--ev-d)", sw: 1.8, arrow: `${id}-arr-d` });
      s += box(576, 102, 174, 52, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.4 });
      s += txt(663, 121, "EPLB 逻辑 → 物理副本", { size: 10.2, weight: 700, anchor: "middle", fill: "var(--ev-c)" });
      s += txt(663, 139, "热点复制 · (rank+tok·23333)%dup", { size: 9, anchor: "middle", mono: true, fill: "var(--text-muted)" });

      // Lower green bypass path: unbiased s_i -> norm x 1.5
      s += path("M 320 156 L 340 156 L 340 188 L 366 188", { stroke: "var(--ev-a)", sw: 2, arrow: `${id}-arr-a` });
      s += box(368, 168, 308, 40, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.4 });
      s += txt(522, 185, "算权重（无偏 sᵢ）：wₖ = 1.5·sₖ / (∑s+1e-20)", { size: 9.8, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-a)" });
      s += txt(522, 200, "绕过 bias · 只取上方 Top-6 索引的原始 sₖ 归一化", { size: 9.1, anchor: "middle", fill: "var(--text-muted)" });
      s += line(449, 154, 449, 166, { stroke: "var(--ev-d)", sw: 1.3, dash: "3 2", arrow: `${id}-arr-d` });

      // Split from input x into Router + Routed + Shared
      s += path("M 132 208 L 146 208 L 146 139 L 172 139", { stroke: "var(--accent)", sw: 1.6, arrow: `${id}-arr-ac` });
      s += path("M 132 246 L 146 246 L 146 286 L 160 286", { stroke: "var(--ev-b)", sw: 1.6, arrow: `${id}-arr-b` });
      s += path("M 132 268 L 146 268 L 146 376 L 160 376", { stroke: "var(--ev-a)", sw: 1.6, arrow: `${id}-arr-a` });

      // MIDDLE: 384 Routed Experts MXFP4
      s += box(158, 240, 608, 96, { fill: "var(--bg-panel)", stroke: "var(--ev-b)", sw: 1.5, rx: 9 });
      s += txt(174, 260, "② 384×MXFP4 路由专家（4.25b · 268.95 GiB · EP64 4.20 GiB/卡）", { size: 10.2, weight: 700, fill: "var(--ev-b)" });

      s += box(174, 272, 134, 52, { fill: "var(--ev-d-bg)", stroke: "var(--ev-d)", sw: 1.3 });
      s += txt(241, 293, "EP Dispatch", { size: 10.6, weight: 700, anchor: "middle", fill: "var(--ev-d)" });
      s += txt(241, 310, "FP8 报文 5,376 B", { size: 9.6, anchor: "middle", mono: true, fill: "var(--text-muted)" });

      s += line(308, 298, 326, 298, { stroke: "var(--text-muted)", sw: 1.5, arrow: `${id}-arr-n` });
      s += box(328, 272, 268, 52, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.4 });
      s += txt(462, 292, "Grouped GEMM ×2 + SwiGLU", { size: 10.6, weight: 700, anchor: "middle", fill: "var(--ev-c)" });
      s += txt(462, 310, "FP8×MXFP4 · limit=10.0 · 提前乘 wₖ", { size: 9.5, anchor: "middle", mono: true, fill: "var(--text-muted)" });

      s += line(596, 298, 614, 298, { stroke: "var(--text-muted)", sw: 1.5, arrow: `${id}-arr-n` });
      s += box(616, 272, 136, 52, { fill: "var(--ev-d-bg)", stroke: "var(--ev-d)", sw: 1.3 });
      s += txt(684, 293, "EP Combine", { size: 10.6, weight: 700, anchor: "middle", fill: "var(--ev-d)" });
      s += txt(684, 310, "BF16 报文 10,304 B", { size: 9.6, anchor: "middle", mono: true, fill: "var(--text-muted)" });

      // Connect router outputs cleanly via empty gutter y=229 (masked label pills, zero line crossings!)
      s += path("M 716 154 L 716 229 L 241 229 L 241 270", { stroke: "var(--ev-c)", sw: 1.4, dash: "4 3", arrow: `${id}-arr-c` });
      s += `<rect x="610" y="221" width="76" height="15" rx="3" fill="var(--bg-code)"/>`;
      s += txt(648, 232, "物理专家路由", { size: 8.8, anchor: "middle", fill: "var(--ev-c)" });
      s += line(560, 208, 560, 270, { stroke: "var(--ev-a)", sw: 1.4, dash: "4 2", arrow: `${id}-arr-a` });
      s += `<rect x="515" y="248" width="90" height="15" rx="3" fill="var(--bg-panel)"/>`;
      s += txt(560, 259, "wₖ 乘入中间激活", { size: 8.8, anchor: "middle", fill: "var(--ev-a)" });

      // BOTTOM: Shared Expert FP8 (0 comm, overlaps Combine)
      s += box(158, 348, 608, 62, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.5, rx: 9 });
      s += txt(174, 372, "③ 共享专家 · 1 × FP8 常驻本卡（仅 ~0.26% 参数，零 EP 通信）", { size: 11, weight: 700, fill: "var(--ev-a)" });
      s += txt(174, 392, "与上方 EP Combine 并行重叠（limit_num_sms 预留 SM），输出直接作为 bias 融合进 Combine epilogue", { size: 9.9, fill: "var(--text-muted)" });
      s += path("M 684 348 L 684 326", { stroke: "var(--ev-a)", sw: 1.8, arrow: `${id}-arr-a` });
      s += pill(550, 355, 200, 18, "∥ 并行重叠 + Epilogue Bias 融合", { fill: "var(--bg-panel)", stroke: "var(--ev-a)", color: "var(--ev-a)", size: 9.3, mono: false });

      // Output hc_post
      s += path("M 752 298 L 786 298", { stroke: "var(--accent)", sw: 1.8, arrow: `${id}-arr-ac` });
      s += box(788, 222, 108, 152, { fill: "var(--bg-panel)", stroke: "var(--accent)", sw: 1.5 });
      s += txt(842, 268, "y_routed", { size: 10.6, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-b)" });
      s += txt(842, 286, "+ y_shared", { size: 10.6, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-a)" });
      s += line(806, 300, 878, 300, { stroke: "var(--border-soft)" });
      s += txt(842, 322, "hc_post", { size: 11, weight: 700, anchor: "middle", mono: true, fill: "var(--accent)" });
      s += txt(842, 340, "写回 4 路残差", { size: 9.8, anchor: "middle", fill: "var(--text-muted)" });

      // Bottom fact strip
      s += box(24, 424, 872, 28, { fill: "var(--bg-panel)", stroke: "var(--border-soft)", rx: 6 });
      s += txt(460, 442, "NVLink 域内启用 use_mega_moe 时，Dispatch + L1 + SwiGLU + L2 + Shared + Combine 全部融为单个持久内核（零跨核 HBM 往返）", { size: 10.2, anchor: "middle", fill: "var(--text-muted)" });
    } else {
      // Tab 2: EP64 Overlap & Prefill vs Decode Bottleneck
      s += txt(24, 30, "图 3 · MoE 硬件执行视图：Unfused 重叠 vs Mega-MoE 单核 · Prefill vs Decode 瓶颈翻转", { size: 13.5, weight: 700 });
      s += txt(24, 49, "同一套 384 MXFP4 专家权重，在大 batch Prefill 与 EP64 Decode 下呈现截然不同的 Arithmetic Intensity 瓶颈", { size: 11, fill: "var(--text-muted)" });

      // Top panel: Dual-lane execution timeline
      s += box(24, 68, 872, 178, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 9 });
      s += txt(42, 92, "A. 执行流水线对比（跨节点 Unfused vs NVLink 域内 Mega-MoE）", { size: 11.8, weight: 700 });

      // Lane 1: Unfused
      s += txt(42, 126, "Unfused 路径", { size: 10.6, weight: 700, fill: "var(--text-muted)" });
      s += box(150, 108, 124, 28, { fill: "var(--ev-d-bg)", stroke: "var(--ev-d)", rx: 5 });
      s += txt(212, 126, "EP Dispatch", { size: 10.2, weight: 700, anchor: "middle", fill: "var(--ev-d)" });
      s += box(280, 108, 224, 28, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", rx: 5 });
      s += txt(392, 126, "L1 GEMM → SwiGLU → L2 GEMM", { size: 10.1, weight: 700, anchor: "middle", fill: "var(--ev-c)" });
      s += box(510, 108, 180, 28, { fill: "var(--ev-d-bg)", stroke: "var(--ev-d)", rx: 5 });
      s += txt(600, 126, "EP Combine (+bias)", { size: 10.2, weight: 700, anchor: "middle", fill: "var(--ev-d)" });

      s += txt(42, 160, "并行 Compute 流", { size: 10, fill: "var(--ev-a)" });
      s += box(510, 142, 152, 26, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", rx: 5 });
      s += txt(586, 159, "Shared Expert (FP8)", { size: 10, weight: 700, anchor: "middle", fill: "var(--ev-a)" });
      s += txt(674, 159, "← limit_num_sms 预留 SM，零暴露延迟", { size: 9.8, fill: "var(--ev-a)" });

      // Lane 2: Mega-MoE
      s += txt(42, 210, "Mega-MoE 单持久核", { size: 10.6, weight: 700, fill: "var(--accent)" });
      s += box(150, 190, 412, 34, { fill: "var(--accent-bg)", stroke: "var(--accent)", sw: 1.8, rx: 6 });
      s += txt(356, 211, "sm100_fp8_fp4_mega_moe_inference_impl（全阶段融合，零 HBM 中间落盘）", { size: 10.2, weight: 700, anchor: "middle", fill: "var(--accent)" });
      s += box(568, 190, 122, 34, { fill: `url(#${id}-hatch)`, stroke: "var(--ok)", dash: "4 3", rx: 6 });
      s += txt(629, 211, "省去 Kernel 启动/访存", { size: 9.6, anchor: "middle", fill: "var(--ok)" });

      // Bottom left: Prefill
      s += box(24, 262, 424, 184, { fill: "var(--bg-panel)", stroke: "var(--ev-b)", sw: 1.4, rx: 9 });
      s += txt(42, 286, "B. Prefill 阶段（EP4DP4 · 大 Batch）", { size: 12, weight: 700, fill: "var(--ev-b)" });
      s += pill(326, 270, 106, 20, "算力受限", { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", color: "var(--ev-b)", mono: false });
      s += txt(42, 314, "• 单专家命中数十~数百 Token → 算术强度（AI）高", { size: 10.8 });
      s += txt(42, 336, "• Two-Batch Overlap (TBO) 把通信完全藏在 GEMM 下", { size: 10.8 });
      s += txt(42, 358, "• 通信量占比低，核心优化目标是 Tensor Core 满载", { size: 10.8 });
      // AI bar
      s += txt(42, 392, "MXFP4 权重读取摊薄", { size: 10, fill: "var(--text-muted)" });
      s += box(42, 400, 384, 16, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 4 });
      s += box(42, 400, 312, 16, { fill: "var(--ev-b)", stroke: "none", rx: 4 });
      s += txt(42, 434, "SM100 EP4DP4 实测：~79,248 tok/s/GPU [B]", { size: 10.2, mono: true, fill: "var(--ev-b)", weight: 700 });

      // Bottom right: Decode
      s += box(472, 262, 424, 184, { fill: "var(--bg-panel)", stroke: "var(--ev-a)", sw: 1.4, rx: 9 });
      s += txt(490, 286, "C. Decode 阶段（EP64DP64 · B_d = 64）", { size: 12, weight: 700, fill: "var(--ev-a)" });
      s += pill(756, 270, 124, 20, "带宽 + 延迟受限", { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", color: "var(--ev-a)", mono: false });
      s += txt(490, 314, "• 均匀路由下每张卡 6 个专家，平均每专家仅 ~6.4 token", { size: 10.8 });
      s += txt(490, 336, "• 必须从 HBM 读完整专家权重：MXFP4 比 FP8 省 50% 带宽！", { size: 10.8, weight: 600, fill: "var(--ev-a)" });
      s += txt(490, 358, "• 单卡路由权重仅 4.20 GiB，为 HBM 留出海量 KV 空间", { size: 10.8 });
      // Band comparison bar
      s += txt(490, 392, "每步权重读流量：MXFP4 (4.25b) vs FP8 (8.25b)", { size: 10, fill: "var(--text-muted)" });
      s += box(490, 400, 384, 16, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 4 });
      s += box(490, 400, 198, 16, { fill: "var(--ev-a)", stroke: "none", rx: 4 });
      s += txt(700, 412, "↓48.5% 带宽", { size: 9.8, weight: 700, fill: "var(--ev-a)", mono: true });
      s += txt(490, 434, "EP64 实测：t_step=11.52 ms · 18,003 tok/s/GPU [B]", { size: 10.2, mono: true, fill: "var(--ev-a)", weight: 700 });
    }

    s += "</svg>";
    return s;
  }

  // =========================================================================
  // 4. Ch 04 · 图 8 — Engram 跨层零停顿异步预取时序与门控解剖
  // =========================================================================
  function renderCh04Engram(id, mode) {
    const H = 450;
    const isImg = mode === "img";
    let s = svgOpen(id, 920, H, "Engram 跨层零停顿异步预取时序与门控解剖");

    s += txt(24, 30, "图 8 · Engram（196.61B 条件记忆）：跨 14 层零停顿 RDMA 异步预取 + 非对称存储 + 门控注入", { size: 13.5, weight: 700 });
    s += txt(
      24,
      49,
      isImg
        ? "图像 Token 路径：embed_hook 哨兵直接将 Engram 注入置 0，彻底阻断多模态表征串扰"
        : "文本 Token 路径：因查表索引只依赖 Token ID，早在 L0 启动前即可发起 RDMA GET，完全隐藏延迟",
      { size: 11, fill: "var(--text-muted)" }
    );

    // Timeline area (x=156..684)
    const tx = 156, tw = 524;
    const stages = [
      { x: tx, w: 96, lbl: "Pre-L0", sub: "仅看 Token ID" },
      { x: tx + 100, w: 80, lbl: "L0", sub: "纯 SWA" },
      { x: tx + 184, w: 68, lbl: "L1", sub: "注入点①" },
      { x: tx + 256, w: 196, lbl: "L2 … L13 (12 层计算)", sub: "Mega-mHC 全融合" },
      { x: tx + 456, w: 68, lbl: "L14", sub: "注入点②" },
    ];

    // Stage headers
    stages.forEach((st) => {
      s += box(st.x, 70, st.w, 34, {
        fill: st.lbl === "L1" || st.lbl === "L14" ? "var(--ev-d-bg)" : "var(--bg-panel)",
        stroke: st.lbl === "L1" || st.lbl === "L14" ? "var(--ev-d)" : "var(--border)",
        rx: 5,
      });
      s += txt(st.x + st.w / 2, 85, st.lbl, { size: 10.6, weight: 700, anchor: "middle", mono: true, fill: st.lbl === "L1" || st.lbl === "L14" ? "var(--ev-d)" : "var(--text)" });
      s += txt(st.x + st.w / 2, 99, st.sub, { size: 9, anchor: "middle", fill: "var(--text-muted)" });
    });

    // Rail background
    const railLabels = [
      { y: 118, h: 68, t: "轨 1 · GPU 主流", sub: "计算 + embed_hook" },
      { y: 200, h: 86, t: "轨 2 · CPU DRAM", sub: "183.11 GiB FP8 表" },
      { y: 300, h: 64, t: "轨 3 · GPU HBM", sub: "5.72 GiB UE8M0 SF" },
    ];
    railLabels.forEach((rl) => {
      s += box(24, rl.y, 122, rl.h, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 6 });
      s += txt(85, rl.y + rl.h / 2 - 4, rl.t, { size: 10.4, weight: 700, anchor: "middle" });
      s += txt(85, rl.y + rl.h / 2 + 12, rl.sub, { size: 9.2, anchor: "middle", mono: true, fill: "var(--text-muted)" });
      s += box(tx, rl.y, tw, rl.h, { fill: "var(--bg-panel)", stroke: "var(--border-soft)", rx: 6 });
    });

    // Rail 1 blocks
    s += box(tx + 4, 128, 90, 48, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.3 });
    s += txt(tx + 49, 148, "词表压缩", { size: 9.8, weight: 700, anchor: "middle", fill: "var(--ev-c)" });
    s += txt(tx + 49, 163, "2/3/4g×8h=24", { size: 8.8, anchor: "middle", mono: true, fill: "var(--text-muted)" });

    s += box(tx + 104, 128, 72, 48, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.3 });
    s += txt(tx + 140, 156, "L0 计算", { size: 10.2, weight: 700, anchor: "middle", fill: "var(--ev-b)" });

    s += box(tx + 188, 128, 60, 48, { fill: isImg ? "var(--bg-code)" : "var(--ev-a-bg)", stroke: isImg ? "var(--danger)" : "var(--ev-a)", sw: 1.8 });
    s += txt(tx + 218, 148, isImg ? "置 0" : "等待+", { size: 9.8, weight: 700, anchor: "middle", fill: isImg ? "var(--danger)" : "var(--ev-a)" });
    s += txt(tx + 218, 163, isImg ? "哨兵" : "注入", { size: 9.5, anchor: "middle", fill: "var(--text-muted)" });

    s += box(tx + 260, 128, 188, 48, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.3 });
    s += txt(tx + 354, 148, "L2–L13 正常前向", { size: 10.5, weight: 700, anchor: "middle", fill: "var(--ev-b)" });
    s += txt(tx + 354, 164, "全量掩盖 Wave 2 拉取", { size: 9.4, anchor: "middle", fill: "var(--text-muted)" });

    s += box(tx + 460, 128, 60, 48, { fill: isImg ? "var(--bg-code)" : "var(--ev-a-bg)", stroke: isImg ? "var(--danger)" : "var(--ev-a)", sw: 1.8 });
    s += txt(tx + 490, 148, isImg ? "置 0" : "等待+", { size: 9.8, weight: 700, anchor: "middle", fill: isImg ? "var(--danger)" : "var(--ev-a)" });
    s += txt(tx + 490, 163, isImg ? "哨兵" : "注入", { size: 9.5, anchor: "middle", fill: "var(--text-muted)" });

    // Rail 2: RDMA GET waves (overlapping L0 and L0..L13)
    s += box(tx + 58, 210, 124, 28, { fill: isImg ? "var(--bg-code)" : "var(--ev-d-bg)", stroke: isImg ? "var(--border)" : "var(--ev-d)", sw: 1.5, dash: isImg ? "4 3" : "" });
    s += txt(tx + 120, 228, isImg ? "跳过 L1 注入 (无效)" : "Wave 1 · L1 (24×256B)", { size: 9.5, weight: 700, anchor: "middle", mono: !isImg, fill: isImg ? "var(--text-dim)" : "var(--ev-d)" });

    s += box(tx + 58, 246, 392, 28, { fill: isImg ? "var(--bg-code)" : "var(--ev-a-bg)", stroke: isImg ? "var(--border)" : "var(--ev-a)", sw: 1.5, dash: isImg ? "4 3" : "" });
    s += txt(tx + 254, 264, isImg ? "图像 Token 哨兵：门控强制归零，不污染残差主干" : "Wave 2 · L14 单边 NCCL GIN RDMA GET（完全隐藏于 L0–L13 共 14 层之下）", { size: 9.8, weight: 700, anchor: "middle", fill: isImg ? "var(--text-dim)" : "var(--ev-a)" });

    // Sync arrows from Pre-L0 -> waves -> L1/L14 inject
    s += line(tx + 49, 176, tx + 49, 224, { stroke: "var(--ev-c)", sw: 1.3, arrow: `${id}-arr-c` });
    if (!isImg) {
      s += path(`M ${tx + 182} 224 L ${tx + 210} 224 L ${tx + 210} 178`, { stroke: "var(--ev-d)", sw: 1.5, arrow: `${id}-arr-d` });
      s += path(`M ${tx + 450} 260 L ${tx + 482} 260 L ${tx + 482} 178`, { stroke: "var(--ev-a)", sw: 1.5, arrow: `${id}-arr-a` });
    }

    // Rail 3: HBM Scale Factors
    s += box(tx + 58, 314, 392, 36, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.3 });
    s += txt(tx + 254, 330, "非对称存储：每行 8B UE8M0 SF 常驻 HBM，经 NVLink LSA 直读", { size: 10, weight: 700, anchor: "middle", fill: "var(--ev-c)" });
    s += txt(tx + 254, 344, "动机：避免把 8B 超小包也发成独立 RDMA GET 吞掉 NIC Mpps 配额", { size: 9.2, anchor: "middle", fill: "var(--text-muted)" });

    // Bottom bottleneck callout bar under timeline
    s += box(24, 382, 656, 46, { fill: "var(--bg-panel)", stroke: "var(--ev-d)", sw: 1.2, rx: 7 });
    s += txt(40, 401, "⚡ 真正硬件瓶颈：NIC 随机读消息率（45–90 Mpps），而非网卡带宽", { size: 10.6, weight: 700, fill: "var(--ev-d)" });
    s += txt(40, 419, "单 token 24 行 × 256B = 6 KiB 离散小包 → 通过 doorbell_threshold + ncclGinOptFlagsAggregateRequests 聚合门铃开销", { size: 9.6, mono: true, fill: "var(--text-muted)" });

    // RIGHT PANEL: embed_hook Gating Anatomy (x=698..896, y=70..428)
    s += box(698, 70, 198, 358, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 9 });
    s += txt(797, 94, "embed_hook 门控解剖", { size: 11.4, weight: 700, anchor: "middle" });
    s += txt(797, 110, "（L1 / L14 绕过 Mega-mHC）", { size: 9.4, anchor: "middle", fill: "var(--ev-d)" });

    s += box(716, 126, 162, 46, { fill: "var(--bg-code)", stroke: "var(--border-soft)" });
    s += txt(797, 146, "24 行 × 264 B", { size: 10.5, weight: 700, anchor: "middle", mono: true });
    s += txt(797, 162, "→ W_K / W_V 投影", { size: 9.8, anchor: "middle", fill: "var(--text-muted)" });

    s += line(797, 172, 797, 194, { stroke: "var(--text-muted)", sw: 1.4, arrow: `${id}-arr-n` });

    s += box(716, 196, 162, 60, { fill: "var(--accent-bg)", stroke: "var(--accent)", sw: 1.4 });
    s += txt(797, 217, "上下文门控 αₜ", { size: 10.6, weight: 700, anchor: "middle", fill: "var(--accent)" });
    s += txt(797, 234, "σ(RMS(h)·RMS(k)/√d)", { size: 9.6, anchor: "middle", mono: true });
    s += txt(797, 248, "copysign(√|x|) 稳定缩放", { size: 9, anchor: "middle", fill: "var(--text-muted)" });

    s += line(797, 256, 797, 278, { stroke: "var(--text-muted)", sw: 1.4, arrow: `${id}-arr-n` });

    // Three outcome chips
    s += box(716, 280, 162, 34, { fill: isImg ? "var(--bg-code)" : "var(--ev-a-bg)", stroke: "var(--ev-a)", opacity: isImg ? 0.45 : 1 });
    s += txt(797, 301, "语义匹配 → αₜ ≈ 1 注入", { size: 9.8, weight: 700, anchor: "middle", fill: "var(--ev-a)" });

    s += box(716, 322, 162, 34, { fill: isImg ? "var(--bg-code)" : "var(--bg-code)", stroke: "var(--border)", opacity: isImg ? 0.45 : 1 });
    s += txt(797, 343, "哈希碰撞 → αₜ ≈ 0 抑制", { size: 9.8, anchor: "middle", fill: "var(--text-muted)" });

    s += box(716, 364, 162, 48, { fill: isImg ? "rgba(248,81,73,0.18)" : "var(--bg-code)", stroke: "var(--danger)", sw: isImg ? 2 : 1.1 });
    s += txt(797, 384, "图像 Token 哨兵", { size: 10.2, weight: 700, anchor: "middle", fill: "var(--danger)" });
    s += txt(797, 400, "强制 αₜ = 0 阻断串扰", { size: 9.6, anchor: "middle", fill: isImg ? "var(--text)" : "var(--text-muted)" });

    s += "</svg>";
    return s;
  }

  // =========================================================================
  // 5. Ch 04 · 图 9 — Single-Pass mHC 移位破除 RAW 依赖 (20d -> 10d)
  // =========================================================================
  function renderCh04Mhc(id, mode) {
    const H = 472;
    const dimV4 = mode === "sp" ? 0.25 : 1;
    const dimSp = mode === "v4" ? 0.25 : 1;

    let s = svgOpen(id, 920, H, "Single-Pass mHC 与传统 mHC 访存量对比（20d 到 10d）");
    s += txt(24, 30, "图 9 · Single-Pass mHC 核心突破：系数移位一格（用 Aₗ₋₁）解除 RAW 依赖，访存 20d → 10d", { size: 13.5, weight: 700 });
    s += txt(24, 49, "以 n=4 流、d=5120 (BF16) 计，1d = 10 KiB/token · 77/80 子层入口启用 Mega-mHC，每步省 ~7.52 MiB/token 激活 HBM 流量", { size: 11, fill: "var(--text-muted)" });

    // Panel A: Traditional V4 mHC (y=68..236)
    s += `<g opacity="${dimV4}">`;
    s += box(24, 68, 872, 168, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 9 });
    s += txt(42, 92, "A. 传统 mHC（DeepSeek-V4）· 3+1 个 Kernel · 总访存 (4n+4)d = 20d = 200 KiB/tok", { size: 11.8, weight: 700, fill: "var(--danger)" });
    s += pill(748, 75, 132, 20, "基线 1.00× (200 KiB)", { fill: "var(--bg-code)", stroke: "var(--danger)", color: "var(--danger)" });

    // Kernels
    s += box(42, 108, 178, 60, { fill: "var(--bg-code)", stroke: "var(--border-soft)", sw: 1.3 });
    s += txt(131, 130, "Kernel 1 · Post", { size: 10.6, weight: 700, anchor: "middle" });
    s += txt(131, 148, "Xₗ = B·Xₗ₋₁ + C·Yₗ₋₁", { size: 9.8, anchor: "middle", mono: true, fill: "var(--text-muted)" });
    s += txt(131, 162, "读写 9d（必须落盘 Xₗ）", { size: 9.2, anchor: "middle", fill: "var(--danger)" });

    // RAW dependency wall (split arrows cleanly enter/exit the wall box)
    s += line(220, 138, 227, 138, { stroke: "var(--danger)", sw: 1.8 });
    s += box(228, 108, 62, 60, { fill: "rgba(248,81,73,0.16)", stroke: "var(--danger)", sw: 1.6 });
    s += txt(259, 129, "⛔", { size: 13, anchor: "middle" });
    s += txt(259, 146, "RAW", { size: 10, weight: 700, anchor: "middle", mono: true, fill: "var(--danger)" });
    s += txt(259, 160, "依赖墙", { size: 9.2, anchor: "middle", fill: "var(--danger)" });
    s += line(290, 138, 297, 138, { stroke: "var(--danger)", sw: 1.8, dash: "3 2", arrow: `${id}-arr-r` });

    s += box(298, 108, 206, 60, { fill: "var(--bg-code)", stroke: "var(--border-soft)", sw: 1.3 });
    s += txt(401, 130, "Kernel 2 · Coeff + Sinkhorn", { size: 10.6, weight: 700, anchor: "middle" });
    s += txt(401, 148, "二次读 Xₗ → H(Xₗ) → Aₗ", { size: 9.8, anchor: "middle", mono: true, fill: "var(--text-muted)" });
    s += txt(401, 162, "读 4d（等 K1 完成才能跑）", { size: 9.2, anchor: "middle", fill: "var(--danger)" });

    s += line(504, 138, 540, 138, { stroke: "var(--text-muted)", sw: 1.5, arrow: `${id}-arr-n` });

    s += box(542, 108, 214, 60, { fill: "var(--bg-code)", stroke: "var(--border-soft)", sw: 1.3 });
    s += txt(649, 130, "Kernel 3 · Pre + RMSNorm", { size: 10.6, weight: 700, anchor: "middle" });
    s += txt(649, 148, "三次读 Xₗ → Aₗ·Xₗ → x_in", { size: 9.8, anchor: "middle", mono: true, fill: "var(--text-muted)" });
    s += txt(649, 162, "读 4d + 写 1d + Norm 2d", { size: 9.2, anchor: "middle", fill: "var(--danger)" });

    s += line(756, 138, 796, 138, { stroke: "var(--text-muted)", sw: 1.5, arrow: `${id}-arr-n` });
    s += box(798, 118, 78, 40, { fill: "var(--bg-code)", stroke: "var(--border)" });
    s += txt(837, 142, "子层 Fₗ", { size: 10.6, weight: 700, anchor: "middle", mono: true });

    // HBM bus below V4
    s += box(42, 196, 834, 24, { fill: "var(--bg-code)", stroke: "var(--danger)", rx: 4 });
    s += txt(459, 212, "HBM 内存总线：Xₗ 被反复往返读写 3 趟（合计 12d 读 + 8d 写 = 20d = 200 KiB/tok）", { size: 10, weight: 700, anchor: "middle", fill: "var(--danger)", mono: true });
    s += line(96, 196, 96, 170, { stroke: "var(--danger)", sw: 1.4, arrow: `${id}-arr-r` });
    s += line(166, 168, 166, 194, { stroke: "var(--danger)", sw: 1.4, arrow: `${id}-arr-r` });
    s += line(401, 196, 401, 170, { stroke: "var(--danger)", sw: 1.4, arrow: `${id}-arr-r` });
    s += line(618, 196, 618, 170, { stroke: "var(--danger)", sw: 1.4, arrow: `${id}-arr-r` });
    s += line(690, 168, 690, 194, { stroke: "var(--danger)", sw: 1.4, arrow: `${id}-arr-r` });
    s += `</g>`;

    // Panel B: V4.1 Single-Pass Mega-mHC (y=252..452)
    s += `<g opacity="${dimSp}">`;
    s += box(24, 252, 872, 200, { fill: "var(--bg-panel)", stroke: "var(--ev-a)", sw: 1.8, rx: 9 });
    s += txt(42, 276, "B. Single-Pass mHC + Mega-mHC（V4.1-Flash）· 1 个融合核 · (2n+2)d = 10d = 100 KiB/tok", { size: 11.8, weight: 700, fill: "var(--ev-a)" });
    s += pill(722, 259, 158, 20, "物理下界 0.50× (↓50%)", { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", color: "var(--ev-a)" });

    // Key breakthrough pill
    s += box(42, 288, 834, 26, { fill: "var(--accent-bg)", stroke: "var(--accent)", rx: 5 });
    s += txt(459, 305, "关键数学突破：Pre 混合移位一格，改用上一层已就绪的 Aₗ₋₁（而非 Aₗ），彻底解除 RAW 依赖！", { size: 10.6, weight: 700, anchor: "middle", fill: "var(--accent)" });

    // Single fused kernel mega-box
    s += box(42, 326, 714, 72, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.8, rx: 8 });
    s += txt(58, 345, "deep_gemm.mega_mhc 单趟 Tile 流式遍历（Split-K=16 铺满 SM）", { size: 10.4, weight: 700, fill: "var(--ev-a)", mono: true });

    s += box(58, 354, 224, 34, { fill: "var(--bg-panel)", stroke: "var(--ev-a)", rx: 5 });
    s += txt(170, 369, "WG0–3 · 寄存器内同步计算", { size: 9.8, weight: 700, anchor: "middle" });
    s += txt(170, 382, "Post → x_in=Aₗ₋₁·Xₗ → 累加 H(Xₗ)", { size: 8.8, anchor: "middle", mono: true, fill: "var(--text-muted)" });

    s += line(282, 371, 306, 371, { stroke: "var(--ev-a)", sw: 1.4, arrow: `${id}-arr-a` });
    s += box(308, 354, 114, 34, { fill: "var(--bg-panel)", stroke: "var(--accent)", rx: 5 });
    s += txt(365, 369, "Split 同步", { size: 9.8, weight: 700, anchor: "middle", fill: "var(--accent)" });
    s += txt(365, 382, "仅 16 标量归约", { size: 8.8, anchor: "middle", fill: "var(--text-muted)" });

    s += line(422, 371, 446, 371, { stroke: "var(--ev-a)", sw: 1.4, arrow: `${id}-arr-a` });
    s += box(448, 354, 146, 34, { fill: "var(--bg-panel)", stroke: "var(--ev-c)", rx: 5 });
    s += txt(521, 369, "WG4 · Sinkhorn 20 轮", { size: 9.6, weight: 700, anchor: "middle", fill: "var(--ev-c)" });
    s += txt(521, 382, "双随机 ‖B‖₂≤1 → 下层系数", { size: 8.8, anchor: "middle", fill: "var(--text-muted)" });

    s += box(604, 354, 138, 34, { fill: "var(--bg-panel)", stroke: "var(--ev-b)", rx: 5 });
    s += txt(673, 369, "WG5 · RMSNorm", { size: 9.6, weight: 700, anchor: "middle", fill: "var(--ev-b)" });
    s += txt(673, 382, "可选直出 FP8 x_in", { size: 8.8, anchor: "middle", fill: "var(--text-muted)" });

    s += line(756, 362, 796, 362, { stroke: "var(--ev-a)", sw: 1.8, arrow: `${id}-arr-a` });
    s += box(798, 342, 78, 40, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.4 });
    s += txt(837, 366, "子层 Fₗ", { size: 10.6, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-b)" });

    // Single HBM pass bus
    s += box(42, 416, 714, 24, { fill: "var(--bg-code)", stroke: "var(--ev-a)", rx: 4 });
    s += txt(399, 432, "HBM 仅 1 趟：读 Xₗ₋₁(4d)+Yₗ₋₁(1d)=5d ↗   |   ↘ 写 Xₗ(4d)+x_in(1d)=5d  （总 10d = 理论下界）", { size: 10, weight: 700, anchor: "middle", fill: "var(--ev-a)", mono: true });
    s += line(170, 416, 170, 398, { stroke: "var(--ev-a)", sw: 1.8, arrow: `${id}-arr-a` });
    s += line(673, 398, 673, 414, { stroke: "var(--ev-a)", sw: 1.8, arrow: `${id}-arr-a` });
    s += txt(768, 432, "注: L0/L1/L14 回退", { size: 9.5, fill: "var(--ev-d)", weight: 600 });
    s += `</g>`;

    s += "</svg>";
    return s;
  }

  // =========================================================================
  // 6. Ch 06 · 图 5a — SM90 vs SM100 微架构代差 + TMEM 512 列切分
  // =========================================================================
  function renderCh06Tmem(id, layoutMode) {
    const H = 458;
    let s = svgOpen(id, 920, H, "SM90 vs SM100 微架构代差与 TMEM 512 列切分");

    s += txt(24, 30, "图 5a · 为何弃用 Hopper SM90 全面转向 Blackwell SM100：TMEM 512 列卸载与 Dual-GEMM", { size: 13.5, weight: 700 });
    s += txt(24, 49, "SM90 已于 2026.09.30（ba89a346）从 FlashMLA 主线移除；SM100 用独立 TMEM + 3-WG 动态寄存器达成零 Spill", { size: 11, fill: "var(--text-muted)" });

    // LEFT: Hopper SM90 (x=24..342)
    s += box(24, 68, 318, 326, { fill: "var(--bg-panel)", stroke: "var(--danger)", sw: 1.4, rx: 9 });
    s += txt(40, 92, "Hopper SM90（已移除 · 历史对照）", { size: 11.8, weight: 700, fill: "var(--danger)" });
    s += txt(40, 110, "每 SM 统一寄存器池：65,536 × 32-bit regs", { size: 10, mono: true, fill: "var(--text-muted)" });

    // Register pressure bar (width 286)
    s += box(40, 126, 286, 46, { fill: "var(--bg-code)", stroke: "var(--border)", rx: 5 });
    s += box(40, 126, 143, 46, { fill: "rgba(248,81,73,0.28)", stroke: "var(--danger)", rx: 5 });
    s += txt(111, 146, "WGMMA 累加器 O", { size: 10, weight: 700, anchor: "middle", fill: "var(--danger)" });
    s += txt(111, 162, "32,768 regs (50%)", { size: 9.2, anchor: "middle", mono: true, fill: "var(--text)" });
    s += box(183, 126, 143, 46, { fill: "var(--ev-d-bg)", stroke: "var(--ev-d)", rx: 4 });
    s += txt(254, 146, "反量化 + Softmax", { size: 9.8, weight: 700, anchor: "middle", fill: "var(--ev-d)" });
    s += txt(254, 162, "+ 地址/流水挤爆！", { size: 9.2, anchor: "middle", fill: "var(--danger)" });

    // Spill arrow
    s += line(183, 174, 183, 212, { stroke: "var(--danger)", sw: 2.2, arrow: `${id}-arr-r` });
    s += box(40, 216, 286, 78, { fill: "rgba(248,81,73,0.12)", stroke: "var(--danger)", dash: "5 3", rx: 7 });
    s += txt(183, 240, "⚠ Register Spill → Local Mem (HBM)", { size: 11, weight: 700, anchor: "middle", fill: "var(--danger)" });
    s += txt(183, 260, "无法同时驻留 64×512 FP32 O 矩阵与", { size: 10, anchor: "middle", fill: "var(--text-muted)" });
    s += txt(183, 276, "FP4 反量化流水 → 带宽/延迟雪崩", { size: 10, anchor: "middle", fill: "var(--text-muted)" });

    s += box(40, 310, 286, 68, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 6 });
    s += txt(54, 332, "• 缺失 tcgen05 与独立 256 KiB TMEM", { size: 10, fill: "var(--text-muted)" });
    s += txt(54, 350, "• 缺失硬件级 2-CTA / CLC 持久调度", { size: 10, fill: "var(--text-muted)" });
    s += txt(54, 368, "• 2026.09.30 移出主线以精简内核矩阵", { size: 10, fill: "var(--text-dim)" });

    // RIGHT: Blackwell SM100 (x=362..896)
    s += box(362, 68, 534, 326, { fill: "var(--bg-panel)", stroke: "var(--ev-a)", sw: 1.6, rx: 9 });
    s += txt(380, 92, "Blackwell SM100 / SM103（现行主线）", { size: 11.8, weight: 700, fill: "var(--ev-a)" });
    s += pill(738, 75, 142, 20, "✓ Zero Register Spill", { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", color: "var(--ev-a)" });

    // TMEM 512 cols exact bar (x=380, w=496 -> ~0.96875 px/col)
    const tx = 380, tw = 496;
    const colX = (c) => tx + (c / 512) * tw;
    const tLabel =
      layoutMode === "dec"
        ? "TMEM 512 列 × 128 行 · head64 Sparse Decode (1-CTA)"
        : layoutMode === "f1"
        ? "TMEM 512 列 · fused_norm_rope_attn 1-CTA (B=64 双缓冲)"
        : "TMEM 512 列 · fused_norm_rope_attn 2-CTA (B=96 单缓冲)";
    s += txt(tx, 118, tLabel, { size: 10.4, weight: 700, mono: true });

    // Scale ticks
    [0, 256, 384, 448, 512].forEach((c) => {
      s += txt(colX(c), 131, String(c), { size: 9, anchor: c === 512 ? "end" : c === 0 ? "start" : "middle", mono: true, fill: "var(--text-dim)" });
    });

    const tY = 136, tH = 52;
    // O [0..256)
    s += box(colX(0), tY, colX(256) - colX(0), tH, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.4, rx: 4 });
    s += txt((colX(0) + colX(256)) / 2, tY + 23, "O (FP32, 64×512)", { size: 10.8, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-a)" });
    s += txt((colX(0) + colX(256)) / 2, tY + 40, "[0..256) · 彻底移出 RF!", { size: 9.4, anchor: "middle", fill: "var(--text-muted)" });

    // Q [256..384)
    s += box(colX(256), tY, colX(384) - colX(256), tH, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.4, rx: 4 });
    s += txt((colX(256) + colX(384)) / 2, tY + 23, "Q (BF16×2)", { size: 10, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-b)" });
    s += txt((colX(256) + colX(384)) / 2, tY + 40, "[256..384)", { size: 9.1, anchor: "middle", mono: true, fill: "var(--text-muted)" });

    if (layoutMode === "dec") {
      s += box(colX(384), tY, colX(400) - colX(384), tH, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 2 });
      s += box(colX(400), tY, colX(464) - colX(400), tH, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.4, rx: 4 });
      s += txt((colX(400) + colX(464)) / 2, tY + 23, "P", { size: 10.4, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-c)" });
      s += txt((colX(400) + colX(464)) / 2, tY + 40, "64c", { size: 9, anchor: "middle", mono: true, fill: "var(--text-muted)" });
      s += box(colX(464), tY, colX(512) - colX(464), tH, { fill: `url(#${id}-hatch)`, stroke: "var(--border-soft)", rx: 3 });
      s += txt((colX(464) + colX(512)) / 2, tY + 30, "空 48", { size: 9, anchor: "middle", fill: "var(--text-dim)" });
    } else if (layoutMode === "f1") {
      s += box(colX(384), tY, colX(448) - colX(384), tH, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.4, rx: 4 });
      s += txt((colX(384) + colX(448)) / 2, tY + 23, "P₀", { size: 10.4, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-c)" });
      s += txt((colX(384) + colX(448)) / 2, tY + 40, "64c", { size: 9, anchor: "middle", mono: true, fill: "var(--text-muted)" });
      s += box(colX(448), tY, colX(512) - colX(448), tH, { fill: "var(--ev-d-bg)", stroke: "var(--ev-d)", sw: 1.4, rx: 4 });
      s += txt((colX(448) + colX(512)) / 2, tY + 23, "P₁", { size: 10.4, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-d)" });
      s += txt((colX(448) + colX(512)) / 2, tY + 40, "免等", { size: 9, anchor: "middle", fill: "var(--ev-d)" });
    } else {
      s += box(colX(384), tY, colX(480) - colX(384), tH, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.4, rx: 4 });
      s += txt((colX(384) + colX(480)) / 2, tY + 23, "P₀ (单缓冲 96c)", { size: 9.8, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-c)" });
      s += txt((colX(384) + colX(480)) / 2, tY + 40, "需 bar_tP_empty", { size: 8.6, anchor: "middle", fill: "var(--text-muted)" });
      s += box(colX(480), tY, colX(512) - colX(480), tH, { fill: `url(#${id}-hatch)`, stroke: "var(--border-soft)", rx: 3 });
      s += txt((colX(480) + colX(512)) / 2, tY + 30, "32", { size: 9, anchor: "middle", mono: true, fill: "var(--text-dim)" });
    }

    // 3-WG dynamic register reallocation
    s += txt(tx, 214, "3-Warpgroup 动态寄存器重配（setmaxnreg，总 384 线程）", { size: 10.4, weight: 700 });
    s += box(tx, 224, 212, 34, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", rx: 5 });
    s += txt(tx + 106, 245, "WG0 Softmax: 224 regs/T", { size: 9.9, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-a)" });
    s += box(tx + 218, 224, 80, 34, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", rx: 5 });
    s += txt(tx + 258, 245, "WG1: 72", { size: 9.9, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-b)" });
    s += box(tx + 304, 224, 192, 34, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", rx: 5 });
    s += txt(tx + 400, 245, "WG2 Dequant: 208 regs/T", { size: 9.9, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-c)" });

    // Dual-GEMM 64-head folding box
    s += box(tx, 274, 496, 104, { fill: "var(--bg-code)", stroke: "var(--accent)", sw: 1.3, rx: 7 });
    s += txt(tx + 14, 296, "Dual-GEMM 双轨 64 头折叠（匹配 tcgen05 原生 128 lane）", { size: 10.6, weight: 700, fill: "var(--accent)" });
    s += box(tx + 14, 308, 228, 28, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", rx: 4 });
    s += txt(tx + 128, 326, "lane 0..63 → Rail 0 (偶 chunk 0|2|4|6)", { size: 9.4, anchor: "middle", mono: true, fill: "var(--text)" });
    s += box(tx + 254, 308, 228, 28, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", rx: 4 });
    s += txt(tx + 368, 326, "lane 64..127 → Rail 1 (奇 chunk 1|3|5|7)", { size: 9.4, anchor: "middle", mono: true, fill: "var(--text)" });
    s += txt(tx + 14, 358, "同一 Token 的 64 个 Q 头共享 1 份 KV block → TMA 抓取与 FP4 反量化成本摊薄 64×！", { size: 9.8, fill: "var(--text-muted)" });

    // Bottom module boundary bar
    s += box(24, 408, 872, 34, { fill: "var(--bg-panel)", stroke: "var(--ev-d)", sw: 1.2, rx: 6 });
    s += txt(460, 429, "跨仓边界：FlashMLA 不含 Lightning Indexer / Top-K 选择器 — 由 DeepInfer(index_attn.py) + DeepSelect 算出 indices 后传入本核", { size: 10.2, weight: 600, anchor: "middle", fill: "var(--ev-d)" });

    s += "</svg>";
    return s;
  }

  // =========================================================================
  // 7. Ch 06 · 图 5b — SM100 head64 5 角色并发流水线与 mbarrier 接力
  // =========================================================================
  function renderCh06Pipe(id, focus) {
    const H = 468;
    const isAll = focus === "all";
    const op = (role) => (isAll || focus === role ? 1 : 0.24);

    let s = svgOpen(id, 920, H, "SM100 head64 Sparse Decode 5 角色并发流水线与 mbarrier 接力");
    s += txt(24, 30, "图 5b · SM100 head64 Sparse Decode：5 角色 Warp 特化 + SMEM 218/227 KiB + mbarrier 环流水", { size: 13.5, weight: 700 });
    s += txt(24, 49, "点击上方角色按钮聚焦专属数据通路、寄存器配额与同步屏障（所有缓冲区在单一 CTA 内 3 阶段软件流水）", { size: 11, fill: "var(--text-muted)" });

    // Top chip datapath (y=72..252)
    // Memory stage backgrounds
    s += box(24, 72, 134, 176, { fill: "var(--bg-panel)", stroke: "var(--border)", dash: "4 3", rx: 8 });
    s += txt(91, 90, "HBM Global Mem", { size: 10, weight: 700, anchor: "middle", fill: "var(--text-muted)" });

    s += box(172, 72, 360, 176, { fill: "var(--bg-panel)", stroke: "var(--accent)", sw: 1.4, rx: 8 });
    s += txt(352, 90, "SMEM 218.0 KiB / 上限 227 KiB（union 复用 200 KiB Q/O 与 KV）", { size: 10, weight: 700, anchor: "middle", fill: "var(--accent)" });

    s += box(546, 72, 186, 176, { fill: "var(--bg-panel)", stroke: "var(--ev-c)", sw: 1.3, rx: 8 });
    s += txt(639, 90, "TMEM (512 cols)", { size: 10, weight: 700, anchor: "middle", fill: "var(--ev-c)" });

    s += box(746, 72, 150, 176, { fill: "var(--bg-panel)", stroke: "var(--ev-a)", sw: 1.3, rx: 8 });
    s += txt(821, 90, "Output / Combine", { size: 10, weight: 700, anchor: "middle", fill: "var(--ev-a)" });

    // Role 1: Warp 7 (indices)
    s += `<g opacity="${op("w7")}">`;
    s += box(34, 104, 114, 54, { fill: "var(--bg-code)", stroke: "var(--text-muted)", sw: 1.4 });
    s += txt(91, 125, "Warp 7 (72r)", { size: 10.2, weight: 700, anchor: "middle", mono: true });
    s += txt(91, 141, "block_table 查页", { size: 9.2, anchor: "middle", fill: "var(--text-muted)" });
    s += line(148, 131, 184, 131, { stroke: "var(--text-muted)", sw: 1.5, arrow: `${id}-arr-n` });
    s += box(186, 104, 112, 54, { fill: "var(--bg-code)", stroke: "var(--border)", sw: 1.3 });
    s += txt(242, 123, "tma_coord[4][64]", { size: 9.1, weight: 700, anchor: "middle", mono: true });
    s += txt(242, 138, "+ valid_mask[4]", { size: 9, anchor: "middle", mono: true, fill: "var(--text-muted)" });
    s += txt(242, 152, "bar_coord_ready", { size: 8.4, anchor: "middle", mono: true, fill: "var(--ev-d)" });
    s += `</g>`;

    // Role 2: Warp 5 (TMA gather4)
    s += `<g opacity="${op("w5")}">`;
    s += box(34, 174, 114, 58, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.4 });
    s += txt(91, 196, "Warp 5 · TMA", { size: 10.2, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-b)" });
    s += txt(91, 212, "gather4 (288B×4)", { size: 9, anchor: "middle", mono: true, fill: "var(--text-muted)" });
    s += txt(91, 224, "1152B % 128 = 0", { size: 8.4, anchor: "middle", mono: true, fill: "var(--ev-b)" });
    s += line(148, 203, 184, 203, { stroke: "var(--ev-b)", sw: 1.8, arrow: `${id}-arr-b` });
    s += box(186, 174, 112, 58, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.4 });
    s += txt(242, 195, "raw_quant[0..1]", { size: 9.3, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-b)" });
    s += txt(242, 210, "36 KiB × 2 双缓冲", { size: 9, anchor: "middle", fill: "var(--text-muted)" });
    s += txt(242, 224, "bar_raw_ready", { size: 8.4, anchor: "middle", mono: true, fill: "var(--ev-d)" });
    s += line(242, 158, 242, 172, { stroke: "var(--ev-d)", sw: 1.3, dash: "3 2", arrow: `${id}-arr-d` });
    s += `</g>`;

    // Role 3: WG2 (Dequant)
    s += `<g opacity="${op("wg2")}">`;
    s += line(298, 203, 318, 203, { stroke: "var(--ev-c)", sw: 1.6, arrow: `${id}-arr-c` });
    s += box(320, 104, 200, 128, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.6 });
    s += txt(420, 128, "WG2 (128T · 208 regs)", { size: 10.4, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-c)" });
    s += txt(420, 148, "PRMT + cvt.rn.bf16x2", { size: 9.6, anchor: "middle", mono: true });
    s += txt(420, 166, "SW128 XOR STS.128 写回", { size: 9.6, anchor: "middle", fill: "var(--text-muted)" });
    s += box(334, 178, 172, 42, { fill: "var(--bg-panel)", stroke: "var(--ev-c)", rx: 5 });
    s += txt(420, 196, "dequant[0..1] · 64 KiB × 2", { size: 9.3, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-c)" });
    s += txt(420, 212, "bar_dequant_ready", { size: 8.5, anchor: "middle", mono: true, fill: "var(--ev-d)" });
    s += `</g>`;

    // Role 4: Warp 4 (UMMA tcgen05)
    s += `<g opacity="${op("w4")}">`;
    s += line(520, 168, 558, 168, { stroke: "var(--danger)", sw: 2, arrow: `${id}-arr-r` });
    s += box(560, 104, 158, 128, { fill: "rgba(248,81,73,0.12)", stroke: "var(--danger)", sw: 1.8 });
    s += txt(639, 128, "Warp 4 · tcgen05", { size: 10.4, weight: 700, anchor: "middle", mono: true, fill: "var(--danger)" });
    s += txt(639, 146, "单线程异步发射 UMMA", { size: 9.3, anchor: "middle", fill: "var(--text-muted)" });
    s += box(572, 158, 134, 28, { fill: "var(--bg-panel)", stroke: "var(--danger)", rx: 4 });
    s += txt(639, 176, "QKᵀ → TMEM P", { size: 9.5, weight: 700, anchor: "middle", mono: true });
    s += box(572, 192, 134, 28, { fill: "var(--bg-panel)", stroke: "var(--danger)", rx: 4 });
    s += txt(639, 210, "PV → TMEM O (FP32)", { size: 9.5, weight: 700, anchor: "middle", mono: true });
    s += `</g>`;

    // Role 5: WG0 (Online Softmax + PDL)
    s += `<g opacity="${op("wg0")}">`;
    s += line(718, 168, 756, 168, { stroke: "var(--ev-a)", sw: 2, arrow: `${id}-arr-a` });
    s += box(758, 104, 126, 128, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.7 });
    s += txt(821, 126, "WG0 (128T·224r)", { size: 9.9, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-a)" });
    s += txt(821, 146, "Online Softmax", { size: 9.8, weight: 600, anchor: "middle" });
    s += txt(821, 162, "滞后 rescale_O", { size: 9.2, anchor: "middle", mono: true, fill: "var(--ev-a)" });
    s += txt(821, 178, "(隐藏 exp2 延迟)", { size: 8.8, anchor: "middle", fill: "var(--text-muted)" });
    s += box(768, 190, 106, 30, { fill: "var(--bg-panel)", stroke: "var(--ev-a)", sw: 1.1, rx: 6 });
    s += txt(821, 203, "PDL 提前唤醒", { size: 8.8, weight: 700, anchor: "middle", fill: "var(--ev-a)" });
    s += txt(821, 215, "Combine 核", { size: 8.8, weight: 700, anchor: "middle", fill: "var(--ev-a)" });
    s += `</g>`;

    // Bottom: 5-lane concurrent software pipeline Gantt (y=266..446)
    s += box(24, 266, 872, 182, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 9 });
    s += txt(42, 289, "并行节拍图：同一时刻 5 个硬件角色处于不同迭代 k / k+1 / k+2（通过 mbarrier 环无锁交接）", { size: 11, weight: 700 });

    const lanes = [
      { id: "w7", y: 304, lbl: "Warp 7 (索引)", col: "var(--text-muted)", bg: "var(--bg-code)", off: 0 },
      { id: "w5", y: 332, lbl: "Warp 5 (TMA)", col: "var(--ev-b)", bg: "var(--ev-b-bg)", off: 1 },
      { id: "wg2", y: 360, lbl: "WG2 (反量化)", col: "var(--ev-c)", bg: "var(--ev-c-bg)", off: 2 },
      { id: "w4", y: 388, lbl: "Warp 4 (UMMA)", col: "var(--danger)", bg: "rgba(248,81,73,0.16)", off: 3 },
      { id: "wg0", y: 416, lbl: "WG0 (Softmax)", col: "var(--ev-a)", bg: "var(--ev-a-bg)", off: 4 },
    ];
    const gx0 = 176, bw = 88, gap = 8, stagger = 52;
    lanes.forEach((ln) => {
      s += `<g opacity="${op(ln.id)}">`;
      s += txt(160, ln.y + 16, ln.lbl, { size: 10, weight: 700, anchor: "end", mono: true, fill: ln.col });
      for (let b = 0; b < 3; b++) {
        const bx = gx0 + ln.off * stagger + b * (bw + gap);
        if (bx + bw > 880) continue;
        s += box(bx, ln.y, bw, 22, { fill: ln.bg, stroke: ln.col, sw: 1.2, rx: 4 });
        s += txt(bx + bw / 2, ln.y + 15, `Iter k+${b}`, { size: 9.4, weight: 700, anchor: "middle", mono: true, fill: ln.col });
      }
      s += `</g>`;
    });
    // Vertical snapshot dashed line showing true concurrency across different iterations
    s += line(430, 300, 430, 440, { stroke: "var(--accent)", sw: 1.6, dash: "4 3" });
    s += pill(374, 291, 112, 16, "同一周期跨迭代重叠", { fill: "var(--bg-code)", stroke: "var(--accent)", color: "var(--accent)", size: 8.5, mono: false });

    s += "</svg>";
    return s;
  }

  // =========================================================================
  // 8. Ch 12 · 图 13 — KV Cache 双物种分流与三类命中决策
  // =========================================================================
  function renderCh12Bifur(id, mode) {
    const H = 468;
    let s = svgOpen(id, 920, H, "KV Cache 双物种分流与三类命中决策");

    s += txt(24, 30, "图 13 · KV Cache 最核心的架构分叉：Global KV 与 SWA 状态是两个完全不同的物种", { size: 13.5, weight: 700 });
    s += txt(24, 49, "切分存储命运：Global KV 随 N 线性增长上 3FS 共享；SWA 是 O(1) 定长边界状态，只留 DRAM，永不落 3FS SSD", { size: 11, fill: "var(--text-muted)" });

    // Top half: Two-species bifurcation (y=68..224)
    s += box(24, 68, 424, 154, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.6, rx: 9 });
    s += txt(42, 92, "物种 A · Global KV（可跨请求前缀共享）", { size: 12, weight: 700, fill: "var(--ev-a)" });
    s += txt(42, 114, "• 来源：L2/L8/L14 (m=2) + L20 (m=1) = 890 B/tok", { size: 10.4, mono: true });
    s += txt(42, 134, "• 粒度：128-tok 页块 = 113,920 → 114,048 B", { size: 10.4, mono: true });
    s += txt(42, 154, "• 增长：O(N) 线性（128K≈114 MiB，1M≈933 MiB）", { size: 10.4 });
    s += box(42, 168, 388, 38, { fill: "var(--bg-panel)", stroke: "var(--ev-a)", rx: 6 });
    s += txt(236, 185, "HBM BuddyBlockAllocator (ref_count Prefix Fork)", { size: 9.9, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-a)" });
    s += txt(236, 199, "↔ 3FS vnext 专用持久化池（100 PiB · 10+2 EC）", { size: 9.6, anchor: "middle", fill: "var(--text-muted)" });

    s += box(472, 68, 424, 154, { fill: "var(--ev-d-bg)", stroke: "var(--ev-d)", sw: 1.6, rx: 9 });
    s += txt(490, 92, "物种 B · SWA State（仅定长滑窗边界状态）", { size: 12, weight: 700, fill: "var(--ev-d)" });
    s += txt(490, 114, "• Stored 区：Enc L0–L19 · 134 tok ≈ 1.35–1.42 MiB", { size: 10.4, mono: true });
    s += txt(490, 134, "• Dropped 区：Dec L20–L39 + ca/ica_state（不存）", { size: 10.4, mono: true });
    s += txt(490, 154, "• 增长：O(1) 恒定，与上下文长度 N 无关！", { size: 10.4, weight: 700, fill: "var(--ev-d)" });
    s += box(490, 168, 388, 38, { fill: "var(--bg-panel)", stroke: "var(--ev-d)", rx: 6 });
    s += txt(684, 185, "本机 Host DRAM 短期池 + 400G VLAN 跨机拉取", { size: 9.9, weight: 700, anchor: "middle", fill: "var(--ev-d)" });
    s += txt(684, 199, "🚫 永不写入 3FS SSD（避免海量碎片写入放大）", { size: 9.6, weight: 700, anchor: "middle", fill: "var(--danger)" });

    // Bottom half: Interactive 3-case request timeline (y=242..448)
    s += box(24, 242, 872, 206, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 9 });
    const cTitle =
      mode === "both"
        ? "Case 1 · Global KV + SWA 双命中（最优热路径：前缀 0 重算）"
        : mode === "gonly"
        ? "Case 2 · 仅 Global 命中（DRAM SWA 过期 → 回退 128 tok 救回 128K 缓存！）"
        : "Case 3 · 冷启动未命中（全量 Prefill → 双物种分流落位）";
    s += txt(42, 268, cTitle, { size: 12, weight: 700, fill: mode === "both" ? "var(--ev-a)" : mode === "gonly" ? "var(--ev-d)" : "var(--ev-b)" });

    // Token ribbon [42..878] (w=836)
    const rx = 42, rw = 836, ry = 288, rh = 58;
    if (mode === "both") {
      s += box(rx, ry, 540, rh, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.6 });
      s += txt(rx + 270, ry + 24, "前缀 0 … H−1（Global 命中 3FS + SWA 命中 DRAM）", { size: 11, weight: 700, anchor: "middle", fill: "var(--ev-a)" });
      s += txt(rx + 270, ry + 43, "GDR 逐层换入 Global KV + 400G VLAN 拉 1.42 MiB SWA · 0 FLOPs 重算", { size: 9.8, anchor: "middle", fill: "var(--text-muted)" });

      s += box(rx + 548, ry, 180, rh, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.5 });
      s += txt(rx + 638, ry + 24, "新后缀 (Enc)", { size: 10.8, weight: 700, anchor: "middle", fill: "var(--ev-b)" });
      s += txt(rx + 638, ry + 43, "增量 Prefill", { size: 9.8, anchor: "middle", fill: "var(--text-muted)" });

      s += box(rx + 736, ry, 100, rh, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.5 });
      s += txt(rx + 786, ry + 24, "Dec 重放", { size: 10.5, weight: 700, anchor: "middle", fill: "var(--ev-c)" });
      s += txt(rx + 786, ry + 43, "140 tok", { size: 9.8, anchor: "middle", mono: true, fill: "var(--text-muted)" });
    } else if (mode === "gonly") {
      s += box(rx, ry, 424, rh, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.6 });
      s += txt(rx + 212, ry + 24, "前缀 0 … H−129（3FS Global 仍完整复用）", { size: 10.8, weight: 700, anchor: "middle", fill: "var(--ev-a)" });
      s += txt(rx + 212, ry + 43, "0 FLOPs 重算 · 救回 ~99.9% 长前缀成本！", { size: 9.8, anchor: "middle", fill: "var(--ev-a)" });

      s += box(rx + 432, ry, 146, rh, { fill: "rgba(248,81,73,0.16)", stroke: "var(--danger)", sw: 2 });
      s += txt(rx + 505, ry + 22, "↺ 回退 128 tok", { size: 10.8, weight: 700, anchor: "middle", fill: "var(--danger)" });
      s += txt(rx + 505, ry + 41, "重建 Enc SWA", { size: 9.6, anchor: "middle", fill: "var(--text)" });
      s += txt(rx + 505, ry + 53, "(O(1) 代价)", { size: 8.6, anchor: "middle", fill: "var(--danger)" });

      s += box(rx + 586, ry, 148, rh, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.5 });
      s += txt(rx + 660, ry + 24, "新后缀 (Enc)", { size: 10.8, weight: 700, anchor: "middle", fill: "var(--ev-b)" });
      s += txt(rx + 660, ry + 43, "拼入同次前向", { size: 9.8, anchor: "middle", fill: "var(--text-muted)" });

      s += box(rx + 742, ry, 94, rh, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.5 });
      s += txt(rx + 789, ry + 24, "Dec 重放", { size: 10.5, weight: 700, anchor: "middle", fill: "var(--ev-c)" });
      s += txt(rx + 789, ry + 43, "140 tok", { size: 9.8, anchor: "middle", mono: true, fill: "var(--text-muted)" });
    } else {
      s += box(rx, ry, 720, rh, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.6 });
      s += txt(rx + 360, ry + 24, "全长 Prompt 0 … N−1（Encoder Prefill · ~8B 激活）", { size: 11.2, weight: 700, anchor: "middle", fill: "var(--ev-b)" });
      s += txt(rx + 360, ry + 43, "产出 Global KV (890 B/tok) + Enc SWA 尾部 StateBlock (1.42 MiB)", { size: 9.8, anchor: "middle", fill: "var(--text-muted)" });

      s += box(rx + 728, ry, 108, rh, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", sw: 1.5 });
      s += txt(rx + 782, ry + 24, "Dec 重放", { size: 10.5, weight: 700, anchor: "middle", fill: "var(--ev-c)" });
      s += txt(rx + 782, ry + 43, "140 tok", { size: 9.8, anchor: "middle", mono: true, fill: "var(--text-muted)" });
    }

    // Lifecycle footer steps
    const steps =
      mode === "both"
        ? ["① 前缀哈希 CHECK（只查元数据）", "② GDR 换入 + VLAN 拉 SWA", "③ P→D 传 Global + StateBlock", "④ 结束时引用归零，增量异步写回"]
        : mode === "gonly"
        ? ["① SWA DRAM TTL 已淘汰", "② 命中长度安全回退 128 tok", "③ 重建 Enc SWA 并拼入新后缀", "④ 新 SWA 刷新回本机 DRAM 池"]
        : ["① 按 128-tok 粒度分块 (KVSTORE_GRAIN)", "② Global KV 异步 10+2 EC 写回 3FS", "③ SWA 仅存本机 DRAM (分钟级 TTL)", "④ Dec SWA 结束立即丢弃"];
    steps.forEach((st, i) => {
      const sx = 42 + i * 212;
      s += box(sx, 368, 200, 44, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 6 });
      s += txt(sx + 100, 394, st, { size: 9.4, weight: 600, anchor: "middle", fill: "var(--text)" });
      if (i < 3) s += line(sx + 200, 390, sx + 212, 390, { stroke: "var(--text-muted)", sw: 1.4, arrow: `${id}-arr-n` });
    });
    s += txt(42, 434, "注：压缩边界天然对齐 KVSTORE_GRAIN = 128，故 ca_state / ica_state 无跨块依赖，无需持久化。", { size: 9.8, mono: true, fill: "var(--text-dim)" });

    s += "</svg>";
    return s;
  }

  // =========================================================================
  // 9. Ch 12 · 图 2.2 — 3FS vnext 旁路直连 Chunk API + 10+2 EC 削尾
  // =========================================================================
  function renderCh12ThreeFs(id, mode) {
    const H = 472;
    const isRead = mode === "read";
    let s = svgOpen(id, 920, H, "3FS vnext 直连 Chunk API 与 10+2 EC 并发削尾");

    s += txt(24, 30, "图 2.2 · 3FS vnext 核心架构：旁路 FUSE/MDS 直连 Chunk API · 10+2 EC 并发削尾 · ChunkEngine", { size: 13.5, weight: 700 });
    s += txt(24, 49, "专用 3FS 集群（~300 节点 / 100 PiB，每机 20×30.73TB SSD，400 Gbps / 8 卡 RDMA 直连）", { size: 11, fill: "var(--text-muted)" });

    // Top演进对比条: Old main crossed out vs vnext bypass
    s += box(24, 68, 872, 74, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 9 });
    s += txt(42, 92, "旧 main（已弃热路径）", { size: 10.2, fill: "var(--text-dim)" });
    s += box(196, 77, 420, 22, { fill: "var(--bg-code)", stroke: "var(--border-soft)", dash: "4 3", rx: 4 });
    s += txt(406, 92, "FUSE / USRBIO  →  Metadata Server (FDB 文件树锁)  →  SSD", { size: 9.8, anchor: "middle", fill: "var(--text-dim)" });
    s += line(202, 88, 610, 88, { stroke: "var(--danger)", sw: 1.5 });

    s += txt(42, 124, "现行 vnext 旁路", { size: 10.4, weight: 700, fill: "var(--ev-a)" });
    s += box(196, 108, 494, 24, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.5, rx: 5 });
    s += txt(443, 124, "libhf3fs_kvcache.so  ──(RDMA 直连 Chunk API，零 FUSE/MDS)──►  storage_main", { size: 10, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-a)" });
    s += box(706, 108, 174, 24, { fill: "var(--bg-code)", stroke: "var(--border)", rx: 5 });
    s += txt(793, 124, "mgmtd+FDB 仅控面路由", { size: 9.4, anchor: "middle", fill: "var(--text-muted)" });

    // Three core columns (y=158..444)
    // Col 1: 4 Chunk prefixes (x=24..286)
    s += box(24, 158, 262, 286, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 9 });
    s += txt(40, 182, "① 4 类 Chunk 前缀隔离", { size: 11.4, weight: 700 });
    s += txt(40, 199, "物理隔离 BlobKV (0x00..0x03)", { size: 9.5, mono: true, fill: "var(--text-dim)" });
    const pfxs = [
      { code: "0x10", name: "KvDataChunk", desc: "<64KB 小对象 · CR 链复制", col: "var(--ev-b)", bg: "var(--ev-b-bg)" },
      { code: "0x11", name: "KvMetaChunk", desc: "etag / root / depth / ec_groups", col: "var(--ev-c)", bg: "var(--ev-c-bg)" },
      { code: "0x12", name: "KvGcChunk", desc: "EC 切换与清理期间 GC 跟踪", col: "var(--ev-d)", bg: "var(--ev-d-bg)" },
      { code: "0x13", name: "KvECFragment", desc: "≥64KB 大块 · 10+2 EC 分片", col: "var(--ev-a)", bg: "var(--ev-a-bg)" },
    ];
    pfxs.forEach((p, i) => {
      const py = 216 + i * 52;
      s += box(40, py, 230, 44, { fill: p.bg, stroke: p.col, sw: p.code === "0x13" ? 1.8 : 1.1, rx: 6 });
      s += pill(48, py + 11, 44, 22, p.code, { fill: "var(--bg-panel)", stroke: p.col, color: p.col, size: 9.8 });
      s += txt(102, py + 20, p.name, { size: 10.4, weight: 700, mono: true });
      s += txt(102, py + 35, p.desc, { size: 9, fill: "var(--text-muted)" });
    });

    // Col 2: 10+2 EC quorum (x=302..612)
    s += box(302, 158, 310, 286, { fill: "var(--bg-panel)", stroke: isRead ? "var(--ev-a)" : "var(--accent)", sw: 1.5, rx: 9 });
    s += txt(318, 182, isRead ? "② 读削尾：ReadQuorum (发11取10)" : "② 写编码：ISA-L 10+2 EC 旋转分发", { size: 11.2, weight: 700, fill: isRead ? "var(--ev-a)" : "var(--accent)" });
    s += txt(318, 200, "113,920 B → 12 shard × 11,392 B (1.2× 空间)", { size: 9.4, mono: true, fill: "var(--text-muted)" });

    // 12 disk tiles (4 cols x 3 rows)
    for (let i = 0; i < 12; i++) {
      const col = i % 4, row = Math.floor(i / 4);
      const dx = 318 + col * 71, dy = 216 + row * 48;
      const isParity = i >= 10;
      const isSlow = isRead && i === 3;
      const isUnused = isRead && i === 11;
      const fill = isSlow ? "rgba(248,81,73,0.2)" : isUnused ? "var(--bg-code)" : isParity ? "var(--ev-d-bg)" : "var(--ev-a-bg)";
      const stroke = isSlow ? "var(--danger)" : isUnused ? "var(--border)" : isParity ? "var(--ev-d)" : "var(--ev-a)";
      s += box(dx, dy, 63, 40, { fill, stroke, sw: isSlow ? 1.8 : 1.1, dash: isUnused ? "3 2" : "", rx: 5 });
      s += txt(dx + 31.5, dy + 17, isParity ? `P${i - 9}` : `D${i}`, { size: 10.2, weight: 700, anchor: "middle", mono: true, fill: isSlow ? "var(--danger)" : isUnused ? "var(--text-dim)" : isParity ? "var(--ev-d)" : "var(--ev-a)" });
      s += txt(dx + 31.5, dy + 32, isSlow ? "18ms 慢盘" : isUnused ? "备用未发" : isRead ? "2.1ms ✓" : "11.4KB", { size: 8.4, anchor: "middle", mono: true, fill: isSlow ? "var(--danger)" : "var(--text-muted)" });
    }

    s += box(318, 366, 278, 64, { fill: "var(--bg-code)", stroke: isRead ? "var(--ev-a)" : "var(--border-soft)", rx: 6 });
    if (isRead) {
      s += txt(330, 386, "✓ 凑齐先到的 10 个 ETag 匹配分片立即返回", { size: 9.8, weight: 700, fill: "var(--ev-a)" });
      s += txt(330, 404, "• D3 慢盘抖动被 P1 免费掩盖（零长尾阻塞）", { size: 9.4, fill: "var(--text-muted)" });
      s += txt(330, 420, "• 若缺数据片则 EC 解码 + CRC32C combine", { size: 9.4, fill: "var(--text-muted)" });
    } else {
      s += txt(330, 386, "✓ 1.2× 空间开销 vs 3 副本 3.0×（省 60% SSD）", { size: 9.8, weight: 700, fill: "var(--accent)" });
      s += txt(330, 404, "• 静态链接 ISA-L 编码，按 ecOffset 旋转打散", { size: 9.4, fill: "var(--text-muted)" });
      s += txt(330, 420, "• 最多容忍任意 2 盘同时损坏/失联无损恢复", { size: 9.4, fill: "var(--text-muted)" });
    }

    // Col 3: ChunkEngine + gc_worker (x=628..896)
    s += box(628, 158, 268, 286, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 9 });
    s += txt(644, 182, "③ ChunkEngine + GC 服务", { size: 11.4, weight: 700 });
    s += txt(644, 199, "Rust + io_uring + O_DIRECT + RocksDB", { size: 9.2, mono: true, fill: "var(--text-dim)" });

    s += box(644, 216, 236, 66, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 6 });
    s += txt(656, 235, "30 TB SSD 盘内分层", { size: 10.2, weight: 700 });
    s += txt(656, 252, "→ 256 Files/尺寸档 (11 档标准尺寸)", { size: 9.2, mono: true, fill: "var(--text-muted)" });
    s += txt(656, 268, "→ Group 256 Chunks (__builtin_ctz)", { size: 9.2, mono: true, fill: "var(--text-muted)" });

    s += box(644, 292, 236, 68, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", rx: 6 });
    s += txt(656, 311, "原子写 & 无锁读", { size: 10.2, weight: 700, fill: "var(--ev-b)" });
    s += txt(656, 328, "1. 先写新物理盘位 (CoW 零覆盖)", { size: 9.2, fill: "var(--text-muted)" });
    s += txt(656, 344, "2. RocksDB WriteBatch 提交 + Arc 读", { size: 9.2, fill: "var(--text-muted)" });

    s += box(644, 370, 236, 60, { fill: "var(--ev-d-bg)", stroke: "var(--ev-d)", rx: 6 });
    s += txt(656, 389, "gc_worker_main (每机 1 实例)", { size: 10, weight: 700, mono: true, fill: "var(--ev-d)" });
    s += txt(656, 406, "300s 周期 · 0.9 水位 · root/table 配额", { size: 9.1, fill: "var(--text-muted)" });
    s += txt(656, 421, "PriorityCalculator → 条件 CAS 删除", { size: 9.1, fill: "var(--text-muted)" });

    s += "</svg>";
    return s;
  }

  // =========================================================================
  // Registry of all 9 Precision Interactive Blueprints
  // =========================================================================
  const BLUEPRINTS = {
    "ch02-ced-yoco": {
      title: "图 2 · CED 2D 时空截断与两处 SWA Bounded Replay",
      tabs: [
        {
          id: "prefill",
          label: "① Prefill 截断（~8B）",
          render: (id) => renderCh02Ced(id, "prefill"),
          takeaway: "<b>一眼看懂：</b>Prefill 时只有 L0–L19（Encoder）和 L20 投影处理 100% token；<b>L21–L39 前 98.3% token 被 YoCo 直接跳过</b>，末尾 140 tok 才走完 Decoder 产出首 token。",
        },
        {
          id: "decode",
          label: "② Decode 步进（~16B）",
          render: (id) => renderCh02Ced(id, "decode"),
          takeaway: "<b>一眼看懂：</b>Decode 每步必须垂直贯通 <b>全部 40 层 + 3 层 DSpark</b>，所以激活参数是 Prefill 的 2 倍（~16B）；历史前缀则全靠稀疏 Top-512 从 HBM 拉取。",
        },
        {
          id: "hit",
          label: "③ 3FS 命中·SWA 缺失重放",
          render: (id) => renderCh02Ced(id, "hit"),
          takeaway: "<b>一眼看懂：</b>即使 DRAM SWA 过期，也不必废掉 128K 的 3FS Global KV 缓存——只需在末尾 <b>回退重放 128 tok</b> 即可重建 Encoder SWA（代价仅 ~0.1%）。",
        },
      ],
    },
    "ch02-csa2-funnel": {
      title: "图 4 · CSA2 40 层复用脊柱 · Pre-RoPE 分叉 · 两级稀疏漏斗",
      tabs: [
        {
          id: "128k",
          label: "128K 上下文（漏斗 8×）",
          render: (id) => renderCh02Csa2(id, "128k"),
          takeaway: "<b>核心洞察：</b>36/40 层不存 Global KV，30/40 层不算 Indexer；L20 先把 128K 压成 16,384 候选池，后续 4 个 Reindex 层全部退化为 <b>O(1)</b> 池内重选。",
        },
        {
          id: "1m",
          label: "1M 上下文（漏斗 64×）",
          render: (id) => renderCh02Csa2(id, "1m"),
          takeaway: "<b>核心洞察：</b>1M 超长上下文 Global KV 总计仅 <b>933.2 MB/req</b>；L20 候选池压缩率达 <b>64×</b>，且末块保护不变量保证最新未满 8 的 token 绝不会被丢弃。",
        },
      ],
    },
    "ch03-moe-arch": {
      title: "图 3 · MoE 双模态选权解耦 · 非对称精度 · EP64 重叠",
      tabs: [
        {
          id: "flow",
          label: "① 选权解耦 + 非对称精度",
          render: (id) => renderCh03Moe(id, "flow"),
          takeaway: "<b>一眼看懂：</b>两条最关键的走线——<b>琥珀线（sᵢ+bias）只管选哪 6 个专家</b>，<b>绿线绕过 bias 回查无偏 sᵢ 算权重</b>；384 路由专家用 MXFP4 省带宽，1 共享专家用 FP8 与 Combine 并行零通信。",
        },
        {
          id: "ep",
          label: "② EP64 重叠 & P/D 瓶颈翻转",
          render: (id) => renderCh03Moe(id, "ep"),
          takeaway: "<b>一眼看懂：</b>Prefill 大 batch 是 <b>Compute-bound</b>（TBO 藏通信）；EP64 Decode 每专家仅 ~6.4 tok 是 <b>MXFP4 权重带宽受限</b>（比 FP8 少读 48.5% 字节）。",
        },
      ],
    },
    "ch04-engram-async": {
      title: "图 8 · Engram 跨 14 层零停顿 RDMA 预取与门控解剖",
      tabs: [
        {
          id: "txt",
          label: "文本 Token（异步预取 + 注入）",
          render: (id) => renderCh04Engram(id, "txt"),
          takeaway: "<b>一眼看懂：</b>查表只依赖 Token ID 不依赖隐状态 → L0 启动前就发起单边 RDMA GET，把 183 GiB DRAM 查表 <b>完全掩盖在 L0 / L0–L13 之下</b>；真瓶颈是 256B 小包 NIC Mpps。",
        },
        {
          id: "img",
          label: "图像 Token（哨兵置 0 拦截）",
          render: (id) => renderCh04Engram(id, "img"),
          takeaway: "<b>一眼看懂：</b>图像 patch token 不对应自然语言 N-gram，<code>embed_hook</code> 通过哨兵强制把门控 <code>αₜ=0</code>，彻底阻断错误查表污染残差主干。",
        },
      ],
    },
    "ch04-mhc-singlepass": {
      title: "图 9 · Single-Pass mHC 移位破除 RAW 依赖（20d → 10d）",
      tabs: [
        {
          id: "both",
          label: "上下对比（20d vs 10d）",
          render: (id) => renderCh04Mhc(id, "both"),
          takeaway: "<b>一眼看懂：</b>传统 mHC 卡在 <b>Xₗ 落盘 RAW 依赖墙</b>，不得不 3 核读写 HBM 共 20d；Single-Pass 把 Pre 移位一格改用上一层 <b>Aₗ₋₁</b>，1 趟流式遍历压到 <b>10d 物理下界</b>。",
        },
        {
          id: "v4",
          label: "聚焦 V4 传统 3 核",
          render: (id) => renderCh04Mhc(id, "v4"),
          takeaway: "<b>瓶颈诊断：</b>传统路径里 <code>Xₗ</code>（40 KiB/tok）必须先写回 HBM，K2 和 K3 再反复读回两遍，造成 200 KiB/tok 的巨额带宽浪费。",
        },
        {
          id: "sp",
          label: "聚焦 V4.1 Mega-mHC",
          render: (id) => renderCh04Mhc(id, "sp"),
          takeaway: "<b>工程落地：</b><code>77/80</code> 子层入口直走单个 <code>deep_gemm.mega_mhc</code>（Split-K=16 铺满 SM），仅 L0 / L1 / L14 因 Engram 外部钩子回退拆分。",
        },
      ],
    },
    "ch06-sm90-vs-sm100-tmem": {
      title: "图 5a · SM90 vs SM100 微架构代差与 TMEM 512 列切分",
      tabs: [
        {
          id: "dec",
          label: "head64 Decode (1-CTA)",
          render: (id) => renderCh06Tmem(id, "dec"),
          takeaway: "<b>一眼看懂：</b>SM100 把 <code>O (64×512 FP32)</code> 搬出寄存器文件放进独立 <b>TMEM [0..256)</b>，配合 3-WG 动态寄存器重配达成零 Spill，并由 Dual-GEMM 双轨把搬运摊薄 64×。",
        },
        {
          id: "f1",
          label: "fused 1-CTA (双缓冲 P₀/P₁)",
          render: (id) => renderCh06Tmem(id, "f1"),
          takeaway: "<b>空间巧思：</b>1-CTA fused（B=64）刚好把尾部 128 列拆成 <b>P₀ [384..448) + P₁ [448..512)</b> 双缓冲，彻底免除 <code>bar_tP_empty</code> 等待。",
        },
        {
          id: "f2",
          label: "fused 2-CTA (B=96 单缓冲)",
          render: (id) => renderCh06Tmem(id, "f2"),
          takeaway: "<b>取舍权衡：</b>2-CTA（B=96）更大 tile 需要 96 列 <code>P₀ [384..480)</code>，无法双缓冲，只能留 32 列空闲并依赖 <code>bar_tP_empty</code> 显式同步。",
        },
      ],
    },
    "ch06-sm100-pipeline": {
      title: "图 5b · SM100 head64 5 角色并发流水线与 mbarrier 接力",
      tabs: [
        { id: "all", label: "全流水并发", render: (id) => renderCh06Pipe(id, "all"), takeaway: "<b>一眼看懂：</b>同一周期内 5 个角色各跑不同迭代 <code>k / k+1 / k+2</code>，靠 <code>mbarrier</code> 环无锁交接，把 HBM 访存与 FP4 反量化藏在 UMMA 背后。" },
        { id: "w7", label: "Warp 7 索引", render: (id) => renderCh06Pipe(id, "w7"), takeaway: "<b>Warp 7 (72r)：</b>查 <code>block_table</code> 转换物理页号写入 <code>tma_coord[4][64]</code> 与 <code>valid_mask</code>，发射 <code>bar_coord_ready</code>。" },
        { id: "w5", label: "Warp 5 TMA", render: (id) => renderCh06Pipe(id, "w5"), takeaway: "<b>Warp 5 (72r)：</b><code>tma_gather4</code> 一次抓 4 行（<code>V41_FP4: 4×288B=1152B</code>，天然 128B 对齐零 padding）进 <code>raw_quant</code> 双缓冲。" },
        { id: "wg2", label: "WG2 反量化", render: (id) => renderCh06Pipe(id, "wg2"), takeaway: "<b>WG2 (128T·208r)：</b><code>PRMT + cvt.rn.bf16x2</code> 原生转换并用 <code>SW128 XOR STS.128</code> 零冲突写回 <code>dequant[0..1]</code>。" },
        { id: "w4", label: "Warp 4 UMMA", render: (id) => renderCh06Pipe(id, "w4"), takeaway: "<b>Warp 4 (72r)：</b>单线程异步发射 <code>tcgen05</code> 的 <code>QKᵀ → TMEM P</code> 与 <code>PV → TMEM O</code>，不占用 WG0/WG2 寄存器。" },
        { id: "wg0", label: "WG0 Softmax+PDL", render: (id) => renderCh06Pipe(id, "wg0"), takeaway: "<b>WG0 (128T·224r)：</b>Online Softmax + 滞后 <code>rescale_O</code> 隐藏 <code>exp2</code> 延迟，末尾用 PDL 提前唤醒 Combine 核。" },
      ],
    },
    "ch12-kv-bifurcation": {
      title: "图 13 · KV Cache 双物种分流与三类命中决策",
      tabs: [
        { id: "both", label: "Case 1：双命中", render: (id) => renderCh12Bifur(id, "both"), takeaway: "<b>最优热路径：</b>Global KV 逐层 GDR 换入 + SWA 400G VLAN 拉取 1.42 MiB，前缀 <b>0 FLOPs 重算</b>。" },
        { id: "gonly", label: "Case 2：仅 Global 命中 (回退 128)", render: (id) => renderCh12Bifur(id, "gonly"), takeaway: "<b>关键设计：</b>SWA 短期 DRAM 过期不会导致 128K 缓存失效——命中长度安全<b>回退 128 tok</b> 重建 Enc SWA，用 O(1) 代价保住 99.9% 复用。" },
        { id: "miss", label: "Case 3：冷启动未命中", render: (id) => renderCh12Bifur(id, "miss"), takeaway: "<b>落位分流：</b>Global KV 按 128-tok 页块走 10+2 EC 写回 3FS；Enc SWA 只留本机 DRAM；Dec SWA 用完即弃。" },
      ],
    },
    "ch12-3fs-vnext-arch": {
      title: "图 2.2 · 3FS vnext 直连 Chunk API 与 10+2 EC 并发削尾",
      tabs: [
        { id: "read", label: "读削尾路径（发 11 取先到 10）", render: (id) => renderCh12ThreeFs(id, "read"), takeaway: "<b>一眼看懂：</b><code>ReadQuorum</code> 并发请求 11 盘，遇到 <code>D3</code> 18ms 慢盘抖动时直接用先到的 <b>10 盘（含 P1）</b>无阻塞还原返回。" },
        { id: "write", label: "写编码路径（ISA-L 10+2）", render: (id) => renderCh12ThreeFs(id, "write"), takeaway: "<b>一眼看懂：</b>绕过 FUSE 与 MDS 文件树锁，直接通过 <code>libhf3fs_kvcache.so</code> 写 <code>0x13</code> EC 分片，仅 <b>1.2× 空间开销</b>（比 3 副本省 60% SSD）。" },
      ],
    },
  };

  window.DEEPSEEK_ARCH_DIAGRAMS = {
    has: (id) => Object.prototype.hasOwnProperty.call(BLUEPRINTS, id),
    meta: (id) => BLUEPRINTS[id] || null,
    mount(host, id) {
      const def = BLUEPRINTS[id];
      if (!def || !host) return false;
      createInteractiveBlueprint(host, def, id);
      return true;
    },
    mountAll(container) {
      if (!container) return;
      container.querySelectorAll("[data-arch-id]").forEach((host) => {
        if (host.dataset.archMounted === "1") return;
        const ok = this.mount(host, host.dataset.archId);
        if (ok) host.dataset.archMounted = "1";
      });
    },
  };
})();
