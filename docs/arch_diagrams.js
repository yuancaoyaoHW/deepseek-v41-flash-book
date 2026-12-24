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

  function svgOpen(id, w, h, label, extraClass = "") {
    return `<svg class="arch-svg${extraClass ? " " + extraClass : ""}" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(label)}">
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

    let layout = "wide";
    const draw = () => {
      const tab = def.tabs.find((t) => t.id === activeTab) || def.tabs[0];
      canvas.innerHTML = tab.draw ? tab.draw(layout) : tab.render(id, layout === "stacked", layout === "split");
      takeaway.innerHTML = tab.takeaway;
      host.querySelectorAll("[data-arch-tab]").forEach((btn) => {
        const active = btn.dataset.archTab === activeTab;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", String(active));
      });
    };

    host.querySelectorAll("[data-arch-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTab = btn.dataset.archTab;
        draw();
      });
    });
    if (def.guided) {
      host.closest(".mermaid-card")?.classList.add("chapter-guide");
      const layoutFor = def.layout || (width => width < 630 ? "stacked" : "wide");
      layout = layoutFor(canvas.clientWidth);
      if (typeof ResizeObserver !== "undefined") {
        new ResizeObserver(([entry]) => {
          const width = entry.contentRect.width;
          if (!width || layoutFor(width) === layout) return;
          layout = layoutFor(width);
          draw();
        }).observe(canvas);
      }
    }
    draw();
  }

  // =========================================================================
  // Keep labels and illustrations in a single, self-contained SVG for export.
  const at = (x, y, content) => `<g transform="translate(${x} ${y})">${content}</g>`;
  function guideOpen(id, w, h, label, rows, stacked) {
    const description = rows.map(([title, first, second]) => title + "。" + first + second).join(" ");
    return `<svg class="arch-svg${stacked ? " guide-stacked" : ""}" xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(label + " " + description)}">
      ${defsBlock(id)}<rect width="${w}" height="${h}" fill="var(--bg-panel)"/>`;
  }

  function guideNotes(i, [heading, first, second]) {
    const muted = { size: 15, fill: "var(--text-muted)" };
    return txt(0, 17, String(i + 1).padStart(2, "0"), {
      size: 14, weight: 600, mono: true, fill: "var(--guide-blue)",
    }) + txt(28, 17, esc(heading), { size: 17, weight: 650, fill: "var(--guide-ink)" }) +
      txt(0, 44, esc(first), muted) + txt(0, 66, esc(second), muted);
  }

  const rule = (x, y, x2, y2) => line(x, y, x2, y2, { stroke: "var(--border-soft)", sw: 1 });

  const blue = "var(--guide-blue)", teal = "var(--guide-teal)", amber = "var(--guide-amber)";
  const sky = "var(--guide-blue-bg)", mint = "var(--guide-teal-bg)", sand = "var(--guide-amber-bg)";
  const ink = "var(--guide-ink)", wire = "var(--guide-wire)", paper = "var(--bg-panel)";
  const labelAt = (x, y, value, fill = ink, size = 14, weight = 550) =>
    txt(x, y, esc(value), { size, weight, anchor: "middle", fill });
  const rect = (x, y, w, h, fill, stroke = "none", rx = 3) =>
    box(x, y, w, h, { fill, stroke, rx, sw: 1.4 });
  const dot = (x, y, r, fill) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`;
  const repeat = (n, draw) => Array.from({length:n}, (_, i) => draw(i)).join("");
  const stroke = (d, color = wire, sw = 1.6, dash = "") => path(d, { stroke: color, sw, dash });
  function arrow(x1, x2, y, color = wire, dash = "") {
    const back = x2 > x1 ? -6 : 6;
    return stroke(`M${x1} ${y}H${x2}`, color, 1.6, dash) +
      stroke(`M${x2 + back} ${y - 5}l${-back} 5l${back} 5`, color);
  }

  // The detailed diagrams need a full 350 × 88 plot beside each explanation.
  function guideFigure(id, stacked, label, rows) {
    const w = stacked ? 360 : 770, step = stacked ? 188 : 114;
    let s = guideOpen(id, w, step * rows.length, label, rows, stacked);
    rows.forEach((row, i) => {
      const y = step * i;
      if (i) s += rule(0, y, w, y);
      s += at(5, y + (stacked ? 12 : 21), guideNotes(i, row));
      s += at(stacked ? 5 : 413, y + (stacked ? 91 : 13), row[3]);
    });
    return s + "</svg>";
  }

  const guideText = (x, y, label, color = "text", anchor = "middle", size = 14) =>
    txt(x, y, label, { size, weight: color === "text-muted" ? 450 : 550, anchor, fill: `var(--${color})` });
  function guideNode(x, y, w, label, color = "b") {
    const tone = { b: "guide-blue", a: "guide-teal", d: "guide-amber", c: "ev-c" }[color];
    return box(x, y, w, 32, {
      fill: tone ? `var(--${tone}-bg)` : "var(--bg-code)",
      stroke: "none", rx: 4,
    }) + guideText(x + w / 2, y + 21, label, tone || "guide-ink");
  }
  const guideArrow = (id, d) => path(d, { stroke: "var(--text-muted)", sw: 1.3, arrow: id + "-arr-n" });
  const guideCount = n => n.toLocaleString("en-US");

  function renderCh02Ced(id, mode, stacked) {
    const arrow = d => guideArrow(id, d);
    if (mode === "decode") {
      return guideFigure(id, stacked, "Decode 单步示例。从刚生成的一个 token 预测下一个，复用已有缓存。", [
        ["把刚生成的 token 作为新输入",
          "假设上一步已经生成了第一个 token。",
          "这一步只把它送入主干，旧记录不用重算。",
          guideNode(0, 26, 210, "已有的 8,192 个位置") +
          guideText(230, 48, "+", "text-muted", "middle", 18) +
          guideNode(250, 26, 100, "新位置", "a")],
        ["新位置走完 40 层",
          "编码器处理新位置，解码器用它查询历史。",
          "每层都能用已有的缓存和当前计算结果。",
          guideNode(0, 5, 154, "编码器  L0–L19", "a") +
          arrow("M 156 21 H 192") + guideNode(196, 5, 154, "解码器  L20–L39", "a") +
          arrow("M 79 52 V 39") + arrow("M 273 52 V 39") + guideNode(0, 55, 350, "从缓存中读取相关的历史信息")],
        ["用这一步的输出预测下一个 token",
          "输出层给出下一步的词表分数。采样后，",
          "新生成的 token 会成为下一步的输入。",
          guideNode(0, 27, 98, "当前输出", "a") + arrow("M 100 43 H 122") +
          guideNode(125, 27, 94, "输出层", "") + arrow("M 221 43 H 243") +
          guideNode(246, 27, 104, "下个 token", "a")],
      ]);
    }
    if (mode === "hit") {
      return guideFigure(id, stacked, "复用 120K 旧前缀，加上 8K 新输入。编码器和解码器重放的位置不同。", [
        ["再接上一段新记录",
          "这次已有 120K 的旧记录，再读入 8K。",
          "旧记录的全局 KV 可以直接从 3FS 取回。",
          guideNode(0, 7, 196, "旧前缀  122,880") + guideNode(205, 7, 145, "新输入  8,192", "a") +
          guideText(175, 70, "合计 131,072 个位置（128K）", "text")],
        ["编码器补旧前缀的末尾",
          "如果旧前缀的局部缓存已过期，就重放它的",
          "最后 128 个位置。旧的全局 KV 保持不变。",
          guideText(98, 19, "旧前缀", "guide-blue") + guideText(278, 19, "新输入", "text-muted") +
          guideNode(0, 32, 83, "复用", "b") + guideNode(87, 32, 109, "重放 128", "d") +
          guideNode(205, 32, 145, "编码 8,192", "a")],
        ["解码器保留整段输入的末尾",
          "新输入已经超过 140 个位置，解码器保留",
          "的查询都在新输入里，用来准备本轮回答。",
          guideText(98, 19, "旧前缀", "text-muted") + guideText(278, 19, "新输入", "guide-teal") +
          guideNode(0, 32, 196, "无需重算", "") +
          guideNode(205, 32, 53, "…", "") + guideNode(262, 32, 88, "留 140", "a")],
      ]);
    }

    // Both bars share a linear scale. Labels stay outside the 1.71% suffix.
    const tail = 350 * 140 / 8192;
    return guideFigure(id, stacked, "Prefill 示例。8,192 个位置都写入全局 KV，末尾 140 个位置发起查询，最后一个位置用于预测。", [
      ["编码器先读完整段记录",
        "前 20 层把每个位置的内容编码成向量。",
        "开头的代号和结尾的问题都经过这一步。",
        guideText(0, 18, "「项目代号是青松」", "guide-blue", "start") +
        guideText(175, 18, "…", "text-muted") + guideText(350, 18, "「代号是什么？」", "guide-teal", "end") +
        arrow("M 63 24 V 43") + arrow("M 292 24 V 43") +
        guideNode(0, 46, 350, "L0–L19   ·   全部 8,192 个位置")],
      ["到了 L20，保存和查询分开",
        "L20 将所有位置的信息写入全局缓存（KV）。",
        "只有末尾 140 个位置继续发起查询（Q）。",
        guideText(0, 15, "可供查询的 KV", "guide-blue", "start") +
        guideText(350, 15, "全部 8,192 个位置", "guide-blue", "end") +
        box(0, 23, 350, 12, { fill: "var(--guide-blue)", stroke: "none", rx: 2 }) +
        guideText(0, 61, "前 8,052 个位置不再发起查询", "text-muted", "start") +
        guideText(350, 61, "末尾 140 个 Q", "guide-teal", "end") +
        box(0, 69, 350 - tail, 12, { fill: "var(--border)", stroke: "none", rx: 2 }) +
        box(350 - tail, 69, tail, 12, { fill: "var(--guide-teal)", stroke: "none", rx: 1 })],
      ["结尾的查询仍能用到开头",
        "解码器各层（L20–L39）共享 L20 写入的 KV。",
        "输出层用最后一个位置预测回答的开头。",
        guideNode(0, 3, 134, "开头的「青松」") + guideNode(216, 3, 134, "最后一个查询", "a") +
        guideText(175, 15, "可选取", "text-muted") + arrow("M 213 26 H 137") +
        arrow("M 283 37 V 52") + guideNode(0, 55, 350, "最后一个位置的输出  →  回答的第一个 token", "")],
    ]);
  }

  function renderCh02Csa2(id, n, stacked) {
    const arrow = d => guideArrow(id, d);
    const blocks = Math.min(n / 8, 2048);
    const pool = guideCount(blocks * 8);
    const total = guideCount(n);
    return guideFigure(id, stacked, `CSA2 最后一个查询。L20 对 ${total} 个位置打分，本层选 512 个位置，后续重选范围为 ${pool} 个位置。`, [
      ["跟踪结尾的一个查询",
        "L20 用索引器给每个可见的全局位置打分。",
        "分数越高，那个位置越有可能被选中。",
        guideNode(0, 5, 132, "最后一个查询", "a") + arrow("M 135 21 H 163") +
        guideNode(166, 5, 184, `${total} 个位置`) +
        guideText(175, 70, "每个位置得到一个相关性分数", "text-muted")],
      ["L20 同时选位置和选块",
        "本层用得分最高的 512 个位置。每 8 个位置",
        "组成一块，最多留 2,048 块供后续层重选。",
        guideNode(0, 27, 108, "L20 的分数", "") +
        arrow("M 110 43 H 130 V 21 H 148") + arrow("M 110 43 H 130 V 65 H 148") +
        guideNode(151, 5, 199, "本层用  ·  512 个位置", "a") +
        guideNode(151, 49, 199, `后续候选  ·  ${guideCount(blocks)} 块`)],
      ["L24 重新选，L25 直接沿用",
        `L24 只给候选中的 ${pool} 个位置重新打分。`,
        "L25–L27 使用 L24 选出的位置，各自算权重。",
        guideNode(0, 5, 161, `${guideCount(blocks)} 块 × 8`) +
        arrow("M 164 21 H 185") + guideNode(188, 5, 162, "L24 重选 512 项", "a") +
        arrow("M 269 39 V 52") + guideNode(188, 55, 162, "L25–L27 沿用", "") +
        guideText(81, 75, "共享 L20 的 KV", "guide-blue")],
      ["注意力还会读取近处的信息",
        "全局分支有机会选中开头的「青松」。",
        "局部分支直接读到结尾的问题。",
        guideNode(0, 5, 164, "全局最多 512 项", "a") + guideNode(186, 5, 164, "局部最多 128 项", "d") +
        arrow("M 82 38 V 47 H 133 V 55") + arrow("M 268 38 V 47 H 217 V 55") +
        guideNode(67, 57, 216, "一起参与注意力计算", "")],
    ]);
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
  // Ch 04 · Engram. Reuse the reader's wide and stacked figure layouts.
  function renderCh04Engram(id, mode, stacked) {
    const arrow = d => guideArrow(id, d);
    if (mode === "prefetch") {
      return guideFigure(id, stacked, "DeepInfer 的异步预取示意，横向长度不代表实测时间。", [
        ["先算地址，再开始跑主干",
          "输入一旦确定，L1 和 L14 各自要读的",
          "24 行就能确定。两层的表和行号各自独立。",
          guideNode(0, 27, 131, "最近 4 个 token") +
          arrow("M 133 43 H 154 V 22 H 176") + arrow("M 154 43 V 66 H 176") +
          guideNode(179, 6, 171, "L1  ·  24 个行号") + guideNode(179, 50, 171, "L14  ·  24 个行号")],
        ["每层只取用到的行",
          "默认 CUDA 路径从主机读 FP8 权重，",
          "从显存取对应的缩放因子，供投影使用。",
          guideNode(0, 5, 163, "主机  ·  183.11 GiB") +
          arrow("M 165 21 H 195") + guideNode(198, 5, 152, "24 × 256 B", "a") +
          guideNode(0, 51, 163, "显存  ·  5.72 GiB") +
          arrow("M 165 67 H 195") + guideNode(198, 51, 152, "24 × 8 B", "a")],
        ["到使用点再等数据",
          "预取和主干计算可以重叠。L1 之前只有",
          "一层计算时间，L14 之前有十四层。",
          guideNode(0, 0, 72, "L0", "") + guideNode(78, 0, 60, "L1", "a") +
          guideNode(144, 0, 139, "L2 – L13", "") + guideNode(289, 0, 61, "L14", "a") +
          guideText(0, 54, "取 L1", "guide-blue", "start") + arrow("M 49 49 H 108 V 35") +
          guideText(0, 81, "取 L14", "guide-blue", "start") + arrow("M 54 76 H 319 V 35")],
      ]);
    }
    if (mode === "img") {
      const strip = (labels, y) => labels.map((t, i) =>
        guideNode(i * 89, y, 82, t, t === "图像" ? "d" : t === "PAD" ? "" : "b")
      ).join("");
      return guideFigure(id, stacked, "图像位置阻断向左回看，图像本身的门值为零。", [
        ["在「丙」处向左看",
          "读到「乙」后遇到图像，回看停止。",
          "更早的「甲」不会跨过图像参与这个短语。",
          strip(["甲", "图像", "乙", "丙"], 5) +
          arrow("M 311 49 V 66 H 181") + guideText(133, 72, "停止", "guide-amber")],
        ["保留右侧文字，左侧补齐",
          "二元组仍是「乙 丙」。三元组补一个 PAD，",
          "四元组补两个。序列开头也用相同补法。",
          strip(["PAD", "PAD", "乙", "丙"], 5) +
          guideText(86, 70, "补齐的两个位置", "text-muted") + guideText(264, 70, "保留的文本", "guide-blue")],
        ["如果当前位置就是图像",
          "图像掩码把 4 个门值全部置零。",
          "当前这一步对 4 条残差流的增量都是零。",
          guideNode(0, 26, 92, "图像", "d") + arrow("M 95 42 H 116") +
          guideNode(119, 26, 118, "g₀ … g₃ = 0", "") + arrow("M 240 42 H 261") +
          guideNode(264, 26, 86, "h′ = h", "a")],
      ]);
    }
    const groups = ["的是 · 苹果", "想到 · 的是 · 苹果", "首先 · 想到 · 的是 · 苹果"];
    const heads = groups.map((label, n) => {
      const y = n * 30;
      return guideText(175, y + 19, label, "text", "end") + arrow(`M 184 ${y + 14} h 24`) +
        Array.from({ length: 8 }, (_, i) => box(217 + 17 * i, y + 5, 13, 18, {
          fill: "var(--guide-blue-bg)", stroke: "var(--guide-blue)", rx: 2, sw: 1,
        })).join("");
    }).join("");
    return guideFigure(id, stacked, "读到苹果时，局部词组选择行号，隐藏状态控制注入量。", [
      ["用短语找到表行",
        "在「苹果」处截取三种长度的结尾。",
        "一个蓝格代表取出一行，每行有 256 个数。",
        heads],
      ["拼接后做一次投影",
        "24 行一起构成一份短语表示。矩阵 wkv",
        "把它变成 4 个用于比较的键和 1 个共享值。",
        guideNode(0, 26, 96, "6,144 维") + arrow("M 99 42 H 124") +
        guideNode(127, 26, 65, "wkv", "") +
        arrow("M 195 42 H 211 V 20 H 229") + arrow("M 211 42 V 65 H 229") +
        guideNode(232, 4, 118, "K₀ K₁ K₂ K₃") + guideNode(232, 49, 118, "共享值 V")],
      ["让上下文决定门值",
        "以第 i 条流为例。比较隐藏状态和对应的键，",
        "将匹配分数变成 0 到 1 之间的一个数。",
        guideNode(0, 4, 117, "当前状态 hᵢ", "d") + guideNode(0, 50, 117, "短语键 Kᵢ") +
        arrow("M 120 20 H 134 V 43 H 149") + path("M 120 66 H 134 V 43", { sw: 1.7 }) +
        guideNode(152, 27, 94, "匹配分数", "") + arrow("M 249 43 H 270") +
        guideNode(273, 27, 77, "门值 gᵢ", "a")],
      ["把值加回残差流",
        "4 条流分别更新，再由 mHC 混合成一份",
        "注意力输入。这个步骤发生在 L1 和 L14。",
        guideNode(0, 27, 159, "hᵢ′ = hᵢ + gᵢ × V", "a") + arrow("M 162 43 H 181") +
        guideNode(184, 27, 68, "mHC", "") + arrow("M 255 43 H 274") +
        guideNode(277, 27, 73, "注意力", "")],
    ]);
  }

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

    s += txt(24, 30, "图 5a · 同一个输出累加器，在两代 GPU 上放在哪里？", { size: 13.5, weight: 700 });
    s += txt(24, 49, "左侧估算用寄存器存放 O 的开销，右侧展示 Blackwell 如何在 TMEM 中分配 O、Q 和 P。", { size: 11, fill: "var(--text-muted)" });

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
    s += txt(254, 162, "地址与流水线状态", { size: 9.2, anchor: "middle", fill: "var(--danger)" });

    // Spill arrow
    s += line(183, 174, 183, 212, { stroke: "var(--danger)", sw: 2.2, arrow: `${id}-arr-r` });
    s += box(40, 216, 286, 78, { fill: "rgba(248,81,73,0.12)", stroke: "var(--danger)", dash: "5 3", rx: 7 });
    s += txt(183, 240, "寄存器压力来自哪里？", { size: 11, weight: 700, anchor: "middle", fill: "var(--danger)" });
    s += txt(183, 260, "若 64 × 512 个 FP32 输出全放在寄存器里，", { size: 10, anchor: "middle", fill: "var(--text-muted)" });
    s += txt(183, 276, "仅 O 就占去一半寄存器，其他步骤共享余量。", { size: 10, anchor: "middle", fill: "var(--text-muted)" });

    s += box(40, 310, 286, 68, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 6 });
    s += txt(54, 332, "• 缺失 tcgen05 与独立 256 KiB TMEM", { size: 10, fill: "var(--text-muted)" });
    s += txt(54, 350, "• 缺失硬件级 2-CTA / CLC 持久调度", { size: 10, fill: "var(--text-muted)" });
    s += txt(54, 368, "• 2026.09.30 起主线移除 SM90 支持", { size: 10, fill: "var(--text-dim)" });

    // RIGHT: Blackwell SM100 (x=362..896)
    s += box(362, 68, 534, 326, { fill: "var(--bg-panel)", stroke: "var(--ev-a)", sw: 1.6, rx: 9 });
    s += txt(380, 92, "Blackwell SM100 / SM103（现行主线）", { size: 11.8, weight: 700, fill: "var(--ev-a)" });
    s += pill(738, 75, 142, 20, "构建时检查寄存器溢出", { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", color: "var(--ev-a)" });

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
    s += txt((colX(0) + colX(256)) / 2, tY + 40, "[0..256) · 输出累加器", { size: 9.4, anchor: "middle", fill: "var(--text-muted)" });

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
    s += txt(tx, 214, "普通 head64 解码的寄存器配额（仅上方 TMEM 布局随页签切换）", { size: 10.4, weight: 700 });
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
    s += txt(tx + 14, 358, "同一头的两路部分点积相加，得到完整的 512 维点积。", { size: 9.8, fill: "var(--text-muted)" });

    // Bottom module boundary bar
    s += box(24, 408, 872, 34, { fill: "var(--bg-panel)", stroke: "var(--ev-d)", sw: 1.2, rx: 6 });
    s += txt(460, 429, "DeepInfer 和 DeepSelect 先选出位置。FlashMLA 根据传入的索引读取 KV，再为每个查询头计算权重。", { size: 10.2, weight: 600, anchor: "middle", fill: "var(--ev-d)" });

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
    s += txt(24, 49, "依次选中五个角色，查看一块 KV 怎样从索引变成输出。Warp 4 在 Softmax 前后各发起一次矩阵乘法。", { size: 11, fill: "var(--text-muted)" });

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
    s += txt(91, 141, "物理槽号转坐标", { size: 9.2, anchor: "middle", fill: "var(--text-muted)" });
    s += line(148, 131, 184, 131, { stroke: "var(--text-muted)", sw: 1.5, arrow: `${id}-arr-n` });
    s += box(186, 104, 112, 54, { fill: "var(--bg-code)", stroke: "var(--border)", sw: 1.3 });
    s += txt(242, 123, "tma_coord[4][64]", { size: 9.1, weight: 700, anchor: "middle", mono: true });
    s += txt(242, 138, "+ 有效位掩码", { size: 9, anchor: "middle", mono: true, fill: "var(--text-muted)" });
    s += txt(242, 152, "坐标就绪", { size: 8.4, anchor: "middle", mono: true, fill: "var(--ev-d)" });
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
    s += txt(420, 212, "BF16 向量就绪", { size: 8.5, anchor: "middle", mono: true, fill: "var(--ev-d)" });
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
    s += txt(639, 210, "SV → TMEM O (FP32)", { size: 9.5, weight: 700, anchor: "middle", mono: true });
    s += `</g>`;

    // Role 5: WG0 (Online Softmax + PDL)
    s += `<g opacity="${op("wg0")}">`;
    s += line(718, 168, 756, 168, { stroke: "var(--ev-a)", sw: 2, arrow: `${id}-arr-a` });
    s += box(758, 104, 126, 128, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.7 });
    s += txt(821, 126, "WG0 (128T·224r)", { size: 9.9, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-a)" });
    s += txt(821, 146, "Online Softmax", { size: 9.8, weight: 600, anchor: "middle" });
    s += txt(821, 162, "滞后 rescale_O", { size: 9.2, anchor: "middle", mono: true, fill: "var(--ev-a)" });
    s += txt(821, 178, "将 S 交还 Warp 4", { size: 8.8, anchor: "middle", fill: "var(--text-muted)" });
    s += box(768, 190, 106, 30, { fill: "var(--bg-panel)", stroke: "var(--ev-a)", sw: 1.1, rx: 6 });
    s += txt(821, 203, "分片时用 PDL", { size: 8.8, weight: 700, anchor: "middle", fill: "var(--ev-a)" });
    s += txt(821, 215, "Combine 核", { size: 8.8, weight: 700, anchor: "middle", fill: "var(--ev-a)" });
    s += `</g>`;

    // Bottom: 5-lane concurrent software pipeline Gantt (y=266..446)
    s += box(24, 266, 872, 182, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 9 });
    s += txt(42, 289, "并行示意图 · 虚线穿过的色块对应同一时刻正在处理的数据块", { size: 11, weight: 700 });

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
  // Follow the same request through the control, data and resource lifetimes.
  function renderCh11(id, mode, stacked) {
    const pair = (from, to, label, color = "a") =>
      labelAt(65, 53, from, blue, 15) + arrow(131, 219, 48) +
      labelAt(175, 35, label, "var(--text-muted)", 14, 450) +
      labelAt(285, 53, to, color === "d" ? amber : teal, 15);
    const views = {
      plan: [
        ["接入请求 A", "入口创建带 ID 的序列。", "引擎把新请求送入等待队列。", pair("LLM", "LLMEngine", "提交")],
        ["挑选这一批", "调度器选择序列，申请页与状态槽。", "资源不足时，等待队列可能继续增长。", pair("Scheduler", "BlockManager", "申请")],
        ["发射计算", "Worker 据本批计划准备设备输入。", "ModelRunner 提交前向和采样。", pair("Worker", "ModelRunner", "发射")],
        ["根据结果更新下一批", "引擎只提交实际接受的结果。", "未结束的序列还可以再次参与调度。", pair("后处理", "下一轮调度", "更新")],
      ],
      data: [
        ["定位历史", "入口先查命中长度，设备据页表读取。", "生产服务的前缀查询位于引擎外。", pair("入口 CHECK", "预填充", "命中长度")],
        ["准备第一个输出", "编码器处理新增的 8,192 个位置。", "解码器保留末尾 140 个查询。", pair("编码器", "解码器", "裁剪查询")],
        ["移交给 Decode", "目标池需要全局 KV 和活动状态。", "短期快照只用于下次恢复。", pair("Prefill", "Decode", "完整状态")],
        ["逐层执行专家计算", "A 的 KV 留在源卡，激活往返专家卡。", "跨域时需要分发与合并。", pair("请求所在卡", "专家所在卡", "当前激活")],
      ],
      release: [
        ["借用的输出", "调用方在下一轮前复制所需的结果。", "否则对象池可能复用旧地址。", pair("RequestOutput", "调用方副本", "clone")],
        ["共享的主机输入", "采样图在设备端读取合法词掩码。", "完成事件保护 CPU 下一次覆写。", pair("采样图", "写新掩码", "读完", "d")],
        ["共享的源页", "分支复制可能仍在执行。", "等复制完成，再解除源页的保护。", pair("克隆源页", "解除 pin", "复制完", "d")],
        ["最后一批", "队列为空也可能仍有在途输出。", "离线循环主动排空后再退出。", pair("在途结果", "最终输出", "flush")],
      ],
    };
    return guideFigure(id, stacked, "DeepInfer 引擎交接关系", views[mode]);
  }

  // 8. Ch 12 · 图 13 — KV Cache 的三类命中决策
  // =========================================================================
  // Chapter 12. The same 128K request, with the saved prefix held fixed.
  function renderCh12Bifur(id, mode, stacked) {
    const cold = mode === "miss", replay = mode === "gonly";
    const positions = cold ? 131072 : replay ? 8320 : 8192;
    const input = cold
      ? guideNode(0, 24, 350, "完整输入 131,072", "a")
      : guideNode(0, 24, 222, "旧前缀 122,880") + guideNode(226, 24, 124, "新增 8,192", "a");
    const restore = cold
      ? guideNode(0, 24, 350, "从位置 0 开始建立全部 KV", "")
      : guideNode(0, 24, 151, "全局 KV · 960 页") + guideText(174, 46, "+") +
        guideNode(198, 24, 152, replay ? "补算旧窗口 128" : "取回窗口状态", replay ? "d" : "b");
    return guideFigure(id, stacked, "请求 A 的缓存恢复", [
      ["入口能匹配到哪里", cold ? "没有兼容的历史可供复用。" : "先查元数据，找到连续的 120K。",
        "总输入保持 128K，图中各段未按比例绘制。", input],
      ["在旧前缀末尾恢复状态", cold ? "不需要读先前的全局记录或窗口。" :
        replay ? "窗口缺失，重放位置 122,752 至 122,879。" : "窗口可用，直接从位置 122,880 继续。",
        replay ? "这 128 个位置的全局 KV 仍然复用。" : cold ? "顺序读入后建立一份新的窗口。" : "全局记录取自 3FS，窗口另从内存取。",
        restore],
      ["哪些位置还要发起查询", "编码器处理 " + guideCount(positions) + " 个位置。",
        "解码器只保留输入最末尾的 140 个查询。",
        guideNode(0, 24, 150, "编码器 " + guideCount(positions), "a") +
        guideArrow(id, "M 153 40 H 192") + guideNode(196, 24, 154, "解码器 140", "c") +
        guideText(175, 80, "compact · 单次读入", "text-muted")],
    ]);
  }

  function renderCh12ThreeFs(id, mode, stacked) {
    const read = mode === "read";
    const flow = (a, b) => guideNode(0, 28, 152, a) + guideArrow(id, "M 156 44 H 192") + guideNode(197, 28, 153, b, "a");
    let pieces = "";
    for (let i = 0; i < 6; i++) {
      const color = read && i === 3 ? "d" : read && i === 5 ? "" : i >= 4 ? "a" : "b";
      pieces += guideNode(2 + i * 58, 7, 54, i < 4 ? "D" + i : "P" + (i - 3), color);
    }
    pieces += guideText(175, 68, read ? "D3 很慢，P1 先到" : "四个数据片，两个校验片", "text-muted");
    return guideFigure(id, stacked, "3FS 大对象分片示意", read ? [
      ["先定位对象和版本", "客户端按元数据找到可用分片。", "同一组里的响应要通过版本校验。", flow("KV 客户端", "路由与元数据")],
      ["示例首轮发 5 份，等 4 份", "假设 D3 很慢，P2 暂未发送。", "先到的 3 个数据片和 P1 足以恢复。", pieces],
      ["恢复缺片与校验", "需要时先解码，再检查完整性。", "之后还要经过主机内存和设备换入。", flow("3 个数据片 + P1", "重建 D3")],
    ] : [
      ["先确定对象边界", "以一个需要纠删编码的大对象为例。", "每 128 个位置为一个逻辑块。", flow("新增全局记录", "KV 对象")],
      ["把 4 份数据编码成 6 份", "D0 至 D3 是数据片，P1、P2 是校验片。", "忽略填充时，编码后共占 1.5 倍。", pieces],
      ["按版本管理读写", "对象元数据与 EC 分片使用不同键。", "回收时还要考虑访问记录和容量水位。", flow("分片 0x13", "元数据 0x11")],
    ]);
  }

  function renderFsTopology(id) {
    let s = svgOpen(id, 800, 410, "客户端从 mgmtd 获取路由。文件打开时还向 Meta 查询布局。客户端直接和存储节点传输数据，管理与目录服务都把持久状态保存在 FoundationDB。");
    const label = (x,y,value,ink="text-muted") => guideText(x,y,value,ink);
    const block = (x,y,w,h,name,color) =>
      box(x,y,w,h,{stroke:`var(--ev-${color})`,fill:`var(--ev-${color}-bg)`}) +
      txt(x+w/2,y+29,name,{size:17,weight:700,anchor:"middle",fill:`var(--ev-${color})`});
    const control = (d) => path(d,{dash:"5 4", sw:1.6, stroke:"var(--text-muted)",arrow:id+"-arr-n"});
    s += block(24,22,228,88,"Meta · 文件元数据","b") + label(138,82,"解析路径，返回文件布局");
    s += block(303,22,194,88,"FoundationDB","c") + label(400,82,"目录和管理状态");
    s += block(548,22,228,88,"mgmtd · 集群管理","b") + label(662,82,"处理心跳，更新链成员");
    s += guideArrow(id,"M 255 66 H 300") + guideArrow(id,"M 545 66 H 500");
    s += control("M 98 224 V 113") + label(157,173,"文件名查询");
    s += control("M 593 113 V 150 H 232 V 224") + label(410,139,"向客户端发布路由");
    s += control("M 666 113 V 224") + control("M 759 224 V 113") +
      label(709,160,"路由 ↓") + label(710,190,"心跳 ↑");
    s += block(24,227,260,155,"计算节点 · 客户端","a") + label(154,285,"按布局或键计算目标");
    s += guideNode(41,305,226,"文件客户端","") + guideNode(41,343,226,"KV 客户端","");
    s += block(516,227,260,155,"存储节点 · Storage","a") + label(646,285,"检查目标，转发与提交");
    s += guideNode(532,305,228,"Chunk Engine","") +
      guideNode(532,343,119,"RocksDB","") + guideNode(658,343,102,"SSD","");
    s += label(400,261,"写入文件块或 KV","ev-a") + label(400,346,"返回读取数据","ev-a");
    for (const d of ["M 289 279 H 511","M 511 316 H 289"]) {
      s += path(d,{sw:2.5,stroke:"var(--ev-a)",arrow:id+"-arr-a"});
    }
    s += label(400,303,"RDMA","ev-a");
    return s + "</svg>";
  }

  // The storage layer has two distinct entry points and a common data plane.
  function renderFsPaths(id, mode, stacked) {
    if (mode === "map" && !stacked) return renderFsTopology(id);
    const route = (a, b, note, color = "a") =>
      guideNode(0, 7, 148, a) + guideArrow(id, "M 152 23 H 196") + guideNode(201, 7, 149, b, color) +
      guideText(175, 68, note, "text-muted");
    const views = {
      map: [
        ["管理面 · 谁能接请求", "存储节点上报心跳与目标状态。", "管理器向客户端和存储服务发布路由。",
          route("存储节点", "mgmtd", "持久状态保存在 FoundationDB")],
        ["文件元数据 · 文件在哪里", "打开文件时查询目录项和 inode。", "客户端取得布局，自己计算块所在的链。",
          route("文件客户端", "Meta 服务", "目录项和 inode 保存在 FoundationDB")],
        ["数据面 · 字节走哪条路", "文件块和 KV 都能直接发给存储服务。", "大块数据不经过管理器或目录服务。",
          route("客户端缓冲区", "Storage 服务", "写入方向  ·  RDMA → 本地 SSD")],
      ],
      file: [
        ["打开检查点文件", "路径解析得到 inode 和布局。", "假设每块 512 KiB，轮流使用三条链。",
          route("目录项", "inode", "条带依次落到链 17、42、9")],
        ["偏移 508 KiB，读取 12 KiB", "前 4 KiB 在块 0，后 8 KiB 在块 1。", "两条链可以并行处理请求。",
          guideNode(0, 7, 114, "链 17 · 4 KiB") + guideNode(118, 7, 232, "链 42 · 8 KiB", "a") +
          guideText(175, 68, "在 512 KiB 处分开", "text-muted")],
        ["按偏移填入缓冲区", "即使后半段先回来，也有自己的位置。", "两段都完成才能交付这次完整读取。",
          route("Storage 服务", "用户缓冲区", "服务端主动推送  ·  RDMA WRITE")],
      ],
      kv: [
        ["定位第 801 块", "表名、根键和块键决定元数据所在的链。", "这里没有文件路径解析。",
          route("KV 客户端", "复制链", "CHECK 只查 MetaChunk")],
        ["按组标签找分片", "本例取 4 份数据片和 2 份校验片。", "READ 重新查元数据，确定要读 E7。",
          guideNode(0, 7, 102, "D0、D1") + guideNode(109, 7, 103, "D2、D3") +
          guideNode(220, 7, 130, "P1、P2", "c") + guideText(175, 68, "六个不同的分片位置", "text-muted")],
        ["重建后再交付", "四份同版有效片足以还原原始内容。", "通过校验后才交给下游消费者。",
          route("主机共享内存", "GPU 显存", "引擎按层换入  ·  GDR")],
      ],
    };
    return guideFigure(id, stacked, "3FS 的管理面与文件、KV 两条路径", views[mode]);
  }

  function renderFsChain(id, mode, stacked) {
    function chain(a, b, c, note, status = "", backward = false) {
      const arrows = backward ? ["M 127 23 H 97", "M 255 23 H 225"] : ["M 97 23 H 127", "M 225 23 H 255"];
      return guideNode(0, 7, 93, a, "b") + guideNode(130, 7, 92, b, "b") +
        guideNode(258, 7, 92, c, status === "off" ? "" : status || "b") + guideArrow(id, arrows[0]) +
        (status === "off" ? "" : guideArrow(id, arrows[1])) +
        guideText(175, 68, note, "text-muted");
    }
    return guideFigure(id, stacked, "复制链的提交和重新同步", mode === "repair" ? [
      ["r21 · B 失联", "路由保留 A、C，写入改由 C 收尾。", "B 即使能回包，也已错过后续修改。",
        chain("A  头", "C  尾", "B  离线", "普通读候选  ·  A、C", "off")],
      ["r22 · B 跟随新写，补齐历史", "B 接在 C 后面，尚不能接普通读。", "前驱 C 比对两边的块，补写或删除。",
        chain("A  头", "C  前驱", "B  同步", "前台新写与后台修复都到 B", "d")],
      ["r23 · 管理器恢复读流量", "当前版本同步完成，B 报告已追平。", "路由把 B 列为 SERVING。",
        chain("A  头", "C  中间", "B  尾", "普通读候选  ·  A、C、B", "a")],
    ] : [
      ["链头排序", "链头 A 将同一块的修改串行化。", "新数据依次传向 B 和 C。",
        chain("A  头", "B  中间", "C  尾", "向后继传播 v8")],
      ["尾部先提交", "C 已提交 v8，B 和 A 仍在等结果。", "此刻客户端还没拿到写成功的应答。",
        chain("A  待定", "B  待定", "C  v8", "确认由尾向头返回", "a", true)],
      ["链头最后确认", "B、A 逐级核对结果并提交。", "成功应答仍可能在去客户端的途中丢失。",
        chain("A  v8", "B  v8", "C  v8", "稳定链上的成功写入", "a", true)],
    ]);
  }

  function sweepWindow(id, mode, stacked) {
    const flow = (a,b,foot) => guideNode(0,6,149,a)+guideArrow(id,"M 153 22 H 193")+
      guideNode(198,6,152,b,"a")+guideText(175,66,foot,"text-muted");
    const views = {
      setup: [
        ["先算源请求的前缀", "固定总长和后缀，构造随机文本。", "本地已有的页可以由后续请求共享。",
          flow("总长 131,072","先算 126,976","不计入新输入的计时窗口")],
        ["把预算分给两条后缀", "每条还差 4,096 个位置。", "这个 rank 一步最多处理 8,192 行。",
          guideNode(0,6,172,"甲 · 4,096") + guideNode(178,6,172,"乙 · 4,096","a") +
          guideText(175,66,"满步共 8,192 行","text-muted")],
        ["只让 K 条进入 Decode", "额外请求拿到首个输出后退出。", "本例 K 为 64，保留下来的请求继续。",
          flow("Prefill 建批","Decode 64 条","两段各有自己的预热和采样")],
      ],
      measure: [
        ["预热和日志", "启动开销与日志区间先单独运行。", "时间戳之间的差才是测量样本。",
          flow("预热与日志","静默采样","第一个采样点仅作起点")],
        ["丢掉碰到汇总的区间", "示例中第三段遇到负载统计汇总。", "保留前两段和第四段，共 33 ms。",
          [10,11,25,12].map((v,i)=>guideNode(i*88,6,84,v+" ms",i===2?"d":"b")).join("")+
          guideText(175,66,"3 个有效区间 ÷ 0.033 秒","text-muted")],
        ["保留两套数字", "稳定窗口用来比较执行效率。", "服务验收要把用户实际经历的等待算回去。",
          flow("稳定 90.91","全程 68.97","同一段示例 · 步/秒")],
      ],
      report: [
        ["读取步速", "示例从图的每卡吞吐反推步速。", "先确认每步记了多少个输出。",
          flow("约 86.55 步/秒","每卡 64 条","每步验证 3 个草稿位置")],
        ["约定每步提交量", "原始吞吐按 4 个 token 记。", "绘图时按 75% 接受假设折算。",
          flow("满接受 4.00","假设 3.25","1 个主输出 + 3 × 0.75")],
        ["算出两种吞吐", "两个数字使用同一份设备时间。", "用户实际收到多少还需核对返回记录。",
          flow("约 22,158","约 18,003","每卡每秒输出 token 数")],
      ],
    };
    return guideFigure(id,stacked,"同一套基准的负载、计时和换算", views[mode]);
  }

  // Independent scenes can sit beside their captions at intermediate widths.
  // A plot with a shared axis stays intact at every size.
  function trainingGuide(title, views) {
    return {
      title, guided: true,
      layout: width => width < 530 ? "stacked" : width < 760 ? "split" : "wide",
      tabs: views.map(([label, takeaway, rows, chart], index) => ({
        id: "view" + index, label, takeaway,
        render(id, stacked, split) {
          const plot = chart?.(stacked || split);
          const caption = title + " · " + label;
          if (split) {
            const step = plot ? 96 : 116, height = rows.length * step;
            let s = guideOpen(id, 610, height, caption, rows);
            if (plot) s += at(0, (height - plot.height) / 2, plot.drawing) + rule(305, 10, 305, height - 10);
            rows.forEach((row, i) => {
              const y = step * i;
              if (i) s += rule(plot ? 324 : 0, y, 610, y);
              if (!plot) s += at(10, y + 5, row[3]);
              s += at(324, y + (step - 70) / 2, guideNotes(i, row));
            });
            return s + "</svg>";
          }

          const illustration = plot ? 0 : 108;
          const step = illustration + 96, top = plot?.height || 0;
          const w = stacked ? 300 : 900, h = top + step * (stacked ? rows.length : 1);
          let s = guideOpen(id, w, h, caption, rows, stacked);
          if (plot) s += plot.drawing;
          rows.forEach((row, i) => {
            const x = stacked ? 10 : i * 300 + 10, y = top + (stacked ? step * i : 0);
            if (i && stacked) s += rule(0, y, w, y);
            if (i && !stacked) s += rule(x - 10, top + 14, x - 10, h - 17);
            if (!plot) s += at(x, y + 5, row[3]);
            s += at(x + 3, y + illustration + 10, guideNotes(i, row));
          });
          return s + "</svg>";
        }
      }))
    };
  }

  // Image memory. Reuse the same pixels and highlighted slots across processes.
  function pixels(x, y, sliced) {
    const landscape = rect(0, 0, 62, 46, sky) + dot(46, 12, 5, "#efad49") +
      path("M2 36L22 13L42 36Z", { fill: blue, stroke: "none" }) +
      path("M2 42L14 29L24 38L39 20L60 42V45H2Z", { fill: teal, stroke: "none" });
    const grid = stroke("M21 0V46M41 0V46M0 15H62M0 31H62", paper, 3);
    const layers = rect(10, -10, 62, 46, mint, teal, 4) + rect(5, -5, 62, 46, sky, blue, 4);
    return at(x, y, (sliced ? "" : layers) + landscape +
      (sliced ? grid : rect(0, 0, 62, 46, "none", blue, 4)));
  }
  function memory(x, y, view) {
    return at(x, y, rect(0, 0, 88, 48, paper, view ? wire : blue, 5) +
      repeat(8, i => rect(6 + 20 * (i % 4), 6 + Math.floor(i / 4) * 20, 16, 16,
        i === 1 || i === 2 ? teal : sky, "none", 2)) +
      (view ? stroke("M23 3H65V25H23Z", teal, 1.5, "3 3") : ""));
  }
  function chip(x, y, name, color, fill) {
    return at(x, y, repeat(5, i => {
      const p = 7 + i * 8;
      return stroke(`M${p} -5V51 M-5 ${p}H51`, color, 2);
    }) + rect(0, 0, 46, 46, fill, color, 6) + labelAt(23, 28, name, color, 15, 650));
  }
  function imageSteps() {
    return [
      pixels(21, 25, false) + arrow(106, 163, 46) + labelAt(134, 35, "copy_", blue) +
        memory(177, 20, false) + labelAt(57, 94, "RGB 张量") + labelAt(221, 94, "主机共享池"),
      at(11, 26, path("M0 0H31L47 17L31 34H0Z", { fill: sky, stroke: blue, sw: 1.5 }) +
        dot(33, 17, 3.5, blue) + stroke("M8 12H21M8 21H17", blue, 2)) +
        arrow(67, 86, 43, wire, "3 4") + memory(95, 19, true) + arrow(192, 214, 43) +
        chip(227, 20, "GPU", teal, mint) + labelAt(33, 94, "句柄") +
        labelAt(139, 94, "主机视图") + labelAt(250, 94, "H2D"),
      pixels(9, 20, true) + arrow(82, 104, 43) + chip(117, 20, "ViT", blue, sky) +
        arrow(176, 198, 43) + repeat(6, i => rect(208 + i * 11, 25, 8, 36, i > 0 && i < 5 ? teal : wire, "none", 2)) +
        labelAt(40, 94, "patch") + labelAt(140, 94, "编码与投影") + labelAt(240, 94, "主干输入")
    ];
  }
  const [copyPixels, mapPixels, encodePixels] = imageSteps();

  function releaseStep(stage) {
    const names = ["worker 释放", "释放并跳过", "等事件再归还"];
    const action = ["部分句柄", "迟到结果", "异步读取"];
    const check = stroke("M214 43l7 7 15 -17", teal, 3);
    const cross = stroke("M47 35l16 16M47 51l16 -16", amber, 3);
    const late = stroke("M43 35H59Q68 35 68 44T59 53H44M50 47L44 53L50 59", amber, 2.4);
    const clock = stroke("M55 30V43L65 48", amber, 2.5);
    return dot(55, 43, 24, sand) + [cross, late, clock][stage] +
      arrow(92, 188, 43, wire, stage === 2 ? "4 5" : "") +
      (stage === 2 ? labelAt(140, 30, "读取完成", teal) : "") +
      dot(225, 43, 24, mint) + check + labelAt(55, 94, action[stage]) + labelAt(225, 94, names[stage]);
  }

  // The pipeline, trajectory and score plots have a shared axis. Do not break
  // these into three separate charts when the text flows into a single column.
  function pipelineChart(narrow, backward) {
    const x = i => narrow ? 27 + 74 * i : 165 + 183 * i;
    let s = "";
    for (let i = 0; i < 4; i++) {
      const cx = x(i);
      s += labelAt(cx, 26, "R" + i) + rule(cx, 37, cx, 147);
      for (const phase of [0, 1]) {
        const y = 60 + phase * 64, color = phase ? teal : blue;
        s += dot(cx, y, 19, phase ? mint : sky) + labelAt(cx, y + 5, "S" + (phase ? 7 - i : i), color, 15, 650);
        if (i < 3) {
          const a = cx + 23, b = x(i + 1) - 23;
          s += backward === Boolean(phase) ? arrow(a, b, y, color) : arrow(b, a, y, color);
        }
      }
    }
    const cy = backward ? 82 : 102;
    s += stroke(`M${x(3)} 82V102M${x(3)-5} ${cy + (backward ? 6 : -6)}L${x(3)} ${cy}l5 ${backward ? 6 : -6}`, amber, 2);
    s += narrow ? labelAt(211, 97, "本地折返", amber, 13) :
      labelAt(787, 97, "本地折返", amber) + labelAt(65, 65, "phase 0", blue) + labelAt(65, 129, "phase 1", teal);
    return { height: 156, drawing: s };
  }

  function parityChart(narrow) {
    const x = i => narrow ? 34 + i * 77 : 45 + i * 270;
    const scores = [-0.80, -0.79, -0.74, -0.60];
    const y = score => 138 - (score + .80) * 480;
    let s = "";
    scores.forEach((score, i) => {
      const cx = x(i), cy = y(score);
      const c = i === 3 ? teal : blue;
      if (i) {
        const prev = scores[i - 1];
        s += stroke(`M${x(i-1)} ${y(prev)}L${cx} ${cy}`, c, 2.6) +
          labelAt((x(i-1) + cx)/2, (y(prev) + cy)/2 - (narrow ? 32 : 16),
            "+" + (score - prev).toFixed(2), c, narrow ? 13 : 15);
      }
    });
    scores.forEach((score, i) => {
      const cx = x(i), cy = y(score), c = i === 3 ? teal : blue;
      const name = ["R", "M", "F", "C"][i];
      s += dot(cx, cy, 8, paper) + dot(cx, cy, 5, c) +
        labelAt(cx, cy + (i === 3 ? -16 : 26), name + "  −" + (-score).toFixed(2), ink, narrow ? 14 : 16, 650);
    });
    return { height: 184, drawing: s };
  }

  function asyncChart(narrow) {
    const left = narrow ? 51 : 153, right = narrow ? 249 : 747, mid = (left + right) / 2;
    const cell = narrow ? 28 : 55, gap = narrow ? 8 : 18;
    let s = labelAt(left, 30, "v40", blue, 16, 650) + labelAt(right, 30, "v41", teal, 16, 650);
    for (let i = 0; i < 6; i++) {
      const x = (i < 3 ? left : right) + (i % 3 - 1) * cell;
      s += rect(x - cell / 2 + 2, 45, cell - 4, 36, i < 3 ? sky : mint) +
        labelAt(x, 69, i + 1, i < 3 ? blue : teal, 16);
    }
    const a = left + cell * 1.5 + gap, b = right - cell * 1.5 - gap;
    s += stroke(`M${a} 50v26 M${a + 6} 50v26`, amber, 3) + arrow(a + 14, b, 63, wire, "4 5") +
      labelAt(mid, 30, "模型更新", amber) + labelAt(mid, 112, "A4 暂停，保留 KV 和路由", ink);
    return { height: 132, drawing: s };
  }

  function transition(from, to, via, note = "") {
    const y = note ? 55 : 64;
    return labelAt(47, y + 5, from, blue, 15) + labelAt(233, y + 5, to, teal, 15) +
      arrow(94, 186, y) + labelAt(140, y - 16, via, ink) +
      (note ? labelAt(140, 94, note, "var(--text-muted)", 14, 450) : "");
  }

  function merge(inputs, result, note) {
    const dy = inputs.length === 3 ? 24 : 36;
    const start = 43 - dy * (inputs.length - 1) / 2;
    return inputs.map((name, i) => {
      const y = start + i * dy;
      return labelAt(61, y + 5, name, blue) + stroke(`M117 ${y}C141 ${y} 138 43 158 43`);
    }).join("") + arrow(158, 183, 43) + labelAt(231, 48, result, teal, 15, 650) +
      labelAt(140, 98, note, "var(--text-muted)", 14, 450);
  }

  function tokenHistory() {
    return repeat(6, i => rect(23 + i * 40, 40, 34, 30, i < 3 ? sky : mint) +
      labelAt(40 + i * 40, 61, i + 1, i < 3 ? blue : teal)) +
      labelAt(80, 27, "v40", blue) + labelAt(200, 27, "v41", teal) +
      labelAt(140, 96, "按原路由重放", ink);
  }

  function maskExample(filter) {
    if (filter) {
      return labelAt(52, 29, "token 7", blue) + arrow(93, 171, 24) + labelAt(221, 29, "保留分数", teal) +
        labelAt(52, 65, "token 8", amber) + arrow(93, 171, 60) + labelAt(221, 65, "−∞", amber, 20) +
        labelAt(140, 97, "过滤 logits 后再采样");
    }
    return ["开", "开", "关", "关"].map((flag, i) => {
      const x = 26 + 58 * i;
      return labelAt(x + 27, 28, "行 " + i, ink) + rect(x, 39, 54, 30, i < 2 ? mint : "var(--bg-code)") +
        labelAt(x + 27, 60, flag, i < 2 ? teal : "var(--text-muted)");
    }).join("") + labelAt(140, 97, "试走 7 后遇到非法的 8");
  }

  function optimizerPlot(kind) {
    function matrix(x, axis) {
      return repeat(16, i => {
        const row = Math.floor(i / 4), col = i % 4;
        return rect(x + 14 * col, 17 + 14 * row, 11, 11,
          (axis === "row" ? row : col) === 1 ? (axis === "row" ? blue : teal) : sky, "none", 1);
      });
    }
    if (kind === "balance") {
      return matrix(24, "row") + arrow(93, 183, 44) + matrix(202, "col") +
        labelAt(138, 31, "交替") + labelAt(51, 96, "按行缩放", blue) + labelAt(229, 96, "按列缩放", teal);
    }
    if (kind === "moment") return merge(["一阶矩", "二阶矩"], "逐元素调整", "AdamW");
    return stroke("M26 68L40 17M26 68L73 31", blue, 2.6) + arrow(93, 183, 44) +
      stroke("M202 16V68H254M202 56H214V68", teal, 2.6) +
      labelAt(138, 31, "Muon") + labelAt(51, 96, "梯度与动量", blue) + labelAt(228, 96, "近似正交化", teal);
  }

  function agentLoop() {
    return labelAt(46, 59, "模型", blue, 17) + labelAt(234, 59, "沙箱", teal, 17) +
      arrow(80, 200, 40, blue) + arrow(200, 80, 68, teal) +
      labelAt(140, 28, "工具调用") + labelAt(140, 94, "返回观测");
  }

  function invocation() {
    return labelAt(140, 23, "ToolCalls", blue, 16, 650) +
      stroke("M90 18H42Q22 18 22 38V68Q22 88 42 88H88", wire) + arrow(88, 102, 88) +
      labelAt(140, 60, "一次调用", ink, 14) + labelAt(140, 93, "invoke", teal, 16, 650) +
      stroke("M178 88H238Q258 88 258 68V38Q258 18 238 18H200", wire) + arrow(200, 190, 18);
  }

  const trainingFigures = {
    "train-image": trainingGuide("跟随一块图像内存", [
      ["正常处理", "跨进程可以只传句柄。进入共享池与送上设备仍有数据搬运。", [
        ["主机准备像素", "解码并缩放，保留真实宽高。", "把非空张量复制到共享池。", copyPixels],
        ["在引擎进程重建视图", "队列携带句柄、形状和类型。", "重建后可调度，读完才能归还池块。", mapPixels],
        ["把视觉特征放进输入", "设备补齐、归一化，切成 patch。", "特征按位置合入，跨度含换行和边界。", encodePixels],
      ]],
      ["取消与回收", "释放工作的归属取决于取消发生在哪一步。提交 H2D 后，设备可能还在读取主机内存。", [
        ["映射中途失败", "worker 可能只申请了部分块。", "先释放已申请部分，再上报失败。", releaseStep(0)],
        ["返回时请求已经取消", "引擎取回结果后找不到在途 ID。", "直接归还句柄，跳过这条请求。", releaseStep(1)],
        ["异步读取已发出", "移交句柄，暂缓释放。", "等最后一次读取完成，再归还池块。", releaseStep(2)],
      ]],
    ]),
    "train-pipeline": trainingGuide("微批 m0 在四个 rank 间往返", [
      ["前向", "路径经过 8 个逻辑阶段，包括 6 次跨 rank 交接和 1 次本地折返。", [
        ["从 R0 进入", "每个 rank 上都有两段模块。", "激活沿 phase 0 从 R0 传到 R3。"],
        ["在 R3 折返", "S3 的输出留在本进程，交给 S4。", "本地保留用于反传的边界。"],
        ["在 R0 得到损失", "沿 phase 1 返回，用 m0 的标签算损失。", "随后从 S7 启动反向。"],
      ], narrow => pipelineChart(narrow, false)],
      ["反向", "反向沿原路交还输入梯度。部分权重梯度可推迟到队列空档计算。", [
        ["从损失往回传", "从 phase 1 开始，逆着前向传递。", "优先算出上游等待的输入梯度。"],
        ["把梯度接回本地前半段", "S4 的输入梯度送进 S3 的队列。", "反向显式接回前向断开的计算图。"],
        ["把尾部工作做完", "S0 和 S7 是两份不同的模块。", "返回 S0 后，更新前仍要等齐梯度。"],
      ], narrow => pipelineChart(narrow, true)],
    ]),
    "train-parity": trainingGuide("位置 4 的分数怎样从 −0.80 变成 −0.60", [
      ["四份记录", "固定目标 55、计分口径和路由。沿这条路径，三次变化相加得到 +0.20 nat。", [
        ["只换执行端", "用原权重和当时的混合缓存重放。", "先检查同状态差异。"],
        ["再重建历史", "参考实现仍用 v41。", "前缀也全部改用 v41 重新计算。"],
        ["最后换权重", "切到 v42 并以该版重新计算前缀。", "保留相同目标和专家路径。"],
      ], parityChart],
    ]),
    "train-async": trainingGuide("长回答 A4 跨过一次模型更新", [
      ["生成与训练", "同一组设备分时工作。暂停的 A4 不参加这一次更新。", [
        ["仍在采样", "A4 已提交三个动作位置。", "其他组收集到了足够的训练样本。"],
        ["先训练其他样本", "就绪样本交给 trainer，更新到 v41。", "保留 A4 的环境和生成进度。"],
        ["续写而后合并", "复用在途状态，拼接两段历史路由。", "完成后可回收独占续写缓冲。"],
      ], asyncChart],
      ["状态回收", "训练档案与恢复生成需要的状态，最后一次消费发生在不同的时刻。", [
        ["已完成的工具操作", "worker 记录调用 ID 和已交付的结果。", "恢复时不能重复执行一次。", transition("工具结果", "观测游标", "记下进度")],
        ["仍在用的缓存", "中断时保留，生成结束释放独占部分。", "共享页还需确认其他读者。", transition("在途 KV", "释放", "最后读取")],
        ["重放仍要读的记录", "把两段选择按原位置拼起来。", "交付训练后再决定档案保留时间。", tokenHistory()],
      ]],
    ]),
    "train-protocol": trainingGuide("同一个工具请求，三种客户端", [
      ["请求进入", "协议决定字段怎么写。模型实际读到什么，还要检查转换选项和编码结果。", [
        ["把工具放进会话", "保留图片和测试套件的字段定义。", "工具是否必选要单独记下。",
          merge(["Chat", "Responses", "Messages"], "统一会话", "客户端声明 run_tests")],
        ["按模型版本渲染", "V4.1 的思考档位写在系统提示里。", "图片位置还要按尺寸单独计算。",
          transition("high", "75", "写入系统段", "先渲染，再由 tokenizer 编码")],
        ["把请求交给后端", "应用传递实际采样值和输出约束。", "示例服务可以只返回模拟结果。",
          transition("推理选项", "后端", "应用回调", "检查后端实际收到的字段")],
      ]],
      ["事件返回", "应用收到完整并通过校验的动作后，才可以运行工具。", [
        ["保留后端的输出边界", "普通文本和特殊 token 要分开。", "一段输出可能跨好几次网络读取。",
          merge(["普通文本", "特殊 token"], "流式解析", "字符串和 token 流的信息量不同")],
        ["按调用编号拼回参数", "保留 JSON 类型和增量顺序。", "参数片段不一定是完整的 JSON。",
          merge(['suite "monthly"', "limit  2"], "完整参数", "monthly 是字符串，2 是整数")],
        ["客户端协议各自收尾", "把解析动作变成协议增量。", "传输层再负责写出 SSE。",
          transition("解析动作", "SSE", "协议事件", "结果带着调用 ID 进入下一轮")],
      ]],
    ]),
    "train-dsml": trainingGuide("结束一次调用，还是结束整个工具块", [
      ["工具流", "关闭 invoke 还可以有下一次调用。关闭 calls 后进入 Finished。", [
        ["先确认从哪里继续", "首段可能仍在思考，也可能已有正文。", "启用工具解析时均可进入工具块。",
          merge(["思考", "正文"], "ToolCalls", "续写还可以直接从工具块开始")],
        ["组装本次调用", "工具名确定后依次识别参数名和值。", "字符串属性决定怎样恢复 JSON。", invocation()],
        ["整个块结束", "最后的关闭标记结束本次输出。", "新观测由应用带回后续请求。",
          transition("ToolCalls", "Finished", "关闭 calls", "尾随文本不会自动变成正文")],
      ]],
    ]),
    "train-grammar": trainingGuide("谁决定下一个 token 合法", [
      ["约束解码", "同一语法可以服务多条请求，每条请求分别维护进度。试走结束后，要回到已确认的历史。", [
        ["编译与创建", "将语法和词表交给编译器。", "恢复请求要重放已确认的 token。",
          transition("语法", "matcher", "编译产物", "当前状态属于一条请求")],
        ["主机按前缀填合法位图", "每 32 个候选占一个字。", "设备跳过未启用的行。", maskExample(false)],
        ["设备先过滤再采样", "禁用的词写成负无穷。", "采样验证后才知道实际提交的历史。", maskExample(true)],
      ]],
    ]),
    "train-optim": trainingGuide("不同参数如何更新", [
      ["三种分工", "同一个 Engram 模块中，嵌入表与投影矩阵走不同的更新路径。", [
        ["线性变换", "主干和投影使用 Muon。", "Q、K 按头处理，避免单头主导统计。", optimizerPlot("muon")],
        ["嵌入与预测头", "掩掉接近零的行，最后按行平衡。", "跨步只保存一份动量。", optimizerPlot("balance")],
        ["归一化、偏置和尺度", "按参数角色决定是否衰减。", "偏置和尺度不做权重衰减。", optimizerPlot("moment")],
      ]],
    ]),
    "train-sharing": trainingGuide("CSA2 的两种共享关系", [
      ["一条微批", "按每段五层做放置练习。共享数据的来源可以早于紧邻的上游层。", [
        ["先有可共享的值", "L20 计算全局 KV 和索引器的键。", "当前这份状态属于 m0。",
          transition("S4 · L20", "共享 KV", "计算", "后续层仍要计算各自的查询")],
        ["选择可以变化", "L24 在已有信息上重新打分。", "L25 直接沿用选出的位置。",
          merge(["L20 的值", "L24 的位置"], "L25 读取", "从 S4 送往 S5")],
        ["反向汇合", "相同行可能被多次读取。", "对共享值的梯度需要累加。",
          merge(["L24 的贡献", "L25 的贡献"], "源端累加", "最后一次消费结束才能释放")],
      ]],
      ["一份权重", "可执行副本有多个，逻辑参数仍由一个 owner 维护。", [
        ["同步本轮版本", "共享索引器在参与阶段放置副本。", "执行前先保证版本一致。",
          transition("owner", "shadow", "同步", "按共享关系放置，无需每层都放")],
        ["收集两处梯度", "两条分支对同一损失有贡献。", "本例已使用相同分母。",
          merge(["梯度 2", "梯度 3"], "合计 5", "不能再按分支数平均")],
        ["单次更新", "由 owner 更新并保存逻辑参数。", "下一轮再传播新版本。",
          transition("梯度汇合", "同步", "更新", "检查权重，也要检查动量")],
      ]],
    ]),
    "train-agent": trainingGuide("一条回答可以包含多次工具调用", [
      ["执行一轮", "一轮模型输出结束后，工具可能才刚开始工作。", [
        ["worker 建立任务", "确定代码起点、环境版本和题目。", "每次独立尝试都有自己的 ID。",
          merge(["题面", "环境"], "尝试 A4", "相同起点允许比较多条回答")],
        ["动作与观测交替", "worker 安排工具执行与下一次调用。", "测试输出留在输入历史中。", agentLoop()],
        ["验证最后状态", "同时验证修复点与原有功能。", "有效奖励回到原题和原 effort。",
          transition("独立测试", "组内优势", "任务分", "平台故障需要单独调查")],
      ]],
    ]),
  };

  // =========================================================================
  // Interactive blueprints
  // =========================================================================
  const BLUEPRINTS = {
    "ch02-ced-yoco": {
      title: "图 2 · 哪些位置继续计算",
      guided: true,
      tabs: [
        {
          id: "prefill",
          label: "读入 · Prefill",
          render: (id, stacked) => renderCh02Ced(id, "prefill", stacked),
          takeaway: "启用 <b>compact</b> 后，灰色部分的 8,052 个位置仍可被查询。解码器省去了 <b>8,052 ÷ 8,192 ≈ 98.3%</b> 的查询位置，实际耗时还取决于编码和缓存写入等工作。",
        },
        {
          id: "decode",
          label: "生成 · Decode",
          render: (id, stacked) => renderCh02Ced(id, "decode", stacked),
          takeaway: "这里画的是<b>一次生成一个 token</b> 的情况。启用 DSpark 时，额外的 3 层会先起草，主干可以一次验证多个位置。",
        },
        {
          id: "hit",
          label: "复用 · 3FS",
          render: (id, stacked) => renderCh02Ced(id, "hit", stacked),
          takeaway: "<b>128</b> 从旧前缀末尾往前数，<b>140</b> 从新输入末尾往前数。图中放大了这两段，便于看清各自的位置。",
        },
      ],
    },
    "ch02-csa2-funnel": {
      title: "图 4 · 一个查询的选择范围",
      guided: true,
      tabs: [
        { id: "8k", label: "8K · 原记录", n: 8192 },
        { id: "128k", label: "128K · 加长", n: 131072 },
        { id: "1m", label: "1M · 最长", n: 1048576 },
      ].map(({ id, label, n }) => ({
        id, label,
        render: (diagramId, stacked) => renderCh02Csa2(diagramId, n, stacked),
        takeaway: n <= 16384
          ? "原记录只有 <b>1,024 块</b>，全部放得进候选池。切到 <b>128K</b>，看 L20 和 L24 的打分范围如何变化。"
          : `L20 仍给 <b>${guideCount(n)}</b> 个位置打分。L24、L28、L32、L36 各自只需给 <b>16,384</b> 个候选位置打分，范围缩到原来的 <b>1/${n / 16384}</b>。`,
      })),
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
      title: "图 8 · Engram 如何读出和使用记忆",
      guided: true,
      tabs: [
        {
          id: "txt", label: "从短语到残差",
          render: (id, stacked) => renderCh04Engram(id, "txt", stacked),
          takeaway: "<b>前两步</b>只依赖短语和模型参数。<b>第三步</b>才用到包含上文信息的隐藏状态，第四步保留原状态并加上增量。",
        },
        {
          id: "prefetch", label: "异步预取",
          render: (id, stacked) => renderCh04Engram(id, "prefetch", stacked),
          takeaway: "图中时间线仅示意依赖关系。<b>183.11 GiB</b> 是两层表的总容量，每个文本位置每层只需读 <b>6 KiB</b> 权重和 <b>192 B</b> 缩放因子。",
        },
        {
          id: "img", label: "遇到图像",
          render: (id, stacked) => renderCh04Engram(id, "img", stacked),
          takeaway: "<b>图像之后的文本</b>仍可查表，只是回看在图像处截断。<b>图像位置本身</b>不接收 Engram 的增量。",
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
          takeaway: "<b>工程落地：</b><code>77/80</code> 子层入口直走单个 <code>deep_gemm.mega_mhc</code>（Split-K=16 铺满 SM），L0 初始化残差流，L1 和 L14 插入 Engram，这三个注意力入口单独处理。",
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
          takeaway: "先看右上角的 <b>O</b>。它占 TMEM 的前 256 列，跨块累加输出。Q 跟在 O 后面，P 保存当前块的部分点积。",
        },
        {
          id: "f1",
          label: "fused 1-CTA (双缓冲 P₀/P₁)",
          render: (id) => renderCh06Tmem(id, "f1"),
          takeaway: "单 CTA 融合核每块占 64 列。<b>P₀ 和 P₁</b> 各用一半剩余空间，读写可以交替进行。",
        },
        {
          id: "f2",
          label: "fused 2-CTA (B=96 单缓冲)",
          render: (id) => renderCh06Tmem(id, "f2"),
          takeaway: "双 CTA 融合核每块占 96 列，剩下的 32 列放不下第二块。下一次写 P 之前，要等待 <code>bar_tP_empty</code>。",
        },
      ],
    },
    "ch06-sm100-pipeline": {
      title: "图 5b · SM100 head64 5 角色并发流水线与 mbarrier 接力",
      tabs: [
        { id: "all", label: "全流水并发", render: (id) => renderCh06Pipe(id, "all"), takeaway: "沿虚线看，WG0 在算第 k 块的权重，WG2 已经在还原第 k+1 块，Warp 5 则在搬第 k+2 块。" },
        { id: "w7", label: "Warp 7 索引", render: (id) => renderCh06Pipe(id, "w7"), takeaway: "<b>Warp 7</b> 把上游传入的物理槽号换算成 <code>tma_coord</code>，写入 <code>is_token_valid</code>，再通过 <code>bar_valid_coord_ready</code> 通知搬运和 Softmax 线程。" },
        { id: "w5", label: "Warp 5 TMA", render: (id) => renderCh06Pipe(id, "w5"), takeaway: "<b>Warp 5 (72r)：</b><code>tma_gather4</code> 一次抓 4 行（<code>V41_FP4: 4×288B=1152B</code>，天然 128B 对齐零 padding）进 <code>raw_quant</code> 双缓冲。" },
        { id: "wg2", label: "WG2 反量化", render: (id) => renderCh06Pipe(id, "wg2"), takeaway: "<b>WG2 (128T·208r)：</b><code>PRMT + cvt.rn.bf16x2</code> 原生转换并用 <code>SW128 XOR STS.128</code> 零冲突写回 <code>dequant[0..1]</code>。" },
        { id: "w4", label: "Warp 4 UMMA", render: (id) => renderCh06Pipe(id, "w4"), takeaway: "<b>Warp 4</b> 先算 <code>QKᵀ</code>，等 WG0 根据点积生成权重 S 后，再算 <code>SV</code> 并累加到 O。" },
        { id: "wg0", label: "WG0 Softmax+PDL", render: (id) => renderCh06Pipe(id, "wg0"), takeaway: "<b>WG0</b> 负责 Online Softmax、按需缩放 O 并写回结果。启用 Split-KV 时，Combine 核可以借助 PDL 提前做准备。" },
      ],
    },
    "ch11-engine": {
      title: "图 11 · 同一条请求，三个视角",
      guided: true,
      tabs: [
        { id: "plan", label: "谁做决定", render: (id, stacked) => renderCh11(id,"plan",stacked), takeaway: "跟踪序列 ID 能把不同批次中的 A 连起来。批内行号会变化。" },
        { id: "data", label: "搬哪些数据", render: (id, stacked) => renderCh11(id,"data",stacked), takeaway: "这里按生产分离部署和 120K 双命中讲解。开源的本地入口可以独立运行，不包含完整的跨池服务。" },
        { id: "release", label: "何时能复用", render: (id, stacked) => renderCh11(id,"release",stacked), takeaway: "四种资源的归还条件各自独立。判断能否复用时，先找到最后一个读者。" },
      ],
    },
    "ch12-kv-bifurcation": {
      title: "图 13 · 128K 输入，哪一段要重算",
      guided: true,
      tabs: [
        { id: "both", label: "两者都命中", render: (id, stacked) => renderCh12Bifur(id, "both", stacked), takeaway: "已有 <b>120K</b> 历史可用，编码器只处理新增的 <b>8,192</b> 个位置。" },
        { id: "gonly", label: "仅全局 KV 命中", render: (id, stacked) => renderCh12Bifur(id, "gonly", stacked), takeaway: "编码器处理 <b>8,320</b> 个位置，其中 <b>128</b> 个用来补窗口。新增的全局历史仍为 8,192 个位置。" },
        { id: "miss", label: "冷启动", render: (id, stacked) => renderCh12Bifur(id, "miss", stacked), takeaway: "编码器处理 <b>131,072</b> 个位置。跨请求复用和本次解码器裁剪是两个独立决定。" },
      ],
    },
    "ch12-3fs-vnext-arch": {
      title: "3FS · 读多少分片，写多少分片",
      guided: true,
      tabs: [
        { id: "read", label: "读取与恢复", render: (id, stacked) => renderCh12ThreeFs(id, "read", stacked), takeaway: "首轮多读一份可以容忍一个慢响应。下一节可以改变慢盘和失效盘的数量。" },
        { id: "write", label: "写入与校验", render: (id, stacked) => renderCh12ThreeFs(id, "write", stacked), takeaway: "两个冗余分片能容忍组内任意两个分片丢失。物理容量还需留出元数据、填充和回收余量。" },
      ],
    },
    "ch12b-storage": {
      title: "3FS · 地址从哪来，字节往哪走",
      guided: true,
      tabs: [
        { id: "map", label: "系统架构", render: (id, stacked) => renderFsPaths(id, "map", stacked), takeaway: "管理器发布当前路由，Meta 服务管理文件名。真正传输大块字节的是客户端和 Storage 服务。" },
        { id: "file", label: "读检查点", render: (id, stacked) => renderFsPaths(id, "file", stacked), takeaway: "文件偏移决定块号，块号和布局决定链。链上的实际成员可以随故障变化。" },
        { id: "kv", label: "读推理 KV", render: (id, stacked) => renderFsPaths(id, "kv", stacked), takeaway: "对象元数据也存放在复制链上。命中、读出、换入 GPU 是三个不同的完成点。" },
      ],
    },
    "ch12b-resync": {
      title: "链 17 · B 离线后，谁可以接读",
      guided: true,
      tabs: [
        { id: "repair", label: "B 离线与恢复", render: (id, stacked) => renderFsChain(id, "repair", stacked), takeaway: "恢复期间的 B 先接收写入。只有历史同步完成，且服务路由更新后，普通客户端才应选 B 读取。" },
        { id: "commit", label: "对照正常提交", render: (id, stacked) => renderFsChain(id, "commit", stacked), takeaway: "正常时写向链尾传播，确认反向返回。链头完成与客户端收到应答之间还有一次网络传输。" },
      ],
    },
    "ch15b-sweep": {
      title: "从一批请求到一个测点",
      guided: true,
      tabs: [
        { id: "setup", label: "建批", render: (id, stacked) => sweepWindow(id, "setup", stacked), takeaway: "每条请求的新增量与一个 rank 的步预算可以不同。" },
        { id: "measure", label: "计时", render: (id, stacked) => sweepWindow(id, "measure", stacked), takeaway: "示例时间戳见第 3 节，原始压测程序只保留指定的干净区间。" },
        { id: "report", label: "换算", render: (id, stacked) => sweepWindow(id, "report", stacked), takeaway: "固定步速只改接受率，图上速度与吞吐会同时改变。第 4 节可以手动调整。" },
      ],
    },
    ...trainingFigures,
  };

  window.DEEPSEEK_ARCH_DIAGRAMS = {
    has: (id) => Object.prototype.hasOwnProperty.call(BLUEPRINTS, id),
    meta: (id) => BLUEPRINTS[id] || null,
    registerGuide(id, def) {
      // Retain the engineering drawing for each tab as a zoomable reference.
      const original = BLUEPRINTS[id];
      if (original) {
        for (const tab of def.tabs) {
          tab.detail = original.tabs.find(t => t.id === tab.id).render;
        }
      }
      BLUEPRINTS[id] = def;
    },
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
