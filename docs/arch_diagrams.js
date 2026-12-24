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

    let stacked = false;
    const draw = () => {
      const tab = def.tabs.find((t) => t.id === activeTab) || def.tabs[0];
      canvas.innerHTML = tab.render(id, stacked);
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
      stacked = canvas.clientWidth < 670;
      if (typeof ResizeObserver !== "undefined") {
        new ResizeObserver(([entry]) => {
          const width = entry.contentRect.width;
          if (!width || (width < 670) === stacked) return;
          stacked = width < 670;
          draw();
        }).observe(canvas);
      }
    }
    draw();
  }

  // =========================================================================
  // Chapter 02 pairs each explanation with its own drawing. The two layouts
  // use the same SVG content so zooming and exporting include the captions.
  function guideFigure(id, stacked, label, rows) {
    const w = stacked ? 380 : 800, step = stacked ? 197 : 118;
    const description = rows.map(([title, first, second]) => title + "。" + first + second).join(" ");
    let s = svgOpen(id, w, step * rows.length + 16, label + " " + description, stacked ? "guide-stacked" : "");
    const y0 = stacked ? 28 : 39;
    for (let i = 0; i < rows.length; i++) {
      const [heading, first, second, drawing] = rows[i];
      const y = 8 + step * i;
      if (i) s += line(18, y, w - 18, y, { stroke: "var(--border)", sw: 1 });
      s += `<g transform="translate(0 ${y})">`;
      s += `<circle cx="28" cy="${y0 - 6}" r="12" fill="var(--accent-bg)"/>`;
      s += txt(28, y0 - 1, i + 1, { size: 15, weight: 700, anchor: "middle", fill: "var(--accent)" });
      s += txt(51, y0, heading, { size: 17, weight: 700 });
      const x = stacked ? 18 : 51;
      s += txt(x, y0 + 27, first, { size: 15, fill: "var(--text-muted)" });
      s += txt(x, y0 + 50, second, { size: 15, fill: "var(--text-muted)" });
      s += `<g transform="translate(${stacked ? "15 95" : "426 15"})">${drawing}</g></g>`;
    }
    return s + "</svg>";
  }

  // Each illustration occupies a 350 × 88 area. Blue marks stored context,
  // green the current query or its selected entries, amber the local window.
  const guideText = (x, y, label, color = "text", anchor = "middle", size = 14) =>
    txt(x, y, label, { size, weight: 600, anchor, fill: `var(--${color})` });
  function guideNode(x, y, w, label, color = "b") {
    const ink = color ? "ev-" + color : "text";
    return box(x, y, w, 32, {
      fill: color ? `var(--${ink}-bg)` : "var(--bg-panel)",
      stroke: color ? `var(--${ink})` : "var(--border)", rx: 6, sw: 1,
    }) + guideText(x + w / 2, y + 21, label, ink);
  }
  const guideArrow = (id, d) => path(d, { stroke: "var(--text-muted)", sw: 1.7, arrow: id + "-arr-n" });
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
          guideText(98, 19, "旧前缀", "ev-b") + guideText(278, 19, "新输入", "text-muted") +
          guideNode(0, 32, 83, "复用", "b") + guideNode(87, 32, 109, "重放 128", "d") +
          guideNode(205, 32, 145, "编码 8,192", "a")],
        ["解码器保留整段输入的末尾",
          "新输入已经超过 140 个位置，解码器保留",
          "的查询都在新输入里，用来准备本轮回答。",
          guideText(98, 19, "旧前缀", "text-muted") + guideText(278, 19, "新输入", "ev-a") +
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
        guideText(0, 18, "「项目代号是青松」", "ev-b", "start") +
        guideText(175, 18, "…", "text-muted") + guideText(350, 18, "「代号是什么？」", "ev-a", "end") +
        arrow("M 63 24 V 43") + arrow("M 292 24 V 43") +
        guideNode(0, 46, 350, "L0–L19   ·   全部 8,192 个位置")],
      ["到了 L20，保存和查询分开",
        "L20 将所有位置的信息写入全局缓存（KV）。",
        "只有末尾 140 个位置继续发起查询（Q）。",
        guideText(0, 15, "可供查询的 KV", "ev-b", "start") +
        guideText(350, 15, "全部 8,192 个位置", "ev-b", "end") +
        box(0, 23, 350, 12, { fill: "var(--ev-b)", stroke: "none", rx: 2 }) +
        guideText(0, 61, "前 8,052 个位置不再发起查询", "text-muted", "start") +
        guideText(350, 61, "末尾 140 个 Q", "ev-a", "end") +
        box(0, 69, 350 - tail, 12, { fill: "var(--border)", stroke: "none", rx: 2 }) +
        box(350 - tail, 69, tail, 12, { fill: "var(--ev-a)", stroke: "none", rx: 1 })],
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
        guideText(81, 75, "共享 L20 的 KV", "ev-b")],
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
          guideText(0, 54, "取 L1", "ev-b", "start") + arrow("M 49 49 H 108 V 35") +
          guideText(0, 81, "取 L14", "ev-b", "start") + arrow("M 54 76 H 319 V 35")],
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
          arrow("M 311 49 V 66 H 181") + guideText(133, 72, "停止", "ev-d")],
        ["保留右侧文字，左侧补齐",
          "二元组仍是「乙 丙」。三元组补一个 PAD，",
          "四元组补两个。序列开头也用相同补法。",
          strip(["PAD", "PAD", "乙", "丙"], 5) +
          guideText(86, 70, "补齐的两个位置", "text-muted") + guideText(264, 70, "保留的文本", "ev-b")],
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
          fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", rx: 2, sw: 1,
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
      guideNode(0, 27, 130, from) + guideArrow(id, "M 134 43 H 216") +
      guideText(175, 29, label, "text-muted", "middle", 13) + guideNode(220, 27, 130, to, color);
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

  function renderCh18Protocol(id, mode) {
    const H = 468;
    const isXg = mode === "xgrammar";
    let s = svgOpen(id, 920, H, "协议层、多模态零拷贝 E 端与 XGrammar 约束解码全链路");

    if (!isXg) {
      s += txt(24, 30, "图 16 · 协议归一化 → 多模态零拷贝 E 端 → <｜DSML｜> 流式输出闭环", { size: 13.5, weight: 700 });
      s += txt(24, 49, "deepseek-recipe (Rust 5-Crate + PyO3) 隔离三类 API 差异 · SharedTorchMemoryPool (8 GiB) 消除 Worker 大张量 IPC 拷贝", { size: 11, fill: "var(--text-muted)" });

      // Stage 1: Clients (x=24..206)
      s += box(24, 72, 182, 236, { fill: "var(--bg-panel)", stroke: "var(--border)", rx: 9 });
      s += txt(115, 96, "① 三类外部协议入口", { size: 11.4, weight: 700, anchor: "middle" });
      ["OpenAI Chat\nCompletions", "OpenAI Responses\n(Custom Tools)", "Anthropic\nMessages API"].forEach((lbl, i) => {
        const [l1, l2] = lbl.split("\n");
        const cy = 114 + i * 62;
        s += box(40, cy, 150, 50, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 6 });
        s += txt(115, cy + 22, l1, { size: 10.4, weight: 700, anchor: "middle" });
        s += txt(115, cy + 38, l2, { size: 9.4, anchor: "middle", fill: "var(--text-muted)" });
      });

      s += line(206, 190, 234, 190, { stroke: "var(--accent)", sw: 1.8, arrow: `${id}-arr-ac` });

      // Stage 2: deepseek-recipe (x=236..498)
      s += box(236, 72, 262, 236, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", sw: 1.6, rx: 9 });
      s += txt(367, 96, "② deepseek-recipe v0.2.0", { size: 11.4, weight: 700, anchor: "middle", fill: "var(--ev-b)" });
      s += txt(367, 113, "Rust Core + PyO3 · 935817c6", { size: 9.2, anchor: "middle", mono: true, fill: "var(--text-muted)" });

      const rcBoxes = [
        { y: 126, t: "reasoning_effort → 50 / 75 / 100", sub: "dsv41.rs · 思考态强制 temp=1.0", c: "var(--ev-b)" },
        { y: 176, t: "JsonSchema / Regex 统一约束", sub: "output_constraint.rs · 写进 prompt", c: "var(--ev-c)" },
        { y: 226, t: "ImageTokenSpec (14px · r=3)", sub: "≤1024 tok · <544² 先放大对齐", c: "var(--ev-a)" },
      ];
      rcBoxes.forEach((b) => {
        s += box(252, b.y, 230, 42, { fill: "var(--bg-panel)", stroke: b.c, rx: 6 });
        s += txt(367, b.y + 18, b.t, { size: 9.9, weight: 700, anchor: "middle", mono: true, fill: b.c });
        s += txt(367, b.y + 33, b.sub, { size: 9.1, anchor: "middle", fill: "var(--text-muted)" });
      });

      s += txt(367, 290, "输出 RenderedPrompt + special_ranges", { size: 9.2, anchor: "middle", mono: true, fill: "var(--text-muted)" });

      s += line(498, 190, 526, 190, { stroke: "var(--ev-a)", sw: 1.8, arrow: `${id}-arr-a` });

      // Stage 3: EPD E-end zero-copy + 4 TileLang ops (x=528..896)
      s += box(528, 72, 368, 236, { fill: "var(--bg-panel)", stroke: "var(--ev-a)", sw: 1.6, rx: 9 });
      s += txt(712, 96, "③ EPD 视觉 E 端零拷贝管线 (DeepInfer)", { size: 11.4, weight: 700, anchor: "middle", fill: "var(--ev-a)" });

      s += box(546, 112, 332, 54, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 1.4, rx: 6 });
      s += txt(712, 134, "SharedTorchMemoryPool（默认 8 GiB）", { size: 10.6, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-a)" });
      s += txt(712, 152, "Worker 仅传句柄，零 Pickle/IPC 拷贝裸 RGB uint8", { size: 9.5, anchor: "middle", fill: "var(--text-muted)" });

      s += line(712, 166, 712, 186, { stroke: "var(--ev-a)", sw: 1.5, arrow: `${id}-arr-a` });

      const vops = [
        { x: 546, t: "rgb_pad_to", t2: "patches_tl" },
        { x: 632, t: "prepare_image", t2: "attn_pos_id" },
        { x: 718, t: "batch_", t2: "downsample" },
        { x: 804, t: "replace_input", t2: "embeds_tl" },
      ];
      vops.forEach((v, i) => {
        s += box(v.x, 188, 76, 48, { fill: "var(--ev-c-bg)", stroke: "var(--ev-c)", rx: 5 });
        s += txt(v.x + 38, 208, v.t, { size: 8.4, weight: 700, anchor: "middle", mono: true, fill: "var(--ev-c)" });
        s += txt(v.x + 38, 222, v.t2, { size: 8.4, anchor: "middle", mono: true, fill: "var(--text-muted)" });
        if (i < 3) s += line(v.x + 76, 212, v.x + 86, 212, { stroke: "var(--ev-c)", sw: 1.2, arrow: `${id}-arr-c` });
      });

      s += box(546, 248, 332, 46, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 6 });
      s += txt(712, 268, "1302×1302×3 uint8 ≈ 5.09 MB/帧 → 8 GiB 约容 1,680 帧", { size: 9.4, weight: 600, anchor: "middle", mono: true });
      s += txt(712, 284, "注入 L0 主干前向 · 支持 CUDA 与 Ascend 950DT 双端对称核", { size: 9.1, anchor: "middle", fill: "var(--text-muted)" });

      // Bottom output return loop: DSML streaming parser
      s += box(24, 332, 872, 112, { fill: "var(--bg-panel)", stroke: "var(--ev-d)", sw: 1.5, rx: 9 });
      s += txt(42, 356, "④ 输出回译：<｜DSML｜> 流式状态机（output_parser.rs · 888L）+ Grounding 特殊标记", { size: 11.4, weight: 700, fill: "var(--ev-d)" });

      const st = [
        { x: 42, w: 146, t: "ThinkingInitial", sub: "识别 </think>", c: "var(--ev-b)", bg: "var(--ev-b-bg)" },
        { x: 210, w: 156, t: "Grounding 标记", sub: "ref / box / point / poly", c: "var(--ev-c)", bg: "var(--ev-c-bg)" },
        { x: 388, w: 170, t: "<｜DSML｜ invoke>", sub: "解析工具名与参数值", c: "var(--ev-d)", bg: "var(--ev-d-bg)" },
        { x: 580, w: 136, t: "JSON 组装", sub: "校验 schema 边界", c: "var(--ev-a)", bg: "var(--ev-a-bg)" },
        { x: 738, w: 140, t: "SSE 流式帧", sub: "回译 3 类客户端协议", c: "var(--accent)", bg: "var(--accent-bg)" },
      ];
      st.forEach((b, i) => {
        s += box(b.x, 372, b.w, 52, { fill: b.bg, stroke: b.c, rx: 6 });
        s += txt(b.x + b.w / 2, 394, b.t, { size: 9.8, weight: 700, anchor: "middle", mono: i === 2 });
        s += txt(b.x + b.w / 2, 412, b.sub, { size: 9.1, anchor: "middle", fill: "var(--text-muted)" });
        if (i < st.length - 1) s += line(b.x + b.w, 398, st[i + 1].x - 2, 398, { stroke: "var(--text-muted)", sw: 1.4, arrow: `${id}-arr-n` });
      });
    } else {
      s += txt(24, 30, "图 16 · XGrammar 约束解码闭环与 SM100 CUDA vs Ascend 950DT 掩码核并排解剖", { size: 13.5, weight: 700 });
      s += txt(24, 49, "vocab=129,280 → Bitmask 仅 16,160 B/row（FP32 logits 505 KiB 的 3.125%）· 缓存上限 10 GiB 防 CVE-2025-32381 DoS", { size: 11, fill: "var(--text-muted)" });

      // Top pipeline strip (y=72..172)
      const steps = [
        { x: 24, w: 204, t: "① XGrammarCompiler", l1: "json(strict) / regex / ebnf", l2: "TIMEOUT=20s · CACHE=10GiB", c: "var(--ev-b)", bg: "var(--ev-b-bg)" },
        { x: 252, w: 204, t: "② prepare_sample.cpp", l1: "pinned host temp/top_p/seed", l2: "异步 H2D 避免 Python 拼装", c: "var(--ev-c)", bg: "var(--ev-c-bg)" },
        { x: 480, w: 204, t: "③ apply_token_bitmask", l1: "target_sampling.py#L385", l2: "row_mask 跳过非结构化请求", c: "var(--danger)", bg: "rgba(248,81,73,0.14)" },
        { x: 708, w: 188, t: "④ fused / rejection", l1: "float_to_fixed 定点采样", l2: "衔接 DSpark 变长验证", c: "var(--ev-a)", bg: "var(--ev-a-bg)" },
      ];
      steps.forEach((b, i) => {
        s += box(b.x, 72, b.w, 84, { fill: b.bg, stroke: b.c, sw: 1.5, rx: 8 });
        s += txt(b.x + b.w / 2, 97, b.t, { size: 10.6, weight: 700, anchor: "middle", mono: true, fill: b.c });
        s += txt(b.x + b.w / 2, 118, b.l1, { size: 9.5, anchor: "middle", mono: true });
        s += txt(b.x + b.w / 2, 138, b.l2, { size: 9.1, anchor: "middle", fill: "var(--text-muted)" });
        if (i < steps.length - 1) s += line(b.x + b.w, 114, steps[i + 1].x - 2, 114, { stroke: "var(--text-muted)", sw: 1.5, arrow: `${id}-arr-n` });
      });

      // Bottom side-by-side comparison: CUDA 43L vs Ascend 78L (y=184..444)
      s += box(24, 184, 424, 258, { fill: "var(--bg-panel)", stroke: "var(--ev-b)", sw: 1.5, rx: 9 });
      s += txt(42, 210, "CUDA · structure_output.py (43L)", { size: 10.6, weight: 700, fill: "var(--ev-b)", mono: true });
      s += pill(326, 193, 108, 20, "稀疏条件写", { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", color: "var(--ev-b)", mono: false });
      s += box(42, 226, 388, 44, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 6 });
      s += txt(56, 245, "T.Kernel(num_rows, ceil(V/8192), threads=128)", { size: 9.6, weight: 700, mono: true });
      s += txt(56, 261, "T.pdl_sync() → 等上游 Logits 核完成（硬件重叠）", { size: 9.1, fill: "var(--text-muted)" });
      s += box(42, 282, 388, 92, { fill: "var(--bg-code)", stroke: "var(--ev-b)", dash: "4 3", rx: 6 });
      s += txt(56, 304, "1. bitmask_smem 仅 1,024 B/tile (8192/32×4B)", { size: 9.6, mono: true });
      s += txt(56, 326, "2. for i in T.Parallel(8192):", { size: 9.6, mono: true });
      s += txt(56, 348, "   if (word & (1<<(i%32))) == 0:", { size: 9.6, mono: true, fill: "var(--ev-b)" });
      s += txt(56, 366, "       logits[n, col] = -inf   // 合法 token 零写回!", { size: 9.4, weight: 700, mono: true, fill: "var(--ev-a)" });
      s += txt(42, 404, "核心取舍：高并发线程束 + 仅改写被禁 token，最大限度压低", { size: 9.8, fill: "var(--text-muted)" });
      s += txt(42, 422, "HBM 写流量；当约束很宽松时几乎不产生额外写带宽。", { size: 9.8, fill: "var(--text-muted)" });

      s += box(472, 184, 424, 258, { fill: "var(--bg-panel)", stroke: "var(--ev-a)", sw: 1.5, rx: 9 });
      s += txt(490, 210, "Ascend · structure_output.py (78L)", { size: 10.6, weight: 700, fill: "var(--ev-a)", mono: true });
      s += pill(768, 193, 114, 20, "7-stage SIMD", { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", color: "var(--ev-a)", mono: false });
      s += box(490, 226, 388, 44, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 6 });
      s += txt(504, 245, "T.Persistent([num_rows], num_cores) + 7-stage UB", { size: 9.6, weight: 700, mono: true });
      s += txt(504, 261, "T.assume_no_conflict → 声明 disjoint tile 安全原地写", { size: 9.1, fill: "var(--text-muted)" });
      s += box(490, 282, 388, 92, { fill: "var(--bg-code)", stroke: "var(--ev-a)", dash: "4 3", rx: 6 });
      s += txt(504, 304, "with T.SimdVF():  // 64-lane 向量指令作用域", { size: 9.6, mono: true });
      s += txt(504, 326, "  words = T.simd.vsel(word0, word1, low_half)", { size: 9.4, mono: true });
      s += txt(504, 348, "  allowed = T.simd.vcmps(words & flags, 0, \"ne\")", { size: 9.3, mono: true, fill: "var(--ev-a)" });
      s += txt(504, 366, "  T.simd.vsts(ub, vsel(vals, -inf, allowed))", { size: 9.4, weight: 700, mono: true, fill: "var(--ev-c)" });
      s += txt(490, 404, "核心取舍：UB 7 级流水掩盖 GM DMA 延迟 + 无分支 SIMD", { size: 9.8, fill: "var(--text-muted)" });
      s += txt(490, 422, "整块写回，最大化跑满 Vector Core 吞吐。", { size: 9.8, fill: "var(--text-muted)" });
    }

    s += "</svg>";
    return s;
  }

  // =========================================================================
  // 11. Ch 19 · 图 18 — 异步后训练闭环、DSec 百万沙箱与 1–100 指数惩罚
  // =========================================================================
  function renderCh19Training(id, mode) {
    const H = 468;
    const isDsec = mode === "dsec";
    let s = svgOpen(id, 920, H, "异步后训练闭环、DSec 百万沙箱与可控推理强度指数惩罚");

    if (!isDsec) {
      s += txt(24, 30, "图 18 · Colocated 异步后训练、Token 级零重 Prefill 抢占与 >40 教师全词表 OPD", { size: 13.4, weight: 700 });
      s += txt(24, 49, "Rollout 与 Trainer 时分复用同一 GPU 池 · Sample-level Dispatch 消除批级振荡与 GRPO 组尾长尾 · Engram 在 RL Rollout 期驻留 GPU HBM", { size: 10.6, fill: "var(--text-muted)" });

      // Top lane: Colocated GPU Pool (y=68..264)
      s += box(24, 68, 872, 196, { fill: "var(--bg-panel)", stroke: "var(--accent)", sw: 1.5, rx: 9 });
      s += txt(42, 92, "① Colocated 时分复用 GPU 池（无静态 P/D 卡数切分）", { size: 11.3, weight: 700, fill: "var(--accent)" });
      s += pill(694, 75, 184, 21, "Sample-level Dispatch", { fill: "var(--accent-bg)", stroke: "var(--accent)", color: "var(--accent)", size: 9.6, mono: false });

      const topCards = [
        { x: 42, w: 192, t: "GRPO 组队列", l1: "按 (x, b) 同努力度分组", l2: "凑满组尺寸立刻派发下一题", l3: "告别 Batch 振荡 / Prompt 长尾", c: "var(--ev-b)", bg: "var(--ev-b-bg)" },
        { x: 258, w: 204, t: "异步 Rollout (ckptₜ)", l1: "任意 Token 边界可中断", l2: "Engram 表驻留 GPU HBM", l3: "防 Host DRAM 碎片 OOM", c: "var(--ev-a)", bg: "var(--ev-a-bg)" },
        { x: 486, w: 192, t: "Token 级持久化缓冲", l1: "存 KV[0..k] + routeₜ", l2: "抢占/切 ckpt 零重 Prefill", l3: "样本完成即 Sample-GC", c: "var(--ev-c)", bg: "var(--ev-c-bg)" },
        { x: 702, w: 176, t: "异步 Trainer", l1: "Concatenated Routing-", l2: "Replay（不重算专家路由）", l3: "更新后无停顿切换 ckptₜ₊₁", c: "var(--ev-d)", bg: "var(--ev-d-bg)" },
      ];
      topCards.forEach((b, i) => {
        s += box(b.x, 108, b.w, 106, { fill: b.bg, stroke: b.c, sw: 1.4, rx: 7 });
        s += txt(b.x + b.w / 2, 132, b.t, { size: 10.6, weight: 700, anchor: "middle", fill: b.c });
        s += txt(b.x + b.w / 2, 155, b.l1, { size: 9.4, anchor: "middle", mono: i >= 2 });
        s += txt(b.x + b.w / 2, 174, b.l2, { size: 9.4, anchor: "middle", fill: "var(--text-muted)" });
        s += txt(b.x + b.w / 2, 195, b.l3, { size: 9.0, anchor: "middle", fill: "var(--text-dim)" });
        if (i < 3) s += line(b.x + b.w, 161, topCards[i + 1].x - 2, 161, { stroke: "var(--text-muted)", sw: 1.5, arrow: `${id}-arr-n` });
      });

      // Return feedback dashed arrow under cards
      s += path("M 790 214 L 790 238 L 360 238 L 360 217", { stroke: "var(--ev-d)", sw: 1.4, dash: "5 4", arrow: `${id}-arr-d` });
      s += box(468, 227, 212, 20, { fill: "var(--bg-panel)", stroke: "var(--ev-d)", rx: 10, sw: 0.9 });
      s += txt(574, 241, "权重更新 ckptₜ → ckptₜ₊₁ 无缝续跑", { size: 9.1, weight: 700, anchor: "middle", fill: "var(--ev-d)" });

      // Bottom left: Length Bias + Off-Policy Staleness + Batch Invariant (x=24..450, y=284..444)
      s += box(24, 284, 426, 160, { fill: "var(--bg-panel)", stroke: "var(--danger)", sw: 1.4, rx: 9 });
      s += txt(42, 309, "② 分布偏移治理 & 推理批不变性护栏", { size: 11.2, weight: 700, fill: "var(--danger)" });

      s += box(42, 323, 186, 56, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 6 });
      s += txt(54, 342, "Length Bias 治理", { size: 9.9, weight: 700 });
      s += txt(54, 358, "• 分数据集并发上限限流", { size: 9.0, fill: "var(--text-muted)" });
      s += txt(54, 371, "• Warmup 丢弃早退短样本", { size: 9.0, fill: "var(--text-muted)" });

      s += box(244, 323, 188, 56, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 6 });
      s += txt(256, 342, "Off-Policy Staleness", { size: 9.9, weight: 700 });
      s += txt(256, 358, "• 限最大 off-policy 比例", { size: 9.0, fill: "var(--text-muted)" });
      s += txt(256, 371, "• Token-level Staleness Mask", { size: 9.0, fill: "var(--text-muted)" });

      s += box(42, 389, 390, 42, { fill: "rgba(248,81,73,0.12)", stroke: "var(--danger)", rx: 6 });
      s += txt(237, 407, "DEEPINFER_BATCH_INVARIANT=1  +  MTP_VARLEN=0", { size: 9.6, weight: 700, anchor: "middle", mono: true, fill: "var(--danger)" });
      s += txt(237, 423, "5 处确定性门禁协同（runtime_config / attn / projections×2 / userbuffer）", { size: 8.9, anchor: "middle", fill: "var(--text-muted)" });

      // Bottom right: >40 Teacher Full-Vocab OPD (x=470..896, y=284..444)
      s += box(470, 284, 426, 160, { fill: "var(--bg-panel)", stroke: "var(--ev-b)", sw: 1.4, rx: 9 });
      s += txt(488, 309, "③ >40 异构教师全词表 OPD（§5.2.4）", { size: 11.2, weight: 700, fill: "var(--ev-b)" });

      const tPills = [
        { x: 488, y: 325, w: 88, t: "Math/Code" },
        { x: 586, y: 325, w: 94, t: "SWE Agent" },
        { x: 690, y: 325, w: 88, t: "Multimodal" },
        { x: 788, y: 325, w: 90, t: "37+ 教师..." },
      ];
      tPills.forEach((p) => {
        s += box(p.x, p.y, p.w, 28, { fill: "var(--ev-b-bg)", stroke: "var(--ev-b)", rx: 5 });
        s += txt(p.x + p.w / 2, p.y + 18, p.t, { size: 9.2, weight: 700, anchor: "middle", fill: "var(--ev-b)" });
      });

      s += box(488, 365, 390, 66, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 6 });
      s += txt(502, 386, "异步全词表 logits 生成 · 近零成本热切教师模型", { size: 9.6, weight: 700 });
      s += txt(502, 404, "一致动态配方热更新：数据配比 / 并发上限 / 激活教师集合", { size: 9.1, fill: "var(--text-muted)" });
      s += txt(502, 420, "允许不同历史配置产生的在途样本安全共存，无需停机排空", { size: 9.1, fill: "var(--text-muted)" });

      // Connect bottom panels to Trainer
      s += line(237, 284, 237, 266, { stroke: "var(--danger)", sw: 1.4, arrow: `${id}-arr-r` });
      s += line(790, 284, 790, 266, { stroke: "var(--ev-b)", sw: 1.4, arrow: `${id}-arr-b` });
    } else {
      s += txt(24, 30, "图 18 · DSec 百万级沙箱三层隔离 & 1–100 可控推理强度指数惩罚曲线", { size: 13.4, weight: 700 });
      s += txt(24, 49, "Sub-NUMA 分区把单机并发密度从 ~1,000 提至 >2,500 · 指数衰减惩罚 k(b) 在局部边际收益假设下导出仿射最优长度 l*(b)", { size: 10.6, fill: "var(--text-muted)" });

      // Left half: DSec 3-tier isolation (x=24..468, y=68..444)
      s += box(24, 68, 444, 376, { fill: "var(--bg-panel)", stroke: "var(--ev-a)", sw: 1.5, rx: 9 });
      s += txt(42, 93, "DSec 百万弹性沙箱（独立于可抢占 GPU 池）", { size: 11.4, weight: 700, fill: "var(--ev-a)" });

      const dsecTiers = [
        {
          y: 110, h: 92, c: "var(--ev-b)", bg: "var(--ev-b-bg)",
          title: "Layer 1 · 水平扩展（取代 Kubernetes）",
          l1: "• Scale Units 分片，严格隔离故障爆炸半径",
          l2: "• 自研松弛最终一致性 Placement：多无协调副本预测",
          l3: "• 节点本地硬准入拒绝阈值守底线（消中心锁瓶颈）",
        },
        {
          y: 218, h: 102, c: "var(--ev-a)", bg: "var(--ev-a-bg)",
          title: "Layer 2 · 高密度 & 延迟敏感（LS）隔离",
          l1: "• 硬件 Sub-NUMA 分区：单 Worker VM 绑单 NUMA 域",
          l2: "• 单机退化前容器密度：~1,000  →  >2,500 (+2.5×+)",
          l3: "• 非 LS 任务挂 SCHED_IDLE + Linux Core Scheduling",
        },
        {
          y: 336, h: 92, c: "var(--danger)", bg: "rgba(248,81,73,0.12)",
          title: "Layer 3 · 对抗 Reward Hacking & 沙箱逃逸",
          l1: "• 实测案例：XFS 权限 / AppArmor / 镜像泄密 / 删盘",
          l2: "• 防线：per-sandbox AppArmor + 细粒度 eBPF 策略",
          l3: "• 崩溃或越界统一返回 \"repercussion\" 失败惩罚信号",
        },
      ];
      dsecTiers.forEach((tr, i) => {
        s += box(42, tr.y, 408, tr.h, { fill: tr.bg, stroke: tr.c, sw: 1.3, rx: 7 });
        s += txt(56, tr.y + 22, tr.title, { size: 10.2, weight: 700, fill: tr.c });
        s += txt(56, tr.y + 42, tr.l1, { size: 9.2, fill: "var(--text)" });
        s += txt(56, tr.y + 60, tr.l2, { size: 9.2, fill: "var(--text-muted)" });
        s += txt(56, tr.y + 78, tr.l3, { size: 9.2, fill: "var(--text-muted)" });
        if (i < 2) s += line(246, tr.y + tr.h, 246, dsecTiers[i + 1].y - 2, { stroke: "var(--text-muted)", sw: 1.4, arrow: `${id}-arr-n` });
      });

      // Right half: 1-100 Exponential Token Penalty curve (x=488..896, y=68..444)
      s += box(488, 68, 408, 376, { fill: "var(--bg-panel)", stroke: "var(--ev-c)", sw: 1.5, rx: 9 });
      s += txt(506, 93, "1–100 可控推理强度 · 指数惩罚 k(b)", { size: 11.4, weight: 700, fill: "var(--ev-c)" });
      s += txt(506, 111, "k(b) = k₀ · exp(−(b − 1) / τ),   rₗₑₙ = −min(Cₘₐₓ, k(b)·ℓ/Lₙₒᵣₘ)", { size: 9.2, mono: true, fill: "var(--text-muted)" });

      // Plot frame (x=540..868, y=132..328)
      const px0 = 540, py0 = 132, pw = 328, ph = 186;
      const px1 = px0 + pw, py1 = py0 + ph;
      // Sweet spot band b in [60, 80]
      const bx = (b) => px0 + ((b - 1) / 99) * pw;
      const by = (val) => py1 - val * (ph - 16);
      s += box(bx(60), py0 + 4, bx(80) - bx(60), ph - 4, { fill: "var(--ev-a-bg)", stroke: "var(--ev-a)", sw: 0.9, dash: "3 3", rx: 3 });
      s += txt((bx(60) + bx(80)) / 2, py0 + 18, "60–80", { size: 8.8, weight: 700, anchor: "middle", fill: "var(--ev-a)" });
      s += txt((bx(60) + bx(80)) / 2, py0 + 30, "甜点带", { size: 8.4, anchor: "middle", fill: "var(--ev-a)" });

      // Axes
      s += line(px0, py0, px0, py1, { stroke: "var(--border)", sw: 1.4 });
      s += line(px0, py1, px1, py1, { stroke: "var(--border)", sw: 1.4 });
      s += txt(px0 - 8, by(1.0) + 4, "k₀", { size: 9.2, anchor: "end", mono: true, fill: "var(--text-muted)" });
      s += txt(px0 - 8, by(0.37) + 4, "0.37k₀", { size: 8.6, anchor: "end", mono: true, fill: "var(--text-muted)" });
      s += txt(px0 - 8, py1 + 2, "0", { size: 8.8, anchor: "end", mono: true, fill: "var(--text-muted)" });

      // Exponential penalty curve (tau = 33, normalized)
      const kPts = [];
      for (let b = 1; b <= 100; b += 3) {
        const kv = Math.exp(-(b - 1) / 36);
        kPts.push(`${bx(b).toFixed(1)},${by(kv).toFixed(1)}`);
      }
      s += path("M " + kPts.join(" L "), { stroke: "var(--ev-c)", sw: 2.4 });
      // Affine optimal length l*(b) (scaled 0.12 -> 0.92)
      s += line(bx(1), by(0.12), bx(100), by(0.92), { stroke: "var(--ev-b)", sw: 2.0, dash: "6 4" });

      // Preset markers: low=50, high=75, max=100
      [{ b: 50, lbl: "low=50" }, { b: 75, lbl: "high=75" }, { b: 100, lbl: "max=100" }].forEach(({ b, lbl }) => {
        const kv = Math.exp(-(b - 1) / 36);
        s += line(bx(b), py1, bx(b), by(kv), { stroke: "var(--text-dim)", sw: 0.9, dash: "2 3" });
        s += `<circle cx="${bx(b).toFixed(1)}" cy="${by(kv).toFixed(1)}" r="4" fill="var(--ev-c)" stroke="var(--bg-panel)" stroke-width="1.2"/>`;
        s += txt(bx(b), py1 + 15, lbl, { size: 8.6, weight: 700, anchor: b === 100 ? "end" : "middle", mono: true, fill: "var(--text-muted)" });
      });

      // Legend & derivation summary
      s += box(506, 348, 372, 78, { fill: "var(--bg-code)", stroke: "var(--border-soft)", rx: 6 });
      s += line(520, 366, 544, 366, { stroke: "var(--ev-c)", sw: 2.4 });
      s += txt(552, 370, "惩罚系数 k(b)（指数衰减，高 effort 放松长度惩罚）", { size: 9.2 });
      s += line(520, 388, 544, 388, { stroke: "var(--ev-b)", sw: 2.0, dash: "5 3" });
      s += txt(552, 392, "最优长度 ℓ*(b) ≈ Cₓ − sₓlog k₀ + (sₓ/τ)(b − 1)", { size: 9.2, mono: true, fill: "var(--ev-b)" });
      s += txt(520, 413, "局部一阶条件 p'ₓ(ℓ*) = k(b)/Lₙₒᵣₘ  ⇒  难题 sₓ 大，伸缩幅度更大", { size: 9.0, fill: "var(--text-muted)" });
    }

    s += "</svg>";
    return s;
  }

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
    "ch18-protocol-multimodal-xgrammar": {
      title: "图 16 · 协议层归一化 · 多模态零拷贝 E 端 · XGrammar 约束解码",
      tabs: [
        { id: "proto", label: "① 协议 + 多模态零拷贝 E 端", render: (id) => renderCh18Protocol(id, "proto"), takeaway: "<b>一眼看懂：</b><code>deepseek-recipe</code> 隔离三类 API 差异，<code>SharedTorchMemoryPool (8 GiB)</code> 零拷贝送裸 RGB 上卡，末尾经 <code>&lt;｜DSML｜&gt;</code> 状态机流式回译 SSE。" },
        { id: "xgrammar", label: "② XGrammar 与 SM100/Ascend 掩码核", render: (id) => renderCh18Protocol(id, "xgrammar"), takeaway: "<b>双端本质：</b>Bitmask 仅 <code>16,160 B/row</code>（logits 的 3.125%）；CUDA 靠 <code>if bit==0</code> 稀疏写省带宽，Ascend 靠 7-stage UB + <code>T.SimdVF</code> 无分支满跑 Vector Core。" },
      ],
    },
    "ch19-async-rl-dsec-opd": {
      title: "图 18 · 异步后训练 / >40 教师 OPD · DSec 百万沙箱 · 1–100 指数惩罚",
      tabs: [
        { id: "async", label: "① 异步后训练与 OPD 闭环", render: (id) => renderCh19Training(id, "async"), takeaway: "<b>一眼看懂：</b>Colocated 时分复用 + <code>Sample-level Dispatch</code> 消掉组尾长尾；任意 Token 边界中断持久化 KV/路由实现<b>零重 Prefill</b>；<code>DEEPINFER_BATCH_INVARIANT=1</code> 锁住训推一致。" },
        { id: "dsec", label: "② DSec 百万沙箱 & 指数惩罚曲线", render: (id) => renderCh19Training(id, "dsec"), takeaway: "<b>一眼看懂：</b>Sub-NUMA 分区把单机并发容器从 <code>~1,000</code> 推至 <code>&gt;2,500</code>；指数衰减惩罚 <code>k(b)</code> 与题目边际收益衰减抵消，产生可预测的仿射长度控制 <code>ℓ*(b)</code>。" },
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
