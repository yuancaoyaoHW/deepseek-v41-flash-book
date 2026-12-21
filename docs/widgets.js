/* DeepSeek-V4.1-Flash Interactive Principle Widgets (100% offline, zero external deps) */
(function () {
  "use strict";

  const esc = (s) =>
    String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  // Shared exact math helpers
  const softplus = (x) => (x > 20 ? x : x < -20 ? Math.exp(x) : Math.log1p(Math.exp(x)));
  const sigmoid = (x) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));
  const sqrtSoftplus = (x) => Math.sqrt(softplus(x));
  const sqrtSoftplusDeriv = (x) => {
    const s = sqrtSoftplus(x);
    return s > 1e-12 ? sigmoid(x) / (2 * s) : 0;
  };
  const sigmoidDeriv = (x) => {
    const sg = sigmoid(x);
    return sg * (1 - sg);
  };
  const silu = (x) => x * sigmoid(x);

  const REGISTRY = {};

  function cardShell(badge, title, subtitle) {
    return `
      <div class="w-head">
        <div class="w-head-left">
          <span class="w-badge">${esc(badge)}</span>
          <span class="w-title">${esc(title)}</span>
        </div>
        ${subtitle ? `<span class="w-sub">${esc(subtitle)}</span>` : ""}
      </div>
      <div class="w-body"></div>
    `;
  }

  function makeSvgLineChart(el, opts) {
    const W = opts.w || 400, H = opts.h || 175;
    const p = { l: 42, r: 12, t: 10, b: 24 };
    const sx = (x) => p.l + ((x - opts.xMin) / (opts.xMax - opts.xMin)) * (W - p.l - p.r);
    const sy = (y) => p.t + (1 - y / opts.yMax) * (H - p.t - p.b);
    const build = (fn) => {
      const pts = [];
      for (let i = 0; i <= 120; i++) {
        const x = opts.xMin + (i / 120) * (opts.xMax - opts.xMin);
        const y = Math.min(opts.yMax, Math.max(0, fn(x)));
        pts.push(`${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`);
      }
      return pts.join(" ");
    };
    const yGrid = opts.yTicks.map((t) =>
      `<line x1="${p.l}" y1="${sy(t).toFixed(1)}" x2="${W - p.r}" y2="${sy(t).toFixed(1)}" class="w-svg-grid"/>` +
      `<text x="${p.l - 5}" y="${(sy(t) + 4).toFixed(1)}" text-anchor="end" class="w-svg-lbl">${t.toFixed(1)}</text>`
    ).join("");
    const xLbls = opts.xTicks.map((t) =>
      `<text x="${sx(t).toFixed(1)}" y="${H - 6}" text-anchor="middle" class="w-svg-lbl">${t > 0 ? "+" + t : t}</text>`
    ).join("");
    const cx = sx(opts.curX).toFixed(1);
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="w-svg">
      ${yGrid}${xLbls}
      <line x1="${p.l}" y1="${H - p.b}" x2="${W - p.r}" y2="${H - p.b}" class="w-svg-axis"/>
      <line x1="${p.l}" y1="${p.t}" x2="${p.l}" y2="${H - p.b}" class="w-svg-axis"/>
      <line x1="${cx}" y1="${p.t}" x2="${cx}" y2="${H - p.b}" stroke="var(--text-dim)" stroke-dasharray="2 3"/>
      <path d="${build(opts.fnB)}" fill="none" stroke="var(--text-muted)" stroke-width="1.8" stroke-dasharray="5 4"/>
      <path d="${build(opts.fnA)}" fill="none" stroke="${opts.colorA}" stroke-width="2.4" stroke-linecap="round"/>
      <circle cx="${cx}" cy="${sy(Math.min(opts.yMax, opts.fnB(opts.curX))).toFixed(1)}" r="3.6" fill="var(--text-muted)"/>
      <circle cx="${cx}" cy="${sy(Math.min(opts.yMax, opts.fnA(opts.curX))).toFixed(1)}" r="4.5" fill="${opts.colorA}"/>
    </svg>`;
  }

  // =========================================================================
  // Chapter 02: the two controls use the same examples as figures 2 and 4.
  REGISTRY["ced-replay"] = {
    mount(root) {
      const windowSize = window.DEEPSEEK_BOOK_DATA.config.sliding_window;
      root.innerHTML = cardShell("图 2", "调整输入长度和解码器保留的查询数", "单次读入 · compact");
      const body = root.querySelector(".w-body");
      body.innerHTML = `
        <div class="w-ctrl-grid">
          <label class="w-ctrl"><span>输入长度</span><input type="range" min="256" max="16384" step="256" value="8192" id="w2-new"/><output for="w2-new"></output></label>
          <label class="w-ctrl"><span>保留位置数</span><input type="range" min="64" max="512" step="4" value="140" id="w2-keep"/><output for="w2-keep"></output></label>
          <label class="w-ctrl"><span>最大回退数</span><input type="range" min="0" max="32" step="1" value="0" id="w2-bt"/><output for="w2-bt"></output></label>
        </div>
        <div id="w2-replay-viz"></div>
        <div class="w-readout" id="w2-replay-kpi" aria-live="polite"></div>`;
      const draw = () => {
        const [n, keep, rollback] = Array.from(body.querySelectorAll("input"), input => {
          const value = Number(input.value);
          input.nextElementSibling.value = value.toLocaleString("en-US");
          return value;
        });
        const minimum = windowSize + rollback;
        const active = Math.min(keep, n);
        const skipped = n - active;
        const readout = body.querySelector("#w2-replay-kpi");
        const plot = body.querySelector("#w2-replay-viz");
        if (keep < minimum) {
          plot.innerHTML = "";
          readout.innerHTML = `<b style="color:var(--danger)">保留位置不足。</b>窗口需要 ${windowSize} 个位置，回退还需 ${rollback} 个，请将保留位置数调到至少 ${minimum}。`;
          return;
        }
        const total = n.toLocaleString("en-US");
        const bars = [["写入全局 KV", total, 100, "b"], ["发起查询 Q", active, active / n * 100, "a"]];
        plot.innerHTML = bars.map(([label, value, pct, color]) =>
          `<div class="ch02-bar"><span>${label}</span><div><i style="width:${pct}%;background:var(--ev-${color})"></i></div><b>${value}</b></div>`
        ).join("");
        readout.innerHTML = skipped
          ? `解码器少算 <b>${skipped.toLocaleString("en-US")} ÷ ${total} ≈ ${(skipped / n * 100).toFixed(2)}%</b> 的查询位置。全局 KV 仍覆盖 ${total} 个位置。`
          : `输入长度没有超过保留位置数，全部 <b>${total}</b> 个位置都发起查询。`;
      };
      body.addEventListener("input", draw);
      draw();
    },
  };

  REGISTRY["ced-csa2"] = {
    mount(root) {
      const { layers, config } = window.DEEPSEEK_BOOK_DATA;
      const names = { "Causal Encoder": "编码器", "Decoder": "解码器", "DSpark Draft": "草稿层" };
      const mode = layer => layer.compress_ratio ? layer.csa_mode : "SWA";
      root.innerHTML = cardShell("图 4", "逐层查看全局缓存和选中位置的来源", "按照 config.json 生成");
      const body = root.querySelector(".w-body");
      body.innerHTML = `
        <div class="w-legend">
          <span><i class="w-dot" style="background:var(--ev-b)"></i>写缓存并选位置 · Full</span>
          <span><i class="w-dot" style="background:var(--ev-a)"></i>重新选位置 · Reindex</span>
          <span><i class="w-dot" style="background:var(--text-dim)"></i>沿用位置 · Reuse</span>
          <span><i class="w-dot" style="background:var(--ev-d)"></i>只看局部 · SWA</span>
        </div>
        <div id="w2-strip">${Object.entries(names).map(([stage, name]) =>
          `<div class="ch02-group"><b>${name}</b><div class="w-layer-strip">${layers.filter(l => l.stage === stage).map(l =>
            `<button type="button" class="w-cell w-mode-${mode(l)}" data-l="${l.id}" title="L${l.id} · ${mode(l)}">L${l.id}</button>`
          ).join("")}</div></div>`
        ).join("")}</div>
        <div class="w-readout" id="w2-detail" aria-live="polite"></div>`;

      function select(layer) {
        const m = mode(layer);
        for (const button of body.querySelectorAll("[data-l]")) {
          const id = Number(button.dataset.l);
          const active = id === layer.id;
          button.setAttribute("aria-pressed", String(active));
          button.classList.toggle("selected", active);
          button.classList.toggle("own-kv", !active && id === layer.kv_source);
          button.classList.toggle("own-idx", !active && id === layer.index_source && id !== layer.kv_source);
        }
        const title = `<b>L${layer.id} · ${m}</b>　`;
        let description;
        if (m === "SWA") {
          description = `只读取最近至多 ${layer.swa_window} 个位置，无需全局 KV 和全局索引。`;
        } else if (m === "Full") {
          const entries = layer.compress_ratio === 1 ? "每个位置" : `每 ${layer.compress_ratio} 个位置`;
          description = `${entries}写一条全局 KV，本层自己选出 Top-512。` +
            (layer.is_candidate_source ? "它还按块选出候选位置，供 L24、L28、L32、L36 重新打分。" : "");
        } else if (m === "Reindex") {
          description = `读取 <b>L${layer.kv_source}</b> 的全局 KV，在 L${config.candidate_source_layer_id} 留下的候选中重新选出 Top-512。后续三层沿用这个选择。`;
        } else {
          description = `读取 <b>L${layer.kv_source}</b> 的全局 KV，沿用 <b>L${layer.index_source}</b> 选出的 Top-512。本层自己计算注意力权重，无需重新打分选位置。`;
        }
        body.querySelector("#w2-detail").innerHTML = title + description;
      }
      body.querySelector("#w2-strip").addEventListener("click", event => {
        const button = event.target.closest("[data-l]");
        if (button) select(layers[Number(button.dataset.l)]);
      });
      select(layers[config.candidate_source_layer_id]);
    },
  };

  // =========================================================================
  // 2. Ch 03: MoE sqrtsoftplus + Dual-Modality noaux_tc + EPLB + SwiGLU
  // =========================================================================
  REGISTRY["moe-router"] = {
    badge: "交互微模型 · 第 03 章",
    title: "sqrtsoftplus 曲线 + 双模态 noaux_tc 选权解耦 + EPLB & SwiGLU",
    subtitle: "384 MXFP4 · Top-6",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      const EXPERTS = [
        { id: 17, logit: 1.95, biasTxt: -0.45, biasVl: -0.05, dup: 3, tag: "热·代码" },
        { id: 42, logit: 1.80, biasTxt: 0.00, biasVl: -0.35, dup: 2, tag: "通用" },
        { id: 88, logit: 1.65, biasTxt: -0.38, biasVl: 0.22, dup: 3, tag: "热·视觉" },
        { id: 103, logit: 1.52, biasTxt: 0.08, biasVl: 0.02, dup: 1, tag: "中文" },
        { id: 159, logit: 1.40, biasTxt: 0.12, biasVl: -0.20, dup: 2, tag: "检索" },
        { id: 204, logit: 1.28, biasTxt: -0.10, biasVl: 0.30, dup: 2, tag: "OCR" },
        { id: 241, logit: 1.15, biasTxt: 0.28, biasVl: -0.15, dup: 1, tag: "冷·A" },
        { id: 277, logit: 1.06, biasTxt: 0.34, biasVl: 0.05, dup: 1, tag: "冷·B" },
        { id: 309, logit: 0.96, biasTxt: 0.05, biasVl: 0.46, dup: 1, tag: "冷·VL" },
        { id: 332, logit: 0.85, biasTxt: 0.15, biasVl: 0.10, dup: 1, tag: "稀疏" },
      ];
      let modality = "txt";

      body.innerHTML = `
        <div class="w-tabs">
          <button type="button" class="w-tab active" data-tab="curve">① sqrtsoftplus vs sigmoid</button>
          <button type="button" class="w-tab" data-tab="route">② 双模态 noaux_tc + EPLB</button>
          <button type="button" class="w-tab" data-tab="swiglu">③ SwiGLU 截断 (10.0)</button>
        </div>
        <div class="w-pane" data-pane="curve">
          <div class="w-ctrl-inline">
            <label class="w-ctrl flex1"><span>logit z</span><input id="w3-z" type="range" min="-6" max="12" step="0.1" value="4"/><strong id="w3-zv" class="w-mono">+4.0</strong></label>
            <div class="w-chip-group">
              ${[-4, 0, 1, 4, 10].map((v) => `<button type="button" class="w-mini-btn" data-w3z="${v}">${v > 0 ? "+" : ""}${v}</button>`).join("")}
            </div>
          </div>
          <div class="w-grid-2">
            <div><div class="w-chart-ttl">打分值 s(z) vs σ(z)</div><div id="w3-c1"></div></div>
            <div><div class="w-chart-ttl">一阶导数 s'(z) vs σ'(z)</div><div id="w3-c2"></div></div>
          </div>
          <div class="w-readout" id="w3-knote"></div>
        </div>
        <div class="w-pane hidden" data-pane="route">
          <div class="w-ctrl-inline">
            <div class="w-chip-group">
              <button type="button" class="w-mini-btn active" id="w3-txt">文本 bias</button>
              <button type="button" class="w-mini-btn" id="w3-vl">图像 bias_vl</button>
            </div>
            <label class="w-ctrl"><span>Bias 倍率</span><input id="w3-bg" type="range" min="0" max="2" step="0.1" value="1"/><strong id="w3-bgv" class="w-mono">1.0×</strong></label>
            <label class="w-ctrl"><span>rank</span><input id="w3-r" type="range" min="0" max="63" value="7"/><strong id="w3-rv" class="w-mono">7</strong></label>
            <label class="w-ctrl"><span>tok</span><input id="w3-t" type="range" min="0" max="63" value="19"/><strong id="w3-tv" class="w-mono">19</strong></label>
          </div>
          <div class="w-readout" id="w3-swap"></div>
          <div class="w-bars" id="w3-bars"></div>
          <div class="w-readout w-mono" id="w3-eplb" style="font-size:11.5px"></div>
        </div>
        <div class="w-pane hidden" data-pane="swiglu">
          <div class="w-ctrl-grid">
            <label class="w-ctrl"><span>gate 原始值</span><input id="w3-g" type="range" min="-16" max="16" step="0.5" value="12.5"/><strong id="w3-gv" class="w-mono">+12.5</strong></label>
            <label class="w-ctrl"><span>up 原始值</span><input id="w3-u" type="range" min="-16" max="16" step="0.5" value="-13"/><strong id="w3-uv" class="w-mono">-13.0</strong></label>
          </div>
          <div class="w-kpi-row" id="w3-sw-kpi"></div>
        </div>
      `;

      body.querySelectorAll(".w-tab").forEach((btn) => {
        btn.addEventListener("click", () => {
          body.querySelectorAll(".w-tab").forEach((b) => b.classList.toggle("active", b === btn));
          body.querySelectorAll(".w-pane").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== btn.dataset.tab));
        });
      });

      const drawCurve = () => {
        const z = Number(body.querySelector("#w3-z").value);
        body.querySelector("#w3-zv").textContent = (z > 0 ? "+" : "") + z.toFixed(1);
        const s = sqrtSoftplus(z), sp = sqrtSoftplusDeriv(z), sg = sigmoid(z), sgp = sigmoidDeriv(z);
        const ratio = sgp > 1e-6 ? sp / sgp : 999;
        makeSvgLineChart(body.querySelector("#w3-c1"), {
          xMin: -6, xMax: 12, yMax: 3.8, xTicks: [-4, 0, 4, 8, 10], yTicks: [0, 1, 2, 3],
          curX: z, fnA: sqrtSoftplus, fnB: sigmoid, colorA: "var(--ev-b)",
        });
        makeSvgLineChart(body.querySelector("#w3-c2"), {
          xMin: -6, xMax: 12, yMax: 0.36, xTicks: [-4, 0, 4, 8, 10], yTicks: [0, 0.1, 0.2, 0.3],
          curX: z, fnA: sqrtSoftplusDeriv, fnB: sigmoidDeriv, colorA: "var(--ev-d)",
        });
        body.querySelector("#w3-knote").innerHTML = `
          <code>s(z)=${s.toFixed(4)}</code> · <code>s'(z)=${sp.toFixed(4)}</code> · <code>σ(z)=${sg.toFixed(4)}</code> · <code>σ'(z)=${sgp.toFixed(4)}</code> ·
          <b>梯度比 ${ratio > 100 ? "&gt;100×" : ratio.toFixed(1) + "×"}</b>
          ${Math.abs(z) < 0.05 ? "（<code>z=0</code> 即 TileKernels 常量 <code>_G0 = √ln2 ≈ 0.8326</code>）" : z > 3 ? "（大 <code>z</code> 下 sigmoid 饱和，sqrtsoftplus 仍保留排序区分与梯度）" : ""}
        `;
      };

      const drawRoute = () => {
        const gain = Number(body.querySelector("#w3-bg").value);
        const rank = Number(body.querySelector("#w3-r").value);
        const tok = Number(body.querySelector("#w3-t").value);
        body.querySelector("#w3-bgv").textContent = gain.toFixed(1) + "×";
        body.querySelector("#w3-rv").textContent = String(rank);
        body.querySelector("#w3-tv").textContent = String(tok);
        const rows = EXPERTS.map((e) => {
          const s = sqrtSoftplus(e.logit);
          const b = (modality === "txt" ? e.biasTxt : e.biasVl) * gain;
          return { ...e, s, b, sel: s + b };
        });
        const rawTop6 = new Set([...rows].sort((a, b) => b.s - a.s).slice(0, 6).map((x) => x.id));
        const sorted = [...rows].sort((a, b) => b.sel - a.sel);
        const top6 = sorted.slice(0, 6);
        const top6Set = new Set(top6.map((x) => x.id));
        const sumS = top6.reduce((a, x) => a + x.s, 0);
        const wMap = new Map(top6.map((x) => [x.id, (1.5 * x.s) / (sumS + 1e-20)]));
        const added = [...top6Set].filter((id) => !rawTop6.has(id));
        const dropped = [...rawTop6].filter((id) => !top6Set.has(id));
        body.querySelector("#w3-swap").innerHTML =
          `演示子集：384 专家中取 10 候选槽（<b>选专家=<code>s+bias</code></b>，<b>权重=回查无偏 <code>s</code> × 1.5</b>） · ` +
          (added.length ? `换入 <b>E${added.join("/E")}</b>，挤出 E${dropped.join("/E")}` : "Top-6 与无偏排序一致");

        body.querySelector("#w3-bars").innerHTML = sorted.map((r, idx) => {
          const isSel = top6Set.has(r.id);
          const sPct = Math.min(100, (r.s / 2.2) * 100);
          const bPct = Math.min(100, (Math.abs(r.b) / 2.2) * 100);
          const bLeft = r.b >= 0 ? sPct : Math.max(0, sPct - bPct);
          const w = wMap.get(r.id) || 0;
          const dupIdx = (rank + tok * 23333) % r.dup;
          const tag = isSel && !rawTop6.has(r.id) ? "换入" : !isSel && rawTop6.has(r.id) ? "挤出" : isSel ? `Top-${idx + 1}` : `#${idx + 1}`;
          return `
            <div class="w-bar-row${isSel ? " is-sel" : ""}">
              <span class="w-bar-lbl"><b>E${r.id}</b> <span class="w-muted">${r.tag}</span></span>
              <div class="w-bar-track">
                <div class="w-bar-seg" style="width:${sPct.toFixed(1)}%;background:var(--ev-b)"></div>
                ${Math.abs(r.b) > 0.005 ? `<div class="w-bar-seg" style="left:${bLeft.toFixed(1)}%;width:${bPct.toFixed(1)}%;background:${r.b >= 0 ? "var(--ev-d)" : "var(--danger)"}"></div>` : ""}
              </div>
              <span class="w-bar-val w-mono">${r.s.toFixed(2)}${r.b >= 0 ? "+" : ""}${r.b.toFixed(2)}=${r.sel.toFixed(2)}</span>
              <span class="w-bar-tag w-mono">${tag}${isSel ? ` · w=${w.toFixed(3)}` : ""}${isSel && r.dup > 1 ? ` · #${dupIdx}` : ""}</span>
            </div>
          `;
        }).join("");

        const hot = top6.filter((x) => x.dup > 1);
        body.querySelector("#w3-eplb").innerHTML = hot.length
          ? "EPLB 质数哈希 <code>(rank + tok×23333) % dup</code> → " + hot.map((x) => `<b>E${x.id}</b>:${(rank + tok * 23333) % x.dup}/${x.dup}`).join(" · ")
          : "当前 Top-6 均为单副本专家";
      };

      const drawSwiglu = () => {
        const g = Number(body.querySelector("#w3-g").value);
        const u = Number(body.querySelector("#w3-u").value);
        body.querySelector("#w3-gv").textContent = (g > 0 ? "+" : "") + g.toFixed(1);
        body.querySelector("#w3-uv").textContent = (u > 0 ? "+" : "") + u.toFixed(1);
        const gc = Math.min(g, 10.0), uc = Math.max(-10.0, Math.min(10.0, u));
        const raw = silu(g) * u, clip = silu(gc) * uc;
        body.querySelector("#w3-sw-kpi").innerHTML = `
          <div class="w-kpi"><span>gate 截断 (仅上界)</span><strong class="w-mono">${gc.toFixed(1)} → SiLU=${silu(gc).toFixed(2)}</strong></div>
          <div class="w-kpi"><span>up 截断 (双边 ±10)</span><strong class="w-mono">${uc.toFixed(1)}</strong></div>
          <div class="w-kpi"><span>未截断乘积</span><strong class="w-mono w-muted">${raw.toFixed(1)}</strong></div>
          <div class="w-kpi"><span>截断后输出 (防 ue8m0 溢出)</span><strong class="w-mono" style="color:var(--ok)">${clip.toFixed(1)}</strong></div>
        `;
      };

      body.querySelector("#w3-z").addEventListener("input", drawCurve);
      body.querySelectorAll("[data-w3z]").forEach((b) => b.addEventListener("click", () => {
        body.querySelector("#w3-z").value = b.dataset.w3z;
        drawCurve();
      }));
      body.querySelector("#w3-txt").addEventListener("click", (e) => {
        modality = "txt";
        e.target.classList.add("active");
        body.querySelector("#w3-vl").classList.remove("active");
        drawRoute();
      });
      body.querySelector("#w3-vl").addEventListener("click", (e) => {
        modality = "vl";
        e.target.classList.add("active");
        body.querySelector("#w3-txt").classList.remove("active");
        drawRoute();
      });
      ["#w3-bg", "#w3-r", "#w3-t"].forEach((s) => body.querySelector(s).addEventListener("input", drawRoute));
      ["#w3-g", "#w3-u"].forEach((s) => body.querySelector(s).addEventListener("input", drawSwiglu));
      drawCurve();
      drawRoute();
      drawSwiglu();
    },
  };

  // =========================================================================
  // Ch 04 · The HF V4.1-Flash layout is fixed at 314113f8 (textbook §4.1–4.2).
  // compute_hash_multipliers([1, 14], 4, 99092), EngramLayout.from_args().primes
  // BigInt preserves all bits of the products and XOR (Number bitwise ops use 32 bits).
  const engramTables = {
    1: {
      multipliers: [76632096046245n, 4839876093313n, 35959672319349n, 73987337458391n],
      primes: [
        [16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183],
        [16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321],
        [16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463],
      ],
    },
    14: {
      multipliers: [67716810739261n, 51510806800915n, 30921347202721n, 82619226485591n],
      primes: [
        [16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627],
        [16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769],
        [16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889],
      ],
    },
  };

  function engramRows(ids, layer) {
    const { multipliers, primes } = engramTables[layer];
    const products = ids.slice().reverse().map((id, i) => BigInt(id) * multipliers[i]);
    let mix = products[0], offset = 0;
    return primes.map((heads, n) => {
      mix ^= products[n + 1];
      return heads.map(p => {
        const index = offset + Number(mix % BigInt(p));
        offset += p;
        return index;
      });
    });
  }

  REGISTRY["engram-lookup"] = {
    badge: "Engram",
    title: "改一个词，哪些表行会变？",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title);
      const body = root.querySelector(".w-body");
      const get = selector => root.querySelector(selector);
      // Individual tokens from the pinned tokenizer, mapped by build_compressed_token_map.
      const tokenId = { 首先: 6111, 最后: 3989, 想到: 6320, 的是: 2644, 苹果: 15453, 香蕉: 48153 };
      const original = ["首先", "想到", "的是", "苹果"];
      const baselineIds = original.map(t => tokenId[t]);
      const choices = [
        ["水果 → 手机", "换的是更早的话题。三组行号都相同，前文仍能影响门值。"],
        ["首先 → 最后", "只改了倒数第 4 个 token。前两组仍能复用，只有最长的一组换了行。"],
        ["苹果 → 香蕉", "改的是当前 token。三个片段都包含它，本例中 24 行全部改变。"],
        ["图像位置", "当前位置是图像。DeepInfer 的 CUDA 路径用 −1 标记无效行，四条流的门都关闭。"],
        ["自填 ID", "按输入的压缩 ID 计算，缺少的历史和遇到图像后的更早位置补 PAD。"],
      ];
      get(".w-head").insertAdjacentHTML("beforeend", `
        <label>比较层 <select id="w4-layer"><option value="1">L1</option><option value="14">L14</option></select></label>`);
      body.innerHTML = `
        <div class="eg-options" role="group" aria-label="选择对照句">
          ${choices.map(([name], i) => `<button type="button" data-case="${i}" class="w-mini-btn">${name}</button>`).join("")}
        </div>
        <div id="w4-custom" hidden>
          <label for="w4-toks">从左到右输入压缩 ID，最后一个是当前位置。允许 0–99091，图像用 -1，最多回看 3 个位置。</label>
          <input class="w-input w-mono" id="w4-toks" value="${baselineIds.join(", ")}" autocomplete="off" spellcheck="false">
          <div role="alert" id="w4-error"></div>
        </div>
        <div id="w4-result">
          <div id="w4-pair"></div>
          <div id="w4-slots"></div>
          <div id="w4-eng-out" aria-live="polite"></div>
          <details class="ch04-note" id="w4-rows">
            <summary>核对压缩 ID 和 24 个行号</summary>
            <div id="w4-row-data"></div>
          </details>
          <div class="eg-gate">
            <div class="eg-gate-title"><b>门控决定加多少</b><span>单条流演示 · 分数手动设定</span></div>
            <div id="w4-projection"></div>
            <label class="eg-score">
              <span>匹配分数 <b id="w4-score" class="w-mono"></b></span>
              <input type="range" min="-9" max="9" step="0.5" value="4" id="w4-dot" aria-label="单条残差流的示例匹配分数">
            </label>
            <div class="eg-update">
              <span class="eg-track" aria-hidden="true"><span></span></span>
              <output for="w4-dot" class="w-mono" id="w4-add"></output>
            </div>
            <div id="w4-gate-note"></div>
          </div>
        </div>`;

      let mode = 0;
      const slider = get("#w4-dot");
      function drawGate() {
        const score = Number(slider.value);
        const signedRoot = Math.sqrt(Math.max(1e-6, Math.abs(score))) * (score < 0 ? -1 : 1);
        const gate = slider.disabled ? 0 : sigmoid(signedRoot);
        get("#w4-score").textContent = slider.disabled ? "—" : score.toFixed(1);
        get(".eg-track span").style.width = (gate * 100) + "%";
        get("#w4-add").textContent = `h′ = h + ${gate.toFixed(3)} × V`;
        get("#w4-gate-note").textContent = slider.disabled ? "当前增量为 0，输出等于输入。" :
          `若 V 的某个分量是 2，这一维就加上 ${(2 * gate).toFixed(3)}。拖动分数，行号保持不变。`;
      }

      function draw() {
        const custom = mode === 4;
        get("#w4-custom").hidden = !custom;
        root.querySelectorAll("[data-case]").forEach((btn, i) => {
          btn.classList.toggle("active", mode === i);
          btn.setAttribute("aria-pressed", String(mode === i));
        });

        const words = original.slice();
        if (mode === 1) words[0] = "最后";
        if (mode === 2) words[3] = "香蕉";
        if (mode === 3) words[3] = "图像";
        let ids = words.map(t => tokenId[t] ?? -1);
        if (custom) {
          const tokens = get("#w4-toks").value.trim().split(/[，,\s]+/);
          const valid = tokens.every(t => /^(?:-1|\d+)$/.test(t) && Number(t) < 99092);
          get("#w4-error").textContent = valid ? "" : "请输入 0 到 99091 之间的整数或 -1，用空格或逗号隔开。";
          if (!valid) {
            get("#w4-result").hidden = true;
            return;
          }
          ids = tokens.slice(-4).map(Number);
          // Walk left up to the first image, preserving newer text.
          const boundary = ids.lastIndexOf(-1);
          const image = boundary === ids.length - 1;
          const suffix = ids.slice(boundary + 1);
          const pad = 4 - suffix.length;
          ids = [...Array(pad).fill(2), ...suffix];
          ids.forEach((id, i) => { words[i] = i < pad ? "PAD" : String(id); });
          if (image) { ids[3] = -1; words[3] = "图像"; }
        }
        get("#w4-result").hidden = false;
        const image = ids[3] === -1;
        const layer = get("#w4-layer").value;
        const base = engramRows(baselineIds, layer);
        const rows = image ? null : engramRows(ids, layer);
        const reference = custom ? baselineIds.map(String) : original;
        const sentence = (label, topic, tokens) => `<div class="eg-sentence">
          <b>${label}</b><span>${topic}</span>
          <span class="eg-window">${tokens.map((t,i) => `<span class="${t === reference[i] ? "" : "eg-new"}">${t}</span>`).join("")}</span>
        </div>`;
        get("#w4-pair").innerHTML = sentence("原句", custom ? "末尾 4 个 ID" : "谈到水果，我", reference)
          + sentence("对照", custom ? "末尾 4 个位置" : mode === 0 ? "谈到<em>手机</em>，我" : "谈到水果，我", words);

        let changed = 0;
        get("#w4-slots").innerHTML = base.map((heads, n) => {
          let count = 0;
          const cells = heads.map((index, h) => {
            const diff = !image && index !== rows[n][h];
            if (diff) count++;
            return `<i class="${image ? "eg-off" : diff ? "eg-new" : ""}"></i>`;
          }).join("");
          changed += count;
          return `<div class="eg-order"><b>${n + 2}-gram</b>
            <span>${image ? "跳过读取" : words.slice(2 - n).join(" · ")}</span>
            <div class="eg-heads" aria-hidden="true">${cells}</div>
            <span class="${count ? "eg-diff" : ""}">${image ? "无效" : count ? count + " 行变化" : "8 行相同"}</span></div>`;
        }).join("");
        get("#w4-eng-out").innerHTML = (image ? "" : `<b>L${layer} · ${changed} / 24 行变化</b> `) + choices[image ? 3 : mode][1];
        get("#w4-rows").hidden = image;
        get("#w4-row-data").innerHTML = image ? "" : `
          <div>对照句的压缩 ID（从左到右）<span class="w-mono"> ${ids.join(" · ")}</span></div>
          <div>下方按头 0 到 7 列出 L${layer} 表内的行号，从 0 开始。粗体标出变化的行。</div>
          ${rows.map((heads,n) => `<div class="eg-indices"><b>${n + 2}-gram</b>
            <div class="w-mono">${heads.map((index,h) => `<span class="${index !== base[n][h] ? "eg-diff" : ""}">${index}</span>`).join("")}</div>
          </div>`).join("")}`;
        slider.disabled = image;
        get("#w4-projection").textContent = image ? "图像掩码将四个门值全部置零。" : "24 行 → 6,144 维 → 4 个键 K 和 1 个共享值 V";
        drawGate();
      }

      root.querySelectorAll("[data-case]").forEach((btn, i) => btn.addEventListener("click", () => {
        mode = i;
        draw();
      }));
      get("#w4-layer").addEventListener("change", draw);
      get("#w4-toks").addEventListener("input", draw);
      slider.addEventListener("input", drawGate);
      draw();
    },
  };

  // The Sinkhorn demonstration stays with the mHC diagram.
  REGISTRY["engram-mhc"] = {
    mount(root) {
      root.innerHTML = cardShell("mHC", "Sinkhorn 迭代如何让行和、列和接近 1", "4 条残差流");
      const body = root.querySelector(".w-body");
      const BASE_LOGITS = [
        [2.4, 0.3, -0.4, 0.1],
        [-0.2, 2.0, 0.6, 0.2],
        [0.4, -0.3, 1.9, 0.5],
        [0.1, 0.5, 0.2, 2.2],
      ];
      body.innerHTML = `
          <div class="w-ctrl-inline">
            <label class="w-ctrl flex1"><span>Sinkhorn 迭代次数</span><input id="w4-it" type="range" min="0" max="20" step="1" value="6"/><strong id="w4-itv" class="w-mono">6 / 20</strong></label>
            <button type="button" class="w-mini-btn" id="w4-play">▶ 演示 0→20</button>
          </div>
          <div id="w4-mat" class="w-mat-wrap"></div>
          <div class="w-readout" id="w4-mhc-bw"></div>
      `;
      let timer = null;
      const computeSinkhorn = (iters) => {
        let M = BASE_LOGITS.map((r) => r.map((v) => Math.exp(v)));
        for (let k = 0; k < iters; k++) {
          // row norm
          M = M.map((r) => {
            const s = r.reduce((a, b) => a + b, 0) + 1e-6;
            return r.map((v) => v / s);
          });
          // col norm
          const colSums = [0, 1, 2, 3].map((j) => M.reduce((a, r) => a + r[j], 0) + 1e-6);
          M = M.map((r) => r.map((v, j) => v / colSums[j]));
        }
        return M;
      };

      const drawMhc = () => {
        const it = Number(body.querySelector("#w4-it").value);
        body.querySelector("#w4-itv").textContent = `${it} / 20`;
        const M = computeSinkhorn(it);
        const rowSums = M.map((r) => r.reduce((a, b) => a + b, 0));
        const colSums = [0, 1, 2, 3].map((j) => M.reduce((a, r) => a + r[j], 0));
        const maxErr = Math.max(...rowSums.map((s) => Math.abs(s - 1)), ...colSums.map((s) => Math.abs(s - 1)));
        const maxV = Math.max(...M.flat(), 1);
        let html = `<table class="w-mat"><thead><tr><th>4×4 混合矩阵</th><th>流 0</th><th>流 1</th><th>流 2</th><th>流 3</th><th>行和</th></tr></thead><tbody>`;
        M.forEach((r, i) => {
          html += `<tr><th>流 ${i}</th>` + r.map((v) => {
            const a = Math.min(0.65, 0.08 + (v / maxV) * 0.55);
            return `<td class="w-mono" style="background:rgba(88,166,255,${a.toFixed(2)})">${v.toFixed(3)}</td>`;
          }).join("") + `<td class="w-mono" style="color:${Math.abs(rowSums[i] - 1) < 0.02 ? "var(--ok)" : "var(--ev-d)"}">${rowSums[i].toFixed(3)}</td></tr>`;
        });
        html += `<tr><th>列和</th>` + colSums.map((s) => `<td class="w-mono" style="color:${Math.abs(s - 1) < 0.02 ? "var(--ok)" : "var(--ev-d)"}">${s.toFixed(3)}</td>`).join("") + `<td class="w-mono"><b>Δ=${maxErr.toFixed(4)}</b></td></tr></tbody></table>`;
        body.querySelector("#w4-mat").innerHTML = html;
        body.querySelector("#w4-mhc-bw").innerHTML = `
          <div><b>残差流访存对比</b>（<code>hc_mult=4, d=5120</code>）：未融合分离路径 <b>20d</b>（<code>204.8 KB/tok</code>） vs <b>Single-Pass Mega-mHC</b> <b style="color:var(--ok)">10d</b>（<code>102.4 KB/tok</code>，访存 <b>↓50%</b>）。</div>
          <div class="w-muted">注意：<b>L1 与 L14</b> 因存在 Engram <code>hc_post_intervention</code>，必须绕过 Mega-mHC。</div>
        `;
      };

      body.querySelector("#w4-it").addEventListener("input", drawMhc);
      body.querySelector("#w4-play").addEventListener("click", (e) => {
        if (timer) { clearInterval(timer); timer = null; e.target.textContent = "▶ 演示 0→20"; return; }
        body.querySelector("#w4-it").value = 0;
        drawMhc();
        e.target.textContent = "⏸ 停止";
        timer = setInterval(() => {
          const el = body.querySelector("#w4-it");
          if (!el) { clearInterval(timer); return; }
          const next = Number(el.value) + 1;
          if (next > 20) { clearInterval(timer); timer = null; e.target.textContent = "▶ 演示 0→20"; return; }
          el.value = next;
          drawMhc();
        }, 180);
      });
      drawMhc();
    },
  };

  // =========================================================================
  // 4. Ch 05: DSpark Speculative Decoding Variable-Length Verifier
  // =========================================================================
  REGISTRY["dspark-spec"] = {
    badge: "交互微模型 · 第 05 章",
    title: "DSpark 变长草稿校验 & 置信度阈值动态模拟",
    subtitle: "3L SWA + Markov rank=256",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      const DRAFTS = [
        { tok: "def", p: 0.96, ok: true },
        { tok: "forward", p: 0.91, ok: true },
        { tok: "(self,", p: 0.84, ok: true },
        { tok: "x:", p: 0.68, ok: false },
        { tok: "Tensor)", p: 0.42, ok: false },
      ];
      body.innerHTML = `
        <div class="w-ctrl-inline">
          <label class="w-ctrl flex1"><span>MTP 置信度阈值</span><input id="w5-th" type="range" min="0.2" max="0.98" step="0.02" value="0.6"/><strong id="w5-thv" class="w-mono">0.60</strong></label>
          <label class="w-chk"><input type="checkbox" id="w5-inv"/><span>开启 DEEPINFER_BATCH_INVARIANT=1</span></label>
        </div>
        <div id="w5-slots" class="w-slot-row"></div>
        <div class="w-kpi-row" id="w5-kpi"></div>
      `;
      const draw = () => {
        const th = Number(body.querySelector("#w5-th").value);
        const batchInv = body.querySelector("#w5-inv").checked;
        body.querySelector("#w5-thv").textContent = th.toFixed(2);
        const activeLen = batchInv ? 4 : Math.max(1, DRAFTS.filter((d) => d.p >= th).length);
        let accepted = 1; // guaranteed bonus token / root
        let rejectedAt = -1;
        for (let i = 0; i < Math.min(activeLen, DRAFTS.length); i++) {
          if (DRAFTS[i].ok) accepted++;
          else { rejectedAt = i; break; }
        }
        body.querySelector("#w5-slots").innerHTML = DRAFTS.map((d, i) => {
          const sent = i < activeLen;
          const st = !sent ? "skip" : rejectedAt === -1 ? "acc" : i < rejectedAt ? "acc" : i === rejectedAt ? "rej" : "drop";
          const stLabel = { acc: "✓ 接受", rej: "✕ 拒绝回滚", drop: "截断丢弃", skip: "未送检(省算力)" }[st];
          return `
            <div class="w-tok-card w-tok-${st}">
              <div class="w-mono"><b>t+${i + 1}</b> ${esc(d.tok)}</div>
              <div class="w-bar-track" style="height:8px"><div class="w-bar-seg" style="width:${(d.p * 100).toFixed(0)}%;background:${d.p >= th ? "var(--ev-b)" : "var(--text-dim)"}"></div></div>
              <div class="w-mono" style="font-size:11px">conf=${d.p.toFixed(2)}</div>
              <div style="font-size:11px;font-weight:600">${stLabel}</div>
            </div>
          `;
        }).join("");
        const wasted = sentWasted(activeLen, accepted - 1);
        const effStepMs = batchInv ? 11.52 * 1.11 : 10.6 + activeLen * 0.25;
        const speedup = (accepted / effStepMs) / (1 / 10.1);
        body.querySelector("#w5-kpi").innerHTML = `
          <div class="w-kpi"><span>本步送检草稿数 (block_size=5)</span><strong class="w-mono">${activeLen} ${batchInv ? "(强制固定!)" : "(动态变长)"}</strong></div>
          <div class="w-kpi"><span>有效产出 τ (含验证 Bonus)</span><strong class="w-mono" style="color:var(--ok)">${accepted} tok/step</strong></div>
          <div class="w-kpi"><span>无效验证槽位</span><strong class="w-mono">${wasted} 个</strong></div>
          <div class="w-kpi"><span>相对无投机解码加速比 [D]</span><strong class="w-mono">${speedup.toFixed(2)}×</strong></div>
        `;
      };
      const sentWasted = (sent, accDraft) => Math.max(0, sent - accDraft);
      body.querySelector("#w5-th").addEventListener("input", draw);
      body.querySelector("#w5-inv").addEventListener("change", draw);
      draw();
    },
  };

  // =========================================================================
  // 5. Ch 06: FlashMLA FP4 Byte Slice + SW128 XOR Bank Conflict Visualizer
  // =========================================================================
  REGISTRY["flashmla-layout"] = {
    badge: "交互微模型 · 第 06 章",
    title: "FlashMLA V41_FP4 字节切片 & SMEM SW128 消 Bank Conflict 矩阵",
    subtitle: "288 B / tok · 32 banks",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      let swizzle = false;
      let selByte = 0;

      body.innerHTML = `
        <div class="w-tabs">
          <button type="button" class="w-tab active" data-tab="sw">SW128 Bank Conflict 对比</button>
          <button type="button" class="w-tab" data-tab="byte">V41_FP4 288B 物理布局</button>
        </div>
        <div class="w-pane" data-pane="sw">
          <div class="w-ctrl-inline">
            <div class="w-chip-group">
              <button type="button" class="w-mini-btn active" id="w6-lin">线性排布 (Linear)</button>
              <button type="button" class="w-mini-btn" id="w6-sw">启用 SW128 XOR Swizzle</button>
            </div>
            <span class="w-muted" id="w6-stat"></span>
          </div>
          <div id="w6-grid" class="w-bank-wrap"></div>
          <div class="w-readout">同一列（Warp 并发访问 8 行 × 16B 列向量）若落入相同 <code>bank_id = ((col ^ rowMask) * 4) % 32</code> 会串行化停顿；<b>SW128</b> 零开销 XOR 置换把冲突降到 <b>1-way（无冲突）</b>。</div>
        </div>
        <div class="w-pane hidden" data-pane="byte">
          <div id="w6-bytes" class="w-byte-strip"></div>
          <div class="w-readout" id="w6-binfo"></div>
        </div>
      `;

      body.querySelectorAll(".w-tab").forEach((btn) => {
        btn.addEventListener("click", () => {
          body.querySelectorAll(".w-tab").forEach((b) => b.classList.toggle("active", b === btn));
          body.querySelectorAll(".w-pane").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== btn.dataset.tab));
        });
      });

      const drawSw = () => {
        const rows = 8, cols = 8;
        const bankCounts = new Map();
        const cells = [];
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const effC = swizzle ? (c ^ r) : c;
            const bank = (effC * 4) % 32;
            bankCounts.set(bank, (bankCounts.get(bank) || 0) + 1);
            cells.push({ r, c, bank, effC });
          }
        }
        // Highlight column 0 across 8 rows (vertical read pattern)
        const col0Banks = cells.filter((x) => x.c === 0).map((x) => x.bank);
        const uniq = new Set(col0Banks).size;
        const way = Math.ceil(8 / uniq);
        body.querySelector("#w6-stat").innerHTML = `竖读 col=0 命中 <b>${uniq}/8</b> 个不同 Bank → <b style="color:${way === 1 ? "var(--ok)" : "var(--danger)"}">${way}-way ${way === 1 ? "零冲突 ✓" : "Bank 冲突!"}</b>`;
        let html = `<div class="w-bank-grid">`;
        cells.forEach((x) => {
          const isCol0 = x.c === 0;
          const color = isCol0 ? (way === 1 ? "rgba(63,185,80,0.28)" : "rgba(248,81,73,0.28)") : "var(--bg-code)";
          html += `<div class="w-bank-cell${isCol0 ? " hi" : ""}" style="background:${color}"><span>B${x.bank}</span></div>`;
        });
        html += `</div>`;
        body.querySelector("#w6-grid").innerHTML = html;
      };

      const SEGS = [
        { k: "nope", name: "448×E2M1 NoPE", bytes: 224, off: "0..223", color: "var(--ev-b)", desc: "ch[0..447] 低精度内容主向量，0.5 B/elem（28 个 16-通道组）。" },
        { k: "rope", name: "64×E2M1 RoPE", bytes: 32, off: "224..255", color: "var(--ev-c)", desc: "ch[448..511] 旋转位置编码段，同样打包为 E2M1（4 个 16-通道组）。" },
        { k: "nopesf", name: "28×E4M3 NoPE SF", bytes: 28, off: "256..283", color: "var(--ev-d)", desc: "对应 ch[0..447] 的 28 个 group=16 E4M3 scale factor（每组 1 B，无全局 scale）。" },
        { k: "ropesf", name: "4×E4M3 RoPE SF", bytes: 4, off: "284..287", color: "var(--ev-a)", desc: "对应 ch[448..511] 的 4 个 E4M3 scale；总计刚好 288 B，4×288=1,152 B 天然满足 tma_gather4 128B 对齐！" },
      ];
      const drawBytes = () => {
        const fp4Bar = `<div class="w-byte-row"><span class="w-byte-row-lbl w-mono">V41_FP4<br/><b>288 B</b></span><div class="w-byte-strip flex1">` +
          SEGS.map((s, idx) => `
            <button type="button" class="w-byte-seg${idx === selByte ? " active" : ""}" data-bi="${idx}" style="flex:${Math.max(s.bytes, 24)};border-color:${s.color}">
              <b>${s.bytes} B</b>
              <span>${esc(s.name)}</span>
            </button>
          `).join("") + `</div></div>`;
        const fp8Bar = `<div class="w-byte-row"><span class="w-byte-row-lbl w-mono">V41 FP8<br/><b>576 B</b></span><div class="w-byte-strip flex1">
          <div class="w-byte-seg static" style="flex:512;border-color:var(--ev-b)"><b>512 B</b><span>512×FP8 E4M3 (含 RoPE)</span></div>
          <div class="w-byte-seg static" style="flex:48;border-color:var(--ev-d)"><b>16 B</b><span>UE8M0</span></div>
          <div class="w-byte-seg static pad" style="flex:64;border-color:var(--danger)"><b>+48 B</b><span>Bank 填充</span></div>
        </div></div>`;
        body.querySelector("#w6-bytes").innerHTML = `${fp4Bar}${fp8Bar}
          <div class="w-byte-cmp"><code>V41_FP4</code> 零 padding（<b>288 B</b>，<code>288 mod 64 = 32 B</code> 连续 4 行避开 Bank 冲突）；<code>V41 FP8</code>（528 B）须补 <b>48 B</b> 至 <b>576 B</b>（<code>4×576=2,304 % 128 = 0</code>）。</div>`;
        body.querySelectorAll("[data-bi]").forEach((b) => b.addEventListener("click", () => { selByte = Number(b.dataset.bi); drawBytes(); }));
        const s = SEGS[selByte];
        body.querySelector("#w6-binfo").innerHTML = `<b>${esc(s.name)}</b> · 偏移 <code>[${s.off}]</code> · 占用 <code>${s.bytes} / 288 B</code> (${((s.bytes / 288) * 100).toFixed(1)}%) — ${esc(s.desc)}`;
      };

      body.querySelector("#w6-lin").addEventListener("click", (e) => { swizzle = false; e.target.classList.add("active"); body.querySelector("#w6-sw").classList.remove("active"); drawSw(); });
      body.querySelector("#w6-sw").addEventListener("click", (e) => { swizzle = true; e.target.classList.add("active"); body.querySelector("#w6-lin").classList.remove("active"); drawSw(); });
      drawSw();
      drawBytes();
    },
  };

  // =========================================================================
  // 6. Ch 07: DeepGEMM UTCCP 4x32 SF Transpose + SMEM Ring Buffer Pipeline
  // =========================================================================
  REGISTRY["deepgemm-utccp"] = {
    badge: "交互微模型 · 第 07 章",
    title: "UTCCP 4×32 缩放因子转置 & 持久化 SMEM Ring 流水线",
    subtitle: "SM100 tcgen05",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      let transposed = false;
      body.innerHTML = `
        <div class="w-tabs">
          <button type="button" class="w-tab active" data-tab="ring">SMEM Ring Buffer 流水线</button>
          <button type="button" class="w-tab" data-tab="utccp">UTCCP 4×32 转置示意</button>
        </div>
        <div class="w-pane" data-pane="ring">
          <div class="w-ctrl-grid">
            <label class="w-ctrl"><span>Ring 槽数 (Stages)</span><input id="w7-st" type="range" min="2" max="6" value="4"/><strong id="w7-stv" class="w-mono">4</strong></label>
            <label class="w-ctrl"><span>TMA 搬运 / MMA 耗时比</span><input id="w7-rat" type="range" min="0.4" max="1.6" step="0.1" value="0.8"/><strong id="w7-ratv" class="w-mono">0.8×</strong></label>
          </div>
          <div id="w7-tl"></div>
          <div class="w-readout" id="w7-note"></div>
        </div>
        <div class="w-pane hidden" data-pane="utccp">
          <div class="w-ctrl-inline">
            <button type="button" class="w-mini-btn active" id="w7-raw">原始 Row-Major UE8M0</button>
            <button type="button" class="w-mini-btn" id="w7-tr">执行 UTCCP 128 行内转置</button>
          </div>
          <div id="w7-mat" class="w-mat-wrap"></div>
          <div class="w-readout"><code>tcgen05</code> 要求 4 个 <code>k=32</code> 组按列主序紧排喂给 TMEM；预转置把运行时开销搬到加载期，核内零 <code>STS/LDS</code> 抖动。</div>
        </div>
      `;
      body.querySelectorAll(".w-tab").forEach((btn) => {
        btn.addEventListener("click", () => {
          body.querySelectorAll(".w-tab").forEach((b) => b.classList.toggle("active", b === btn));
          body.querySelectorAll(".w-pane").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== btn.dataset.tab));
        });
      });

      const drawRing = () => {
        const stages = Number(body.querySelector("#w7-st").value);
        const ratio = Number(body.querySelector("#w7-rat").value);
        body.querySelector("#w7-stv").textContent = String(stages);
        body.querySelector("#w7-ratv").textContent = ratio.toFixed(1) + "×";
        const kTiles = 8;
        const mmaT = 1.0, tmaT = ratio;
        const tmaStarts = [], tmaEnds = [], mmaStarts = [], mmaEnds = [];
        for (let i = 0; i < kTiles; i++) {
          const ringFree = i >= stages ? mmaEnds[i - stages] : 0;
          const ts = Math.max(i === 0 ? 0 : tmaEnds[i - 1], ringFree);
          tmaStarts.push(ts);
          tmaEnds.push(ts + tmaT);
          const ms = Math.max(i === 0 ? 0 : mmaEnds[i - 1], tmaEnds[i]);
          mmaStarts.push(ms);
          mmaEnds.push(ms + mmaT);
        }
        const total = mmaEnds[kTiles - 1];
        const bubble = total - kTiles * mmaT;
        const scale = 560 / Math.max(total, 1);
        const drawBar = (s, e, y, col, txt) => `<rect x="${70 + s * scale}" y="${y}" width="${Math.max(4, (e - s) * scale - 2)}" height="20" rx="4" fill="${col}"/><text x="${70 + ((s + e) / 2) * scale}" y="${y + 14}" text-anchor="middle" class="w-svg-lbl" style="fill:var(--bg)">${txt}</text>`;
        let bars = "";
        for (let i = 0; i < kTiles; i++) {
          bars += drawBar(tmaStarts[i], tmaEnds[i], 14, "var(--ev-b)", `S${i % stages}`);
          bars += drawBar(mmaStarts[i], mmaEnds[i], 44, "var(--ev-a)", `K${i}`);
        }
        body.querySelector("#w7-tl").innerHTML = `
          <svg viewBox="0 0 650 78" class="w-svg">
            <text x="6" y="28" class="w-svg-lbl">TMA Producer</text>
            <text x="6" y="58" class="w-svg-lbl">tcgen05 MMA</text>
            ${bars}
          </svg>
        `;
        body.querySelector("#w7-note").innerHTML = `总时间 <code>${total.toFixed(2)}</code> 周期 · MMA 气泡 <code>${bubble.toFixed(2)}</code>（利用率 <b style="color:${bubble < 1.2 ? "var(--ok)" : "var(--ev-d)"}">${(((kTiles * mmaT) / total) * 100).toFixed(1)}%</b>）${ratio > 1 ? " · 当前 TMA 搬运瓶颈，增加 Stages 也无法消除等待。" : " · 计算瓶颈，TMA 延迟被完全掩盖！"}`;
      };

      const drawUtccp = () => {
        const labels = [];
        for (let r = 0; r < 4; r++) labels.push([0, 1, 2, 3].map((c) => `r${r * 32}·k${c}`));
        let html = `<table class="w-mat"><thead><tr><th>${transposed ? "TMEM 视角" : "HBM 原始"}</th><th>c0</th><th>c1</th><th>c2</th><th>c3</th></tr></thead><tbody>`;
        for (let r = 0; r < 4; r++) {
          html += `<tr><th>行 ${r}</th>` + [0, 1, 2, 3].map((c) => {
            const val = transposed ? labels[c][r] : labels[r][c];
            return `<td class="w-mono" style="background:${r === c ? "var(--accent-bg)" : transposed ? "var(--ev-a-bg)" : "var(--bg-code)"}">${val}</td>`;
          }).join("") + `</tr>`;
        }
        html += `</tbody></table>`;
        body.querySelector("#w7-mat").innerHTML = html;
      };

      ["#w7-st", "#w7-rat"].forEach((s) => body.querySelector(s).addEventListener("input", drawRing));
      body.querySelector("#w7-raw").addEventListener("click", (e) => { transposed = false; e.target.classList.add("active"); body.querySelector("#w7-tr").classList.remove("active"); drawUtccp(); });
      body.querySelector("#w7-tr").addEventListener("click", (e) => { transposed = true; e.target.classList.add("active"); body.querySelector("#w7-raw").classList.remove("active"); drawUtccp(); });
      drawRing();
      drawUtccp();
    },
  };

  // =========================================================================
  // 7. Ch 08: DeepEP V2.6 TokenLayout (5,376 B) Wire Packet & Comm Estimator
  // =========================================================================
  REGISTRY["deepep-wire"] = {
    badge: "交互微模型 · 第 08 章",
    title: "DeepEP V2.6 TokenLayout 线协议字节解剖 & EP 流量计算",
    subtitle: "NCCL GIN (GDAKI)",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      let mode = "disp";
      body.innerHTML = `
        <div class="w-ctrl-inline">
          <div class="w-chip-group">
            <button type="button" class="w-mini-btn active" id="w8-disp">FP8 Dispatch (5,376 B)</button>
            <button type="button" class="w-mini-btn" id="w8-comb">BF16 Combine (10,304 B)</button>
          </div>
          <label class="w-ctrl"><span>EP 卡数</span><input id="w8-ep" type="range" min="4" max="64" step="4" value="64"/><strong id="w8-epv" class="w-mono">64</strong></label>
          <label class="w-ctrl"><span>每卡 Token</span><input id="w8-nt" type="range" min="16" max="256" step="16" value="64"/><strong id="w8-ntv" class="w-mono">64</strong></label>
        </div>
        <div id="w8-pkt" class="w-byte-strip"></div>
        <div class="w-kpi-row" id="w8-kpi"></div>
      `;
      const draw = () => {
        const ep = Number(body.querySelector("#w8-ep").value);
        const nt = Number(body.querySelector("#w8-nt").value);
        body.querySelector("#w8-epv").textContent = String(ep);
        body.querySelector("#w8-ntv").textContent = String(nt);
        const isD = mode === "disp";
        const segs = isD
          ? [
              { n: "FP8 Hidden", b: 5120, c: "var(--ev-b)" },
              { n: "UE8M0 SF (40×4)", b: 160, c: "var(--ev-d)" },
              { n: "Meta (76→96B)", b: 96, c: "var(--ev-c)" },
            ]
          : [
              { n: "BF16 Hidden", b: 10240, c: "var(--ev-a)" },
              { n: "Meta (48→64B)", b: 64, c: "var(--ev-c)" },
            ];
        const totalB = isD ? 5376 : 10304;
        const metaPct = isD ? (96 / totalB) * 100 : (64 / totalB) * 100;
        // Expected unique cards hit (uniform top-6 over 384 experts)
        const perCardExp = 384 / ep;
        const comb = (n, k) => {
          if (k > n) return 0;
          let r = 1;
          for (let i = 1; i <= k; i++) r = (r * (n - i + 1)) / i;
          return r;
        };
        const pMiss = comb(384 - perCardExp, 6) / comb(384, 6);
        const eHit = ep * (1 - pMiss);
        const txMB = (nt * eHit * totalB) / 1024 / 1024;
        body.querySelector("#w8-pkt").innerHTML = segs.map((s) => `
          <div class="w-byte-seg" style="flex:${Math.max(s.b, totalB * 0.08)};border-color:${s.c}">
            <b>${s.b.toLocaleString()} B</b><span>${s.n}</span>
          </div>
        `).join("");
        body.querySelector("#w8-kpi").innerHTML = `
          <div class="w-kpi"><span>align₆₄ 单报文总长</span><strong class="w-mono">${totalB.toLocaleString()} B</strong></div>
          <div class="w-kpi"><span>Metadata 协议开销</span><strong class="w-mono">${metaPct.toFixed(2)}%</strong></div>
          <div class="w-kpi"><span>Top-6 期望命中卡数</span><strong class="w-mono">${eHit.toFixed(2)} / ${ep} 卡</strong></div>
          <div class="w-kpi"><span>单卡单层发送流量</span><strong class="w-mono">${txMB.toFixed(2)} MiB</strong></div>
        `;
      };
      body.querySelector("#w8-disp").addEventListener("click", (e) => { mode = "disp"; e.target.classList.add("active"); body.querySelector("#w8-comb").classList.remove("active"); draw(); });
      body.querySelector("#w8-comb").addEventListener("click", (e) => { mode = "comb"; e.target.classList.add("active"); body.querySelector("#w8-disp").classList.remove("active"); draw(); });
      ["#w8-ep", "#w8-nt"].forEach((s) => body.querySelector(s).addEventListener("input", draw));
      draw();
    },
  };

  // =========================================================================
  // 8. Ch 10: DeepSelect Threshold Pre-Filter + Sink 256 + v3_cluster 16-CTA
  // =========================================================================
  REGISTRY["deepselect-cluster"] = {
    badge: "交互微模型 · 第 10 章",
    title: "DeepSelect 随机块序阈值预筛 + dp4a hit_mask + sink 槽 256",
    subtitle: "Top-512 · 16-CTA",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      // Deterministic pseudo-random candidate pool (32 blocks representing 2048 blocks)
      const scores = Array.from({ length: 32 }, (_, i) => {
        const raw = Math.sin(i * 12.9898) * 43758.5453;
        const frac = raw - Math.floor(raw);
        return i === 0 || i === 1 ? 0.94 - i * 0.05 : 0.1 + frac * 0.78;
      });
      body.innerHTML = `
        <div class="w-ctrl-inline">
          <label class="w-ctrl flex1"><span>阈值预筛门槛 (th)</span><input id="w10-th" type="range" min="0.1" max="0.9" step="0.02" value="0.58"/><strong id="w10-thv" class="w-mono">0.58</strong></label>
          <label class="w-chk"><input type="checkbox" id="w10-sink" checked/><span>启用 sink 槽 256 免分支</span></label>
        </div>
        <div id="w10-hist" class="w-hist"></div>
        <div class="w-kpi-row" id="w10-kpi"></div>
      `;
      const draw = () => {
        const th = Number(body.querySelector("#w10-th").value);
        const sink = body.querySelector("#w10-sink").checked;
        body.querySelector("#w10-thv").textContent = th.toFixed(2);
        const pass = scores.filter((v) => v >= th).length;
        const prunePct = ((scores.length - pass) / scores.length) * 100;
        const kTarget = 8; // 8/32 = 25% of pool ≈ 512/2048
        body.querySelector("#w10-hist").innerHTML = scores.map((v, i) => {
          const ok = v >= th;
          return `<div class="w-hist-col" title="块 ${i}: ${v.toFixed(2)}"><div class="w-hist-bar" style="height:${Math.round(v * 72)}px;background:${ok ? "var(--ev-a)" : "var(--text-dim)"};opacity:${ok ? 0.9 : 0.35}"></div></div>`;
        }).join("") + `<div class="w-hist-line" style="bottom:${Math.round(th * 72)}px"></div>`;
        body.querySelector("#w10-kpi").innerHTML = `
          <div class="w-kpi"><span>通过 dp4a 预筛候选数</span><strong class="w-mono">${pass} / 32 (目标 ≥${kTarget})</strong></div>
          <div class="w-kpi"><span>提前裁剪比例</span><strong class="w-mono" style="color:var(--ok)">${prunePct.toFixed(1)}%</strong></div>
          <div class="w-kpi"><span>状态判断</span><strong style="color:${pass >= kTarget ? "var(--ok)" : "var(--ev-d)"}">${pass >= kTarget ? "✓ 直接 Radix-Select" : "回退放宽阈值"}</strong></div>
          <div class="w-kpi"><span>尾部填充策略</span><strong class="w-mono">${sink ? "sink=256 免分支写入" : "逐元素边界 if 判断"}</strong></div>
        `;
      };
      body.querySelector("#w10-th").addEventListener("input", draw);
      body.querySelector("#w10-sink").addEventListener("change", draw);
      draw();
    },
  };

  // =========================================================================
  // 9. Ch 12: 3FS 10+2 EC Tail-Latency Simulator & StateBlock Slice
  // =========================================================================
  REGISTRY["kv-3fs-ec"] = {
    badge: "交互微模型 · 第 12 章",
    title: "3FS 10+2 EC 读削尾（区分首轮 11→10 与二次补读第 12 盘）& O(N)/O(1) 双物种容量",
    subtitle: "114,048 B / 页块",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      const baseLat = [1.8, 2.0, 1.9, 2.1, 2.2, 2.0, 2.3, 1.9, 2.4, 2.5, 2.6, 2.7];
      const slow = new Set([3]);
      body.innerHTML = `
        <div class="w-readout">点击任意分片模拟 <b>慢盘/宕机 (18 ms 抖动)</b>，对比 <code>ReadQuorum(k=10, extra=1)</code> 的三档行为：0 故障 / 1 故障首轮无重试掩盖 / 2 故障补读第 12 盘恢复 / ≥3 不可恢复：</div>
        <div id="w12-shards" class="w-shard-grid"></div>
        <div class="w-kpi-row" id="w12-kpi"></div>
        <div class="w-ctrl-inline" style="margin-top:4px">
          <label class="w-ctrl flex1"><span>上下文长度 (双物种增长对比)</span><input id="w12-ctx" type="range" min="32" max="1024" step="32" value="128"/><strong id="w12-ctxv" class="w-mono">128K tok</strong></label>
        </div>
        <div id="w12-cap" class="w-cap-bars"></div>
      `;
      const draw = () => {
        const lats = baseLat.map((b, i) => ({ i, lat: slow.has(i) ? 18.0 : b, isParity: i >= 10, bad: slow.has(i) }));
        // First wave requests 11 shards (indices 0..10)
        const wave1 = lats.slice(0, 11);
        const wave1Good = wave1.filter((x) => !x.bad).sort((a, b) => a.lat - b.lat);
        const allGood = lats.filter((x) => !x.bad).sort((a, b) => a.lat - b.lat);
        const noEcLatency = Math.max(...lats.slice(0, 10).map((x) => x.lat));
        const ok = allGood.length >= 10;
        let ecText = "";
        let ecColor = "var(--ok)";
        let statusTxt = "";
        if (!ok) {
          ecText = "失败 (不可恢复)";
          ecColor = "var(--danger)";
          statusTxt = "✕ 坏盘 > 2";
        } else if (wave1Good.length >= 10) {
          const lat10 = wave1Good[9].lat;
          ecText = `${lat10.toFixed(1)} ms (零重试)`;
          statusTxt = slow.size === 0 ? "✓ 全健康" : "✓ 首轮 11→10 削尾";
        } else {
          // Need retry shard 11 (P2), modeled as +2.7ms extra RTT
          const latRetry = allGood[9].lat + 2.7;
          ecText = `${latRetry.toFixed(1)} ms (补读 P2)`;
          ecColor = "var(--ev-d)";
          statusTxt = "⚠ 触发第 12 盘重试";
        }
        body.querySelector("#w12-shards").innerHTML = lats.map((x) => `
          <button type="button" class="w-shard${x.bad ? " bad" : ""}${x.isParity ? " parity" : ""}${x.i === 11 && !x.bad ? " spare" : ""}" data-s="${x.i}">
            <b>${x.isParity ? `P${x.i - 9}` : `D${x.i}`}</b>
            <span class="w-mono">${x.lat.toFixed(1)}ms</span>
            <span class="w-muted">${x.bad ? "慢/故障" : x.i === 11 ? "备用盘" : "首轮发"}</span>
          </button>
        `).join("");
        body.querySelectorAll("[data-s]").forEach((b) => b.addEventListener("click", () => {
          const i = Number(b.dataset.s);
          if (slow.has(i)) slow.delete(i); else slow.add(i);
          draw();
        }));
        body.querySelector("#w12-kpi").innerHTML = `
          <div class="w-kpi"><span>慢盘/故障分片数</span><strong class="w-mono">${slow.size} / 12</strong></div>
          <div class="w-kpi"><span>无 EC 读 10 盘耗时</span><strong class="w-mono" style="color:${noEcLatency > 5 ? "var(--danger)" : "var(--text)"}">${noEcLatency.toFixed(1)} ms</strong></div>
          <div class="w-kpi"><span>10+2 EC (发11取10)</span><strong class="w-mono" style="color:${ecColor}">${ecText}</strong></div>
          <div class="w-kpi"><span>容错判定</span><strong style="color:${ecColor}">${statusTxt}</strong></div>
        `;
      };
      const drawCap = () => {
        const ctxK = Number(body.querySelector("#w12-ctx").value);
        body.querySelector("#w12-ctxv").textContent = ctxK === 1024 ? "1M tok" : `${ctxK}K tok`;
        const tokens = ctxK * 1024;
        const globalMiB = (tokens * 890) / (1024 * 1024);
        const globalMaxMiB = (1024 * 1024 * 890) / (1024 * 1024); // ~890 MiB
        const swaMiB = 1.35; // constant O(1)
        const gPct = Math.max(2, (globalMiB / globalMaxMiB) * 100);
        const sPct = 1.5;
        body.querySelector("#w12-cap").innerHTML = `
          <div class="w-cap-row">
            <span class="w-mono">Global KV (3FS)</span>
            <div class="w-bar-track"><div class="w-bar-seg" style="width:${gPct.toFixed(1)}%;background:var(--ev-a)"></div></div>
            <strong class="w-mono" style="color:var(--ev-a)">${globalMiB.toFixed(1)} MiB (${Math.ceil(tokens / 128)} 块)</strong>
          </div>
          <div class="w-cap-row">
            <span class="w-mono">Enc SWA (DRAM)</span>
            <div class="w-bar-track"><div class="w-bar-seg" style="width:${sPct}%;background:var(--ev-d)"></div></div>
            <strong class="w-mono" style="color:var(--ev-d)">${swaMiB.toFixed(2)} MiB (恒定 O(1))</strong>
          </div>
          <div class="w-muted">SSD SWA 写入量：<b>0 B</b>（Global KV 在 1M 上下文约 ${(globalMiB * 1.048576).toFixed(0)} MB；10+2 EC 实际落盘仅 <b>1.2×</b>）</div>
        `;
      };
      body.querySelector("#w12-ctx").addEventListener("input", drawCap);
      draw();
      drawCap();
    },
  };

  // =========================================================================
  // 10. Ch 13: SM100 5-Stream Overlap & PDL (griddepcontrol) / ZOS Timeline
  // =========================================================================
  REGISTRY["gpu-pdl-streams"] = {
    badge: "交互微模型 · 第 13 章",
    title: "SM100 异步重叠流水线：ZOS + PDL (griddepcontrol) 消气泡",
    subtitle: "Decode 11.52 ms 关键路径",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      body.innerHTML = `
        <div class="w-ctrl-inline">
          <label class="w-chk"><input type="checkbox" id="w13-zos" checked/><span>启用 ZOS 零开销调度</span></label>
          <label class="w-chk"><input type="checkbox" id="w13-pdl" checked/><span>启用 PDL (griddepcontrol)</span></label>
          <label class="w-chk"><input type="checkbox" id="w13-eng" checked/><span>启用 L0 前 engram_fetch 预取</span></label>
        </div>
        <div id="w13-gantt"></div>
        <div class="w-kpi-row" id="w13-kpi"></div>
      `;
      const draw = () => {
        const zos = body.querySelector("#w13-zos").checked;
        const pdl = body.querySelector("#w13-pdl").checked;
        const eng = body.querySelector("#w13-eng").checked;
        const host = zos ? 0.28 : 2.1;
        const engramWait = eng ? 0.0 : 1.85;
        const attn = 2.65;
        const pdlGap = pdl ? 0.0 : 1.25;
        const moe = 4.85;
        const dspark = 2.45;
        const mhc = 1.29;
        const tTotal = host + engramWait + attn + pdlGap + moe + mhc + dspark;
        const W = 680;
        const scale = (W - 96) / 18;
        const seg = (label, s, d, y, col) =>
          `<rect x="${86 + s * scale}" y="${y}" width="${Math.max(4, d * scale)}" height="18" rx="4" fill="${col}"/>` +
          (d * scale > 34 ? `<text x="${86 + (s + d / 2) * scale}" y="${y + 13}" text-anchor="middle" class="w-svg-lbl" style="fill:var(--bg)">${label}</text>` : "");
        const t1 = host;
        const t2 = t1 + engramWait;
        const t3 = t2 + attn;
        const t4 = t3 + pdlGap;
        const t5 = t4 + moe;
        const t6 = t5 + mhc;
        const gantt = `
          <svg viewBox="0 0 ${W} 142" class="w-svg">
            <text x="6" y="25" class="w-svg-lbl">Host / ZOS</text>
            <text x="6" y="51" class="w-svg-lbl">RDMA Stream</text>
            <text x="6" y="77" class="w-svg-lbl">Attn / Index</text>
            <text x="6" y="103" class="w-svg-lbl">Mega-MoE+EP</text>
            <text x="6" y="129" class="w-svg-lbl">mHC / DSpark</text>
            ${seg(zos ? "ZOS" : "CPU Bubble", 0, host, 12, zos ? "var(--ev-a)" : "var(--danger)")}
            ${seg(eng ? "engram预取(重叠)" : "停顿等网卡", eng ? 0.05 : t1, 1.85, 38, eng ? "var(--ev-c)" : "var(--danger)")}
            ${seg("Attn+Idx", t2, attn, 64, "var(--ev-b)")}
            ${pdl ? "" : seg("Gap", t3, pdlGap, 90, "var(--danger)")}
            ${seg("Mega-MoE", t4, moe, 90, "var(--ev-d)")}
            ${seg("mHC", t5, mhc, 116, "var(--ev-c)")}
            ${seg("DSpark", t6, dspark, 116, "var(--ev-a)")}
            <line x1="${86 + tTotal * scale}" y1="6" x2="${86 + tTotal * scale}" y2="138" stroke="var(--text)" stroke-dasharray="3 3"/>
          </svg>
        `;
        body.querySelector("#w13-gantt").innerHTML = gantt;
        const diff = ((tTotal - 11.52) / 11.52) * 100;
        body.querySelector("#w13-kpi").innerHTML = `
          <div class="w-kpi"><span>估算单步墙钟 (基线 11.52ms)</span><strong class="w-mono" style="color:${tTotal <= 11.8 ? "var(--ok)" : "var(--danger)"}">${tTotal.toFixed(2)} ms</strong></div>
          <div class="w-kpi"><span>相对全开基线退化</span><strong class="w-mono">${diff <= 0.5 ? "0% (最优)" : "+" + diff.toFixed(1) + "%"}</strong></div>
          <div class="w-kpi"><span>暴露的气泡总和</span><strong class="w-mono">${((zos ? 0 : 1.82) + engramWait + pdlGap).toFixed(2)} ms</strong></div>
          <div class="w-kpi"><span>PDL 安全门禁</span><strong class="w-mono">${pdl ? "禁 __ldg 防脏读" : "传统 Grid 屏障"}</strong></div>
        `;
      };
      ["#w13-zos", "#w13-pdl", "#w13-eng"].forEach((s) => body.querySelector(s).addEventListener("change", draw));
      draw();
    },
  };

  // =========================================================================
  // 11. Ch 14: DP+Wide-EP64 vs Pure TP64 & SM100 vs Ascend 950DT Ridge Point
  // =========================================================================
  REGISTRY["epd-topology"] = {
    badge: "交互微模型 · 第 14 章",
    title: "DP+Wide-EP64 vs 纯 TP64 显存账本 & SM100 / 950DT 屋脊拐点",
    subtitle: "1-KV-head 约束",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      body.innerHTML = `
        <div class="w-ctrl-grid">
          <label class="w-ctrl"><span>并行规模 (GPUs)</span><input id="w14-n" type="range" min="8" max="64" step="8" value="64"/><strong id="w14-nv" class="w-mono">64</strong></label>
          <label class="w-ctrl"><span>每卡并发请求 (B_d, 128K)</span><input id="w14-b" type="range" min="8" max="96" step="8" value="64"/><strong id="w14-bv" class="w-mono">64</strong></label>
        </div>
        <div id="w14-cmp" class="w-grid-2"></div>
        <div class="w-readout">硬件屋脊拐点（Ridge Point）参考：<b>SM100</b> 约 <code>562.5 F/B</code> vs <b>Ascend 950DT</b> 约 <code>216.3 F/B</code>（EPD 分离需独立定标 EP4/EP8 与 P:D 卡数比）。</div>
      `;
      const draw = () => {
        const N = Number(body.querySelector("#w14-n").value);
        const B = Number(body.querySelector("#w14-b").value);
        body.querySelector("#w14-nv").textContent = String(N);
        body.querySelector("#w14-bv").textContent = String(B);
        const routedW = 268.95 / N; // GiB
        const kvPerReq = (890 * 131072) / 1024 ** 3; // 0.1086 GiB
        // DP+EP: each GPU stores only its own B requests
        const epKv = kvPerReq * B;
        // Pure TP: 1-KV-head must be replicated on ALL N GPUs!
        const tpKv = kvPerReq * B * N;
        body.querySelector("#w14-cmp").innerHTML = `
          <div class="w-cmp-box ok">
            <div class="w-cmp-ttl">✓ Attention DP + MoE Wide-EP${N}</div>
            <div class="w-mono">单卡路由专家：<b>${routedW.toFixed(2)} GiB</b></div>
            <div class="w-mono">单卡 Global KV：<b>${epKv.toFixed(2)} GiB</b> (每 req 仅存 1 份)</div>
            <div class="w-mono">通信形态：All-to-All (GIN GDAKI)</div>
            <div class="w-muted">1-KV-head 天然零复制，可撑起 B_d=64 高并发。</div>
          </div>
          <div class="w-cmp-box bad">
            <div class="w-cmp-ttl">✕ 纯 TP${N} (若强行切分 1-KV-head)</div>
            <div class="w-mono">单卡路由专家：<b>${routedW.toFixed(2)} GiB</b></div>
            <div class="w-mono" style="color:var(--danger)">单卡复制 Global KV：<b>${tpKv.toFixed(2)} GiB</b> (${N}× 膨胀!)</div>
            <div class="w-mono">通信形态：每层 2× 全网 AllReduce</div>
            <div class="w-muted">单卡 KV 直接 OOM，且跨节点同步开销剧增。</div>
          </div>
        `;
      };
      ["#w14-n", "#w14-b"].forEach((s) => body.querySelector(s).addEventListener("input", draw));
      draw();
    },
  };

  // =========================================================================
  // 12. Ch 16: V1 -> V4.1-Flash 437.21× Global KV Compression Builder
  // =========================================================================
  REGISTRY["kv-evolution"] = {
    badge: "交互微模型 · 第 16 章",
    title: "V1 → V4.1-Flash 437× Global KV 压缩对数演进尺",
    subtitle: "389,120 → 890 B/tok",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      const GENS = [
        { k: "v1", name: "V1 · 67B (GQA)", bpt: 389120, note: "基准起点" },
        { k: "v2", name: "V2 · 236B (MLA)", bpt: 69120, note: "低秩 KV 潜空间 (5.6×)" },
        { k: "v3", name: "V3 · 671B (MLA)", bpt: 70272, note: "无辅损 MoE + FP8 权重" },
        { k: "v4", name: "V4 (CSA+FP8 KV)", bpt: 3560, note: "跨层复用 + 压缩 (≈109×)" },
        { k: "v41", name: "V4.1-Flash (CSA2+FP4)", bpt: 890, note: "2.5 槽 × (288+68) = 437.21×" },
      ];
      body.innerHTML = `
        <div class="w-ctrl-inline">
          <label class="w-chk"><input type="checkbox" id="w16-mla" checked/><span>① MLA 低秩投影</span></label>
          <label class="w-chk"><input type="checkbox" id="w16-csa" checked/><span>② CED+CSA2 跨层共享</span></label>
          <label class="w-chk"><input type="checkbox" id="w16-fp4" checked/><span>③ FP4 E2M1 主 KV</span></label>
        </div>
        <div id="w16-bars" class="w-bars"></div>
        <div class="w-kpi-row" id="w16-kpi"></div>
      `;
      const draw = () => {
        const mla = body.querySelector("#w16-mla").checked;
        const csa = body.querySelector("#w16-csa").checked;
        const fp4 = body.querySelector("#w16-fp4").checked;
        let cur = 389120;
        if (mla) cur = 70272;
        if (csa) cur = fp4 ? 890 : (mla ? 1610 : 24320);
        else if (fp4) cur = Math.round(cur * 0.56);
        const ratio = 389120 / cur;
        const logMax = Math.log10(389120);
        const rows = [...GENS, { k: "cur", name: "▶ 当前组合配置", bpt: cur, note: `${ratio.toFixed(1)}× 压缩`, hi: true }];
        body.querySelector("#w16-bars").innerHTML = rows.map((g) => {
          const pct = Math.max(4, (Math.log10(g.bpt) / logMax) * 100);
          return `
            <div class="w-bar-row${g.hi ? " is-sel" : ""}">
              <span class="w-bar-lbl"><b>${g.name}</b></span>
              <div class="w-bar-track"><div class="w-bar-seg" style="width:${pct.toFixed(1)}%;background:${g.hi ? "var(--ev-a)" : g.k === "v41" ? "var(--ev-b)" : "var(--text-dim)"}"></div></div>
              <span class="w-bar-val w-mono">${g.bpt.toLocaleString()} B/tok</span>
              <span class="w-bar-tag">${g.note}</span>
            </div>
          `;
        }).join("");
        const batchGiB = (cur * 131072 * 64) / 1024 ** 3;
        body.querySelector("#w16-kpi").innerHTML = `
          <div class="w-kpi"><span>当前 Global KV / token</span><strong class="w-mono">${cur.toLocaleString()} B</strong></div>
          <div class="w-kpi"><span>相对 V1 压缩比</span><strong class="w-mono" style="color:var(--ok)">${ratio.toFixed(2)}×</strong></div>
          <div class="w-kpi"><span>128K × B64 集群总 KV</span><strong class="w-mono">${batchGiB.toFixed(1)} GiB</strong></div>
          <div class="w-kpi"><span>单请求 128K 3FS 体积</span><strong class="w-mono">${((cur * 131072) / 1024 ** 2).toFixed(1)} MiB</strong></div>
        `;
      };
      ["#w16-mla", "#w16-csa", "#w16-fp4"].forEach((s) => body.querySelector(s).addEventListener("change", draw));
      draw();
    },
  };

  window.DEEPSEEK_WIDGETS = {
    names: Object.keys(REGISTRY),
    mountAll(container) {
      if (!container) return;
      container.querySelectorAll("[data-widget]").forEach((el) => {
        const name = (el.dataset.widget || "").trim();
        const def = REGISTRY[name];
        if (!def) {
          el.innerHTML = `<div class="w-readout" style="color:var(--danger)">未知交互微模型: <code>${esc(name)}</code></div>`;
          return;
        }
        el.innerHTML = "";
        try {
          def.mount(el);
        } catch (err) {
          el.innerHTML = `<div class="w-readout" style="color:var(--danger)">组件渲染异常: ${esc(String(err))}</div>`;
        }
      });
    },
  };
})();
