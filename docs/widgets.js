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
  // Part II. All worked examples are local, deterministic and independent of the theme.
  function exampleStats(rows) {
    return rows.map(([label, value]) => `<div class="w-kpi"><span>${esc(label)}</span><strong>${esc(value)}</strong></div>`).join("");
  }

  function exampleTabs(body) {
    const tabs = body.querySelectorAll(".w-tab");
    for (const btn of tabs) {
      btn.setAttribute("aria-pressed", String(btn.classList.contains("active")));
      btn.addEventListener("click", () => {
        for (const tab of tabs) {
          tab.classList.toggle("active", tab === btn);
          tab.setAttribute("aria-pressed", String(tab === btn));
        }
        body.querySelectorAll(".w-pane").forEach(pane =>
          pane.classList.toggle("hidden", pane.dataset.pane !== btn.dataset.tab));
      });
    }
  }

  REGISTRY["flashmla-softmax"] = {
    badge: "第 06 章 · 手算",
    title: "两份缓存怎样分配权重",
    subtitle: "1 个查询头",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      body.innerHTML = `
        <div class="w-ctrl-inline">
          <label class="w-ctrl flex1">历史分数的指数值<input type="range" id="w6-mass" min="1" max="9" value="3"><output for="w6-mass"></output></label>
          <label class="w-chk"><input type="checkbox" id="w6-sink">加入 sink（分数 0）</label>
        </div>
        <div class="ex-mass" aria-hidden="true"></div>
        <div class="w-kpi-row" aria-live="polite"></div>
        <div class="w-readout"></div>
      `;
      const draw = () => {
        const h = Number(body.querySelector("#w6-mass").value);
        const sink = Number(body.querySelector("#w6-sink").checked);
        const sum = 1 + h + sink;
        const out = (2 + 6 * h) / sum;
        body.querySelector("output").value = h;
        const pieces = [["窗口", 1], ["历史", h], ["sink", sink]];
        body.querySelector(".ex-mass").innerHTML = pieces.filter(([,n]) => n).map(([label,n]) =>
          `<span style="flex:${n}">${label} ${n}/${sum}</span>`).join("");
        body.querySelector(".w-kpi-row").innerHTML = exampleStats([
          ["分子", `2 + 6 × ${h} = ${2+6*h}`], ["分母", `1 + ${h}${sink ? " + 1" : ""} = ${sum}`],
          ["输出", Number(out.toFixed(4))], ["返回的 LSE", `ln ${1+h}`]]);
        body.querySelector(".w-readout").textContent = sink
          ? "sink 给分母加 1，分子不变。返回的 LSE 只统计两份缓存。"
          : h === 1 ? "两份权重恰好相等，此时直接平均也能得到 4。"
            : "直接平均始终是 4。调整历史记录的分数，共同归一化的结果会跟着变化。";
      };
      body.addEventListener("input", draw);
      draw();
    },
  };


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
          <button type="button" class="w-tab" data-tab="byte">FP4 与 FP8 的字节布局</button>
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
          <div class="w-readout">同一列（示意 8 行 × 16B 列向量）若落入相同 <code>bank_id = ((col ^ rowMask) * 4) % 32</code> 会串行化停顿；<b>SW128</b> 零开销 XOR 置换把冲突降到 <b>1-way（无冲突）</b>。</div>
        </div>
        <div class="w-pane hidden" data-pane="byte">
          <div id="w6-bytes" class="w-byte-strip"></div>
          <div class="w-readout" id="w6-binfo"></div>
        </div>
      `;

      exampleTabs(body);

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
        body.querySelector("#w6-stat").innerHTML = `竖读 col=0 命中 <b>${uniq}/8</b> 个不同起始 Bank → <b style="color:${way === 1 ? "var(--ok)" : "var(--danger)"}">${way}-way ${way === 1 ? "零冲突 ✓" : "Bank 冲突!"}</b>`;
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
        const fp8Bar = `<div class="w-byte-row"><span class="w-byte-row-lbl w-mono">FP8 片上<br/><b>576 B</b></span><div class="w-byte-strip flex1">
          <div class="w-byte-seg static" style="flex:512;border-color:var(--ev-b)"><b>512 B</b><span>512×FP8 E4M3 (含 RoPE)</span></div>
          <div class="w-byte-seg static" style="flex:48;border-color:var(--ev-d)"><b>16 B</b><span>UE8M0</span></div>
          <div class="w-byte-seg static pad" style="flex:64;border-color:var(--danger)"><b>+48 B</b><span>Bank 填充</span></div>
        </div></div>`;
        body.querySelector("#w6-bytes").innerHTML = `${fp4Bar}${fp8Bar}
          <div class="w-byte-cmp"><code>V41_FP4</code> 零 padding（<b>288 B</b>，<code>288 mod 64 = 32 B</code> 连续 4 行避开 Bank 冲突）；<code>V41 FP8</code> 在显存中每行 528 B。普通 head64 只在 SMEM 补 <b>48 B</b> 至 <b>576 B</b>（<code>4×576=2,304 % 128 = 0</code>）。</div>`;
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
    badge: "第 07 章 · 流水",
    title: "同一个槽位何时可以再用",
    subtitle: "SM100 tcgen05",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      let transposed = false;
      body.innerHTML = `
        <div class="w-tabs">
          <button type="button" class="w-tab active" data-tab="ring">搬运与计算</button>
          <button type="button" class="w-tab" data-tab="utccp">UTCCP 4×32 转置示意</button>
        </div>
        <div class="w-pane" data-pane="ring">
          <div class="w-ctrl-grid">
            <label class="w-ctrl"><span>Ring 槽数 (Stages)</span><input id="w7-st" type="range" min="1" max="6" value="2"/><strong id="w7-stv" class="w-mono">2</strong></label>
            <label class="w-ctrl"><span>TMA 搬运 / MMA 耗时比</span><input id="w7-rat" type="range" min="0.4" max="1.6" step="0.1" value="0.8"/><strong id="w7-ratv" class="w-mono">0.8×</strong></label>
          </div>
          <div id="w7-tl"></div>
          <div class="w-readout" id="w7-note"></div>
        </div>
        <div class="w-pane hidden" data-pane="utccp">
          <div class="w-ctrl-inline">
            <button type="button" class="w-mini-btn active" id="w7-raw">连续行号</button>
            <button type="button" class="w-mini-btn" id="w7-tr">4 × 32 转置后</button>
          </div>
          <div id="w7-mat" class="w-mat-wrap"></div>
          <div class="w-readout">固定一个 K 打包字，格内数字是原始行号。这里仅显示前四个 16 B 分组。转置后第一组依次取 0、32、64、96 行，第二组从第 1 行开始。普通 GEMM 在片上重排，Mega-MoE 权重在加载阶段预排。</div>
        </div>
      `;
      exampleTabs(body);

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
        const track = (starts, ends, label) => {
          const blocks = starts.map((start, i) => {
            const left = 100 * start / total;
            const width = 100 * (ends[i] - start) / total;
            return `<span style="left:${left}%;width:${width}%" title="${i} 号块 · 槽 ${i%stages}">${label(i)}</span>`;
          });
          return blocks.join("");
        };
        body.querySelector("#w7-tl").innerHTML = `
          <div class="ex-timeline">
            <b>搬运</b><div>${track(tmaStarts,tmaEnds,i=>"S"+(i%stages))}</div>
            <b>计算</b><div>${track(mmaStarts,mmaEnds,i=>"K"+i)}</div>
          </div>
          <div class="w-muted">S 为缓冲槽号，K 为数据块号，计算行的橙色空隙表示等待。每块计算耗时记为 1。</div>`;
        const reason = stages === 1 ? "只有一个槽，搬运必须等计算释放它。"
          : ratio > 1 ? "搬运较慢，即使交替使用多个槽，计算仍需等待。"
          : "首块到达后，后续搬运可以与计算重叠。";
        body.querySelector("#w7-note").textContent =
          `总耗时 ${total.toFixed(1)}，计算等待 ${bubble.toFixed(1)}，计算占比 ${(100*kTiles*mmaT/total).toFixed(1)}%。${reason} 仅模拟串行搬运和串行计算，不代表设备实测。`;
      };

      const drawUtccp = () => {
        const rows = Array.from({length:4}, (_,r) => {
          const cells = Array.from({length:4}, (_,c) => {
            const sourceRow = transposed ? r + c * 32 : r * 4 + c;
            return `<td class="w-mono">${sourceRow}</td>`;
          });
          return `<tr><th>第 ${r} 组</th>${cells.join("")}</tr>`;
        });
        body.querySelector("#w7-mat").innerHTML =
          `<table class="w-mat"><thead><tr><th>原行号</th><th>+0 B</th><th>+4 B</th><th>+8 B</th><th>+12 B</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
        body.querySelector("#w7-raw").setAttribute("aria-pressed", String(!transposed));
        body.querySelector("#w7-tr").setAttribute("aria-pressed", String(transposed));
      };

      ["#w7-st", "#w7-rat"].forEach((s) => body.querySelector(s).addEventListener("input", drawRing));
      body.querySelector("#w7-raw").addEventListener("click", (e) => { transposed = false; e.target.classList.add("active"); body.querySelector("#w7-tr").classList.remove("active"); drawUtccp(); });
      body.querySelector("#w7-tr").addEventListener("click", (e) => { transposed = true; e.target.classList.add("active"); body.querySelector("#w7-raw").classList.remove("active"); drawUtccp(); });
      drawRing();
      drawUtccp();
    },
  };

  // =========================================================================
  REGISTRY["deepep-wire"] = {
    badge: "第 08 章 · 路由",
    title: "同一个 token 要跨机发几份",
    subtitle: "384 位专家 · Top-6",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      const dispatchBytes = 5120 + 160 + 96;
      const combineBytes = 10240 + 64;
      body.innerHTML = `
        <div class="w-tabs">
          <button type="button" class="w-tab active" data-tab="route">跟一个 token</button>
          <button type="button" class="w-tab" data-tab="mean">均匀路由与报文</button>
        </div>
        <div class="w-pane ex-panel" data-pane="route">
          <div class="w-ctrl-inline">
            <label class="w-chk"><input type="radio" name="w8-path" value="direct" checked>Direct 直连</label>
            <label class="w-chk"><input type="radio" name="w8-path" value="hybrid">Hybrid 中转</label>
            <span class="w-muted">8 机 × 8 卡 · A0 发出</span>
          </div>
          <div id="w8-map" class="ex-route"></div>
          <div id="w8-route-stats" class="w-kpi-row" aria-live="polite"></div>
          <div class="w-readout" id="w8-route-note"></div>
        </div>
        <div class="w-pane ex-panel hidden" data-pane="mean">
          <div class="w-ctrl-inline">
            <label class="w-ctrl">机器 × 每机卡数
              <select id="w8-ep">${[[1,4],[1,8],[2,8],[4,8],[4,16],[8,8]].map(([nodes,cards]) =>
                `<option value="${nodes}x${cards}" ${nodes===8?"selected":""}>${nodes} × ${cards} · EP${nodes*cards}</option>`).join("")}</select>
            </label>
            <label class="w-ctrl flex1">每卡 token<input id="w8-nt" type="range" min="16" max="256" step="16" value="64"><output for="w8-nt"></output></label>
          </div>
          <div id="w8-kpi" class="w-kpi-row" aria-live="polite"></div>
          <div class="w-readout" id="w8-traffic"></div>
          <div class="w-ctrl-inline">
            <label class="w-ctrl">查看单份布局
              <select id="w8-packet"><option value="disp">FP8 Dispatch</option><option value="comb">BF16 Combine</option></select>
            </label>
            <strong id="w8-total"></strong>
          </div>
          <div id="w8-pkt" class="w-byte-strip"></div>
          <div class="w-muted">布局按字段标注大小，不按比例绘制。5,408 B 包含共享内存中的屏障及填充。Combine 的槽位大小不能直接换算成回程流量。</div>
        </div>`;
      exampleTabs(body);
      // Physical destinations in the chapter. Group by card first, then by machine.
      const destinations = ["A1", "A3", "B2", "B6", "B6", "C4"];
      const cards = [...new Set(destinations)];
      const remote = cards.filter(c => c[0] !== "A");
      const machines = [...new Set(remote.map(c => c[0]))];
      const drawRoute = () => {
        const hybrid = body.querySelector('[name=w8-path]:checked').value === "hybrid";
        const count = hybrid ? machines.length : remote.length;
        body.querySelector("#w8-map").innerHTML = ["A", ...machines].map(machine => {
          const targets = cards.filter(c => c[0] === machine);
          const hops = machine === "A" ? "本机" : hybrid ? "经 " + machine + "0 中转 · 1 份" : `跨机直连 · ${targets.length} 份`;
          return `<div><b>机器 ${machine}</b><span>${hops}</span><strong>${targets.map(c => c === "B6" ? "B6 × 2 位专家" : c).join("、")}</strong></div>`;
        }).join("");
        body.querySelector("#w8-route-stats").innerHTML = exampleStats([
          ["专家行数", destinations.length], ["命中卡数", cards.length], ["跨机报文", count + " 份"],
          ["跨机有效载荷", (count*dispatchBytes).toLocaleString("en-US") + " B"]]);
        body.querySelector("#w8-route-note").textContent = hybrid
          ? "B0 收到一份激活，再发给 B2、B6。与直连相比，跨机少发一份，B6 仍展开成两行。"
          : "A1 和 A3 不经过网卡。B2、B6 和 C4 各接收一份跨机报文，B6 让专家 84 和 85 共用这份输入。";
      };
      const expectedHits = groups => {
        // Probability of missing one group in six draws without replacement.
        let miss = 1;
        for (let i = 0; i < 6; i++) miss *= Math.max(0, 384 - 384 / groups - i) / (384 - i);
        return groups * (1 - miss);
      };
      const drawMean = () => {
        const [nodes, perNode] = body.querySelector("#w8-ep").value.split("x").map(Number);
        const tokens = Number(body.querySelector("#w8-nt").value);
        const ranks = nodes * perNode;
        const cardHits = expectedHits(ranks), nodeHits = expectedHits(nodes);
        const remoteMiB = n => (tokens * n * (1 - 1 / nodes) * dispatchBytes / 2 ** 20).toFixed(3) + " MiB";
        body.querySelector('[for="w8-nt"]').value = tokens;
        body.querySelector("#w8-kpi").innerHTML = exampleStats([
          ["期望命中卡数", cardHits.toFixed(3)], ["期望命中机器数", nodeHits.toFixed(3)],
          ["直连跨机量", remoteMiB(cardHits)], ["中转跨机量", remoteMiB(nodeHits)]]);
        body.querySelector("#w8-traffic").textContent =
          (nodes === 1 ? "单机没有跨机传输。" : `按机器中转，预计跨机载荷减少 ${(100*(1-nodeHits/cardHits)).toFixed(2)}%。`) +
          "按每卡每层 FP8 Dispatch 估算，去掉本机命中，不含通知和协议开销。";
        const dispatch = body.querySelector("#w8-packet").value === "disp";
        const parts = dispatch ? [["FP8 激活",5120],["40 份 scale 包",160],["元数据及填充",96]] : [["BF16 激活",10240],["元数据及填充",64]];
        const bytes = dispatch ? dispatchBytes : combineBytes;
        body.querySelector("#w8-total").textContent = bytes.toLocaleString("en-US") + " B / 份";
        body.querySelector("#w8-pkt").innerHTML = parts.map(([name,size],i) =>
          `<div class="w-byte-seg static" style="flex:${Math.max(size,bytes*0.14)};border-color:var(--ev-${"bdc"[i]})"><b>${size.toLocaleString("en-US")} B</b><span>${name}</span></div>`).join("");
      };
      body.querySelector('[data-pane="route"]').addEventListener("change", drawRoute);
      body.querySelector('[data-pane="mean"]').addEventListener("input", drawMean);
      drawRoute();
      drawMean();
    },
  };

  REGISTRY["tilelang-sample"] = {
    badge: "第 09 章 · 采样",
    title: "一行分数经过哪些缓冲区",
    subtitle: "CUDA · FP32",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      body.innerHTML = `
        <div class="w-ctrl-inline">
          <label class="w-ctrl">输入列数
            <select id="w9-cols">${[512,1024,1032,4096,8192,8200,129280].map(n =>
              `<option value="${n}" ${n===129280?"selected":""}>${n.toLocaleString("en-US")}</option>`).join("")}</select>
          </label>
          <span class="w-muted">只统计 fused_sample 内部，不包括上游 Top-K。</span>
        </div>
        <div id="w9-stats" class="w-kpi-row" aria-live="polite"></div>
        <div class="ex-path" id="w9-path"></div>
        <div id="w9-chunks" class="ex-chunks" aria-hidden="true"></div>
        <div class="w-readout" id="w9-note"></div>`;
      const draw = () => {
        const width = Number(body.querySelector("#w9-cols").value);
        const tile = Math.min(8192, 2 ** Math.ceil(Math.log2(width)));
        const chunks = Math.ceil(width/tile);
        const tail = width - (chunks-1)*tile;
        const single = width <= 1024;
        body.querySelector("#w9-stats").innerHTML = exampleStats([
          ["内核启动", single ? "1 次" : "2 次"], ["LSE 块容量", tile], ["扫描块数", chunks], ["末块有效列", tail]]);
        const path = chunks > 1 ? ["全局内存", "共享内存", "线程片段"] : ["全局内存", "线程片段"];
        body.querySelector("#w9-path").innerHTML = path.map(label => `<span>${label}</span>`).join(" → ");
        body.querySelector("#w9-chunks").innerHTML = Array.from({length: chunks}, (_,i) =>
          `<span style="--used:${i === chunks-1 ? 100*tail/tile : 100}%"></span>`).join("");
        body.querySelector("#w9-note").textContent = (single ? "归一化与采样在同一次启动内完成。" : "归一化单独启动，将两个 FP32 数交给采样核。") +
          (chunks > 1 ? "拆成多块后，经共享内存做两级流水。" : "整行只用一块，无需为 LSE 分配共享中转区。") +
          `每格代表一个 LSE 块，末格有 ${tile-tail} 个无效位置。`;
      };
      body.querySelector("#w9-cols").addEventListener("change", draw);
      draw();
    },
  };

  REGISTRY["deepselect-cluster"] = {
    badge: "第 10 章 · 源码分支",
    title: "这行 BF16 分数分给几个线程块",
    subtitle: "CUDA · SM100",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      body.innerHTML = `
        <div class="w-ctrl-inline">
          <label class="w-ctrl">输入行数<select id="w10-rows">
            <option>4</option><option>6</option><option>7</option><option selected>64</option>
          </select></label>
          <label class="w-ctrl">行宽<select id="w10-width">
            ${[16384,131072,523776,524288,1048576].map(n => `<option value="${n}">${n.toLocaleString("en-US")}</option>`).join("")}
          </select></label>
          <label class="w-ctrl">k<select id="w10-k"><option>512</option><option>1024</option><option>2048</option></select></label>
          <label class="w-ctrl">有效前缀<select id="w10-end">
            <option value="full">整行</option><option value="16384">16,384</option><option value="512">512</option>
          </select></label>
        </div>
        <div class="w-kpi-row" id="w10-config" aria-live="polite"></div>
        <div class="w-readout" id="w10-why"></div>`;
      const read = key => body.querySelector("#w10-" + key).value;
      const draw = () => {
        const rows = Number(read("rows"));
        const width = Number(read("width"));
        const k = Number(read("k"));
        const end = read("end") === "full" ? width : Number(read("end"));
        const missing = [];
        if (rows > 6) missing.push("行数超过 6");
        if (width < 512 * 1024) missing.push("行宽小于 524,288");
        if (k > 1024) missing.push("k 超过 1,024");
        const cluster = !missing.length;
        const route = cluster ? "v3_cluster" : "v3";
        const why = cluster ? "同时满足三个 Cluster 条件。" : "普通核的原因是" + missing.join("、") + "。";
        // Dispatch sees the allocated width. The device reads end for the current row.
        const branch = end <= k ? "短路，输出有效下标并按需填充"
          : cluster ? "各 CTA 按本地范围选择，CTA 0 汇总"
          : end <= 16384 ? "只需初始窗口" : "初始窗口后继续扫描";
        body.querySelector("#w10-config").innerHTML = exampleStats([
          ["分发结果", route], ["每行启动", cluster ? "16 CTA" : "1 CTA"], ["有效位置", end.toLocaleString("en-US")]]);
        body.querySelector("#w10-why").textContent = why + "当前行的处理方式为" + branch +
          "。只改有效前缀，观察它对启动配置和实际工作量的不同影响。";
      };
      body.addEventListener("change", draw);
      draw();
    },
  };


  REGISTRY["deepselect-topk"] = {
    badge: "第 10 章 · Top-3",
    title: "旧的三个保留项去了哪里",
    subtitle: "缩小的算法示例",
    mount(root) {
      root.innerHTML = cardShell(this.badge, this.title, this.subtitle);
      const body = root.querySelector(".w-body");
      const rows = [[4,9,1,6], [2,7,4,3], [10,8,5,0], [7,11,8,3]];
      const k = 3, trigger = 3;
      let keep = [], pending = [];
      const rounds = rows.map((values, i) => {
        const before = i ? keep[k-1].value : null;
        const input = values.map((value,j) => ({value, index: i*4+j}));
        const added = input.filter(x => before === null || x.value > before);
        pending = pending.concat(added);
        const merged = !i || pending.length >= trigger || i === rows.length-1;
        const candidates = pending;
        if (merged) {
          // Sort the tiny teaching set for display only. The kernel uses radix selection.
          keep = keep.concat(pending).sort((a,b) => b.value - a.value).slice(0,k);
          pending = [];
        }
        return {before, input, added, candidates, merged, keep, pending, threshold: keep[k-1].value};
      });
      body.innerHTML = `
        <div class="w-ctrl-inline">
          <button type="button" class="w-mini-btn" id="w10-prev">← 上一轮</button>
          <strong id="w10-round"></strong>
          <button type="button" class="w-mini-btn" id="w10-next">下一轮 →</button>
          <button type="button" class="w-mini-btn" id="w10-reset">重置</button>
        </div>
        <div class="ex-scores" id="w10-row"></div>
        <div class="w-kpi-row" id="w10-stats" aria-live="polite"></div>
        <div class="w-readout" id="w10-note"></div>
        <div class="w-muted">按值排列保留项以便核算。真实内核用基数选择，直方图的 sink 槽 256 接收前缀不匹配的计数。</div>`;
      let step = 0;
      const list = items => items.map(x => x.value).join("、") || "空";
      const draw = () => {
        const r = rounds[step];
        body.querySelector("#w10-round").textContent = `第 ${step+1} / ${rounds.length} 轮`;
        body.querySelector("#w10-prev").disabled = !step;
        body.querySelector("#w10-next").disabled = step === rounds.length-1;
        body.querySelector("#w10-row").innerHTML = r.input.map(x =>
          `<div class="${r.added.includes(x)?"is-hit":""}"><span>下标 ${x.index}</span><b>${x.value}</b><small>${!step?"初始窗口":r.added.includes(x)?"追加":"跳过"}</small></div>`).join("");
        body.querySelector("#w10-stats").innerHTML = exampleStats([
          ["本轮比较门槛", r.before ?? "初始化"], ["保留的 Top-3", list(r.keep)],
          ["轮末暂存区", list(r.pending)], [step === rounds.length-1 ? "最终门槛" : "下一轮门槛", r.threshold]]);
        const finalIndices = r.keep.map(x => x.index).sort((a,b) => a-b).join(", ");
        const note = !step ? "先选出三个保留项。最小值 4 成为下一轮的门槛。"
          : step === rounds.length-1 ? `收尾压缩。按位置升序返回下标 [${finalIndices}]。`
          : r.merged ? `暂存区有 ${list(r.candidates)}。与原有三项合并，保留最大的三项。`
          : "只有 7 通过，等于门槛的 4 不追加。旧的三个保留项仍在，先不压缩。";
        body.querySelector("#w10-note").textContent = note;
      };
      body.querySelector("#w10-prev").onclick = () => { if (step > 0) step--; draw(); };
      body.querySelector("#w10-next").onclick = () => { if (step < rounds.length-1) step++; draw(); };
      body.querySelector("#w10-reset").onclick = () => { step = 0; draw(); };
      draw();
    },
  };


  // =========================================================================
  // Part III. Workload assumptions are local to each experiment.
  const sysNumber = n => n.toLocaleString("en-US");
  function sysStats(rows) {
    return rows.map(([label, value]) =>
      `<div class="w-kpi"><span>${esc(label)}</span><strong class="w-mono">${esc(value)}</strong></div>`).join("");
  }

  REGISTRY["engine-step"] = {
    mount(root) {
      root.innerHTML = cardShell("11 · 调度", "跨过第 128 个位置时，第二页还能不能用", "nextn = 3");
      const body = root.querySelector(".w-body");
      body.innerHTML = `
        <div class="w-ctrl-inline">
          <label>接受的草稿数 <select id="w11-accepted">
            <option>0</option><option selected>1</option><option>2</option><option>3</option>
          </select></label>
          <label class="w-chk"><input type="checkbox" id="w11-stop"/> 第一个输出即 EOS</label>
        </div>
        <div class="w-tabs" id="w11-phase">
          ${["① 预留", "② 验证", "③ 提交", "④ 收尾"].map((label, i) =>
            `<button type="button" data-phase="${i}" class="w-tab">${label}</button>`).join("")}
        </div>
        <div class="sys-pages" id="w11-pages"></div>
        <div class="w-kpi-row" id="w11-kpi"></div>
        <div class="w-readout" aria-live="polite" id="w11-note"></div>`;
      const buttons = [...body.querySelectorAll("[data-phase]")];
      let phase = 2;
      function draw() {
        const accepted = Number(body.querySelector("#w11-accepted").value);
        const eos = body.querySelector("#w11-stop").checked;
        const committed = eos ? 1 : accepted + 1;
        const valid = 126 + (phase >= 2 ? committed : 0);
        const released = phase === 3 && eos;
        buttons.forEach((b, i) => {
          b.setAttribute("aria-pressed", String(i === phase));
          b.classList.toggle("active", i === phase);
        });
        const positions = [124,125,126,127,128,129];
        body.querySelector("#w11-pages").innerHTML = [0,1].map(page => {
          const cells = positions.filter(p => Math.floor(p / 128) === page).map(p => {
            const [state, label] = released ? ["", "释放"] : p < 126 ? ["old", "历史"] :
              phase === 0 ? ["held", "预留"] : phase === 1 ? ["held", "待确认"] :
              p < valid ? ["new", "提交"] : ["", "无效"];
            return `<div class="${state}"><b>${p}</b>${label}</div>`;
          });
          return `<div><small>第 ${page + 1} 页 · ${page ? "开头" : "末尾"}</small><div>${cells.join("")}</div></div>`;
        }).join("");
        body.querySelector("#w11-kpi").innerHTML = sysStats([
          ["调度覆盖到的长度", "130"], ["有效 KV 位置数", released ? "已释放" : valid],
          ["本步已提交输出", phase >= 2 ? committed : 0],
        ]);
        body.querySelector("#w11-note").textContent = [
          "CPU 还不知道会采纳几个草稿。先按 126 + 4 预留两页的空间，已确认的 KV 仍是 126 个。",
          "设备已计算 4 个查询位置。即使结果已经写入，也要等采样和停止条件确定后才更新有效长度。",
          (eos ? "首个输出遇到 EOS，停止追加。" : `接受 ${accepted} 个草稿，再输出 1 个目标 token。`) +
            `KV 进度增至 ${valid}。${valid <= 128 ? "第二页目前没有有效历史。" : "第二页已有 " + (valid - 128) + " 个有效位置。"}`,
          eos ? "A 已结束。此处假设在途访问已完成、没有共享引用，才归还资源。没有下一批时仍要排空在途输出。" :
            `A 仍在运行，从位置 ${valid} 继续。现有页能否归还由引用和后续预留决定。`,
        ][phase];
      }
      buttons.forEach((b, i) => b.addEventListener("click", () => { phase = i; draw(); }));
      body.addEventListener("change", () => { phase = 2; draw(); });
      draw();
    },
  };

  REGISTRY["state-layout"] = {
    mount(root) {
      root.innerHTML = cardShell("12 · 状态", "保存一段历史和移交当前请求，相差多少", "DeepInfer cdd32f0c");
      const body = root.querySelector(".w-body");
      body.innerHTML = `
        <div class="w-ctrl-inline">
          <label>截断 <select id="w12-mode"><option>compact</option><option>mask</option><option>off</option></select></label>
          <label>nextn <select id="w12-n"><option>0</option><option>1</option><option selected>3</option><option>5</option></select></label>
          <label>业务回退上限 <select id="w12-back"><option>0</option><option>1</option><option>6</option><option>12</option><option>20</option></select></label>
        </div>
        <div class="sys-stack" aria-hidden="true" id="w12-stack"></div>
        <div class="w-kpi-row" id="w12-state"></div>
        <div class="w-readout" id="w12-note" aria-live="polite"></div>`;
      const cfg = window.DEEPSEEK_BOOK_DATA.config;
      const align = (n, a) => Math.ceil(n / a) * a;
      function draw() {
        const truncated = body.querySelector("#w12-mode").value !== "off";
        const n = Number(body.querySelector("#w12-n").value);
        const business = Number(body.querySelector("#w12-back").value);
        const reserve = Math.max(business, n ? 3 * cfg.dspark_block_size + 1 : 1);
        const layers = cfg.num_hidden_layers + cfg.num_nextn_predict_layers;
        const storedLayers = truncated ? cfg.compress_ratios.indexOf(1) : layers;
        const ring = cfg.sliding_window + reserve;
        const bytes = align(ring * 528, 32);
        const stored = storedLayers * bytes;
        // Only the three C2 main compressors own a state. Index uses K projection.
        const comp = cfg.kv_source_layer_ids.filter(l => cfg.compress_ratios[l] === 2).length *
          (reserve + 1) * 2 * cfg.head_dim * 4;
        const total = align(layers * bytes + comp, 1056);
        const pad = total - (layers * bytes + comp);
        body.querySelector("#w12-stack").innerHTML = [stored, (layers - storedLayers) * bytes, comp + pad].map(
          v => `<i style="width:${100 * v / total}%"></i>`).join("");
        body.querySelector("#w12-state").innerHTML = sysStats([
          ["每层的环长度", ring + " 个位置"], ["① 保存区", sysNumber(stored) + " B"],
          ["② 额外窗口", sysNumber((layers - storedLayers) * bytes) + " B"],
          ["③ 累加器及填充", sysNumber(comp) + " + " + pad + " B"],
        ]);
        const keep = Math.max(140, cfg.sliding_window + business);
        body.querySelector("#w12-note").innerHTML = `<b>P → D 合计 ${sysNumber(total)} B</b>（${(total / 1048576).toFixed(2)} MiB）。保存区取 ${storedLayers} 层，完整移交含 ${layers} 层。<br>
          预留 max(${business}, ${n ? "3 × " + cfg.dspark_block_size + " + 1" : "1"}) = ${reserve}。
          ${truncated ? "保留查询设为 " + keep + "，满足窗口和业务回退要求。" : "截断已关，全部窗口进入保存区。"}本例关闭额外历史。`;
      }
      body.addEventListener("change", draw);
      draw();
    },
  };


  REGISTRY["kv-3fs-ec"] = {
    mount(root) {
      root.innerHTML = cardShell("12 · 3FS", "慢响应和丢失分片，哪种要等", "教学时间 · 非实测");
      const body = root.querySelector(".w-body");
      let k, normal, names, status, buttons;
      body.innerHTML = `
        <label>纠删码方案 <select id="w12-code"><option value="4">4 + 2 · V4.1-Flash</option><option value="10">10 + 2 · 问答示例</option></select></label>
        <div id="w12-instructions"></div>
        <div id="w12-shards" class="w-shard-grid"></div>
        <div class="w-ctrl-inline">
          <label>读超时 <select id="w12-limit"><option value="25">25 ms</option><option value="10">10 ms</option></select></label>
          <button class="w-tab" type="button" id="w12-reset">全部正常</button>
        </div>
        <div id="w12-kpi" class="w-kpi-row"></div>
        <div class="w-readout" id="w12-explain" aria-live="polite"></div>
        <label class="w-ctrl">上下文长度 <input id="w12-ctx" type="range" min="32" max="1024" step="32" value="128"><output for="w12-ctx" id="w12-ctxv"></output></label>
        <div class="w-readout" id="w12-cap"></div>`;
      const modes = ["正常", "慢 18 ms", "失效"];
      const draw = () => {
        const limit = Number(body.querySelector("#w12-limit").value);
        const arrivals = normal.map((t, i) => [t,18,Infinity][status[i]]);
        const ready = arr => [...arr].sort((a, b) => a - b)[k-1];
        const initial = ready(arrivals.slice(0, k + 1));
        const retry = initial > 3;
        if (retry) arrivals[k + 1] += 3;
        const end = retry ? ready(arrivals) : initial;
        const late = end > limit;
        const failed = !Number.isFinite(end);
        buttons.forEach((b, i) => {
          b.dataset.state = status[i];
          b.querySelector("span").textContent = status[i] ? modes[status[i]] : normal[i].toFixed(1) + " ms";
          b.setAttribute("aria-label", names[i] + " " + modes[status[i]] + "，切换到" + modes[(status[i]+1)%3]);
        });
        body.querySelector("#w12-kpi").innerHTML = sysStats([
          ["慢响应 / 失效", status.filter(s => s === 1).length + " / " + status.filter(s => s === 2).length],
          ["补读 P2", retry ? "3 ms 发出" : "未发"],
          ["本次读取", failed ? "无法恢复" : late ? "超时" : end.toFixed(1) + " ms"],
        ]);
        body.querySelector("#w12-explain").textContent = failed ? `不足 ${k} 个可用分片。即使延长超时也无法从这一组恢复。` :
          late ? `到 ${limit} ms 仍不够 ${k} 份。第 ${k} 份预计在 ${end.toFixed(1)} ms 到达，仍有足够的可用分片。` :
          `第 ${k} 份有效响应在 ${end.toFixed(1)} ms 到达。` + (retry ? "补读与首轮的慢响应并行等待。" : "首轮已经够用。");
      };
      const setCode = () => {
        k = Number(body.querySelector("#w12-code").value);
        normal = [1.8,2.0,1.9,2.1,2.2,2.0,2.3,1.9,2.4,2.5].slice(0,k).concat(2.6,2.7);
        names = normal.map((_,i) => i < k ? "D" + i : "P" + (i-k+1));
        status = normal.map((_,i) => i === 3 ? 1 : 0);
        body.querySelector("#w12-instructions").textContent =
          `点击分片，依次切换正常、慢响应、失效。先发 D0 至 P1，3 ms 仍未凑齐 ${k} 份就补发 P2。忽略解码与校验耗时。`;
        body.querySelector("#w12-shards").innerHTML = names.map((name,i) =>
          `<button type="button" class="w-shard" data-s="${i}"><b>${name}</b><span></span></button>`).join("");
        buttons = [...body.querySelectorAll("[data-s]")];
        buttons.forEach((b,i) => b.onclick = () => { status[i] = (status[i]+1)%3; draw(); });
        draw();
        capacity();
      };
      body.querySelector("#w12-reset").onclick = () => { status.fill(0); draw(); };
      body.querySelector("#w12-limit").onchange = draw;
      const length = body.querySelector("#w12-ctx");
      const capacity = () => {
        const tokens = Number(length.value) * 1024;
        const bytes = tokens * 890;
        body.querySelector("#w12-ctxv").textContent = tokens === 1048576 ? "1M" : length.value + "K";
        body.querySelector("#w12-cap").innerHTML = `全局 KV 共 ${sysNumber(tokens/128)} 页，净载荷 <b>${(bytes / 1048576).toFixed(2)} MiB</b>。
          按 ${k}+2 编码约 ${(bytes * (k+2) / k / 1048576).toFixed(2)} MiB，不计填充和元数据。按生产问答，窗口仍占主机约 1.35 MiB，写入 SSD 为 0 B。`;
      };
      length.oninput = capacity;
      body.querySelector("#w12-code").onchange = setCode;
      setCode();
    },
  };


  // Chapter 12B follows a single object. Labels are example identities, not ordered ETags.
  const fsPieces = ["D0", "D1", "D2", "D3", "P1", "P2"];

  REGISTRY["fs-publish"] = {
    mount(root) {
      root.innerHTML = cardShell("12B · 写入", "六片都在，读者能看到 E7 吗", "4 + 2 · 条件发布");
      const body = root.querySelector(".w-body");
      const phases = ["旧版可见", "登记写入", "分片写完", "尝试发布"];
      body.innerHTML = `
        <div class="w-tabs" role="group" aria-label="观察写入阶段">
          ${phases.map((name,i)=>`<button class="w-tab" type="button" data-publish="${i}">${i+1} · ${name}</button>`).join("")}
        </div>
        <div class="w-ctrl-inline">
          <label>写片失败数 <select id="fs-lost"><option>0</option><option>1</option><option>2</option></select></label>
          <label>写端容许失败 <select id="fs-allow"><option>0</option><option>1</option></select></label>
          <label class="w-chk"><input type="checkbox" id="fs-takeover"> 发布前 G7 被接管</label>
        </div>
        <div class="w-shard-grid fs-pieces">${fsPieces.map(name=>`<div class="w-shard"><b>${name}</b><span></span></div>`).join("")}</div>
        <div class="w-kpi-row" aria-live="polite"></div>
        <div class="w-readout"></div>
        <div class="fs-caption">假设预检通过，覆盖同一组位置，第一片失败设为 D2，第二片为 D3，失败处仍是 E6。成功发布时无旧组待清。</div>`;
      const buttons = [...body.querySelectorAll("[data-publish]")];
      const cells = [...body.querySelectorAll(".w-shard")];
      let phase = 2;
      function draw() {
        const lost = Number(body.querySelector("#fs-lost").value);
        const limit = Number(body.querySelector("#fs-allow").value);
        const taken = phase === 3 && body.querySelector("#fs-takeover").checked;
        // The first failed write is D2, the stale fragment in the following read example.
        const failed = fsPieces.slice(2, 2 + lost);
        const sent = phase >= 2 ? 6 - lost : 0;
        const published = phase === 3 && lost <= limit && !taken;
        buttons.forEach((b,i) => {
          b.classList.toggle("active", i === phase);
          b.setAttribute("aria-pressed", String(i === phase));
        });
        cells.forEach((cell,i) => {
          const written = phase >= 2 && !failed.includes(fsPieces[i]);
          cell.dataset.kind = written ? "ok" : phase < 2 ? "idle" : "old";
          cell.querySelector("span").textContent = written ? "E7" : "E6";
        });
        const meta = phase === 0 ? "E6" : published ? "E7" : "无";
        const gc = phase === 0 || published ? "无" : taken ? "已换标签" : "G7";
        body.querySelector(".w-kpi-row").innerHTML = sysStats([
          ["MetaChunk", meta], ["GcChunk", gc], ["新查找", meta === "无" ? "未命中" : "可见 " + meta],
        ]);
        body.querySelector(".w-readout").textContent = phase === 0 ? "旧版 E6 已发布。先固定一个新标签 E7，后续重试仍要识别这次写。" :
          phase === 1 ? "同一批更新撤下 E6 的元数据，并登记 G7。即使旧片仍在，新查找也没有可用的元数据。" :
          phase === 2 ? `E7 已有 ${sent} 片，数学上可以解码。此时还没发布 MetaChunk。${lost > limit ? "失败数还超过了写端限制。" : "下一步要验证 G7 仍属于本次写入。"}` :
          taken ? "原写者已经失去 G7，不能发布。这里停在接管者尚未发布或清理的时刻。" :
          !published ? `失败 ${lost} 片，超过策略允许的 ${limit} 片。停止发布，保留过渡记录供重试或清理。` :
          `成功创建 E7 的元数据并移除 G7。读者可按 E7 查找，还能承受 ${sent - 4} 片同版数据丢失。`;
      }
      buttons.forEach((b,i) => b.onclick = () => { phase = i; draw(); });
      body.addEventListener("change", draw);
      draw();
    },
  };

  // All six chains are initially routable. A timeout stays transient through the second pass.
  function fsReadOutcome(states, extra) {
    const first = states.slice(0, 4 + extra);
    const good = set => set.filter(s => s === 0).length;
    const firstCount = good(first);
    const scan = firstCount < 4;
    const seen = scan ? states : first;
    const matching = good(seen);
    const names = predicate => fsPieces.filter((_,i) => i < seen.length && predicate(seen[i],i));
    const bad = names(s => s === 1 || s === 2);
    const retry = names((s,i) => scan && (i >= first.length || s === 3));
    const missing = names((s,i) => i < 4 && s !== 0);
    const result = matching >= 4 ? (missing.length ? "解码后可读" : "直接可读") :
      bad.length > 2 ? "该版不可恢复" : "暂时不足";
    return {firstCount, scan, matching, bad, retry, missing, result};
  }

  REGISTRY["fs-recovery"] = {
    mount(root) {
      root.innerHTML = cardShell("12B · 降级读", "第 801 块能否恢复", "4 + 2 · 目标版本 E7");
      const body = root.querySelector(".w-body");
      const samples = [
        ["第 801 块", [0,0,1,3,0,0]], ["三片超时", [3,3,3,0,0,0]],
        ["三片缺失", [2,2,2,0,0,0]], ["全部同版", [0,0,0,0,0,0]],
      ];
      const kinds = ["ok","old","lost","timeout"];
      const labels = ["同版 E7","旧版 E6","缺失","超时"];
      let states = samples[0][1].slice();
      body.innerHTML = `
        <div class="w-tabs" role="group" aria-label="读取示例">
          ${samples.map(([name],i)=>`<button type="button" class="w-tab" data-readcase="${i}">${name}</button>`).join("")}
        </div>
        <div class="w-ctrl-inline">
          <label>首轮多读 <select id="fs-extra"><option value="0">0 片</option><option value="1" selected>1 片</option><option value="2">2 片</option></select></label>
          <label class="w-chk"><input type="checkbox" id="fs-newer"> 修复前元数据变为 E8</label>
        </div>
        <div>点击一片可轮换同版、旧版、缺失、超时。未发出的片不计入判断。</div>
        <div class="w-shard-grid fs-pieces">${fsPieces.map((name,i)=>`<button class="w-shard" type="button" data-frag="${i}"><b>${name}</b><span></span><small></small></button>`).join("")}</div>
        <div class="w-kpi-row" aria-live="polite"></div>
        <div class="w-readout" aria-live="polite"></div>
        <div class="fs-caption">假设首轮路由均可用，超时片重试仍超时，同版数据校验通过。只判断修复资格，未模拟带宽和时间限制。</div>`;
      const buttons = [...body.querySelectorAll("[data-frag]")];
      const presets = [...body.querySelectorAll("[data-readcase]")];
      function draw() {
        const extra = Number(body.querySelector("#fs-extra").value);
        const newer = body.querySelector("#fs-newer").checked;
        const r = fsReadOutcome(states, extra);
        presets.forEach((b,i) => {
          const active = samples[i][1].every((s,j) => s === states[j]);
          b.setAttribute("aria-pressed", String(active));
          b.classList.toggle("active", active);
        });
        buttons.forEach((b,i) => {
          const state = states[i];
          const label = labels[state];
          const status = i < 4 + extra ? (r.retry.includes(fsPieces[i]) ? "首轮及补查" : "首轮") : r.scan ? "补查" : "未发";
          b.dataset.kind = status === "未发" ? "idle" : kinds[state];
          b.querySelector("span").textContent = label;
          b.querySelector("small").textContent = status;
          b.setAttribute("aria-label", fsPieces[i] + " " + label + "，" + status + "，切换到" + labels[(state+1)%4]);
        });
        body.querySelector(".w-kpi-row").innerHTML = sysStats([
          ["首轮匹配 / 发出", r.firstCount + " / " + (4 + extra)],
          ["最终匹配 / 需要", r.matching + " / 4"], ["本次结果", r.result],
        ]);
        const scan = !r.scan ? "首轮已够用。" : r.retry.length ? "补查 " + r.retry.join("、") + "。" : "全组已查完，没有可再读的片。";
        let note;
        if (r.matching < 4) {
          note = r.bad.length > 2 ?
            "确定不匹配的片超过两份。返回不可恢复错误。" + (newer ? "E8 已发布，以 E7 为条件的清理不能撤下 E8。" : "尝试按 E7 条件清理，不能直接删除其他版本。") :
            "可用片数不足，超时片可能仍完好。返回暂时性错误，不能据此删掉对象。";
        } else {
          note = r.missing.length ? "用校验片还原 " + r.missing.join("、") + "。" : "四个数据片齐全，无需解码。";
          note += !r.bad.length ? "没有确认损坏的片，无需写回。" :
            newer ? "复查时元数据已是 E8，跳过 E7 的修复。" :
            "只对 " + r.bad.join("、") + " 尝试条件修复。超时本身不触发写回。";
        }
        body.querySelector(".w-readout").textContent = scan + note;
      }
      buttons.forEach((b,i) => b.onclick = () => { states[i] = (states[i]+1)%4; draw(); });
      presets.forEach((b,i) => b.onclick = () => { states = samples[i][1].slice(); draw(); });
      body.addEventListener("change", draw);
      draw();
    },
  };

  REGISTRY["gpu-pdl-streams"] = {
    mount(root) {
      root.innerHTML = cardShell("13 · 关键路径", "这一步的采样在等谁", "教学时间 · 非实测");
      const body = root.querySelector(".w-body");
      const parts = [["cpu","CPU 后处理",3],["l0","第 0 层",1],["fetch","词表取数",2],["rest","其余前向",5]];
      body.innerHTML = `
        <div class="w-ctrl-grid">${parts.map(([id,label,v]) =>
          `<label class="w-ctrl">${label}<input id="w13-${id}" type="range" min="1" max="10" value="${v}">
            <output for="w13-${id}"></output></label>`).join("")}</div>
        <div class="w-ctrl-inline">
          <label class="w-chk"><input id="w13-zos" type="checkbox" checked>允许 ZOS 重叠</label>
          <label class="w-chk"><input id="w13-eng" type="checkbox" checked>提前取词表</label>
          <button class="w-tab" type="button" id="w13-reset">恢复初值</button>
        </div>
        <div id="w13-gantt"></div>
        <div class="w-kpi-row" id="w13-kpi"></div>
        <div class="w-readout" id="w13-note" aria-live="polite"></div>`;
      const inputs = [...body.querySelectorAll("input")];
      function draw() {
        const [cpu, l0, fetch, rest] = parts.map(([id]) => {
          const input = body.querySelector("#w13-" + id);
          input.nextElementSibling.value = input.value + " ms";
          return Number(input.value);
        });
        const zos = body.querySelector("#w13-zos").checked;
        const first = zos ? 0 : cpu;
        const remote = first + (body.querySelector("#w13-eng").checked ? 0 : l0);
        const consume = Math.max(first + l0, remote + fetch);
        const fwdDone = consume + rest;
        const sample = Math.max(cpu, fwdDone);
        const end = sample + 1;
        const serial = cpu + l0 + fetch + rest + 1;
        const rows = [
          ["CPU 后处理", 0, cpu, "c"], ["第 0 层", first, l0, "b"],
          ["词表取数", remote, fetch, "d"], ["其余前向", consume, rest, "b"],
          ["采样", sample, 1, "a"],
        ];
        const chart = body.querySelector("#w13-gantt");
        chart.innerHTML = rows.map(([label, start, len, color]) => `
          <div class="sys-time"><span>${label}</span>
            <div><i style="margin-left:${100*start/serial}%;width:${100*len/serial}%;background:var(--ev-${color})"></i>
            <b style="left:${100*end/serial}%"></b></div>
            <span>${start}–${start+len} ms</span>
          </div>`).join("") + `<div class="w-muted">虚线表示完成时刻，横轴从 0 到完全串行的 ${serial} ms。</div>`;
        body.querySelector("#w13-kpi").innerHTML = sysStats([
          ["前向耗时", (fwdDone-first) + " ms"],["采样开始", sample + " ms"],
          ["单步完成", end + " ms"],["相对串行省下", (serial-end) + " ms"],
        ]);
        const join = !zos ? "后处理与前向串行，CPU 时间直接计入本步。" :
          cpu === fwdDone ? "CPU 与前向同时完成，单独缩短一边无法再提前采样。" :
          cpu > fwdDone ? `前向完成后还要等 CPU ${cpu-fwdDone} ms。` :
          `CPU 提前 ${fwdDone-cpu} ms 就绪，采样在等设备前向。`;
        body.querySelector("#w13-note").textContent = `第 0 层结束后还需等待取数 ${consume-first-l0} ms。${join}采样固定 1 ms。`;
      }
      inputs.forEach(input => input.addEventListener("input", draw));
      body.querySelector("#w13-reset").onclick = () => {
        inputs.forEach(input => {
          if (input.type === "checkbox") input.checked = input.defaultChecked;
          else input.value = input.defaultValue;
        });
        draw();
      };
      draw();
    },
  };

  REGISTRY["epd-topology"] = {
    mount(root) {
      root.innerHTML = cardShell("14 · 部署", "同一批长请求，历史放在哪些卡上", "128K / 请求 · NVIDIA");
      const body = root.querySelector(".w-body");
      body.innerHTML = `
        <div class="w-ctrl-grid">
          <label class="w-ctrl">并行卡数 <select id="w14-n"><option>8</option><option>16</option><option>32</option><option selected>64</option></select></label>
          <label class="w-ctrl">互联域 <select id="w14-domain"><option value="8">每域 8 卡</option><option value="all">全组在单域</option></select></label>
          <label class="w-ctrl">DP 每卡请求 <input type="range" min="8" max="96" step="8" value="64" id="w14-b"/><output for="w14-b" id="w14-bv"></output></label>
          <label class="w-ctrl">每卡全局 KV 预算 <select id="w14-pool"><option>4</option><option>8</option><option>32</option><option selected>80</option><option>128</option></select> GiB</label>
        </div>
        <div id="w14-domains" class="sys-domains" aria-hidden="true"></div>
        <div id="w14-route" class="w-readout" aria-live="polite"></div>
        <div id="w14-cmp" class="w-grid-2"></div>
        <div class="w-muted">每条请求按 1,024 页计。页池预算已扣掉其他占用，每卡留 1 个哨兵页，不含后续生成预留。只检查 KV 容量。</div>`;
      function draw() {
        const n = Number(body.querySelector("#w14-n").value);
        const b = Number(body.querySelector("#w14-b").value);
        const pool = Number(body.querySelector("#w14-pool").value);
        const domain = body.querySelector("#w14-domain").value === "all" ? n : 8;
        body.querySelector("#w14-bv").value = b;
        body.querySelector("#w14-domains").innerHTML = Array.from({length:n/domain}, (_, d) =>
          `<div style="grid-template-columns:repeat(${domain === n && n > 8 ? 16 : 4},1fr)">${Array.from({length:domain}, (_, i) =>
            `<i class="${i === 0 && d === 0 ? "owner" : ""}"></i>`).join("")}</div>`).join("");
        body.querySelector("#w14-route").innerHTML = `共 <b>${sysNumber(n*b)} 条请求</b>，${n/domain} 个互联域，每域 ${domain} 张卡。绿色为 DP 中持有 A 的 rank 0。<br>` +
          (n === domain ? "本例精度符合条件，可使用同域 SymmBuffer 和 Mega-MoE。" :
            "EP 组跨域，使用 EPBuffer，由 DeepEP 分发、分组计算后合并。");
        const show = (label, count) => {
          const payload = 890 * 131072 * count / 2**30;
          const requested = 1024 * count;
          const available = Math.floor(pool * 2**30 / 114048) - 1;
          const fits = requested <= available;
          return `<div class="sys-budget">
            <b>${label}</b><div>每卡保存 ${sysNumber(count)} 条历史</div>
            <div>净载荷 ${payload.toFixed(2)} GiB</div>
            <div>对齐页 ${(requested * 114048 / 2**30).toFixed(2)} GiB</div>
            <div class="sys-meter"><i style="width:${Math.min(100,requested/available*100)}%;background:var(--${fits?"ok":"danger"})"></i></div>
            <strong style="color:var(--${fits?"ok":"danger"})">${fits ? "预算内，余 " : "超预算，缺 "}${sysNumber(Math.abs(available-requested))} 页</strong>
          </div>`;
        };
        body.querySelector("#w14-cmp").innerHTML = show("DP + EP" + n, b) + show("复制 KV 的 TP" + n, n*b);
      }
      body.addEventListener("input", draw);
      draw();
    },
  };


  REGISTRY["mirror-cp"] = {
    mount(root) {
      root.innerHTML = cardShell("14 · 上下文并行", "首尾配对后，各卡还差多少工作", "CP = 4 · r = 2");
      const body = root.querySelector(".w-body");
      body.innerHTML = `
        <div class="w-ctrl-grid">
          <label class="w-ctrl">历史位置 <input id="w14-prefix" type="range" min="0" max="8" value="3"><output for="w14-prefix"></output></label>
          <label class="w-ctrl">本次查询 <input id="w14-q" type="range" min="8" max="32" value="15"><output for="w14-q"></output></label>
        </div>
        <div class="w-ctrl-inline">${[[3,15],[2,15],[2,16]].map(([p,q]) =>
          `<button type="button" class="w-tab" data-cp="${p},${q}">历史 ${p} ＋ 查询 ${q}</button>`).join("")}</div>
        <div class="w-muted">蓝色为前半段，绿色为后半段。空位不参与求和。每个 q 的下标从 0 开始。</div>
        <div id="w14-cp"></div>
        <div id="w14-sum" class="w-readout" aria-live="polite"></div>`;
      const prefix = body.querySelector("#w14-prefix");
      const count = body.querySelector("#w14-q");
      const presets = [...body.querySelectorAll("[data-cp]")];
      function draw() {
        const c = Number(prefix.value), q = Number(count.value);
        prefix.nextElementSibling.value = c;
        count.nextElementSibling.value = q;
        for (const b of presets) {
          const active = b.dataset.cp === [c,q].join(",");
          b.classList.toggle("active", active);
          b.setAttribute("aria-pressed", String(active));
        }
        const a = c % 2, groups = Math.ceil((q+a)/2), ps = 2*Math.ceil(groups/8);
        const rows = Array.from({length:4}, () => Array(2*ps).fill(-1));
        for (let j=0; j<q; j++) {
          const blk = Math.floor(Math.floor((j+a)/2)*8/groups);
          const rank = Math.min(blk, 7-blk);
          const offset = j+a - 2*Math.ceil(blk*groups/8);
          rows[rank][(blk < 4 ? 0 : ps)+offset] = j;
        }
        const sums = rows.map(row => row.reduce((s,j) => s+(j<0 ? 0 : c+j+1),0));
        body.querySelector("#w14-cp").innerHTML = rows.map((row, rank) => `
          <div class="sys-cp-row"><b>Rank ${rank}</b>
            <div>${[0,ps].map(half => `<div>${row.slice(half,half+ps).map(j => j < 0 ?
              '<span class="pad">空</span>' : `<span title="因果长度 ${c+j+1}">q${j}</span>`).join("")}</div>`).join("")}</div>
            <strong>${sums[rank]}</strong>
          </div>`).join("");
        body.querySelector("#w14-sum").textContent = `${groups} 个压缩组，每卡 ${2*ps} 个槽。有效因果长度之和 ${sums.join(" / ")}。` +
          (Math.min(...sums) === Math.max(...sums) ? "本例四卡相等，实际稀疏计算量还取决于选中的位置。" :
            a ? "前缀末尾有半组。还要检查尾部空位和组数。" : "前缀已经对齐，但末尾或分块仍有空位。");
      }
      presets.forEach(b => b.onclick = () => {
        [prefix.value, count.value] = b.dataset.cp.split(",");
        draw();
      });
      body.addEventListener("input", draw);
      draw();
    },
  };

  // Chapter 16: equivalent inputs under explicitly selected cache conditions.
  REGISTRY["engine-prefix-compare"] = {
    mount(root) {
      root.innerHTML = cardShell("16 · 前缀复用", "同一段历史，从哪个位置继续算", "128K 文本 · 条件推演");
      const body = root.querySelector(".w-body");
      const length = 131072;
      const prefix = 122880;
      const cases = [
        ["di", "DeepInfer", [
          ["生产问答 · 窗口命中", 0, "全局历史和窗口都可用，从命中端点继续。"],
          ["生产问答 · 窗口缺失", 128, "从命中端点退一块，补窗口。旧的全局 KV 保持不变。"],
        ]],
        ["vl", "vLLM V1", [
          ["只恢复全局组", 128, "已开启有界重放，加载结果缺少窗口组。调度器回退 128 行。"],
          ["加载时带回全部窗口组", 0, "连接器确认所有重放组已恢复。这是带窗口加载的条件对照。"],
        ]],
        ["sg", "SGLang", [
          ["新请求槽 · 开启重放", 128, "新请求槽没有自己的工作窗口。重放计入计算预算。"],
          ["撤回后重新入场", 128, "旧窗口需要重建，前缀仍能命中。"],
          ["后续块 · 已保有窗口", 0, "此时 120K 是同一请求的已处理部分。延续时无需再补窗口。"],
        ]],
        ["trt", "TensorRT-LLM", [
          ["没有公共恢复点", 140, "显式开启块复用，块长 128，允许编码器重放，恢复窗口为 140。"],
          ["公共恢复点早 64 行", 64, "各组可用区间的交集止于 122,816。只重放交点之后的 64 行。"],
          ["端点处有完整检查点", 0, "所有组都能在 122,880 恢复，且新后缀足以提供解码器所需的行。"],
          ["改取全量上下文 logits", null, "内置 CSA2 的私有 Decoder 窗口路径下，这次需要完整输出，不能跳过旧历史。任务条件已改变。"],
        ]],
      ];
      body.innerHTML = `
        <div>已知 120K 历史，新增 8,192 个位置。分别切换各行条件，比较编码器执行行数。下列分支并非四家的统一默认配置。</div>
        <div class="e16-cases">${cases.map(([key, label, variants]) => `
          <div class="e16-case">
            <label>${label}<select id="w16-${key}" aria-label="${label} 恢复条件">
              ${variants.map(([name], i) => `<option value="${i}">${name}</option>`).join("")}
            </select></label>
            <div class="e16-values" id="w16-${key}-out" aria-live="polite"></div>
            <div class="e16-small" id="w16-${key}-why"></div>
          </div>`).join("")}</div>
        <div class="w-ctrl-inline"><button class="w-tab" type="button" id="w16-no-window">对比窗口缺失</button>
          <button type="button" class="w-tab" id="w16-start">恢复初始条件</button></div>
        <div class="e16-small">只算位置数。硬件、数据所在层级、是否分块和排队时间各不相同，行数不能直接换算成延迟。</div>`;
      const selects = cases.map(([id,, variants]) => {
        const select = body.querySelector("#w16-" + id);
        const draw = () => {
          const [, extra, note] = variants[select.selectedIndex];
          const start = extra === null ? 0 : prefix - extra;
          const result = [["起点",sysNumber(start)],["重放旧行",extra === null ? "全量计算" : sysNumber(extra)],["执行行数",sysNumber(length-start)]];
          body.querySelector("#w16-" + id + "-out").innerHTML = result.map(([name, value]) =>
            `<span>${name}<b>${value}</b></span>`).join("");
          body.querySelector("#w16-" + id + "-why").textContent = note;
        };
        select.onchange = draw;
        draw();
        return {select, draw};
      });
      for (const button of body.querySelectorAll("button")) {
        button.onclick = () => selects.forEach(({select, draw}, i) => {
          select.selectedIndex = i === 0 && button.id === "w16-no-window" ? 1 : 0;
          draw();
        });
      }
    },
  };

  REGISTRY["engine-step-budget"] = {
    mount(root) {
      root.innerHTML = cardShell("16 · 调度", "一轮预算，先给谁用", "教学模型 · 每条生成 1 行");
      const body = root.querySelector(".w-body");
      body.innerHTML = `
        <div class="w-ctrl-inline">
          <label>每轮预算 <select id="w16-total"><option>512</option><option selected>1024</option><option>2048</option><option>4096</option></select> 行</label>
          <label>正在生成 <select id="w16-running"><option>0</option><option selected>64</option><option>128</option><option>256</option></select> 条</label>
          <label class="w-chk"><input id="w16-replay" type="checkbox">首轮需补 128 行窗口</label>
        </div>
        <div class="e16-small">蓝色为原有请求的生成，黄色为补窗口，绿色为 A 的新增位置。每行使用相同的总预算。</div>
        <div id="w16-bands"></div>
        <div id="w16-budget-info" class="w-readout" aria-live="polite"></div>`;
      function draw() {
        const budget = Number(body.querySelector("#w16-total").value);
        const running = Number(body.querySelector("#w16-running").value);
        const replay = body.querySelector("#w16-replay").checked ? 128 : 0;
        const mixed = budget - running - replay;
        const scenarios = [
          ["整轮做 Prefill",0,replay,budget-replay],
          ["先留 Decode，再混批",running,replay,mixed],
          ["本轮只做 Decode",running,0,0],
        ];
        body.querySelector("#w16-bands").innerHTML = scenarios.map(([label,decode,rebuild,fresh]) => `
          <div class="e16-band"><b>${label}</b>
            <div class="e16-meter" aria-hidden="true">${[decode,rebuild,fresh].map(x=>`<i style="width:${x/budget*100}%"></i>`).join("")}</div>
            <div class="e16-small">生成 ${decode}　补算 ${rebuild}　新增 <strong>${sysNumber(fresh)}</strong></div>
          </div>`).join("");
        const rounds = Math.ceil((8192 + replay)/(budget - running));
        body.querySelector("#w16-budget-info").innerHTML = `混批首轮，A 推进 <b>${sysNumber(mixed)}</b> 个新位置，余 <b>${sysNumber(8192-mixed)}</b>。
          假设旧请求数量固定、后面不再重放、没有其他限制，需要 <b>${rounds} 轮</b> 才读完 A。只做 Decode 时，未用预算也不能给 A。`;
      }
      body.addEventListener("change", draw);
      draw();
    },
  };

  // 12. Ch 16: V1 -> V4.1-Flash 437.21× Global KV Compression Builder
  // =========================================================================
  REGISTRY["kv-evolution"] = {
    mount(root) {
      root.classList.add("perf");
      root.innerHTML = cardShell("16 · 等长对照","历史占多少，下一行又要查多少","逻辑载荷 · 不含分配与窗口");
      const body=root.querySelector(".w-body");
      body.innerHTML=`<div class="pf-controls">
        <label>已有上下文<select data-field="history"><option value="32768">32K</option><option value="131072" selected>128K</option><option value="1048576">1M</option></select></label>
        <label>V4 索引记录假设<select data-field="index"><option value="68">68 B</option><option value="132">132 B</option></select></label>
        </div><div class="pf-era"></div><div class="w-readout" aria-live="polite"></div>`;
      const fmt=v=>v.toLocaleString("en-US",{maximumFractionDigits:1});
      const update=()=>{
        const length=+body.querySelector('[data-field="history"]').value;
        const idx=+body.querySelector('[data-field="index"]').value;
        const flash=21/4*(528+idx)+20/128*528;
        const scenarios=[
          ["V3 · BF16",70272,"主注意力看全长 "+fmt(length)],
          ["V3.2 · 布局估算",47336,"先打分 "+fmt(length)+"，至多选 2,048"],
          ["V4-Flash",flash,`CSA 打分 ${fmt(length/4)}，HCA 遍历 ${fmt(length/128)}`],
          ["V4.1-Flash",890,`L20 打分 ${fmt(length)}，L24 最多重排 ${fmt(Math.min(length,16384))}`],
        ];
        body.querySelector(".pf-era").innerHTML=scenarios.map(([label,bytes,work])=>
          `<div><b>${label}</b><span>${fmt(bytes)} B/tok</span><strong>${(bytes*length/2**20).toLocaleString("en-US",{maximumFractionDigits:2})} MiB</strong><small>${work}</small></div>`
        ).join("");
        body.querySelector(".w-readout").textContent=`按这里的位宽假设，V4-Flash 与 V4.1 的全局记录体积比约 ${(flash/890).toFixed(2)}。只改变 V4 的索引记录宽度，不改变 HCA 的遍历长度。对早期模型，超出其支持长度的数字只作等长外推。`;
      };
      body.onchange=update;
      update();
    },
  };

  REGISTRY["reference-finder"] = {
    mount(root) {
      root.classList.add("perf");
      root.innerHTML = cardShell("17 · 索引", "从文件名或职责找到源码", "仅在第 5 节内查找");
      const body = root.querySelector(".w-body");
      const rows = [...root.closest("article").querySelectorAll(".source-list tbody tr")];
      const entries = rows.map(row=>{
        const first = row.cells[0].querySelector("a");
        return {first, row, text:row.textContent.toLowerCase(), repo:first.textContent.split("/")[0]};
      });
      body.innerHTML = `<div class="pf-controls">
        <label>仓库<select aria-label="筛选仓库"><option value="">全部仓库</option></select></label>
        <label>关键词<input type="search" placeholder="例如 benchmark 或窗口" /></label>
      </div>
      <div class="pf-caption" aria-live="polite"></div><div class="ref-results"></div>`;
      const select=body.querySelector("select"), input=body.querySelector("input");
      for (const repo of [...new Set(entries.map(e=>e.repo))].sort()) select.add(new Option(repo,repo));
      const results=body.querySelector(".ref-results");
      function render() {
        const terms=input.value.trim().toLowerCase().split(/\s+/);
        const matches=entries.filter(e=>(!select.value || select.value===e.repo) && terms.every(t=>e.text.includes(t)));
        const shown=matches.slice(0,6);
        body.querySelector(".pf-caption").textContent=`${matches.length} / ${entries.length} 条匹配` +
          (matches.length>shown.length ? "，先列 6 条，可继续输入以缩小范围。" : matches.length ? "，文件名直达固定提交。" : "，试试只输入文件名。");
        results.replaceChildren();
        for (const {first,row} of shown) {
          const item=document.createElement("div"), goto=document.createElement("button");
          goto.type="button"; goto.textContent="定位条目"; goto.className="w-tab";
          goto.onclick=()=>{
            row.scrollIntoView({block:"center",behavior:"instant"});
            row.tabIndex=-1;
            row.focus({preventScroll:true});
          };
          const link=first.cloneNode(false);
          link.textContent=first.textContent;
          const info=document.createElement("span");
          info.textContent=row.cells[2].textContent;
          item.append(link,goto,info);
          results.append(item);
        }
      }
      select.onchange=input.oninput=render;
      render();
    },
  };

  Object.assign(REGISTRY, window.Handbook.widgets({cardShell, stats:sysStats, esc}));
  Object.assign(REGISTRY, window.createTrainingWidgets({cardShell, stats:sysStats}));
  Object.assign(REGISTRY, window.createPerformanceWidgets({cardShell, stats:sysStats}));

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
