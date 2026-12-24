/* Lab 1. A classic script so the offline reader also works from file://. */
window.mountLayerLab = function mountLayerLab(root, data, ctx) {
  "use strict";
  const { layers: records, config } = data;
  // SWA-only records have a local kv_source, but no global KV or index.
  const layers = records.map((row) => {
    const draft = row.id >= config.num_hidden_layers;
    const local = row.csa_mode.startsWith("SWA-Only");
    return {
      ...row,
      n: row.id,
      k: local ? null : row.kv_source,
      t: local ? null : row.index_source,
      stage: draft ? "DSpark" : row.stage.replace("Causal ", ""),
      draft,
      m: draft ? "Draft" : local ? "SWA" : row.csa_mode,
      eng: row.engram,
      r: row.compress_ratio,
      add: row.global_kv_bytes_per_tok,
    };
  });
  const backbone = layers.filter((l) => !l.draft);
  const totalBytes = layers.reduce((sum, l) => sum + l.add, 0);
  const kvSources = layers.filter((l) => l.is_kv_source).map((l) => l.n);
  const engrams = layers.filter((l) => l.eng).map((l) => l.n);
  const candidate = layers.find((l) => l.is_candidate_source).n;
  const targets = layers.filter((l) => l.dspark_target).map((l) => l.n);
  const span = (a, b) => (a === b ? "L" + a : `L${a}–${b}`);
  const targetLabel = span(targets[0], targets.at(-1));
  const stages = new Map();
  const ends = { k: new Map(), t: new Map() };
  for (const l of layers) {
    if (!stages.has(l.stage)) stages.set(l.stage, { start: l.n, count: 0 });
    stages.get(l.stage).count++;
    if (l.k !== null) ends.k.set(l.k, l.n);
    if (l.t !== null) ends.t.set(l.t, l.n);
  }
  const lastUser = (field, source) => ends[field].get(source);
  const last = layers.length - 1;
  // Start on a reuse layer with distinct KV and Top-512 sources.
  let n = ctx.s.layer,
    lens = ctx.s.lens,
    info = ctx.s.info,
    speed = 1,
    timer = null;
  root.innerHTML = `
<div id="dsv41-flow" lang="zh-CN" aria-label="DeepSeek-V4.1-Flash 层间数据流">
  <header>
    <div class="lab-name">
      <svg width="31" height="33" viewBox="0 0 32 34" aria-hidden="true">
        <path fill="#1c53c9" d="M1 18 16 11 31 18 31 24 16 32 1 24Z"/>
        <path fill="#2989fe" d="M1 12 16 5 31 12 31 17 16 25 1 17Z"/>
        <path fill="#66c3fb" d="M1 8.5 16 1 31 8.5 16 16Z"/>
        <path d="M1 8.5 16 16 31 8.5V12L16 20 1 12Z" fill="#1268de"/>
        <path d="M16 16 31 8.5V12L16 20ZM16 25 31 17V20L16 28Z" fill="#0a3fa1"/>
      </svg>
      <div><div class="model"><span class="prefix">Lab 1 · </span>DeepSeek-V4.1-Flash</div><h1>层间数据流</h1></div>
    </div>
    <div class="transport">
      <button type="button" data-step="-1" aria-label="上一层"><svg viewBox="0 0 20 20"><path d="M5 4v12M15 5l-7 5 7 5Z"/></svg></button>
      <button type="button" data-play><svg viewBox="0 0 20 20"><path d="M5 3.5 16 10 5 16.5Z"/></svg><span>逐层播放</span></button>
      <button type="button" data-step="1" aria-label="下一层"><svg viewBox="0 0 20 20"><path d="M15 4v12M5 5l7 5-7 5Z"/></svg></button>
      <button type="button" data-speed aria-label="切换播放速度">1×</button>
    </div>
  </header>
  <div class="stage">
    <div class="mode-row">
      <div class="selected-layer"><label><select aria-label="跳转到层"></select><svg viewBox="0 0 14 14"><path d="m3 5 4 4 4-4"/></svg></label><span class="phase"></span><span class="mode"></span></div>
      <div class="lens" role="group" aria-label="观察方式">
        <button type="button" data-lens="path" aria-pressed="true"><svg viewBox="0 0 18 18"><rect x="2" y="3" width="4" height="4" rx="1"/><rect x="12" y="11" width="4" height="4" rx="1"/><path d="M6 5h5q3 0 3 3v3M12 13H7q-3 0-3-3V7"/></svg>数据路径</button>
        <button type="button" data-lens="range" aria-pressed="false"><svg viewBox="0 0 18 18"><path d="M9 3v4M3 12V9q0-2 2-2h8q2 0 2 2v3M9 7v5"/><circle cx="3" cy="14" r="1.5"/><circle cx="9" cy="14" r="1.5"/><circle cx="15" cy="14" r="1.5"/></svg>共享范围</button>
      </div>
    </div>
    <div class="lx-layer-modes"></div>
    <div class="drawing"></div>
    <div class="reading"><div class="insight" aria-live="polite"></div><div class="increment"></div></div>
  </div>
  <div class="lx-layer-exec"></div>
  <div class="nav-wrap">
    <div class="rail"></div>
    <div class="markers"></div>
  </div>
  <div class="expanders">
    <button type="button" data-info="detail" aria-expanded="false"><span class="mini-icon"><svg viewBox="0 0 20 20"><rect x="4" y="4" width="12" height="12" rx="2"/><path d="M8 1v3m4-3v3M8 16v3m4-3v3M1 8h3m-3 4h3m12-4h3m-3 4h3M8 8h4v4H8z"/></svg></span><span class="detail-title"></span><span class="detail-mini"></span><svg class="down" viewBox="0 0 14 14"><path d="m3 5 4 4 4-4"/></svg></button>
    <button type="button" data-info="budget" aria-expanded="false"><span class="mini-icon"><svg viewBox="0 0 20 20"><ellipse cx="10" cy="5" rx="7" ry="3"/><path d="M3 5v10c0 4 14 4 14 0V5M3 10c0 4 14 4 14 0"/></svg></span>全局缓存 <b>${totalBytes} B/tok</b><svg class="down" viewBox="0 0 14 14"><path d="m3 5 4 4 4-4"/></svg></button>
  </div>
  <div class="extra" hidden></div>
</div>

 <div class="layer-notes">
   <span>结构取自固定配置，图中为跨层共享基线。融合须按每次调用判断。</span>
   <nav aria-label="相关章节">
     <a href="#ch:02_CED与Attention">02 CED 与 Attention</a>
     <a href="#ch:04_Engram与mHC">04 Engram</a> <a href="#ch:04B_mHC与Mega-mHC">04B mHC</a>
   </nav>
   <span><a href="#ch:05_DSpark推测解码">05 DSpark</a> <a href="#ch:05B_DSpark运行时与调度">05B 运行时</a></span>
 </div>`;
  const app = root.querySelector("#dsv41-flow");
  const el = (q) => app.querySelector(q),
    all = (q) => app.querySelectorAll(q),
    art = el(".drawing");
  const mono = "var(--mono)",
    ink = "var(--ink)",
    muted = "var(--muted)",
    teal = "var(--key)",
    gold = "var(--top)",
    blue = "var(--cobalt)";
  const f = (x) => Math.round(x * 100) / 100;
  const pts = (a) => a.map((p) => p.map(f).join(",")).join(" ");
  const poly = (a, fill, extra = "") => `<polygon points="${pts(a)}" fill="${fill}" ${extra}/>`;
  const line = (d, c, w = 1, attrs = "") =>
    `<path d="${d}" stroke="${c}" stroke-width="${w}" fill="none" stroke-linecap="round" stroke-linejoin="round" ${attrs}/>`;
  const dot = (x, y, r, c, extra = "") => `<circle cx="${f(x)}" cy="${f(y)}" r="${r}" fill="${c}" ${extra}/>`;
  const word = (x, y, s, c = ink, size = 13, weight = 550, font = "", anchor = "middle") =>
    `<text x="${f(x)}" y="${f(y)}" fill="${c}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}" style="${font ? "font-family:" + font : ""}">${s}</text>`;
  const route = (d, c, dashed = false) => {
    let a = line(d, "var(--canvas)", 5) + line(d, c, 1.8, dashed ? 'stroke-dasharray="4 4"' : "");
    a += `<path d="${d}" stroke="none" fill="none" marker-end="url(#lf-${c === teal ? "k" : c === gold ? "t" : "b"})"/>`;
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches)
      a += `<circle class="pulse" fill="${c}" stroke="var(--paper)" stroke-width="1.2" r="3.5"><animateMotion path="${d}" dur="${dashed ? 2.2 : 3.1}s" repeatCount="indefinite"/></circle>`;
    return a;
  };
  const defs = `<defs><filter id="lf-s" x="-60%" y="-60%" width="220%" height="250%"><feGaussianBlur stdDeviation="7"/></filter>
 ${[
   ["k", teal],
   ["t", gold],
   ["b", blue],
 ]
   .map(
     ([id, c]) =>
       `<marker id="lf-${id}" markerWidth="11" markerHeight="11" refX="9" refY="5" markerUnits="userSpaceOnUse" orient="auto"><path d="M2 1 L9 5 L2 9" fill="none" stroke="${c}" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.9"/></marker>`,
   )
   .join("")}
 ${Object.entries({
   kt: ["#a7ffef", "#2fd2ba", "#00a49e"],
   kl: ["#11b4a5", "#047673"],
   kr: ["#088780", "#004e56"],
   tt: ["#fff1b1", "#ffc04d", "#f2861d"],
   tl: ["#ffae37", "#cb6210"],
   tr: ["#db700a", "#934311"],
   bt: ["#9dd8ff", "#3d90ff", "#1b55cf"],
   bl: ["#3183fc", "#1346b4"],
   br: ["#114db1", "#0a2665"],
   die: ["#2569e4", "#0a2c88", "#071e62"],
   grey: ["#e1ebf8", "#97b1d1", "#7994bd"],
   vl: ["#9372eb", "#5537a5"],
   vr: ["#7355c1", "#3e297a"],
   vt: ["#e4d9ff", "#bc97fb", "#8156f3"],
 })
   .map(
     ([id, colors]) =>
       `<linearGradient id="lf-${id}" x1="0" y1="0" x2=".85" y2="1">${colors.map((c, i) => `<stop offset="${i / (colors.length - 1)}" stop-color="${c}"/>`).join("")}</linearGradient>`,
   )
   .join("")}
 </defs>`;
  const grad = (s) => "url(#lf-" + s + ")";
  const iso = (u, v, z = 0) => [u - v, (u + v) * 0.45 - z];
  const quad = (u, v, size, z) =>
    [
      [u, v],
      [u + size, v],
      [u + size, v + size],
      [u, v + size],
    ].map(([a, b]) => iso(a, b, z));
  const tile = (r, z, h, kind, opacity = 1, roof = "") => {
    const l = [-r, -z],
      a = [0, r * 0.45 - z],
      b = [r, -z],
      lo = [-r, h - z],
      ao = [0, r * 0.45 + h - z],
      bo = [r, h - z];
    return (
      `<g opacity="${opacity}" stroke-linejoin="round">` +
      poly([l, a, ao, lo], grad(kind + "l")) +
      poly([a, b, bo, ao], grad(kind + "r")) +
      poly(
        [l, [0, -r * 0.45 - z], b, a],
        grad(roof || kind + "t"),
        'stroke="#e5faff" stroke-opacity=".75" stroke-width=".9"',
      ) +
      line(`M${-r} ${h - z - 0.8}l${r} ${r * 0.45} ${r} ${-r * 0.45}`, "white", 0.9, 'opacity=".32"') +
      "</g>"
    );
  };
  // A graphic unit is 1/100 of a tile radius. Faces and wiring share the same isometric projection.
  function solid(kind, x, y, r, label) {
    let a = `<g transform="translate(${f(x)} ${f(y)}) scale(${f(r / 100)})">`;
    a += poly(quad(-49, -49, 98, -38), "#193963", 'filter="url(#lf-s)" opacity=".27"');
    const slots = (z, count, c) => {
      let s = "";
      for (let j = 0; j < count; j++) {
        const x = 8 + j * (82 / count);
        s += line(`M${x} ${45 - 0.45 * x - z + 2}l0 3.5`, c, 1.7, 'opacity=".85"');
      }
      return s;
    };
    if (kind === "k" || kind === "v") {
      for (let j = 0; j < 4; j++) {
        const z = -20 + j * 15;
        a += tile(98, z, 10, kind) + slots(z, 13, kind === "k" ? "#60ffda" : "#cdb9ff");
        a += line(`M-83 ${11 - z}l46 20.7`, "#faffff", 1.9, 'opacity=".8"');
        for (let k = 0; k < 3; k++) a += dot(-22 + 5 * k, 38 - z + 2.25 * k, 1.25, "#c2fff0");
      }
      a += poly(quad(-43, -43, 86, 25), "none", 'stroke="#e1ffff" stroke-opacity=".88"');
      for (let j = 0; j < 7; j++)
        for (let i = 0; i < 7; i++) {
          const emph = (j === 1 || j === 4 || j === 5) && i % 4 !== 1;
          a += poly(
            quad(-39 + i * 11.4, -39 + j * 11.4, 9.1, 25.6),
            emph ? "#f1ffff" : kind === "k" ? "#007870" : "#6241b2",
            `opacity="${emph ? 0.86 : 0.42}"`,
          );
        }
    } else if (kind === "t") {
      a += tile(98, -18, 11, "t") + slots(-18, 16, "#ffe798") + tile(98, -3, 11, "t");
      for (let j = 0; j < 8; j++)
        for (let i = 0; i < 8; i++) {
          const u = -42 + i * 10.8,
            v = -42 + j * 10.8;
          a += poly(quad(u, v, 8.6, -2.3), "#b54a05", 'opacity=".52"');
          const selected = [1, 4, 13, 17, 20, 22, 27, 32, 36, 42, 46, 52, 55, 58, 61].includes(j * 8 + i);
          const h = selected ? 15 + ((j + i * 2) % 4) * 5 : 2 + ((i + j) % 3) * 1.5;
          const [l, b, p, d] = quad(u, v, 8.6, h - 3),
            base = quad(u, v, 8.6, -3);
          a +=
            poly([base[2], base[3], d, p], selected ? "#dd720a" : "#e49a44") +
            poly([p, b, base[1], base[2]], selected ? "#af4d14" : "#d68830") +
            poly([l, b, p, d], selected ? "#fff3b2" : "#ffd16a", 'stroke="#fff5c3" stroke-width=".4"');
        }
      a += line("M-80 16l48 21.6m6 2.7 10 4.5", "#ffda75", 2);
    } else {
      a +=
        tile(99, -18, 11, "b") +
        slots(-18, 16, "#a1ceff") +
        tile(99, -2, 12, "b") +
        slots(-2, 16, "#96d9ff") +
        tile(99, 14, 12, "b");
      for (let k = 0; k < 4; k++) {
        for (let j = 0; j < 10; j++) {
          const u = -28 + j * 6.2;
          const rotate = (x, y) =>
            [
              [x, y],
              [y, -x],
              [-x, -y],
              [-y, x],
            ][k];
          const path = [rotate(u, -30), rotate(u, -34), rotate(u * 1.4, -39), rotate(u * 1.4, -45)].map(([x, y]) =>
            iso(x, y, 14.8),
          );
          a += line("M" + pts(path), "#d9f4ff", 1, 'opacity=".88"') + dot(...path[3], 1.25, "#daedff");
        }
      }
      a +=
        tile(59, 23, 9, "b", 1, "die") +
        poly(quad(-25, -25, 50, 23.3), "none", 'stroke="#83c9ff" stroke-width="1.4"');
      a +=
        `<g transform="translate(0 -23) matrix(1 .45 -.82 .5 0 0)">` +
        word(0, 6, label, "#e7fbff", label.length > 4 ? 13 : 19, 700, mono) +
        "</g>";
      a += line("M-85 -2l18 8m6 2.8 22 9.9", "#b0faff", 2.3);
    }
    return a + "</g>";
  }
  const phaseNames = {
    Full: "生成 KV 与索引",
    Reindex: "重选索引",
    Reuse: "复用 KV 与索引",
    SWA: "局部注意力",
    Draft: "草稿层",
  };
  function describe(l) {
    const kv = `<b class="key">L${l.k}</b>`,
      ix = `<b class="top">L${l.t}</b>`;
    if (l.m === "Full")
      return l.is_candidate_source
        ? "生成 Decoder 共用的 KV、首组索引和后续重选所需的候选池。"
        : (l.eng ? "注入 Engram，" : "") +
            `每 ${l.r} 个 token 压缩为 1 个条目，KV 和索引供本组 ${lastUser("t", l.t) - l.t + 1} 层使用。`;
    if (l.m === "Reindex")
      return `沿用 ${kv} 的 KV，在候选池内重新打分。${span(l.n + 1, lastUser("t", l.t))} 沿用本次结果。`;
    if (l.m === "Reuse") return `按 ${ix} 选出的 Top-512 索引读取 ${kv} 的 KV，本层无需重新打分。`;
    if (l.m === "Draft") return targetLabel + " 的特征拼入草稿输入。草稿层只用局部滑窗。";
    return (l.eng ? "L1 注入 Engram，绕过 Mega-mHC。" : "L0 从局部滑窗起步。") + "本层不读写全局 KV。";
  }
  // Separate cached Indexer K (from k) from the Top-K selection (from t).
  function pathView(l, w, h, small) {
    const { n, k, t, m } = l;
    let s = "",
      controls = "";
    const isLocal = k === null;
    const next = isLocal || m === "Reuse" ? n : n + 1;
    const dest = isLocal || m === "Reuse" ? "L" + n : span(t + 1, lastUser("t", t));
    const obj = isLocal
      ? [
          [
            l.draft ? "v" : "k",
            null,
            l.draft ? targetLabel : l.swa_window + " tokens",
            !l.draft ? "局部滑动窗口" : "主干特征",
          ],
          ["b", n, "L" + n, !l.draft ? (l.eng ? "SWA + Engram" : "纯 SWA") : "DSpark 草稿层"],
        ]
      : [
          [
            "k",
            k,
            "L" + k,
            layers[k].is_candidate_source ? (small ? "KV 与候选池" : "生成 KV 和候选池") : "生成压缩 KV",
          ],
          ["t", t, "L" + t, t === k ? "全范围打分" : small ? "池内重选" : "在候选池内重选"],
          ["b", next, dest, "按索引读取 KV"],
        ];
    const r = small ? Math.min(61, w * 0.165) : Math.min(h * 0.316, w * 0.109);
    const y = small ? 75 : h * 0.478;
    const cx = isLocal
      ? [w * 0.215, w * 0.785]
      : small
        ? [w * 0.202, w * 0.798, w * 0.5]
        : [w * 0.146, w * 0.5, w * 0.854];
    const cy = small ? (isLocal ? [66, 239] : [68, 68, 233]) : cx.map((_) => y);
    if (small && isLocal) cx[0] = cx[1] = w / 2;
    const FS = w < 560 ? 11 : 12;
    const bridgeText = (x, y, t, c) => word(x, y, t, c, FS, 620);
    if (isLocal) {
      const desc = !l.draft ? "窗口内的 KV" : "拼接特征";
      if (small) {
        s += route(`M${w / 2} ${cy[0] + r * 0.72 + 48}V${cy[1] - r * 0.71 - 8}`, blue);
        s += word(w / 2 + 13, 181, desc, blue, 12, 550, "", "start");
      } else {
        s += route(`M${cx[0] + r + 8} ${y}H${cx[1] - r - 8}`, blue) + bridgeText(w / 2, y - 12, desc, blue);
      }
    } else {
      const [a, b, c] = cx;
      const y0 = cy[0],
        g = a + r + 7,
        t0 = b - r - 8;
      const upY = small ? y0 - 10 : y0 - 12;
      s += route(`M${g} ${y0}H${t0}`, gold, true);
      s += bridgeText((a + b) / 2, upY, "Indexer K", gold);
      if (t !== k) s += bridgeText((a + b) / 2, y0 + 19, "候选池", gold);
      if (small) {
        const destY = cy[2] + 1,
          edge = 4;
        s += route(
          `M${a - r * 0.81} ${y0 + 13} H${edge + 8} Q${edge} ${y0 + 13} ${edge} ${y0 + 21} V${destY - 12} Q${edge} ${destY} ${edge + 12} ${destY} H${c - r - 7}`,
          teal,
        );
        s += route(
          `M${b + r * 0.81} ${y0 + 13} H${w - edge - 8} Q${w - edge} ${y0 + 13} ${w - edge} ${y0 + 21} V${destY - 12} Q${w - edge} ${destY} ${w - edge - 12} ${destY} H${c + r + 7}`,
          gold,
          true,
        );
        s +=
          bridgeText((edge + c - r) / 2, destY - 11, "Global KV", teal) +
          bridgeText((w - edge + c + r) / 2, destY - 11, "Top-512", gold);
      } else {
        const sky = 35,
          edge = y0 - r * 0.69 - 7;
        s += route(
          `M${a} ${edge}V${sky + 16}Q${a} ${sky} ${a + 16} ${sky}H${c - 16}Q${c} ${sky} ${c} ${sky + 16}V${edge}`,
          teal,
        );
        s += word(b, 24, "Global KV", teal, 13, 650);
        s += route(`M${b + r + 7} ${y}H${c - r - 8}`, gold, true) + bridgeText((b + c) / 2, y - 12, "Top-512", gold);
      }
    }
    obj.forEach(([type, id, tag, role], i) => {
      const x = cx[i],
        dy = cy[i],
        fg = type === "k" ? teal : type === "t" ? gold : type === "v" ? "var(--draft)" : blue;
      const selected = n === id && (type !== "t" || t !== k);
      const lo = small ? dy + r * 0.74 + 19 : h - 46;
      const layerWidth = small ? Math.min(w * 0.38, 126) : Math.min(w * 0.272, 210);
      if (selected) {
        s += poly(
          quad(-0.55 * r, -0.55 * r, 1.1 * r, -r * 0.374).map(([a, b]) => [x + a, dy + b]),
          "none",
          `stroke="${fg}" stroke-width="1.25" opacity=".7"`,
        );
      }
      s += solid(type, x, dy, r, type === "b" ? (id === n ? "L" + n : "KV") : "");
      s += word(
        x,
        lo,
        !small && t === k && !isLocal && i < 2 ? tag + (i ? " · Indexer" : " · KV") : tag,
        fg,
        small ? 15 : 18,
        700,
        mono,
      );
      s += word(x, lo + (small ? 17 : 21), role, ink, small || w < 520 ? 11 : 13, 540);
      if (id !== null && id !== n) {
        controls += `<button type="button" data-pick="${id}" class="hit" style="left:${x - layerWidth / 2}px;top:${dy - r * 0.75}px;width:${layerWidth}px;height:${lo + 28 - dy + r * 0.75}px" aria-label="查看 L${id}，${role}"></button>`;
      }
    });
    return [s, controls];
  }
  function rangeView(l, w, h, small) {
    const { n, k, t } = l;
    const { start: a, count } = stages.get(l.stage);
    const margin = count === 3 ? w * 0.12 : small ? 4 : 12;
    const pitch = (w - 2 * margin) / count,
      X = (id) => margin + pitch * (id - a + 0.5),
      Y = h * 0.49;
    const radius = Math.min(30, pitch * 0.337),
      bh = small ? 68 : 90;
    let s = "",
      hits = "";
    const tracks = [
      [k, lastUser("k", k), "Global KV", teal, -1],
      [t, lastUser("t", t), "Top-512", gold, 1],
    ];
    if (k !== null)
      for (const [from, to, label, c, d] of tracks) {
        const y = Y + d * (bh / 2 + 46),
          top = Y + d * (bh / 2 + 10);
        s += line(`M${X(from)} ${y}H${X(to)}`, c, 2);
        for (let id = from; id <= to; id++) {
          const emph = id === n || id === from,
            x = X(id);
          s += line(`M${x} ${y}V${top}`, c, emph ? 2 : 1, emph ? "" : 'opacity=".42"');
          s += dot(x, y, emph ? 3.6 : 1.75, c);
          if (id === n && from !== n) s += line(`M${x - 3} ${top + 6 * d}l3 ${-d * 6} 3 ${d * 6}`, c, 1.8);
        }
        if (from !== n) s += route(`M${X(from)} ${y}H${X(n)}`, c, d > 0);
        const text = `${label}　L${from}–${to}　·　${to - from + 1} 层共用`;
        s += word(w / 2, y + d * (small ? 31 : 24) + 4, text, c, small ? 13 : 14, 630);
      }
    else {
      s += word(w / 2, 35, l.draft ? "草稿层各用本层滑窗" : "L0、L1 各用本层滑窗", blue, 14, 600);
      s += word(w / 2, h - 24, "无 Global KV 和 Top-512 索引", muted, 12, 500);
    }
    for (let i = a; i < a + count; i++) {
      const x = X(i),
        selected = i === n,
        src = i === k || i === t;
      const live = k !== null && layers[i].k === k,
        idx = t !== null && layers[i].t === t;
      const fill = selected ? "b" : i === k ? "k" : i === t ? "t" : "grey";
      const rw = radius * 0.92,
        dep = radius * 0.61,
        y = Y - bh / 2;

      const txt = small ? String(i) : "L" + i;
      const fade = live || selected || (k === null && layers[i].k === null) ? 1 : 0.4;
      s += `<g opacity="${fade}">`;
      s += poly(
        [
          [x - rw, y + 4],
          [x - rw + dep, y - 3],
          [x + rw + dep, y - 3],
          [x + rw, y + 4],
        ],
        grad(fill === "grey" ? "grey" : fill + "t"),
      );
      s += poly(
        [
          [x + rw, y + 4],
          [x + rw + dep, y - 3],
          [x + rw + dep, y + bh - 5],
          [x + rw, y + bh + 2],
        ],
        fill === "grey" ? "#788da8" : grad(fill + "r"),
      );
      s += `<rect x="${x - rw}" y="${y + 4}" width="${rw * 2}" height="${bh - 2}" rx="1.2" fill="${fill === "grey" ? "var(--faint)" : grad(fill + "l")}" stroke="${fill === "grey" ? "var(--track)" : "#ffffff80"}" stroke-width=".8"/>`;
      if (live) s += line(`M${x - rw * 0.68} ${y + 9}h${rw * 1.36}`, i === k ? "white" : teal, 3);
      if (idx) s += line(`M${x - rw * 0.68} ${y + bh - 4}h${rw * 1.36}`, i === t ? "white" : gold, 3);
      const chipText = fill === "grey" ? ink : fill === "t" ? "#432404" : "#fff";
      if (pitch > 34) s += word(x, Y + 6, txt, chipText, 12, 700, mono);
      else if (pitch > 17 || selected || (src && Math.abs(i - n) > 1))
        s +=
          `<g transform="translate(${x + 3} ${Y + 3}) rotate(-90)">` +
          word(0, 0, "L" + i, chipText, 11, 650, mono) +
          "</g>";
      s += "</g>";
      hits += `<button type="button" data-pick="${i}" class="hit" style="left:${x - pitch / 2}px;top:${y - 6}px;width:${pitch}px;height:${bh + 14}px" aria-label="选择 L${i}" aria-pressed="${selected}"></button>`;
    }
    return [s, hits];
  }
  function draw() {
    const w = art.clientWidth,
      h = art.clientHeight;
    if (!w || !h) return;
    const [svg, buttons] = (lens === "range" ? rangeView : pathView)(layers[n], w, h, app.clientWidth <= 475);
    art.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${art.getAttribute("aria-label")}">${defs}${svg}</svg>${buttons}`;
  }
  const description = (l) =>
    `L${l.n} · ${l.m} · ` + (l.k === null ? "局部滑窗" : `全局 KV 源为 L${l.k}，Top-512 源为 L${l.t}`);
  const pick = (id, title = "L" + id) => `<button type="button" data-pick="${id}">${title}</button>`;
  el("select").innerHTML = layers.map((l) => `<option value="${l.n}">L${l.n}</option>`).join("");
  let rail = "";
  for (const [stage, { start: a, count }] of stages) {
    const end = a + count;
    rail += `<section class="bank" style="--count:${count}" data-bank="${stage}" aria-label="${stage}"><h3>${stage}${layers[a].draft ? "" : "<small>L" + a + "–" + (end - 1) + "</small>"}</h3><div class="rows">`;
    if (!layers[a].draft)
      rail +=
        '<span class="rowname" style="top:0">层号</span><span class="rowname key" style="top:31px">Global KV</span><span class="rowname top" style="top:58px">Top-512</span>';
    rail += layers
      .slice(a, end)
      .map(
        (l) =>
          `<button type="button" data-pick="${l.n}" class="col ${l.t === l.n || layers[a].draft ? "src" : ""}" aria-label="${description(l)}"><span>${l.n}</span></button>`,
      )
      .join("");
    for (const [field, row, style] of [
      ["k", 2, "key"],
      ["t", 3, "top"],
    ]) {
      for (let p = a; p < end;) {
        const val = layers[p][field];
        let j = p + 1;
        while (j < end && layers[j][field] === val) j++;
        if (val !== null)
          rail += `<span class="segment ${style}" data-${field}="${val}" style="grid-column:${p - a + 1}/span ${j - p};grid-row:${row}" aria-label="L${p} 到 L${j - 1} 的 ${row === 2 ? "Global KV" : "Top-512"} 来自 L${val}">L${val}</span>`;
        else if (row === 2)
          rail += `<span class="segment local" style="grid-column:1/span ${j - p};grid-row:2/4">SWA</span>`;
        p = j;
      }
    }
    rail += "</div></section>";
  }
  el(".rail").innerHTML = rail;
  const roles = ["SWA", "Full", "Reindex", "Reuse"]
    .map(
      (mode) =>
        `<span data-mode="${mode}">${mode === "SWA" ? "纯 SWA" : mode} <b>${backbone.filter((l) => l.m === mode).length}</b></span>`,
    )
    .join("");
  el(".markers").innerHTML =
    `<div class="roles"><span>主干 ${backbone.length} 层</span>${roles}<span>草稿 <b>${layers.length - backbone.length}</b></span></div><div class="special"><span>Engram ${engrams.map((i) => pick(i)).join(" · ")}</span><span>候选池 ${pick(candidate)}</span><span>草稿特征 ${pick(targets[0], targetLabel)}</span></div>`;
  function updateInfo() {
    const l = layers[n],
      extra = el(".extra");
    el(".detail-title").textContent = "L" + n + " 层参数";
    el(".detail-mini").textContent = `SWA ${l.swa_window} · MoE Top-${l.topk}`;
    all("[data-info]").forEach((b) => b.setAttribute("aria-expanded", String(b.dataset.info === info)));
    extra.hidden = !info;
    if (info === "detail") {
      const source = (id) => (id === null ? "无（纯 SWA）" : id === n ? "本层 L" + n : pick(id));
      const pool = l.is_candidate_source ? "本层生成" : l.uses_candidate_pool ? "使用 L" + candidate : "无";
      const vals = [
        ["阶段", l.stage],
        ["Attention 模式", phaseNames[l.m]],
        ["Global KV 来源", source(l.k)],
        ["Top-512 来源", source(l.t)],
        [
          "候选池",
          pool === "无" ? pool : `${pool}（${config.candidate_topk_blocks} × ${config.candidate_block_size}）`,
        ],
        ["滑窗大小", l.swa_window + " tokens"],
        ["滑窗 KV", "FP8 · 528 B/tok/layer"],
        ["compress_ratio", l.r],
        ["路由专家", `${l.experts} 个 · Top-${l.topk}`],
        ["共享专家", l.shared_experts + " 个"],
        ["Engram", l.eng ? "注入" : "无"],
        ["注意力前的 mHC 边界", l.draft ? "另查草稿路径" : !n ? "首层无前序 post" : l.mega_mhc ? "还需匹配形状与延后数据" : "Engram 干预，绕过"],
        ["DSpark 特征", l.draft ? "使用 " + targetLabel + " 特征" : l.dspark_target ? "提供特征" : "无"],
      ];
      extra.innerHTML = "<dl>" + vals.map(([key, v]) => `<div><dt>${key}</dt><dd>${v}</dd></div>`).join("") + "</dl>";
    } else if (info === "budget") {
      extra.innerHTML =
        '<div class="allocation">' +
        kvSources
          .map(
            (i) =>
              `<button type="button" style="flex:${layers[i].add}" data-pick="${i}" aria-pressed="${i === l.k}">L${i}<span>${layers[i].add} B/tok</span></button>`,
          )
          .join("") +
        "</div><div>每个条目包含 288 B 的主 KV 和 68 B 的 Indexer K。L2、L8、L14 每两个 token 写入一条，L20 每个 token 写入一条。这里仅计全局缓存。</div>";
    } else extra.innerHTML = "";
  }
  const {group,mark,grid,src,hop,chapter,num}=ctx;
  el(".lx-layer-modes").innerHTML=group("phase",[["prefill","Prefill"],["decode","Decode"],["draft","DSpark"]],ctx.s.phase);
  const comparison=document.createElement("div");
  comparison.className="lx-card";
  root.append(comparison);
  function renderExecution(l){
    const s=ctx.s,r=ctx.budget(s),prefill=s.phase==="prefill",draft=s.phase==="draft";
    mark(app,"phase",s.phase);
    const q=l.draft ? (draft ? s.b*s.nextn : 0) : draft?0:prefill?(n<20?r.work:r.decoder):r.queries;
    const note=l.draft ? (prefill?"预填充只播种草稿窗口，不做完整草稿前向。":draft?
       (s.nextn?"三层草稿接收主干特征，生成下一轮候选。":"未启用推测。"):"先由目标模型验证前一轮草稿。"):
       draft?(l.dspark_target?"当前层提供特征，交给草稿分支。":"此阶段不重复执行主干。"):
       prefill&&n===20?`新增 ${num(r.fresh)} 个位置，重放 ${r.replay} 行不重复计入历史。仅尾部查询。`:
       prefill?`每请求新增 ${num(r.fresh)}，重放 ${r.replay}，编码器执行 ${num(r.work)} 行。`:"按一个 DP 副本算，动态验证显示行数上限。";
    const size=!q?"本阶段无新增查询":l.draft?`${num(q)} 个草稿位置`:`[${num(q)}, 4, 5120]`;
    el(".lx-layer-exec").innerHTML=`<div><b>${size} · BF16</b><span>${note}</span></div>
      <small>${s.reuse&&s.fp4?"图示为模型的静态依赖，行数为逻辑工作量。":"反事实仅在容量推演中生效，层图保留原始结构。"}${s.cp>1?"CP 重排前。":""}</small>`;
    const origin=l.draft?"model_executor/models/v4_modules/builder.py#L108-L124":l.eng?"model_executor/models/decoder_layer.py#L111-L118":
      l.m==="Reindex"?"model_executor/models/v4_modules/index_attn.py#L96-L118":"model_executor/models/v4_modules/attn.py#L719-L728";
    comparison.innerHTML=`<div class="lx-cardline"><h2>同一份缓存，三种读法</h2><span class="lx-tag">点击层号定位</span></div>
      <div class="lx-three">${[20,24,25].map((id,i)=>`<button type="button" data-layer-jump="${id}" aria-pressed="${n===id}">
        <b>L${id}　${layers[id].m}</b><span>KV 源 L${layers[id].k} · 索引源 L${layers[id].t}</span><small>${["写入全局 KV，产生候选池","在候选池内重新打分","按已有位置取值，仍计算自己的查询"][i]}</small></button>`).join("")}</div>
      <div class="lx-links">${src("DeepInfer","deepinfer/"+origin,"L"+l.n+" 实现入口")}
      ${l.draft?chapter("05","草稿模型"):l.eng?chapter("04","嵌入与干预"):l.m==="Reindex"?chapter("10","稀疏选择"):chapter("06","注意力算子")}
      ${chapter("10B","逐步读一层")}${hop("kvcalc","带入容量模型")}${hop("tracer","沿请求追踪")}</div>`;
  }
  comparison.onclick=e=>{const b=e.target.closest("[data-layer-jump]");if(b){choose(+b.dataset.layerJump);app.scrollIntoView({block:"start"});}};
  ctx.buttons(app,"data-phase",phase=>{
    ctx.commit({phase});
    choose(phase==="draft"?40:n>=40?24:n);
  });

  function transport() {
    const b = el("[data-play]");
    b.querySelector("path").setAttribute("d", timer ? "M5 4h3v12H5zM12 4h3v12h-3z" : "M5 3.5 16 10 5 16.5Z");
    const name = timer ? "暂停播放" : "逐层播放";
    b.querySelector("span").textContent = name;
    b.setAttribute("aria-label", name);
    el("[data-speed]").textContent = speed + "×";
    el("[data-speed]").setAttribute("aria-label", `切换播放速度，当前 ${speed} 倍`);
    el('[data-step="-1"]').disabled = n === 0;
    el('[data-step="1"]').disabled = n === last;
  }
  function paint() {
    const l = layers[n];
    ctx.commit({layer:n,lens,info});
    renderExecution(l);
    el("select").value = n;
    el(".phase").textContent = l.stage;
    el(".mode").textContent = l.m;
    art.setAttribute("aria-label", description(l));
    el(".insight").innerHTML = describe(l);
    el(".increment").innerHTML = `全局缓存增量 <strong>+${l.add} B/tok</strong>`;
    all("[data-lens]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lens === lens)));
    all(".bank").forEach((b) => b.classList.toggle("current", b.dataset.bank === l.stage));
    all(".col").forEach((b) => {
      const d = Number(b.dataset.pick);
      b.setAttribute("aria-pressed", String(d === n));
      b.classList.toggle("nextTo", Math.abs(n - d) === 1 && layers[d].stage === l.stage && !l.draft);
    });
    all("[data-k]").forEach((b) => b.classList.toggle("active", Number(b.dataset.k) === l.k));
    all("[data-t]").forEach((b) => b.classList.toggle("active", Number(b.dataset.t) === l.t));
    draw();
    updateInfo();
    transport();
  }
  function stop() {
    clearInterval(timer);
    timer = null;
    transport();
  }
  function run() {
    stop();
    if (n === last) {
      n = 0;
      if(ctx.s.phase==="draft")ctx.commit({phase:"decode"});
      paint();
    }
    timer = setInterval(() => {
      if (!app.isConnected || document.hidden) {
        stop();
        return;
      }
      n++;
      if(n===config.num_hidden_layers && ctx.s.phase==="decode")ctx.commit({phase:"draft"});
      if (n >= last) stop();
      paint();
    }, 1650 / speed);
    transport();
  }
  function choose(id) {
    if (!Number.isInteger(id) || id < 0 || id > last) return;
    const focused = app.contains(document.activeElement) ? document.activeElement : null;
    stop();
    n = id;
    if(n>=config.num_hidden_layers && ctx.s.phase==="decode")ctx.commit({phase:"draft"});
    if(n<config.num_hidden_layers && ctx.s.phase==="draft" && !layers[n].dspark_target)ctx.commit({phase:"decode"});
    paint();
    if (focused && !focused.isConnected) el('.col[aria-pressed="true"]').focus({ preventScroll: true });
  }

  app.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn || btn.disabled) return;
    const d = btn.dataset;
    if ("pick" in d) choose(Number(d.pick));
    else if ("step" in d) choose(n + Number(d.step));
    else if ("play" in d) {
      if (timer) stop();
      else run();
    } else if ("speed" in d) {
      speed = speed === 1 ? 2 : speed === 2 ? 0.5 : 1;
      if (timer) run();
      else transport();
    } else if ("info" in d) {
      stop();
      info = d.info === info ? "" : d.info;
      ctx.commit({info});
      updateInfo();
      if (info) el(".extra").scrollIntoView({ block: "nearest" });
    } else if ("lens" in d) {
      lens = d.lens;
      paint();
    }
  });
  el("select").addEventListener("change", (e) => choose(+e.target.value));
  app.addEventListener("keydown", (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.target.matches("select")) return;
    if (e.key === "Escape") {
      stop();
      return;
    }
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    choose(n + (e.key === "ArrowRight" ? 1 : -1));
    if (e.target.closest(".rows") || !e.target.isConnected)
      el('.col[aria-pressed="true"]').focus({ preventScroll: true });
  });

  const workspace = root.closest(".workspace");
  workspace.classList.add("layer-lab");
  paint();
  const observer = new ResizeObserver(draw);
  observer.observe(art);
  return () => {
    clearInterval(timer);
    observer.disconnect();
    workspace.classList.remove("layer-lab");
    root.replaceChildren();
  };
};
