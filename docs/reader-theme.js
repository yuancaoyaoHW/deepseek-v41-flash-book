/* Run in <head> before painting the reader. "system" stores intent, while
   data-theme always names a concrete palette used by the rest of the book. */
window.ReaderTheme = (() => {
  "use strict";
  const key = "dsv41_theme";
  const root = document.documentElement;
  const system = window.matchMedia("(prefers-color-scheme: dark)");
  const names = {light:"亮色", dark:"暗色", system:"跟随系统"};
  const normalize = value => Object.hasOwn(names, value) ? value : "system";
  let mode = "system";
  try { mode = normalize(localStorage.getItem(key)); } catch { /* session only */ }
  const resolve = () => mode === "system" ? (system.matches ? "dark" : "light") : mode;

  // Keep both offline highlight styles cached. Switching media does not
  // discard the current selection, code folds, or horizontal scroll.
  const dark = document.getElementById("hljs-theme");
  const light = dark.cloneNode(false);
  light.removeAttribute("id");
  light.href = "./vendor/hljs/styles/github.min.css";
  light.media = "not all";
  dark.after(light);
  function paint(theme) {
    root.dataset.theme = theme;
    root.dataset.themeMode = mode;
    root.style.colorScheme = theme;
    const [active, other] = theme === "dark" ? [dark,light] : [light,dark];
    other.removeAttribute("id");
    other.media = "not all";
    active.id = "hljs-theme";
    active.media = "all";
  }
  paint(resolve());

  const icons = {
    light:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
    dark:'<path d="M20.9 13.4A9 9 0 0 1 10.6 3.1 9 9 0 1 0 20.9 13.4Z"/>',
    system:'<rect x="2" y="4" width="20" height="14" rx="2"/><path d="M12 18v3m-5 0h10"/>'
  };
  const icon = name => `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name]}</svg>`;

  function mount(configureMermaid, palettes) {
    const toggle = document.getElementById("btn-theme-toggle");
    const options = document.getElementById("reader-theme-options");
    const pop = document.createElement("div");
    pop.id = "reader-theme-picker";
    pop.hidden = true;
    document.body.append(pop);
    const buttons = [];
    for (const group of [options, pop]) {
      group.classList.add("reader-theme-group");
      group.setAttribute("role", "group");
      group.setAttribute("aria-label", "阅读主题");
      group.innerHTML = Object.entries(names).map(([value, label]) =>
        `<button type="button" data-theme-choice="${value}">${icon(value)}${label}</button>`).join("");
      for (const button of group.children) {
        buttons.push(button);
        button.onclick = () => {
          apply(button.dataset.themeChoice, true);
          if (group === pop) close(true);
        };
      }
    }

    let palette;
    function apply(next, save = false) {
      mode = normalize(next);
      if (save) {
        try { localStorage.setItem(key, mode); } catch { /* retain this tab's choice */ }
      }
      const theme = resolve();
      paint(theme);
      if (theme !== palette) {
        palette = theme;
        // Mermaid 13 exposes theme variables on flowchart and sequence SVG.
        // Set them on the root so open diagrams and the lightbox retain their
        // viewBox, scroll and zoom. The export helper snapshots these variables.
        for (const [name, value] of Object.entries(palettes[theme])) {
          if (typeof value === "string" && value.startsWith("#")) {
            root.style.setProperty("--mermaid-" + name, value);
          }
        }
        root.style.setProperty("--mermaid-flowchartEdgeLabelColor", palettes[theme].textColor);
        configureMermaid(theme);
      }
      for (const button of buttons) {
        button.setAttribute("aria-pressed", String(button.dataset.themeChoice === mode));
      }
      const nextTheme = theme === "dark" ? "light" : "dark";
      const current = mode === "system" ? "跟随系统，当前" + names[theme] : names[theme];
      toggle.innerHTML = icon(nextTheme);
      toggle.title = `切换至${names[nextTheme]}（${current}），长按或按 ↓ 选择主题`;
      toggle.setAttribute("aria-label", toggle.title);
    }
    apply(mode);
    system.addEventListener("change", () => { if (mode === "system") apply(mode); });
    window.addEventListener("storage", event => {
      if (event.key === key || event.key === null) apply(event.newValue);
    });

    // A tap is always a quick override. The same three choices are also
    // discoverable in the sidebar without needing any pointer gesture.
    toggle.setAttribute("aria-controls", pop.id);
    toggle.setAttribute("aria-expanded", "false");
    toggle.setAttribute("aria-keyshortcuts", "ArrowDown");
    let timer, held = false;
    function close(restoreFocus) {
      pop.hidden = true;
      toggle.setAttribute("aria-expanded", "false");
      if (restoreFocus) toggle.focus({preventScroll:true});
    }
    function open() {
      pop.hidden = false;
      toggle.setAttribute("aria-expanded","true");
      pop.querySelector('[aria-pressed="true"]').focus({preventScroll:true});
    }
    toggle.addEventListener("click", event => {
      if (held && event.detail) { held = false; return; }
      if (!pop.hidden) { close(true); return; }
      apply(resolve() === "dark" ? "light" : "dark", true);
    });
    toggle.addEventListener("keydown", event => {
      if (event.key === "ArrowDown") { event.preventDefault(); open(); }
    });
    toggle.addEventListener("contextmenu", event => {
      event.preventDefault();
      clearTimeout(timer);
      held = event.pointerType === "touch";
      open();
    });
    toggle.addEventListener("pointerdown", event => {
      held = false;
      if (event.isPrimary && event.button === 0) {
        timer = setTimeout(() => { held = true; open(); }, 550);
      }
    });
    for (const name of ["pointerup","pointercancel","pointerleave"]) {
      toggle.addEventListener(name, () => clearTimeout(timer));
    }
    document.addEventListener("keydown", event => {
      if (!pop.hidden && event.key === "Escape") {
        event.stopPropagation();
        close(true);
      }
    });
    // Safari can blur the active button before a tap triggers click.
    // Dismiss based on the new target instead of focusout.relatedTarget.
    const dismiss = event => {
      if (!pop.hidden && !pop.contains(event.target) && !toggle.contains(event.target)) close(false);
    };
    document.addEventListener("pointerdown", dismiss);
    document.addEventListener("focusin", dismiss);
  }
  return {mount};
})();
