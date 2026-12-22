/* Offline CloverOS ROS 2 documentation interactions: search, theme, copy buttons, mobile nav */
(() => {
  "use strict";

  const root = document.documentElement;
  // Browsers may block storage when opening an HTML file directly.
  let savedTheme;
  try {
    savedTheme = localStorage.getItem("clover-docs-theme");
  } catch {
    savedTheme = null;
  }
  if (savedTheme === "light" || savedTheme === "dark") {
    root.setAttribute("data-theme", savedTheme);
  }

  const themeBtn = document.getElementById("theme-toggle");
  function syncThemeLabel() {
    if (!themeBtn) return;
    const isLight = root.getAttribute("data-theme") === "light";
    themeBtn.textContent = isLight ? "Тёмная тема" : "Светлая тема";
  }
  syncThemeLabel();

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
      root.setAttribute("data-theme", next);
      try {
        localStorage.setItem("clover-docs-theme", next);
      } catch {
        // Keep the theme for the current page when storage is unavailable.
      }
      syncThemeLabel();
    });
  }

  const sidebar = document.getElementById("docs-sidebar");
  const backdrop = document.getElementById("docs-backdrop");
  const menuBtn = document.getElementById("menu-toggle");
  function toggleMenu(force) {
    if (!sidebar || !backdrop) return;
    const open = force !== undefined ? force : !sidebar.classList.contains("open");
    sidebar.classList.toggle("open", open);
    backdrop.classList.toggle("open", open);
  }
  if (menuBtn) menuBtn.addEventListener("click", () => toggleMenu());
  if (backdrop) backdrop.addEventListener("click", () => toggleMenu(false));

  function tokenPattern(rules, flags = "gm") {
    return new RegExp(
      Object.entries(rules).map(([kind, pattern]) => "(?<" + kind + ">" + pattern.source + ")").join("|"),
      flags,
    );
  }

  const configTokens = tokenPattern({
    comment: /[#;].*/,
    section: /^[ \t]*\[[^\]\r\n]+\]/,
    key: /\b[\w.-]+(?=[ \t]*(?::(?!\/)|=))/,
    string: /"(?:\\.|[^"\\\r\n])*"|'(?:''|[^'\r\n])*'/,
    keyword: /\b(?:true|false|null|yes|no|on|off)\b/,
    number: /[+-]?\b(?:0x[\da-f]+|\d+(?:\.\d+)?(?:e[+-]?\d+)?)\b/,
  }, "gim");
  const shellVariable = /\$(?:\{[^}\r\n]+\}|[A-Za-z_]\w*|[0-9?#!$@*-])/;
  const shellExpansion = new RegExp("\\\\.|(" + shellVariable.source + ")", "g");
  const syntax = {
    python: tokenPattern({
      comment: /#.*/,
      string: /(?:\b(?:[bBfF][rR]|[rR][bBfF]|[bBrRfFuU]))?(?:"""(?:\\[\s\S]|(?!""")[^\\])*"""|'''(?:\\[\s\S]|(?!''')[^\\])*'''|"(?:\\[\s\S]|[^"\\\r\n])*"|'(?:\\[\s\S]|[^'\\\r\n])*')/,
      decorator: /^[ \t]*@[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*/,
      keyword: /\b(?:def|class|import|from|as|return|if|elif|else|for|while|try|except|finally|with|pass|break|continue|True|False|None|and|or|not|in|is|lambda|yield|raise|async|await|assert|del|global|nonlocal)\b/,
      number: /(?<!\w)(?:0[xX][\da-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:[eE][+-]?\d[\d_]*)?)[jJ]?(?!\w)/,
      builtin: /(?<!\.)\b(?:abs|all|any|bool|dict|enumerate|float|int|len|list|max|min|object|open|print|range|round|set|str|sum|super|tuple|type|zip|Exception|KeyboardInterrupt|RuntimeError|TimeoutError|ValueError|__name__)\b/,
      call: /\b[A-Za-z_]\w*(?=[ \t]*\()/,
    }),
    bash: tokenPattern({
      escape: /\\./,
      comment: /(?<![^\s;|&(])#.*/,
      string: /"(?:\\[\s\S]|[^"\\])*"|'[^']*'/,
      variable: shellVariable,
      flag: /(?<![\w-])--?[A-Za-z][\w-]*/,
      keyword: /\b(?:if|then|else|elif|fi|for|in|do|done|while|case|esac|function|export|source|exec)\b/,
      command: /(?<![\w/-])(?:sudo|ros2|rosrun|rostopic|rosservice|rosnode|systemctl|journalctl|python3?|bash|cd|ls|cat|nano|echo|chmod|sha256sum|shasum|ssh|passwd|apt(?:-get)?|colcon|genmap|i2cdetect|rpicam-hello|clover-(?:led|telemetry|land|show)|rviz2|rqt)(?![\w/-])/,
    }),
    yaml: configTokens,
    ini: configTokens,
    text: /(?<comment>#.*)|(?<number>[+-]?\b\d+(?:\.\d+)?\b)/g,
  };

  function appendToken(fragment, kind, value) {
    const span = document.createElement("span");
    span.className = "syntax-" + kind;
    span.textContent = value;
    fragment.append(span);
  }

  function highlight(codeEl, language) {
    if (!Object.hasOwn(syntax, language)) return;
    const source = codeEl.textContent;
    const fragment = document.createDocumentFragment();
    let offset = 0;
    for (const match of source.matchAll(syntax[language])) {
      fragment.append(document.createTextNode(source.slice(offset, match.index)));
      const kind = Object.keys(match.groups).find((key) => match.groups[key] !== undefined);
      const value = match[0];
      if (kind === "escape") {
        fragment.append(document.createTextNode(value));
      } else if (language === "bash" && kind === "string" && value.startsWith('"')) {
        let start = 0;
        // Consume escaped characters before looking for expansion inside double quotes.
        for (const part of value.matchAll(shellExpansion)) {
          if (!part[1]) continue;
          appendToken(fragment, "string", value.slice(start, part.index));
          appendToken(fragment, "variable", part[0]);
          start = part.index + part[0].length;
        }
        appendToken(fragment, "string", value.slice(start));
      } else {
        appendToken(fragment, kind, value);
      }
      offset = match.index + value.length;
    }
    fragment.append(document.createTextNode(source.slice(offset)));
    codeEl.replaceChildren(fragment);
  }

  document.querySelectorAll(".code-block pre code").forEach((codeEl) => {
    const label = codeEl.closest(".code-block")?.querySelector(".code-head span");
    if (label) highlight(codeEl, label.textContent.trim().toLowerCase());
  });

  // Copy the original text, including whitespace and decoded entities.
  document.querySelectorAll(".code-copy").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const codeEl = btn.closest(".code-block")?.querySelector("pre code");
      if (!codeEl) return;
      const text = codeEl.textContent || "";
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
        } else {
          const area = document.createElement("textarea");
          area.value = text;
          area.style.position = "fixed";
          area.style.opacity = "0";
          document.body.appendChild(area);
          area.select();
          document.execCommand("copy");
          area.remove();
        }
        const prev = btn.textContent;
        btn.textContent = "Скопировано";
        window.setTimeout(() => { btn.textContent = prev; }, 1400);
      } catch (_err) {
        btn.textContent = "Ошибка";
      }
    });
  });

  // Offline search
  const searchInput = document.getElementById("docs-search");
  const resultsBox = document.getElementById("docs-search-results");
  if (searchInput && resultsBox) {
    const pages = Array.isArray(window.CLOVER_DOCS_INDEX) ? window.CLOVER_DOCS_INDEX : [];

    function makeSnippet(text, query) {
      const lower = text.toLocaleLowerCase();
      const idx = lower.indexOf(query);
      if (idx < 0) return text.slice(0, 110) + (text.length > 110 ? "…" : "");
      const start = Math.max(0, idx - 36);
      const end = Math.min(text.length, idx + query.length + 72);
      return (start > 0 ? "…" : "") + text.slice(start, end) + (end < text.length ? "…" : "");
    }

    function runSearch() {
      const raw = searchInput.value.trim();
      const query = raw.toLocaleLowerCase().replace(/^clover(?:client)?\./, "").replace(/\(\)$/, "");
      resultsBox.replaceChildren();
      if (query.length < 2) {
        resultsBox.classList.remove("open");
        return;
      }
      const tokens = query.split(/\s+/).filter(Boolean);
      const scored = [];
      for (const page of pages) {
        const hayTitle = (page.title || "").toLocaleLowerCase();
        const hayBody = (page.text || "").toLocaleLowerCase();
        if (!tokens.every((tok) => hayTitle.includes(tok) || hayBody.includes(tok))) continue;
        let score = 0;
        for (const tok of tokens) {
          if (hayTitle.includes(tok)) score += 10;
          if (hayBody.includes(tok)) score += 2;
        }
        const heading = page.headings?.find(({ title }) => title.toLocaleLowerCase() === query);
        if (heading) score += 20;
        scored.push({ page, heading, score });
      }
      scored.sort((a, b) => b.score - a.score);
      if (!scored.length) {
        const empty = document.createElement("div");
        empty.className = "search-empty";
        empty.textContent = "Ничего не найдено";
        resultsBox.append(empty);
      } else {
        for (const { page, heading } of scored.slice(0, 8)) {
          const link = document.createElement("a");
          link.className = "search-item";
          link.href = heading ? page.href + "#" + heading.id : page.href;
          link.addEventListener("click", () => {
            toggleMenu(false);
            resultsBox.classList.remove("open");
          });
          const title = document.createElement("span");
          title.className = "search-item-title";
          title.textContent = page.title;
          const snippet = document.createElement("span");
          snippet.className = "search-item-snippet";
          snippet.textContent = makeSnippet(page.text || "", tokens[0]);
          link.append(title, snippet);
          resultsBox.append(link);
        }
      }
      resultsBox.classList.add("open");
    }

    searchInput.addEventListener("input", runSearch);
    searchInput.addEventListener("focus", runSearch);
    document.addEventListener("click", (ev) => {
      if (!resultsBox.contains(ev.target) && ev.target !== searchInput) {
        resultsBox.classList.remove("open");
      }
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") resultsBox.classList.remove("open");
    });
  }
})();
