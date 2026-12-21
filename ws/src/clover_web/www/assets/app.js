/* Local-only flight dashboard; all scripts and styles are served by nginx. */
(() => {
  "use strict";

  const topicLabels = {
    "/main_camera/image_raw": "main",
    "/main_camera/image_raw_throttled": "HD",
    "/aruco_detect/debug": "aruco detect debug",
    "/optical_flow/debug": "optical flow",
    "/aruco_map/image": "Карта ArUco",
  };
  const mapUrl = "/api/aruco_map.png";
  const encodeTopicPath = (topic) => String(topic).split("/").map(encodeURIComponent).join("/");
  const streamUrl = (topic) => {
    if (topic === "/aruco_map/image") return mapUrl;
    const type = topic === "/main_camera/image_raw_throttled" ? "ros_compressed" : "mjpeg";
    return `/stream/stream?topic=${encodeTopicPath(topic)}&type=${type}&qos_profile=sensor_data`;
  };
  const byId = (id) => document.getElementById(id);
  const state = {
    status: null,
    telemetry: null,
    topicTimer: null,
    topicRequest: null,
    topicSignature: null,
    topics: [],
    page: null,
    three: null,
    calibrationThree: null,
    mapMarkers: [],
    mapBounds: null,
    mapStatusSignature: null,
    mapRequest: null,
    mapGeometrySignature: null,
    mapTextureRevision: null,
    mapTextureRequest: null,
    logs: { paused: false, rows: [], timer: 0, generation: 0, running: false },
  };
  const poseStream = { socket: null, pending: null, reconnect: 0, animation: 0, page: null,
    socketPage: null, lastFrame: 0, lastSample: 0, lastReadout: 0 };
  const attitudeReadout = window.THREE ? new THREE.Euler(0, 0, 0, "ZYX") : null;
  const readoutQuaternion = window.THREE ? new THREE.Quaternion() : null;
  let droneLoad, glowTexture, rotorTexture;

  const themeKey = "clover-docs-theme";
  const themeRoot = document.documentElement;
  const themeToggle = byId("theme-toggle");
  function applyTheme(theme) {
    const light = theme === "light";
    themeRoot.dataset.theme = light ? "light" : "dark";
    themeToggle.textContent = light ? "☾" : "☀";
    themeToggle.title = light ? "Тёмная тема" : "Светлая тема";
    themeToggle.setAttribute("aria-pressed", String(light));
    const palette = getComputedStyle(themeRoot);
    document.querySelector('meta[name="theme-color"]').content = palette.getPropertyValue("--bg").trim();

    const background = palette.getPropertyValue("--scene-bg").trim();
    for (const model of [state.three, state.calibrationThree]) {
      if (!model) continue;
      model.scene.background.set(background);
      applyDroneTheme(model, light);
    }
    state.calibrationThree?.horizon.material.color.set(palette.getPropertyValue("--grid-center").trim());
    if (state.three) {
      const { grid, gridDivisions } = state.three;
      const colors = grid.geometry.attributes.color;
      const center = new THREE.Color(palette.getPropertyValue("--grid-center").trim());
      const line = new THREE.Color(palette.getPropertyValue("--grid-line").trim());
      for (let i = 0; i < colors.count; i += 4) {
        const color = i / 4 === gridDivisions / 2 ? center : line;
        for (let j = i; j < i + 4; j++) colors.setXYZ(j, color.r, color.g, color.b);
      }
      colors.needsUpdate = true;
    }
  }

  function savedTheme() {
    try { return localStorage.getItem(themeKey); } catch { return null; }
  }

  themeToggle.addEventListener("click", () => {
    const theme = themeRoot.dataset.theme === "light" ? "dark" : "light";
    try { localStorage.setItem(themeKey, theme); } catch { /* Storage is optional. */ }
    applyTheme(theme);
  });
  window.addEventListener("storage", (event) => {
    if (event.key === themeKey || event.key === null) applyTheme(savedTheme());
  });
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) applyTheme(savedTheme());
  });
  applyTheme(savedTheme());

  function terminalUrl(path) {
    if (themeRoot.dataset.theme !== "light") return path;
    const palette = getComputedStyle(themeRoot);
    const foreground = palette.getPropertyValue("--text").trim();
    const theme = {
      background: palette.getPropertyValue("--surface").trim(),
      foreground,
      cursor: foreground,
      black: foreground,
      white: palette.getPropertyValue("--text-secondary").trim(),
    };
    return `${path}?theme=${encodeURIComponent(JSON.stringify(theme))}`;
  }

  function navigate(page) {
    if (state.page === page) return;
    state.page = page;
    document.querySelectorAll(".nav-item[data-page]").forEach((item) => {
      const active = item.dataset.page === page;
      item.classList.toggle("active", active);
      if (active) item.setAttribute("aria-current", "page");
      else item.removeAttribute("aria-current");
    });
    document.querySelectorAll(".page").forEach((item) => item.classList.toggle("active", item.id === `page-${page}`));
    const titles = {
      overview: "Обзор",
      topics: "Топики",
      images: "Изображения",
      visualization: "3D визуализация",
      calibration: "Калибровка",
      terminal: "Терминал",
      docs: "Документация",
      logs: "Логи",
    };
    byId("page-title").textContent = titles[page] || "Обзор";
    for (const group of ["overview", "images"]) {
      const image = byId(group + "-stream");
      if (page === group && image.dataset.loaded !== "true") {
        const selected = document.querySelector('[data-stream-group="' + group + '"] .stream-tab.active');
        if (selected) setStream(group, selected.dataset.topic);
      } else if (page !== group && image.dataset.loaded === "true") {
        image.removeAttribute("src");
        image.dataset.loaded = "false";
      }
    }
    const terminal = document.querySelector("#page-terminal iframe");
    if (page === "terminal" && !terminal.hasAttribute("src")) terminal.src = terminalUrl(terminal.dataset.src);
    if (page === "visualization") requestAnimationFrame(resizeScene);
    if (page === "calibration") requestAnimationFrame(resizeCalibrationScene);
    if (page === "topics") refreshTopics();
    else {
      stopTopicPreview();
      state.topicSignature = null;
    }
    syncPoseView();
    if (page === "logs") startLogsStream();
    else stopLogsStream();
  }

  function routeFromHash() {
    const page = location.hash.slice(1);
    const valid = [...document.querySelectorAll(".nav-item[data-page]")].some((item) => item.dataset.page === page);
    navigate(valid ? page : "overview");
  }
  window.addEventListener("hashchange", routeFromHash);

  function setStream(group, topic) {
    const isOverview = group === "overview";
    const image = byId(isOverview ? "overview-stream" : "images-stream");
    const name = byId(isOverview ? "overview-stream-name" : "images-stream-name");
    const open = byId(isOverview ? "overview-open" : "images-open");
    const empty = byId(isOverview ? "overview-empty" : "images-empty");
    const label = topicLabels[topic] || topic;
    const url = streamUrl(topic);
    document.querySelectorAll(`[data-stream-group="${group}"] .stream-tab`).forEach((tab) => tab.classList.toggle("active", tab.dataset.topic === topic));
    if (name) name.textContent = label;
    open.href = url;
    empty.textContent = `Ожидание ${label}`;
    image.onerror = () => { empty.textContent = `Поток ${label} недоступен`; };
    image.onload = () => { empty.textContent = ""; };
    image.src = url;
    image.classList.toggle("map-image", topic === "/aruco_map/image");
    image.dataset.loaded = "true";
    image.dataset.topic = topic;
  }

  document.querySelectorAll("[data-stream-group]").forEach((group) => {
    group.querySelectorAll(".stream-tab").forEach((tab) => tab.addEventListener("click", () => { if (!tab.disabled) setStream(group.dataset.streamGroup, tab.dataset.topic); }));
    const first = group.querySelector(".stream-tab");
    if (first && group.dataset.streamGroup === "images") {
      byId("images-stream-name").textContent = topicLabels[first.dataset.topic] || first.dataset.topic;
      byId("images-open").href = streamUrl(first.dataset.topic);
      byId("images-stream").dataset.topic = first.dataset.topic;
    }
  });

  function setConnection(online, label, fcuConnected = null) {
    if (!online) byId("kill-switch-badge").hidden = true;
    byId("backend-dot").className = `live-dot ${online ? "online" : "offline"}`;
    const fcuOnline = online && fcuConnected !== false;
    byId("status-dot").className = `live-dot ${fcuOnline ? "online" : "offline"}`;
    byId("backend-label").textContent = online ? "ROS 2 подключён" : "Нет связи с бэкендом";
    byId("fcu-label").textContent = label || (online ? "FCU: ожидание" : "Ожидание FCU");
  }

  function renderWifi(wifi = {}) {
    const clients = Array.isArray(wifi.clients) ? wifi.clients : [];
    if (wifi.mode === "ap") {
      byId("wifi-main").textContent = "Точка доступа";
      byId("wifi-detail").textContent = clients.length ? `${clients.length} клиент(ов) · ${clients.join(", ")}` : (wifi.ssid || "Клиенты не подключены");
    } else if (wifi.mode === "client") {
      byId("wifi-main").textContent = "Клиент";
      byId("wifi-detail").textContent = wifi.ssid || "Сеть подключена";
    } else {
      byId("wifi-main").textContent = "Нет сети";
      byId("wifi-detail").textContent = "NetworkManager недоступен";
    }
  }

  function refreshMap(revision) {
    const image = byId("map-preview");
    const fallback = byId("map-disabled");
    const openLink = byId("map-open");
    if (!revision) {
      clearFloorMapTexture();
      image.removeAttribute("src");
      fallback.classList.add("visible");
      if (openLink) openLink.href = mapUrl;
      return;
    }
    const url = mapUrl + "?v=" + encodeURIComponent(revision);
    if (openLink) openLink.href = url;
    if (image.getAttribute("src") === url) return;
    image.onload = () => { fallback.classList.remove("visible"); };
    image.onerror = () => { fallback.classList.add("visible"); };
    image.src = url;
  }

  let lastStatusAt = -Infinity;
  function renderStatus(data) {
    lastStatusAt = performance.now();
    state.status = data;

    if (data.image_version) {
      const version = String(data.image_version);
      byId("image-version").textContent = version;
      byId("footer-version").textContent = version;
      if (document.title !== version) document.title = version;
    }

    const fcu = data.fcu || {};
    setConnection(true, fcu.connected ? (fcu.armed ? "FCU · armed" : "FCU · disarmed") :
      (data.starting ? "FCU · запуск" : "FCU · нет связи"), Boolean(fcu.connected));
    byId("kill-switch-badge").hidden = !fcu.kill_switch;
    renderWifi(data.wifi);

    const map = data.aruco_map || {};
    byId("map-preview-panel").style.display = map.enabled ? "" : "none";
    byId("map-enabled-badge").textContent = map.enabled ? "ВКЛ" : "ВЫКЛ";
    byId("map-enabled-badge").classList.toggle("on", Boolean(map.enabled));
    byId("map-title").textContent = map.filename || "Карта меток";
    refreshMap(map.enabled ? map.image_revision : null);
    if (activePosePage() === "visualization") refreshSceneMap(map);
    const markerSize = Number(map.marker_size_m || 0);
    const metaText = map.enabled
      ? `${map.marker_count || 0} меток · ${markerSize.toFixed(2)} м · словарь ${map.dictionary ?? "—"}`
      : "Отключена";
    byId("map-meta").textContent = metaText;
    byId("aruco-main").textContent = map.enabled ? (map.filename || "Включена") : "Выкл";
    byId("aruco-detail").textContent = metaText;

    const battery = data.battery || {};
    byId("battery-main").textContent = battery.available && Number.isFinite(battery.percentage)
      ? `${battery.percentage.toFixed(0)}%`
      : "—";
    byId("battery-detail").textContent = battery.available && Number.isFinite(battery.voltage)
      ? `${battery.voltage.toFixed(2)} В`
      : "Нет данных";
    const range = data.rangefinder || {};
    byId("range-main").textContent = range.enabled ? (range.formatted || "—") : "—";
    const rangeDetails = { offline: "Нет данных", invalid: "Некорректное измерение", ground: "На земле" };
    byId("range-detail").textContent = range.enabled ? (rangeDetails[range.status] || "Лазерный дальномер") : "Отключён";
    const cpu = data.cpu || {};
    byId("cpu-main").textContent = Number.isFinite(cpu.temperature_c) ? `${cpu.temperature_c.toFixed(1)} °C` : "—";
    byId("cpu-detail").textContent = Number.isFinite(cpu.load_pct) ? `CPU ${cpu.load_pct.toFixed(0)}%` : "CPU —";
    renderCritical(data.critical_errors || []);
    renderStreamAvailability(data.features || {});
    renderCalibrationStatus(data.calibration || {}, fcu);
  }

  function renderStreamAvailability(features = {}) {
    const checks = {
      "/optical_flow/debug": features.optical_flow !== false,
      "/aruco_detect/debug": features.aruco_detect !== false,
      "/aruco_map/image": features.aruco_map !== false,
    };
    for (const [topic, enabled] of Object.entries(checks)) {
      document.querySelectorAll(`.stream-tab[data-topic="${topic}"]`).forEach((tab) => {
        tab.disabled = !enabled;
        const unavailable = topic === "/aruco_map/image" ? "Карта ArUco недоступна" : "Модуль отключён в ~/clover.yaml";
        tab.title = enabled ? "" : unavailable;
        if (!enabled && tab.classList.contains("active")) {
          const groupEl = tab.closest("[data-stream-group]");
          const fallbackTab = groupEl?.querySelector(".stream-tab:not(:disabled)");
          if (groupEl && fallbackTab) {
            tab.classList.remove("active");
            fallbackTab.classList.add("active");
            if (state.page === groupEl.dataset.streamGroup) setStream(groupEl.dataset.streamGroup, fallbackTab.dataset.topic);
          }
        }
      });
    }
  }

  function renderCalibrationStatus(calibration = {}, fcu = {}) {
    const connected = Boolean(fcu.connected ?? calibration.connected);
    const armed = Boolean(connected ? (fcu.armed ?? calibration.armed) : calibration.armed);
    const calibrating = calibration.state === "calibrating";
    const paused = Boolean(calibration.paused) || calibration.state === "paused";
    const fcuBadge = byId("calibration-fcu-badge");
    if (fcuBadge.dataset.connected !== String(connected)) {
      fcuBadge.dataset.connected = String(connected);
      fcuBadge.firstElementChild.className = `live-dot ${connected ? "online" : "offline"}`;
      fcuBadge.lastChild.textContent = connected ? "FCU подключён" : "Нет связи с FCU";
    }

    const armBadge = byId("calibration-arm-badge");
    armBadge.textContent = armed ? "ARMED" : "DISARMED";
    armBadge.classList.toggle("on", !armed && connected);
    armBadge.classList.toggle("armed", armed);
    const stateLabels = {
      waiting_boot: "Ожидание запуска",
      idle: "Ожидание",
      calibrating: "Идёт калибровка",
      paused: "Пауза",
      armed: "Заармлен",
      disconnected: "Нет связи",
    };
    const stateBadge = byId("calibration-state-badge");
    stateBadge.textContent = stateLabels[calibration.state] || "Ожидание запуска";
    stateBadge.classList.toggle("on", calibration.state === "idle");
    stateBadge.classList.toggle("working", calibrating);
    const seconds = Number(calibration.seconds_until_next);
    const hasCountdown = calibration.seconds_until_next !== null
      && calibration.seconds_until_next !== undefined
      && Number.isFinite(seconds);
    let countdown;
    if (calibrating) countdown = "Идёт калибровка...";
    else if (paused) countdown = "Пауза";
    else if (armed) countdown = "Заармлен";
    else if (hasCountdown) {
      const total = Math.max(0, Math.ceil(seconds));
      const clock = `${String(Math.floor(total / 60)).padStart(2, "0")}:${String(total % 60).padStart(2, "0")}`;
      countdown = `До следующей автокалибровки: ${clock}`;
    } else countdown = connected ? "Ожидание таймера" : "Нет связи с FCU";
    byId("calibration-countdown").textContent = countdown;
    byId("calibration-last-result").textContent = calibration.last_result || "Пока нет данных";
    byId("calibration-trigger").disabled = !connected || armed || calibrating;
    byId("calibration-pause").textContent = paused ? "Возобновить автокалибровку" : "Остановить автокалибровку";
  }

  async function sendCalibrationAction(path, body) {
    const feedback = byId("calibration-feedback");
    feedback.textContent = "Отправка команды…";
    feedback.classList.remove("error");
    try {
      const options = { method: "POST" };
      if (body !== undefined) {
        options.headers = { "Content-Type": "application/json" };
        options.body = JSON.stringify(body);
      }
      const response = await fetch(path, options);
      const result = await response.json();
      feedback.textContent = result.message || (result.success ? "Команда выполнена" : "Команда отклонена");
      feedback.classList.toggle("error", !response.ok || !result.success);
      if (result.success && path.endsWith("/pause") && state.status) {
        const calibration = state.status.calibration || {};
        state.status.calibration = {
          ...calibration,
          paused: result.paused,
          state: result.paused ? "paused" : "idle",
          seconds_until_next: result.paused ? calibration.seconds_until_next : calibration.interval_sec,
        };
        renderCalibrationStatus(state.status.calibration, state.status.fcu || {});
      }
    } catch (_error) {
      feedback.textContent = "Нет ответа от сервера калибровки";
      feedback.classList.add("error");
    }
  }

  byId("calibration-trigger").addEventListener("click", () => sendCalibrationAction("/api/calibration/trigger"));
  byId("calibration-pause").addEventListener("click", () => {
    const paused = Boolean(state.status?.calibration?.paused);
    sendCalibrationAction("/api/calibration/pause", { paused: !paused });
  });

  function renderCritical(alerts) {
    const banner = byId("critical-banner");
    const list = byId("critical-list");
    list.replaceChildren();
    banner.hidden = alerts.length === 0;
    for (const alert of alerts) {
      const row = document.createElement("div");
      row.className = "critical-item";
      const message = document.createElement("div");
      message.className = "critical-message";
      const title = document.createElement("span");
      title.className = "critical-title";
      title.textContent = alert.title || "Ошибка";
      const detail = document.createElement("span");
      detail.className = "critical-detail";
      detail.textContent = alert.detail || "";
      message.append(title, detail);
      row.append(message);
      if (alert.dismissible) {
        const dismiss = document.createElement("button");
        dismiss.className = "dismiss-alert";
        dismiss.type = "button";
        dismiss.textContent = "Скрыть";
        dismiss.setAttribute("aria-label", `Скрыть: ${alert.title || "ошибка"}`);
        dismiss.addEventListener("click", async () => {
          try {
            await fetch(`/api/errors/${encodeURIComponent(alert.code)}/dismiss`, { method: "POST" });
          } catch (_error) { /* websocket reconnect reports current state */ }
        });
        row.append(dismiss);
      }
      list.append(row);
    }
  }

  function renderTopics(topics) {
    const signature = JSON.stringify([byId("hide-mavlink").checked, topics]);
    if (signature === state.topicSignature) return;
    state.topicSignature = signature;
    stopTopicPreview();
    const container = byId("topic-list");
    const hideMavlink = byId("hide-mavlink").checked;
    const visible = topics.filter((topic) => !hideMavlink || !topic.name.startsWith("/mavros/"));
    container.replaceChildren();
    if (!visible.length) {
      const empty = document.createElement("p");
      empty.className = "empty-state";
      empty.textContent = "Активные топики не обнаружены";
      container.append(empty);
      return;
    }
    for (const topic of visible) {
      const row = document.createElement("div");
      row.className = "topic-row";
      const name = document.createElement("span");
      name.className = "topic-name";
      name.textContent = topic.name;
      const type = document.createElement("span");
      type.className = "topic-type";
      type.textContent = topic.type;
      const previewButton = document.createElement("button");
      previewButton.className = "topic-active";
      previewButton.type = "button";
      previewButton.textContent = "Показать";
      previewButton.setAttribute("aria-expanded", "false");
      row.append(name, type, previewButton);
      const sample = document.createElement("pre");
      sample.className = "topic-preview";
      sample.hidden = true;
      const wrapper = document.createElement("div");
      wrapper.className = "topic-row-wrap";
      wrapper.append(row, sample);
      previewButton.addEventListener("click", () => toggleTopicPreview(previewButton, sample, topic.name));
      container.append(wrapper);
    }
  }

  function stopTopicPreview() {
    clearInterval(state.topicTimer);
    state.topicTimer = null;
    state.topicRequest?.abort();
    state.topicRequest = null;
  }

  function toggleTopicPreview(button, panel, name) {
    const opening = panel.hidden;
    panel.hidden = !opening;
    button.setAttribute("aria-expanded", String(opening));
    button.textContent = opening ? "Скрыть" : "Показать";
    stopTopicPreview();
    if (!opening) return;
    const request = new AbortController();
    state.topicRequest = request;
    const refresh = async () => {
      if (state.page !== "topics" || document.hidden || request.signal.aborted) return;
      try {
        const response = await fetch(`/api/topic-preview?name=${encodeURIComponent(name)}`, { signal: request.signal });
        const data = await response.json();
        if (request.signal.aborted) return;
        panel.textContent = data.error || (data.message ? `${data.type}
${JSON.stringify(data.message, null, 2)}` : `${data.type}
Ожидание сообщения…`);
      } catch (_error) {
        if (request.signal.aborted) return;
        panel.textContent = "Предпросмотр недоступен";
      }
    };
    refresh();
    state.topicTimer = setInterval(refresh, 1000);
  }

  async function refreshTopics() {
    if (state.page !== "topics" || document.hidden) return;
    try {
      const response = await fetch("/api/topics");
      if (!response.ok) return;
      state.topics = await response.json();
      if (state.page === "topics") renderTopics(state.topics);
    } catch (_) { /* Retry while the Topics page is visible. */ }
  }
  byId("hide-mavlink").addEventListener("change", () => { state.topicSignature = null; renderTopics(state.topics); });
  window.setInterval(refreshTopics, 3000);

  let statusSocket;

  function reportStatusVisibility() {
    if (statusSocket?.readyState === WebSocket.OPEN) {
      statusSocket.send(document.hidden ? "hidden" : "visible");
    }
  }

  function connectStatusSocket() {
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    const socket = new WebSocket(`${scheme}://${location.host}/api/ws/status?topics=0&visibility=1`);
    statusSocket = socket;
    socket.addEventListener("open", reportStatusVisibility);
    socket.addEventListener("message", (event) => {
      try { renderStatus(JSON.parse(event.data)); } catch (error) { console.warn("Invalid dashboard payload", error); }
    });
    socket.addEventListener("close", () => {
      window.setTimeout(connectStatusSocket, 1800);
    });
    socket.addEventListener("error", () => socket.close());
  }

  setConnection(false);
  window.setInterval(() => {
    if (performance.now() - lastStatusAt > 8000) setConnection(false);
  }, 1000);
  connectStatusSocket();
  window.setInterval(() => { byId("clock").textContent = new Date().toLocaleTimeString("ru-RU", { hour12: false }); }, 1000);

  /* Session logs */
  const logs = state.logs;
  const logViewer = byId("log-viewer");
  const logFile = byId("log-file");
  const logWindow = 400;
  let searchTimer;

  function logStatus(label, ok = true) {
    const status = byId("logs-connection");
    status.querySelector(".live-dot").className = "live-dot " + (ok ? "online" : "offline");
    status.lastChild.textContent = label;
  }

  async function getLogJson(url) {
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) throw new Error("HTTP " + response.status);
    return response.json();
  }

  async function refreshLogFiles() {
    const files = await getLogJson("/api/logs/files");
    if (!logs.running) return;
    const signature = files.map((file) => file.id).join();
    if (signature !== logs.fileSignature) {
      const selected = logFile.value;
      logs.fileSignature = signature;
      logFile.replaceChildren(new Option("Текущий сеанс", ""));
      for (const { id } of files) {
        const stamp = id.match(/(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})/);
        const date = stamp && new Date(stamp[1] + "-" + stamp[2] + "-" + stamp[3] + "T" +
          stamp[4] + ":" + stamp[5] + ":" + stamp[6] + "Z");
        logFile.add(new Option(date ? date.toLocaleString("ru-RU") : id, id));
      }
      if (files.some((file) => file.id === selected)) logFile.value = selected;
    }
    const selected = logFile.value || files[0]?.id;
    if (selected !== logs.file) {
      logs.file = selected;
      resetLogWindow();
    } else if (!selected) renderLogWindow();
  }

  function resetLogWindow() {
    logs.generation++;
    logs.loading = null;
    logs.rows = [];
    logs.before = logs.after = null;
    logs.moreBefore = true;
    logs.moreAfter = false;
    renderLogWindow();
    if (logs.file && logs.running) loadLogPage("initial");
  }

  function renderLogWindow({ tail = false, anchor } = {}) {
    const fragment = document.createDocumentFragment();
    for (const record of logs.rows) {
      const row = document.createElement("div");
      row.className = "log-line severity-" + record.severity.toLowerCase();
      row.dataset.offset = record.offset;
      const stamp = Number(record.timestamp) / 1000;
      const clock = Number.isFinite(stamp) && stamp > 0
        ? new Date(stamp).toLocaleTimeString("ru-RU", { hour12: false }) : "—";
      row.textContent = clock + " [" + record.severity + "] [" + record.name + "] " + record.message;
      row.title = row.textContent;
      fragment.append(row);
    }
    if (!logs.rows.length) {
      const empty = document.createElement("div");
      empty.className = "log-placeholder";
      empty.textContent = logs.file ? "Строки не найдены" : "Сохранённых логов пока нет";
      fragment.append(empty);
    }
    logViewer.replaceChildren(fragment);
    if (tail) logViewer.scrollTop = logViewer.scrollHeight;
    else if (anchor) {
      const row = logViewer.querySelector('[data-offset="' + anchor.offset + '"]');
      if (row) logViewer.scrollTop = row.offsetTop + anchor.delta;
    }
    byId("logs-count").textContent = logs.rows.length + " строк в окне";
  }

  function currentLogAnchor() {
    const rows = [...logViewer.querySelectorAll(".log-line")];
    const row = rows.find((item) => item.offsetTop + item.offsetHeight > logViewer.scrollTop);
    return row ? { offset: row.dataset.offset, delta: logViewer.scrollTop - row.offsetTop } : null;
  }

  async function loadLogPage(direction) {
    if (!logs.file || !logs.running || logs.loading) return;
    const generation = logs.generation;
    const anchor = currentLogAnchor();
    const params = new URLSearchParams({
      file: logs.file, source: byId("log-source").value, level: byId("log-level").value,
      q: byId("log-search").value,
    });
    if (direction === "older" && logs.before !== null) params.set("before", logs.before);
    if (direction === "newer" && logs.after !== null) params.set("after", logs.after);
    const request = Symbol();
    logs.loading = request;
    try {
      const page = await getLogJson("/api/logs/page?" + params);
      if (!logs.running || logs.generation !== generation) return;
      if (direction !== "newer") {
        logs.before = page.cursor;
        logs.moreBefore = page.more;
        if (direction === "initial") logs.after = page.size;
        logs.rows.unshift(...page.rows);
        if (logs.rows.length > logWindow) {
          logs.rows.length = logWindow;
          logs.after = logs.rows.at(-1).end;
          logs.moreAfter = true;
        }
      } else {
        logs.rows.push(...page.rows);
        logs.after = page.cursor;
        logs.moreAfter = page.more;
        if (logs.rows.length > logWindow) {
          logs.rows.splice(0, logs.rows.length - logWindow);
          logs.before = logs.rows[0].offset;
          logs.moreBefore = true;
        }
      }
      if (page.rows.length || direction === "initial") {
        renderLogWindow({ tail: direction === "initial" ||
          (direction === "newer" && byId("log-autoscroll").checked), anchor });
      }
      logStatus(logFile.value ? "Архив" : (logs.paused ? "Пауза" : "Текущий сеанс"));
    } catch (_) {
      if (logs.running && logs.generation === generation) logStatus("Журнал недоступен", false);
    } finally {
      if (logs.loading === request) logs.loading = null;
    }
    if (logs.running && logs.generation === generation && logs.rows.length < 100 && logs.moreBefore &&
        logs.before !== null && direction !== "newer") loadLogPage("older");
  }

  function nearLogBottom() {
    return logViewer.scrollHeight - logViewer.clientHeight - logViewer.scrollTop < 140;
  }
  async function pollLogs() {
    if (!logs.running || logs.paused || document.hidden || logs.polling) return;
    logs.polling = true;
    try {
      await refreshLogFiles();
      if (logs.after !== null && nearLogBottom() && (!logFile.value || logs.moreAfter)) {
        loadLogPage("newer");
      }
    } catch (_) {
      if (logs.running) logStatus("Журнал недоступен", false);
    } finally {
      logs.polling = false;
    }
  }
  function startLogsStream() {
    logs.running = true;
    logs.file = undefined;
    logs.timer = setInterval(pollLogs, 2000);
    if (logs.paused) {
      refreshLogFiles().catch(() => logStatus("Журнал недоступен", false));
    } else pollLogs();
  }
  function stopLogsStream() {
    logs.running = false;
    logs.generation++;
    logs.loading = null;
    clearInterval(logs.timer);
  }

  logViewer.addEventListener("scroll", () => {
    if (!logs.running || logs.loading) return;
    if (logViewer.scrollTop < 140 && logs.moreBefore) loadLogPage("older");
    else if (nearLogBottom() && logs.moreAfter) loadLogPage("newer");
  }, { passive: true });
  logFile.addEventListener("change", () => {
    const latest = logFile.options[1]?.value;
    logs.file = logFile.value || latest;
    resetLogWindow();
  });
  for (const id of ["log-source", "log-level"]) byId(id).addEventListener("change", resetLogWindow);
  byId("log-search").addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(resetLogWindow, 220);
  });
  byId("logs-pause").addEventListener("click", () => {
    logs.paused = !logs.paused;
    byId("logs-pause").textContent = logs.paused ? "Продолжить" : "Пауза";
    if (logs.paused) logStatus("Пауза");
    else pollLogs();
  });
  byId("logs-clear").addEventListener("click", () => {
    logs.rows = [];
    logs.moreBefore = false;
    renderLogWindow();
  });
  byId("logs-download").addEventListener("click", () => {
    if (logs.file) location.assign("/api/logs/download?file=" + encodeURIComponent(logs.file));
  });


  function makeMarkerLabel(text, color = "#f4f4f5") {
    const canvas = document.createElement("canvas");
    canvas.width = 96;
    canvas.height = 48;
    const context = canvas.getContext("2d");
    drawCleanText(context, 96, 48, text, color, 28);
    const texture = new THREE.CanvasTexture(canvas);
    texture.encoding = THREE.sRGBEncoding;
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false }));
    sprite.scale.set(0.22, 0.11, 1);
    sprite.renderOrder = 15;
    sprite.userData = { canvas, context, width: 96, height: 48, fontSize: 28 };
    return sprite;
  }

  function drawCleanText(context, width, height, text, color, fontSize) {
    context.clearRect(0, 0, width, height);
    context.font = `600 ${fontSize}px Inter, system-ui, sans-serif`;
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.lineWidth = 4;
    context.strokeStyle = "rgba(12, 12, 14, 0.88)";
    context.strokeText(text, width / 2, height / 2);
    context.fillStyle = color;
    context.fillText(text, width / 2, height / 2);
  }

  function updateCleanText(sprite, text, color) {
    if (sprite.userData.text === text && sprite.userData.color === color) return;
    Object.assign(sprite.userData, { text, color });
    const { context, width, height, fontSize } = sprite.userData;
    drawCleanText(context, width, height, text, color, fontSize);
    sprite.material.map.needsUpdate = true;
  }

  function line(points, color, dashed = false, opacity = 1.0) {
    const geometry = new THREE.BufferGeometry().setFromPoints(points.map((point) => new THREE.Vector3(...point)));
    const material = dashed
      ? new THREE.LineDashedMaterial({ color, dashSize: 0.08, gapSize: 0.06, transparent: true, opacity })
      : new THREE.LineBasicMaterial({ color, transparent: opacity < 1.0, opacity });
    const result = new THREE.Line(geometry, material);
    if (dashed) result.computeLineDistances();
    return result;
  }

  function rosSceneRoot(scene) {
    // All children use ROS ENU/FLU coordinates. This proper rotation maps
    // (X, Y, Z) to (X, Z, -Y) for the Y-up camera, including child orientations.
    const root = new THREE.Group();
    root.rotation.x = -Math.PI / 2;
    scene.add(root);
    return root;
  }

  function addSceneLights(scene) {
    const key = new THREE.DirectionalLight(0xffffff, 0.8);
    key.position.set(-4, 9, 5);
    const fill = new THREE.DirectionalLight(0xdceaff, 0.5);
    fill.position.set(5, 2, -4);
    const ambient = new THREE.HemisphereLight(0xf4f4f5, 0x27272a, 1.1);
    scene.add(ambient, key, fill);
    return ambient;
  }

  function applyDroneTheme(model, light) {
    model.ambient.intensity = light ? 0.55 : 1.1;
    model.glow.material.opacity = light ? 0.22 : 0.48;
    model.blurMaterial?.color.setHex(light ? 0x335978 : 0xc3ebff);
    model.drone.getObjectByName("nose").setColor(light ? 0x087a99 : 0x67e8f9);
  }

  function radialTexture(stops) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 128;
    const context = canvas.getContext("2d");
    const gradient = context.createRadialGradient(64, 64, 0, 64, 64, 64);
    for (const [radius, alpha] of stops) gradient.addColorStop(radius, `rgba(255,255,255,${alpha})`);
    context.fillStyle = gradient;
    context.fillRect(0, 0, 128, 128);
    return new THREE.CanvasTexture(canvas);
  }

  function buildPlaceholder(ledMaterial) {
    const group = new THREE.Group();
    const frame = new THREE.MeshStandardMaterial({ color: 0x45454f });
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.076, 0.04, 8), frame);
    hub.rotation.x = Math.PI / 2;
    group.add(hub);
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.25, 0.015, 0.012), frame);
    arm.rotation.z = Math.PI / 4;
    group.add(arm);
    const cross = arm.clone();
    cross.rotation.z = -Math.PI / 4;
    group.add(cross);
    const guard = new THREE.Mesh(new THREE.RingGeometry(0.078, 0.084, 32),
      new THREE.MeshBasicMaterial({ color: 0x9ca3af, side: THREE.DoubleSide }));
    for (const x of [-0.083, 0.083]) {
      for (const y of [-0.083, 0.083]) {
        const ring = guard.clone();
        ring.position.set(x, y, 0.026);
        group.add(ring);
      }
    }
    group.add(new THREE.Mesh(new THREE.RingGeometry(0.076, 0.083, 48), ledMaterial));
    return group;
  }

  function buildDroneModel({ scale }) {
    const drone = new THREE.Group();
    const ledMaterial = new THREE.MeshStandardMaterial({ color: 0x6b7280, side: THREE.DoubleSide });
    const placeholder = buildPlaceholder(ledMaterial);
    placeholder.scale.setScalar(scale);
    drone.add(placeholder);

    // Keep the helpers in ROS body coordinates, independent of the glTF axes.
    drone.add(new THREE.AxesHelper(0.38));
    const nose = new THREE.ArrowHelper(
      new THREE.Vector3(1, 0, 0), new THREE.Vector3(0.12, 0, 0.07), 0.34, 0x67e8f9, 0.09, 0.06,
    );
    nose.name = "nose";
    drone.add(nose);
    const labelRadius = scale > 1 ? 0.57 : 0.43;
    for (const [axis, point, color] of [
      ["X", [labelRadius, 0, 0], "#fca5a5"], ["Y", [0, labelRadius, 0], "#86efac"], ["Z", [0, 0, 0.43], "#93c5fd"],
    ]) {
      const label = makeMarkerLabel(axis, color);
      label.position.set(...point);
      drone.add(label);
    }

    glowTexture ??= radialTexture([[0, 1], [0.36, 0.72], [0.65, 0.18], [1, 0]]);
    const glow = new THREE.Sprite(new THREE.SpriteMaterial({
      map: glowTexture, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    glow.scale.set(0.42, 0.42, 1);
    glow.visible = false;
    const ledLight = new THREE.PointLight(0xffffff, 0, 0.7, 2);
    ledLight.position.z = -0.025;
    placeholder.add(glow);
    drone.add(ledLight);
    return { drone, placeholder, ledMaterial, glow, ledLight, armed: false, rotorSpeed: 0, rotors: [] };
  }

  function updateDroneLed(model, led) {
    const { ledMaterial, glow, ledLight } = model;
    model.led = led;
    glow.visible = Boolean(led.active);
    ledLight.intensity = led.active ? 0.85 : 0;
    ledMaterial.emissiveIntensity = led.active ? 2.4 : 0;
    if (led.active) {
      ledMaterial.color.setRGB(led.r / 255, led.g / 255, led.b / 255);
      ledMaterial.emissive.copy(ledMaterial.color);
      glow.material.color.copy(ledMaterial.color);
      ledLight.color.copy(ledMaterial.color);
    } else {
      ledMaterial.color.setHex(0x6b7280);
      ledMaterial.emissive.setHex(0);
    }
  }

  function attachDroneModel(model, template) {
    const wrapper = new THREE.Group();
    // glTF nose -Z, up +Y, right +X -> base_link forward +X, up +Z, right -Y.
    wrapper.quaternion.set(0.5, -0.5, -0.5, 0.5);
    wrapper.scale.copy(model.placeholder.scale);
    wrapper.add(template.clone());
    const strip = wrapper.getObjectByName("led_strip");
    strip.material = strip.material.clone();
    const guards = wrapper.getObjectByName("guards");
    guards.material = guards.material.clone();
    guards.material.color.multiplyScalar(0.58);

    // Blade tips in clover4.glb sweep a 61 mm radius, 16 mm above the rotor pivots.
    rotorTexture ??= radialTexture([[0, 0.1], [0.22, 0.45], [0.72, 0.85], [0.93, 1], [1, 0]]);
    const geometry = new THREE.CircleGeometry(0.062, 40);
    const blurMaterial = new THREE.MeshBasicMaterial({
      map: rotorTexture, side: THREE.DoubleSide, transparent: true, depthWrite: false, opacity: 0,
    });
    model.rotors = [1, 1, -1, -1].map((sign, index) => {
      const rotor = wrapper.getObjectByName(`rotor_${index}`);
      const disc = new THREE.Mesh(geometry, blurMaterial);
      disc.rotation.x = -Math.PI / 2;
      disc.position.y = 0.016;
      disc.visible = false;
      rotor.add(disc);
      return { rotor, sign, disc };
    });

    model.drone.add(wrapper);
    model.drone.remove(model.placeholder);
    strip.add(model.glow);
    const parts = model.placeholder.children;
    for (const geometry of new Set(parts.map((part) => part.geometry))) geometry.dispose();
    for (const material of new Set(parts.map((part) => part.material))) material.dispose();
    model.placeholder = null;
    model.ledMaterial = strip.material;
    model.blurMaterial = blurMaterial;
    applyDroneTheme(model, themeRoot.dataset.theme === "light");
    updateDroneLed(model, model.led || {});
  }

  async function loadDroneModels() {
    if (!THREE.GLTFLoader) return;
    try {
      const { scene } = await new THREE.GLTFLoader().loadAsync("/assets/clover4.glb");
      for (const model of [state.three, state.calibrationThree]) {
        if (model) attachDroneModel(model, scene);
      }
    } catch (error) {
      console.warn("Unable to load Clover 4 model, keeping fallback geometry", error);
    }
  }

  function computeFallbackBounds({ min, max }, parameters = {}) {
    const { image_width: width = 2000, image_height: height = 2000, image_margin: margin = 200 } = parameters;
    const scale = Math.min(
      (width - 2 * margin) / Math.max(max.x - min.x, 1e-6),
      (height - 2 * margin) / Math.max(max.y - min.y, 1e-6),
    );
    return {
      center_x: (min.x + max.x) / 2,
      center_y: (min.y + max.y) / 2,
      world_width: width / scale,
      world_height: height / scale,
    };
  }

  function clearFloorMapTexture() {
    state.mapTextureRevision = null;
    state.mapTextureRequest = null;
    const group = state.three?.floorMapGroup;
    if (!group) return;
    while (group.children.length) {
      const child = group.children[0];
      group.remove(child);
      child.geometry.dispose();
      child.material.map.dispose();
      child.material.dispose();
    }
  }

  function loadFloorMapTexture(revision) {
    if (!revision || !state.three || !state.mapBounds || state.mapTextureRevision === revision ||
        state.mapTextureRequest?.revision === revision) return;
    // Only use the top-down projection as a texture for flat floor maps.
    if (state.mapMarkers.some(({ z, roll, pitch }) => Math.abs(z) + Math.abs(roll) + Math.abs(pitch) > 1e-5)) return;
    const { floorMapGroup, renderer } = state.three;
    const request = { revision };
    state.mapTextureRequest = request;
    const url = `${mapUrl}?v=${encodeURIComponent(revision)}`;
    const loader = new THREE.TextureLoader();
    loader.load(
      url,
      (texture) => {
        if (state.mapTextureRequest !== request || state.status?.aruco_map?.image_revision !== revision) {
          texture.dispose();
          return;
        }
        texture.encoding = THREE.sRGBEncoding;
        texture.anisotropy = Math.min(4, renderer.capabilities.getMaxAnisotropy());
        clearFloorMapTexture();
        const { center_x, center_y, world_width, world_height } = state.mapBounds;
        const material = new THREE.MeshBasicMaterial({
          map: texture,
          transparent: true,
          opacity: 0.9,
          side: THREE.DoubleSide,
          polygonOffset: true,
          polygonOffsetFactor: 1,
          polygonOffsetUnits: 1,
        });
        const plane = new THREE.Mesh(new THREE.PlaneGeometry(world_width, world_height), material);
        plane.position.set(center_x, center_y, -0.004);
        plane.renderOrder = 1;
        floorMapGroup.add(plane);
        state.mapTextureRevision = revision;
      },
      undefined,
      () => {
        if (state.mapTextureRequest === request) state.mapTextureRequest = null;
      },
    );
  }

  function initScene() {
    const container = byId("scene-container");
    if (!window.THREE || !THREE.OrbitControls) {
      byId("scene-message").textContent = "Локальные библиотеки 3D сцены недоступны";
      return;
    }
    const scene = new THREE.Scene();
    scene.background = new THREE.Color();
    const root = rosSceneRoot(scene);
    const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 250);
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "low-power" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.outputEncoding = THREE.sRGBEncoding;
    container.append(renderer.domElement);
    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.maxPolarAngle = Math.PI * 0.495;

    const ambient = addSceneLights(scene);

    const gridDivisions = 32;
    const grid = new THREE.GridHelper(16, gridDivisions);
    grid.rotation.x = Math.PI / 2;
    grid.position.z = -0.008;
    grid.material.transparent = true;
    grid.material.opacity = 0.55;
    root.add(grid);

    const originAxes = new THREE.AxesHelper(0.6);
    originAxes.position.z = 0.002;
    root.add(originAxes);

    const floorMapGroup = new THREE.Group();
    floorMapGroup.visible = false;
    root.add(floorMapGroup);

    const markerGroup = new THREE.Group();
    markerGroup.visible = false;
    root.add(markerGroup);

    const model = buildDroneModel({ scale: 1.0 });
    model.drone.visible = false;
    root.add(model.drone);

    // The grid and map are unlit, so project the same LED falloff onto the floor.
    const diameter = model.ledLight.distance;
    const floorGlow = new THREE.Mesh(new THREE.PlaneGeometry(diameter, diameter),
      new THREE.MeshBasicMaterial({ map: glowTexture, transparent: true, depthWrite: false }));
    floorGlow.material.color = model.ledLight.color;
    floorGlow.renderOrder = 2;
    floorGlow.visible = false;
    root.add(floorGlow);

    const rangeRay = line([[0, 0, 0], [0, 0, 1]], 0xfbbf24);
    rangeRay.visible = false;
    rangeRay.frustumCulled = false;
    root.add(rangeRay);

    const velocityArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 1, 0x4ade80);
    velocityArrow.visible = false;
    root.add(velocityArrow);

    const targetDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.075, 18, 14),
      new THREE.MeshStandardMaterial({ color: 0xef4444, emissive: 0x450a0a, roughness: 0.35 }),
    );
    targetDot.visible = false;
    root.add(targetDot);
    const targetGround = new THREE.Mesh(
      new THREE.CircleGeometry(0.06, 20),
      new THREE.MeshBasicMaterial({ color: 0xef4444, side: THREE.DoubleSide }),
    );
    targetGround.visible = false;
    root.add(targetGround);
    const targetDrop = line([[0, 0, 0], [0, 0, 1]], 0xef4444, true, 0.65);
    targetDrop.visible = false;
    root.add(targetDrop);

    state.three = {
      scene,
      ambient,
      grid,
      gridDivisions,
      camera,
      renderer,
      controls,
      ...model,
      floorGlow,
      rangeRay,
      velocityArrow,
      velocityDirection: new THREE.Vector3(),
      targetDot,
      targetGround,
      targetDrop,
      markerGroup,
      floorMapGroup,
      mode: "flow",
    };
    frameSceneCamera("flow");

    window.addEventListener("resize", () => {
      resizeScene();
      resizeCalibrationScene();
    });

    resizeScene();
  }

  function resizeScene() {
    if (!state.three) return;
    const { camera, renderer } = state.three;
    const box = byId("scene-container").getBoundingClientRect();
    if (box.width < 5 || box.height < 5) return;
    camera.aspect = box.width / box.height;
    camera.updateProjectionMatrix();
    renderer.setSize(box.width, box.height, false);
  }

  function initCalibrationScene() {
    const container = byId("calibration-scene-container");
    if (!window.THREE) {
      byId("calibration-scene-message").textContent = "Локальная библиотека 3D сцены недоступна";
      return;
    }
    const scene = new THREE.Scene();
    scene.background = new THREE.Color();
    const root = rosSceneRoot(scene);
    const camera = new THREE.PerspectiveCamera(40, 1, 0.05, 40);
    camera.position.set(0.92, 0.99, 1.14);
    camera.lookAt(0, 0, 0);
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "low-power" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.outputEncoding = THREE.sRGBEncoding;
    container.append(renderer.domElement);

    const ambient = addSceneLights(scene);

    const horizon = new THREE.Mesh(
      new THREE.RingGeometry(0.49, 0.50, 72),
      new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, transparent: true, opacity: 0.7 }),
    );
    horizon.position.z = -0.12;
    root.add(horizon);

    const model = buildDroneModel({ scale: 1.85 });
    root.add(model.drone);

    state.calibrationThree = {
      scene,
      ambient,
      horizon,
      camera,
      renderer,
      ...model,
    };
    byId("calibration-scene-message").classList.add("hidden");
    resizeCalibrationScene();
  }

  function resizeCalibrationScene() {
    if (!state.calibrationThree) return;
    const { camera, renderer } = state.calibrationThree;
    const box = byId("calibration-scene-container").getBoundingClientRect();
    if (box.width < 5 || box.height < 5) return;
    camera.aspect = box.width / box.height;
    camera.zoom = Math.min(1, camera.aspect);
    camera.updateProjectionMatrix();
    renderer.setSize(box.width, box.height, false);
  }

  function refreshSceneMap(map) {
    if (!state.three || !map) return;
    const signature = JSON.stringify([Boolean(map.enabled), map.filename, map.marker_revision]);
    if (signature !== state.mapStatusSignature) {
      state.mapStatusSignature = signature;
      state.mapRequest = null;
      if (map.enabled) fetchMap3d();
      else renderMap3d({ enabled: false, markers: [] });
    } else if (map.enabled) {
      loadFloorMapTexture(map.image_revision);
    }
  }

  function frameSceneCamera(mode) {
    const { controls, camera } = state.three;
    if (mode === "aruco" && state.mapBounds) {
      const { center_x, center_y, world_width, world_height } = state.mapBounds;
      const dist = Math.max(2.6, Math.max(world_width, world_height) * 1.45);
      controls.target.set(center_x, 0.2, -center_y);
      camera.position.set(center_x + dist * 0.75, dist * 0.85, -center_y + dist * 0.95);
    } else {
      controls.target.set(0, 0.35, 0);
      camera.position.set(2.6, 2.8, 3.1);
    }
    controls.update();
  }

  async function fetchMap3d() {
    const request = Symbol();
    state.mapRequest = request;
    try {
      const response = await fetch("/api/aruco_map.json", { cache: "no-store" });
      if (!response.ok) throw new Error(`ArUco map HTTP ${response.status}`);
      const map = await response.json();
      if (state.mapRequest === request) renderMap3d(map);
    } catch (_error) {
      if (state.mapRequest !== request) return;
      state.mapStatusSignature = null;
    }
  }

  function renderMap3d(map) {
    const markers = map.enabled ? (map.markers || []) : [];
    const signature = JSON.stringify([map.enabled, map.filename, map.image_bounds, map.parameters, markers]);
    state.markerFrame = map.markers_parent_frame || map.parameters?.markers_parent_frame || map.frame_id || "aruco_map";
    const revision = state.status?.aruco_map?.image_revision;
    if (!map.enabled || !markers.length) clearFloorMapTexture();
    if (!state.three) return;
    if (state.mapGeometrySignature === signature) {
      loadFloorMapTexture(revision);
      return;
    }
    state.mapGeometrySignature = signature;
    const firstBounds = state.mapBounds === null;
    clearFloorMapTexture();
    const { markerGroup } = state.three;
    while (markerGroup.children.length) {
      const child = markerGroup.children[0];
      markerGroup.remove(child);
      child.traverse?.((node) => {
        node.geometry?.dispose();
        if (Array.isArray(node.material)) node.material.forEach((m) => m.dispose());
        else {
          node.material?.map?.dispose();
          node.material?.dispose();
        }
      });
    }
    state.mapMarkers = markers;
    const bounds = markers.length ? map.image_bounds : null;
    const fallback = markers.length && !bounds ? new THREE.Box3() : null;

    for (const marker of state.mapMarkers) {
      const group = new THREE.Group();
      group.position.set(marker.x, marker.y, marker.z);
      if (marker.quaternion) group.quaternion.fromArray(marker.quaternion);
      else group.rotation.set(marker.roll, marker.pitch, marker.yaw, "ZYX");
      const half = marker.length / 2;
      const corners = [[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0], [-half, -half, 0]];
      if (fallback) {
        for (const corner of corners) {
          fallback.expandByPoint(new THREE.Vector3(...corner).applyQuaternion(group.quaternion).add(group.position));
        }
      }
      const square = line(corners, 0x71717a, false, 0.72);
      group.add(square);
      group.userData.markerId = marker.id;
      group.userData.marker = marker;

      const label = makeMarkerLabel(String(marker.id), "#e4e4e7");
      label.position.set(half * 0.78, -half * 0.78, 0.018);
      group.add(label);
      markerGroup.add(group);
    }

    state.mapBounds = bounds && {
      ...bounds,
      world_width: bounds.world_width ?? bounds.world_size,
      world_height: bounds.world_height ?? bounds.world_size,
    };
    if (fallback) state.mapBounds = computeFallbackBounds(fallback, map.parameters);
    if (state.mapBounds && firstBounds && state.three.mode === "aruco") frameSceneCamera("aruco");
    loadFloorMapTexture(revision);
  }

  function activePosePage() {
    if (document.hidden || !window.THREE) return null;
    if (byId("page-visualization").classList.contains("active")) return "visualization";
    if (byId("page-calibration").classList.contains("active")) return "calibration";
    return null;
  }

  function syncPoseView() {
    const page = activePosePage();
    if (!page) {
      clearTimeout(poseStream.reconnect);
      cancelAnimationFrame(poseStream.animation);
      poseStream.animation = poseStream.reconnect = 0;
      const socket = poseStream.socket;
      poseStream.socket = poseStream.pending = poseStream.page = state.telemetry = null;
      socket?.close();
      return;
    }
    droneLoad ??= loadDroneModels();
    if (poseStream.socket && poseStream.socketPage !== page) {
      const socket = poseStream.socket;
      poseStream.socket = poseStream.pending = null;
      state.telemetry = null;
      socket.close();
    }
    if (page === "visualization") refreshSceneMap(state.status?.aruco_map);
    if (!poseStream.animation) poseStream.animation = requestAnimationFrame(drawPoseView);
    if (!poseStream.socket && !poseStream.reconnect) connectPoseSocket();
  }

  function connectPoseSocket() {
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    poseStream.socketPage = activePosePage();
    const socket = new WebSocket(`${scheme}://${location.host}/api/ws/3d?raw=1&view=${poseStream.socketPage}`);
    poseStream.socket = socket;
    let lastSequence = 0;
    const acknowledge = (sequence) => {
      if (poseStream.socket === socket && socket.readyState === WebSocket.OPEN) {
        socket.send(String(sequence));
      }
    };
    socket.addEventListener("message", (event) => {
      if (poseStream.socket !== socket) return;
      let data;
      try { data = JSON.parse(event.data); } catch (_error) { socket.close(); return; }
      if (!Number.isSafeInteger(data.sequence) || data.sequence <= lastSequence) {
        socket.close();
        return;
      }
      lastSequence = data.sequence;
      poseStream.pending = { data, acknowledge };
    });
    socket.addEventListener("close", () => {
      if (poseStream.socket !== socket) return;
      poseStream.socket = poseStream.pending = null;
      if (state.three) {
        const message = byId("scene-message");
        message.textContent = "Переподключение к 3D телеметрии…";
        message.classList.remove("hidden");
      }
      if (activePosePage()) {
        poseStream.reconnect = setTimeout(() => {
          poseStream.reconnect = 0;
          syncPoseView();
        }, 500);
      }
    });
    socket.addEventListener("error", () => socket.close());
  }

  function drawPoseView(now) {
    poseStream.animation = 0;
    const page = activePosePage();
    if (!page) return;

    const pending = poseStream.pending;
    poseStream.pending = null;
    if (pending) {
      state.telemetry = pending.data;
      poseStream.lastSample = now;
    }
    const viewChanged = page !== poseStream.page;
    poseStream.page = page;
    if (state.telemetry && (pending || viewChanged)) {
      state.telemetry.armed ??= state.status?.fcu?.armed;
      updateScene(resolveSceneSample(state.telemetry, THREE, state.markerFrame), page);
    }
    const dt = THREE.MathUtils.clamp((now - poseStream.lastFrame) / 1000, 0, 0.06);
    poseStream.lastFrame = now;

    if (page === "visualization" && state.three) {
      const { controls, renderer, scene, camera } = state.three;
      smoothDrone(state.three, dt);
      controls.update();
      renderer.render(scene, camera);
    } else if (page === "calibration" && state.calibrationThree) {
      const model = state.calibrationThree;
      const { renderer, scene, camera } = model;
      smoothDrone(model, dt);
      if (now - poseStream.lastReadout >= 120) {
        poseStream.lastReadout = now;
        const fresh = now - poseStream.lastSample < 2400 && model.attitudeValid;
        byId("calibration-scene-message").classList.toggle("hidden", !!fresh);
        if (fresh) attitudeReadout.setFromQuaternion(model.drone.quaternion);
        for (const [index, id] of ["calibration-roll", "calibration-pitch", "calibration-yaw"].entries()) {
          const value = [attitudeReadout.x, attitudeReadout.y, attitudeReadout.z][index];
          byId(id).textContent = fresh ? `${THREE.MathUtils.radToDeg(value).toFixed(1)}°` : "—";
        }
      }
      renderer.render(scene, camera);
    }
    if (pending) pending.acknowledge(pending.data.sequence);
    poseStream.animation = requestAnimationFrame(drawPoseView);
  }

  function smoothDrone(model, dt) {
    const alpha = 1 - Math.exp(-dt / 0.13);
    if (model.goalPosition) model.drone.position.lerp(model.goalPosition, alpha);
    if (model.goalRotation) model.drone.quaternion.slerp(model.goalRotation, alpha);

    const { floorGlow, drone, ledLight } = model;
    if (floorGlow) {
      const { x, y, z } = drone.position;
      floorGlow.visible = drone.visible && ledLight.intensity > 0 && Math.abs(z) < ledLight.distance;
      if (floorGlow.visible) {
        floorGlow.position.set(x, y, 0);
        floorGlow.material.opacity = 0.32 * ledLight.intensity * (1 - Math.abs(z) / ledLight.distance) ** ledLight.decay;
      }
    }

    if (!model.rotors.length || (!model.armed && !model.rotorSpeed)) return;
    const maxSpeed = 35;
    model.rotorSpeed = THREE.MathUtils.clamp(model.rotorSpeed + dt * (model.armed ? 80 : -55), 0, maxSpeed);
    model.blurMaterial.opacity = 0.28 * model.rotorSpeed / maxSpeed;
    for (const { rotor, sign, disc } of model.rotors) {
      rotor.rotation.y += dt * model.rotorSpeed * sign;
      disc.visible = model.rotorSpeed > 0;
    }
  }

  function setVerticalLine(line, point) {
    line.position.set(point.x, point.y, 0.015);
    line.scale.z = point.z - 0.015;
    const distance = line.geometry.getAttribute("lineDistance");
    distance.setX(1, Math.abs(line.scale.z));
    distance.needsUpdate = true;
  }

  function updateScene(data, page) {
    const degrees = (angle) => `${THREE.MathUtils.radToDeg(angle).toFixed(1)}°`;
    const model = page === "calibration" ? state.calibrationThree : state.three;
    if (model) {
      model.armed = data.armed;
      updateDroneLed(model, data.led);
    }
    if (page === "calibration") {
      if (!model) return;
      model.attitudeValid = Boolean(data.local_attitude);
      if (model.attitudeValid) {
        if (!model.goalRotation) {
          model.goalRotation = new THREE.Quaternion().fromArray(data.local_attitude);
          model.drone.quaternion.copy(model.goalRotation);
        } else model.goalRotation.fromArray(data.local_attitude);
      }
      return;
    }

    const { mode, position, quaternion, velocity, range_m, range_ray, target } = data;
    const aruco = mode === "aruco";
    byId("scene-mode").textContent = aruco ? "ArUco Map" : "Optical Flow (XY зафиксирован)";
    byId("scene-motors").textContent = data.armed ? "Вкл" : "Выкл";
    byId("scene-position").textContent = position ? position.map((value) => value.toFixed(2)).join(" / ") : "—";
    byId("scene-range").textContent = range_m === null ? "—" : `${range_m.toFixed(2)} м`;
    byId("scene-velocity").textContent = velocity ? `${velocity[0].toFixed(2)} / ${velocity[1].toFixed(2)}` : "—";
    if (quaternion) attitudeReadout.setFromQuaternion(readoutQuaternion.fromArray(quaternion));
    byId("scene-rpy").textContent = quaternion
      ? `${degrees(attitudeReadout.x)} / ${degrees(attitudeReadout.y)} / ${degrees(attitudeReadout.z)}` : "—";
    if (!state.three) return;
    const message = byId("scene-message");
    message.textContent = aruco ? "Ожидание позы относительно карты ArUco" : "Ожидание телеметрии";
    message.classList.toggle("hidden", Boolean(position));
    const { drone, rangeRay, velocityArrow, velocityDirection, targetDot, targetGround, targetDrop,
      markerGroup, floorMapGroup } = state.three;
    if (state.three.mode !== mode) {
      state.three.mode = mode;
      state.three.goalPosition = state.three.goalRotation = null;
      frameSceneCamera(mode);
    }
    markerGroup.visible = floorMapGroup.visible = aruco;
    if (position) {
      if (!state.three.goalPosition) {
        state.three.goalPosition = new THREE.Vector3().fromArray(position);
        drone.position.copy(state.three.goalPosition);
      } else state.three.goalPosition.fromArray(position);
    }
    drone.visible = Boolean(state.three.goalPosition);
    if (quaternion) {
      if (!state.three.goalRotation) {
        state.three.goalRotation = readoutQuaternion.clone();
        drone.quaternion.copy(state.three.goalRotation);
      } else state.three.goalRotation.copy(readoutQuaternion);
    }

    const speed = velocity ? Math.hypot(...velocity) : 0;
    velocityArrow.visible = speed > 0.05;
    if (velocityArrow.visible) {
      const length = Math.min(2.6, speed * 1.4);
      velocityArrow.position.copy(drone.position);
      velocityArrow.setDirection(velocityDirection.fromArray(velocity).divideScalar(speed));
      velocityArrow.setLength(length, Math.min(0.18, length * 0.22), Math.min(0.11, length * 0.14));
    }

    rangeRay.visible = Boolean(range_ray);
    if (range_ray) {
      const points = rangeRay.geometry.getAttribute("position");
      points.setXYZ(0, ...range_ray[0]);
      points.setXYZ(1, ...range_ray[1]);
      points.needsUpdate = true;
    }

    if (!aruco) {
      targetDot.visible = targetGround.visible = targetDrop.visible = false;
      return;
    }
    const point = target?.position;
    targetDot.visible = targetGround.visible = targetDrop.visible = Boolean(point);
    if (point) {
      targetDot.position.fromArray(point);
      targetGround.position.set(point[0], point[1], 0.015);
      setVerticalLine(targetDrop, targetDot.position);
    }
    const markerId = target?.marker_id;
    for (const markerObject of markerGroup.children) {
      const marker = markerObject.userData.marker;
      const isActive = marker.id === markerId;
      if (markerObject.userData.highlighted === isActive) continue;
      markerObject.userData.highlighted = isActive;
      const [outline, label] = markerObject.children;
      outline.material.color.set(isActive ? 0xef4444 : 0x71717a);
      outline.material.opacity = isActive ? 0.95 : 0.72;
      updateCleanText(label, String(marker.id), isActive ? "#fca5a5" : "#e4e4e7");
    }
  }

  try {
    initScene();
    initCalibrationScene();
  } catch (error) {
    console.error("Unable to initialize dashboard 3D scene", error);
    byId("scene-message").textContent = "Не удалось запустить 3D визуализацию";
  }
  applyTheme(themeRoot.dataset.theme);
  document.addEventListener("visibilitychange", () => {
    reportStatusVisibility();
    syncPoseView();
    if (document.hidden) {
      stopTopicPreview();
      state.topicSignature = null;
    } else {
      refreshTopics();
    }
  });
  routeFromHash();
})();
