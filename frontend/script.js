/* AUTOSENSE AI — Frontend Telemetry & Diagnostics Controller */

(() => {
  "use strict";

  const API_BASE =
    window.location.protocol === "file:" ||
    (!window.location.pathname.startsWith("/dashboard") &&
      window.location.port &&
      window.location.port !== "8000")
      ? "http://127.0.0.1:8000"
      : "";

  const MAX_POINTS = 24;

  const PRESET_SAMPLES = {
    NORMAL: {
      engine_temp: 89.5,
      engine_rpm: 2150,
      battery_voltage: 13.9,
      engine_vibration: 1.35,
      oil_pressure: 44.0,
      coolant_temp: 85.5,
      vehicle_speed: 64.0,
    },
    WARNING: {
      engine_temp: 103.2,
      engine_rpm: 2750,
      battery_voltage: 13.85,
      engine_vibration: 1.85,
      oil_pressure: 36.5,
      coolant_temp: 99.1,
      vehicle_speed: 74.0,
    },
    CRITICAL: {
      engine_temp: 119.5,
      engine_rpm: 5200,
      battery_voltage: 11.0,
      engine_vibration: 7.4,
      oil_pressure: 12.5,
      coolant_temp: 115.0,
      vehicle_speed: 108.0,
    },
  };

  const SENSOR_RANGES = {
    engine_temp: { label: "Engine Temperature", min: 20, max: 160, unit: "°C" },
    engine_rpm: { label: "Engine RPM", min: 0, max: 8500, unit: "RPM" },
    battery_voltage: { label: "Battery Voltage", min: 6, max: 18, unit: "V" },
    engine_vibration: { label: "Engine Vibration", min: 0, max: 20, unit: "mm/s" },
    oil_pressure: { label: "Oil Pressure", min: 0, max: 120, unit: "PSI" },
    coolant_temp: { label: "Coolant Temperature", min: 20, max: 150, unit: "°C" },
    vehicle_speed: { label: "Vehicle Speed", min: 0, max: 260, unit: "km/h" },
  };

  const state = {
    activeView: "overview",
    telemetryMode: "hil_simulation",
    scenario: "NORMAL",
    pollingIntervalMs: 2500,
    isStreaming: true,
    pollTimerId: null,
    pollInFlight: false,
    connectionFailures: 0,
    connectionLostBanner: false,
    latestDiagnostic: null,
    historyRecords: [],
    clearConfirmPending: false,
    clearConfirmTimer: null,
    buffers: {
      labels: [],
      engine_temp: [],
      engine_rpm: [],
      battery_voltage: [],
      engine_vibration: [],
    },
    charts: {
      overview: {},
      live: {},
      distribution: null,
      importance: null,
    },
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function formatTimestamp(isoString) {
    if (!isoString) return "--";
    const dt = new Date(isoString);
    if (Number.isNaN(dt.getTime())) return isoString;
    return dt.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function formatTimeShort(isoString) {
    const dt = isoString ? new Date(isoString) : new Date();
    return dt.toLocaleTimeString([], {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  async function apiFetch(path, options = {}) {
    const response = await fetch(`${API_BASE}${path}`, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const errBody = await response.json();
        if (errBody.detail) {
          detail = Array.isArray(errBody.detail)
            ? errBody.detail.map((d) => `${d.loc?.slice(-1)[0] || "field"}: ${d.msg}`).join("; ")
            : String(errBody.detail);
        }
      } catch {
        // Ignore JSON parse error
      }
      throw new Error(detail);
    }
    return response.json();
  }

  function showBanner(message, isError = false) {
    const banner = $("alertBanner");
    const text = $("alertBannerText");
    if (!banner || !text) return;
    text.textContent = message;
    banner.classList.toggle("is-error", isError);
    banner.classList.remove("hidden");
  }

  function hideBanner() {
    $("alertBanner")?.classList.add("hidden");
  }

  function badgeClass(condition) {
    if (condition === "CRITICAL") return "badge-critical";
    if (condition === "WARNING") return "badge-warning";
    return "badge-normal";
  }

  function conditionColor(condition) {
    if (condition === "CRITICAL") return "#FF5468";
    if (condition === "WARNING") return "#FFB347";
    return "#2CE59B";
  }

  function applyTheme(theme) {
    const isLight = theme === "light";
    document.body.classList.toggle("theme-light", isLight);
    try {
      localStorage.setItem("autosense_theme", theme);
    } catch {
      // Ignore storage restrictions
    }
    const label = $("themeToggleLabel");
    if (label) label.textContent = isLight ? "Aurora Dark" : "Daylight";

    const tickColor = isLight ? "#475569" : "#94A3B8";
    const gridColor = isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(255, 255, 255, 0.07)";
    for (const group of [state.charts.overview, state.charts.live]) {
      Object.values(group).forEach((chart) => {
        if (!chart) return;
        chart.options.scales.x.ticks.color = tickColor;
        chart.options.scales.y.ticks.color = tickColor;
        chart.options.scales.x.grid.color = gridColor;
        chart.options.scales.y.grid.color = gridColor;
        chart.update("none");
      });
    }
    if (state.charts.importance) {
      state.charts.importance.options.scales.x.ticks.color = tickColor;
      state.charts.importance.options.scales.y.ticks.color = isLight ? "#0F172A" : "#F8FAFC";
      state.charts.importance.update("none");
    }
    if (state.charts.distribution) {
      state.charts.distribution.options.plugins.legend.labels.color = isLight ? "#0F172A" : "#F8FAFC";
      state.charts.distribution.data.datasets[0].borderColor = isLight ? "#FFFFFF" : "#15192E";
      state.charts.distribution.update("none");
    }
  }

  function updateDriverGreeting() {
    const el = $("driverGreeting");
    if (!el) return;
    const hr = new Date().getHours();
    const part = hr < 12 ? "Good Morning" : hr < 17 ? "Good Afternoon" : "Good Evening";
    el.textContent = `${part}, Alex`;
  }

  /* ==================== CLOCK & NAVIGATION ==================== */

  function startClock() {
    const update = () => {
      const el = $("liveClock");
      if (el) {
        el.textContent = new Date().toLocaleString([], {
          month: "short",
          day: "2-digit",
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
          hour12: false,
        });
      }
    };
    update();
    setInterval(update, 1000);
  }

  function switchView(viewName) {
    state.activeView = viewName;
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    document.querySelectorAll(".view-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${viewName}`);
    });

    closeMobileMenu();

    if (viewName === "analytics") {
      loadAnalyticsView();
    } else if (viewName === "history") {
      loadHistoryView();
    } else if (viewName === "settings") {
      checkBackendStatus();
    } else if (viewName === "live") {
      Object.values(state.charts.live).forEach((c) => c?.resize());
    } else if (viewName === "overview") {
      Object.values(state.charts.overview).forEach((c) => c?.resize());
    }
  }

  function closeMobileMenu() {
    $("sidebar")?.classList.remove("open");
    $("sidebarBackdrop")?.classList.remove("open");
  }

  /* ==================== CHARTS SETUP ==================== */

  function createLineChart(canvasId, label, color, yMin, yMax) {
    const canvas = $(canvasId);
    if (!canvas || typeof Chart === "undefined") return null;

    const ctx = canvas.getContext("2d");
    const gradient = ctx.createLinearGradient(0, 0, 0, 220);
    gradient.addColorStop(0, `${color}38`);
    gradient.addColorStop(1, `${color}02`);

    return new Chart(ctx, {
      type: "line",
      data: {
        labels: [],
        datasets: [
          {
            label,
            data: [],
            borderColor: color,
            backgroundColor: gradient,
            borderWidth: 2.2,
            fill: true,
            tension: 0.34,
            pointRadius: 2.2,
            pointHoverRadius: 5,
            pointBackgroundColor: color,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 220 },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "#0F172A",
            borderColor: "rgba(0, 212, 255, 0.35)",
            borderWidth: 1,
            titleColor: "#F1F5F9",
            bodyColor: "#94A3B8",
          },
        },
        scales: {
          x: {
            ticks: { color: "#64748B", maxTicksLimit: 6, font: { size: 10 } },
            grid: { color: "rgba(148, 163, 184, 0.07)" },
          },
          y: {
            suggestedMin: yMin,
            suggestedMax: yMax,
            ticks: { color: "#94A3B8", font: { size: 10.5 } },
            grid: { color: "rgba(148, 163, 184, 0.09)" },
          },
        },
      },
    });
  }

  function initCharts() {
    state.charts.overview = {
      engine_temp: createLineChart("overviewChartTemp", "Engine Temp (°C)", "#FF7849", 70, 130),
      engine_rpm: createLineChart("overviewChartRpm", "Engine RPM", "#7B7CFF", 500, 6000),
      battery_voltage: createLineChart("overviewChartVolt", "Battery Voltage (V)", "#2CE59B", 10, 15.5),
      engine_vibration: createLineChart("overviewChartVib", "Engine Vibration (mm/s)", "#FFB347", 0, 9),
    };

    state.charts.live = {
      engine_temp: createLineChart("liveChartTemp", "Engine Temp (°C)", "#FF7849", 70, 130),
      engine_rpm: createLineChart("liveChartRpm", "Engine RPM", "#7B7CFF", 500, 6000),
      battery_voltage: createLineChart("liveChartVolt", "Battery Voltage (V)", "#2CE59B", 10, 15.5),
      engine_vibration: createLineChart("liveChartVib", "Engine Vibration (mm/s)", "#FFB347", 0, 9),
    };
  }

  function pushTelemetryBuffer(timestamp, sensors) {
    const label = formatTimeShort(timestamp);
    state.buffers.labels.push(label);
    state.buffers.engine_temp.push(sensors.engine_temp);
    state.buffers.engine_rpm.push(sensors.engine_rpm);
    state.buffers.battery_voltage.push(sensors.battery_voltage);
    state.buffers.engine_vibration.push(sensors.engine_vibration);

    if (state.buffers.labels.length > MAX_POINTS) {
      state.buffers.labels.shift();
      state.buffers.engine_temp.shift();
      state.buffers.engine_rpm.shift();
      state.buffers.battery_voltage.shift();
      state.buffers.engine_vibration.shift();
    }

    const syncChart = (chart, dataArr) => {
      if (!chart) return;
      chart.data.labels = [...state.buffers.labels];
      chart.data.datasets[0].data = [...dataArr];
      chart.update("none");
    };

    for (const key of ["engine_temp", "engine_rpm", "battery_voltage", "engine_vibration"]) {
      syncChart(state.charts.overview[key], state.buffers[key]);
      syncChart(state.charts.live[key], state.buffers[key]);
    }
  }

  function resetTelemetryBuffers() {
    state.buffers.labels = [];
    state.buffers.engine_temp = [];
    state.buffers.engine_rpm = [];
    state.buffers.battery_voltage = [];
    state.buffers.engine_vibration = [];
    for (const group of [state.charts.overview, state.charts.live]) {
      Object.values(group).forEach((chart) => {
        if (!chart) return;
        chart.data.labels = [];
        chart.data.datasets[0].data = [];
        chart.update();
      });
    }
  }

  /* ==================== RENDER TELEMETRY & DIAGNOSTICS ==================== */

  function renderTelemetryData(payload, pushToChart = true) {
    state.latestDiagnostic = payload;
    const { sensors, prediction, source, scenario, timestamp, vehicle_id, replay_info } = payload;

    if (vehicle_id && $("vehicleIdDisplay")) {
      $("vehicleIdDisplay").textContent = vehicle_id;
    }

    const isReplay = source === "drive_replay" && replay_info;
    if (source === "drive_replay") {
      state.telemetryMode = "drive_replay";
    } else if (source === "live_simulation" || source === "scenario_simulation") {
      state.telemetryMode = "hil_simulation";
    }
    document.querySelectorAll(".scenario-btn").forEach((btn) => {
      btn.classList.toggle("active", !isReplay && btn.dataset.scenario === scenario);
    });
    $("btnStartReplay")?.classList.toggle("btn-replay-active", Boolean(isReplay));

    if (!isReplay && scenario) {
      state.scenario = scenario;
    }

    if ($("activeSourceBadge")) {
      if (isReplay) {
        $("activeSourceBadge").textContent = `REPLAY: ${replay_info.log_name} (${replay_info.frame}/${replay_info.total_frames})`;
      } else if (source === "scenario_simulation") {
        $("activeSourceBadge").textContent = `SOURCE: HIL (${scenario || "DEMO"})`;
      } else if (source === "manual_input") {
        $("activeSourceBadge").textContent = "SOURCE: MANUAL DIAGNOSTIC";
      } else {
        $("activeSourceBadge").textContent = `SOURCE: HIL SIMULATION (${scenario || "NORMAL"})`;
      }
    }

    // Health Gauge
    const score = Number(prediction.health_score ?? 0);
    const circumference = 2 * Math.PI * 74; // ~464.96
    const offset = circumference * (1 - Math.max(0, Math.min(100, score)) / 100);
    const arc = $("healthGaugeArc");
    const color = conditionColor(prediction.condition);
    if (arc) {
      arc.style.strokeDashoffset = offset.toFixed(2);
      const grad =
        prediction.condition === "CRITICAL"
          ? "url(#gaugeGradCritical)"
          : prediction.condition === "WARNING"
          ? "url(#gaugeGradWarning)"
          : "url(#gaugeGradNormal)";
      arc.style.stroke = grad;
    }

    const moodEl = $("humanMoodLine");
    if (moodEl) {
      if (prediction.condition === "CRITICAL") {
        moodEl.textContent = "Urgent care needed — multiple vital signs are stressed.";
      } else if (prediction.condition === "WARNING") {
        moodEl.textContent = "A few readings are running warm — worth a check soon.";
      } else {
        moodEl.textContent = "Running smoothly — all core systems look comfortable.";
      }
    }

    $("healthScoreValue").textContent = String(score);
    $("healthGradeLabel").textContent = prediction.health_grade || "--";
    $("healthGradeLabel").style.color = color;
    $("overviewConfidence").textContent = `${Number(prediction.confidence).toFixed(1)}%`;
    $("overviewScenarioLabel").textContent = isReplay
      ? `REPLAY ${replay_info.frame}/${replay_info.total_frames}`
      : scenario || "MANUAL";
    $("healthScoreExplanation").textContent = prediction.score_explanation || "";

    const condBadge = $("overviewConditionBadge");
    condBadge.textContent = prediction.condition;
    condBadge.className = `condition-badge ${badgeClass(prediction.condition)}`;

    // 7 Sensor Cards & Severity Highlights
    const abnormalMap = {};
    (prediction.abnormal_parameters || []).forEach((item) => {
      abnormalMap[item.parameter] = item.severity;
    });

    const formattedSensors = {
      engine_temp: sensors.engine_temp.toFixed(1),
      battery_voltage: sensors.battery_voltage.toFixed(2),
      engine_rpm: Math.round(sensors.engine_rpm).toLocaleString(),
      engine_vibration: sensors.engine_vibration.toFixed(2),
      oil_pressure: sensors.oil_pressure.toFixed(1),
      coolant_temp: sensors.coolant_temp.toFixed(1),
      vehicle_speed: sensors.vehicle_speed.toFixed(1),
    };

    for (const [key, textVal] of Object.entries(formattedSensors)) {
      const valEl = $(`val-${key}`);
      const cardEl = $(`card-${key}`);
      if (valEl) valEl.textContent = textVal;
      if (cardEl) {
        cardEl.classList.remove("state-warning", "state-critical");
        if (abnormalMap[key] === "CRITICAL") cardEl.classList.add("state-critical");
        else if (abnormalMap[key] === "WARNING") cardEl.classList.add("state-warning");
      }
    }

    // Chart Tag Readouts
    $("chartTagTemp").textContent = `${sensors.engine_temp.toFixed(1)} °C`;
    $("chartTagRpm").textContent = `${Math.round(sensors.engine_rpm)} RPM`;
    $("chartTagVolt").textContent = `${sensors.battery_voltage.toFixed(2)} V`;
    $("chartTagVib").textContent = `${sensors.engine_vibration.toFixed(2)} mm/s`;

    $("liveTagTemp").textContent = `${sensors.engine_temp.toFixed(1)} °C`;
    $("liveTagRpm").textContent = `${Math.round(sensors.engine_rpm)} RPM`;
    $("liveTagVolt").textContent = `${sensors.battery_voltage.toFixed(2)} V`;
    $("liveTagVib").textContent = `${sensors.engine_vibration.toFixed(2)} mm/s`;

    // Live Strip
    $("live-oil_pressure").textContent = `${sensors.oil_pressure.toFixed(1)} PSI`;
    $("live-coolant_temp").textContent = `${sensors.coolant_temp.toFixed(1)} °C`;
    $("live-vehicle_speed").textContent = `${sensors.vehicle_speed.toFixed(1)} km/h`;
    $("live-health_score").textContent = `${score} / 100 (${prediction.health_grade})`;
    $("live-condition").textContent = prediction.condition;
    $("live-condition").style.color = color;

    // Vehicle HUD Subsystem Beacons
    updateSubsystemHud(prediction.subsystem_status);

    // AI Diagnostics Probabilities & Lists
    const probs = prediction.probabilities || {};
    const pNorm = (probs.NORMAL || 0) * 100;
    const pWarn = (probs.WARNING || 0) * 100;
    const pCrit = (probs.CRITICAL || 0) * 100;

    $("probNormalVal").textContent = `${pNorm.toFixed(1)}%`;
    $("probWarningVal").textContent = `${pWarn.toFixed(1)}%`;
    $("probCriticalVal").textContent = `${pCrit.toFixed(1)}%`;
    $("probNormalBar").style.width = `${pNorm}%`;
    $("probWarningBar").style.width = `${pWarn}%`;
    $("probCriticalBar").style.width = `${pCrit}%`;

    renderDiagnosticLists(
      "overviewAbnormalList",
      "overviewCausesList",
      "overviewActionsList",
      prediction
    );

    // Update Predictive Maintenance view from latest state
    renderPredictiveMaintenance(prediction, sensors);

    if (pushToChart) {
      pushTelemetryBuffer(timestamp, sensors);
    }
  }

  function updateSubsystemHud(subsystems = {}) {
    const map = [
      { key: "engine", node: "hudNodeEngine", text: "hudEngineText", beacon: "beaconEngine" },
      { key: "cooling", node: "hudNodeCooling", text: "hudCoolingText", beacon: "beaconCooling" },
      { key: "battery", node: "hudNodeBattery", text: "hudBatteryText", beacon: "beaconBattery" },
      { key: "oil", node: "hudNodeOil", text: "hudOilText", beacon: "beaconOil" },
    ];

    map.forEach(({ key, node, text, beacon }) => {
      const status = subsystems[key] || "NORMAL";
      const nodeEl = $(node);
      const textEl = $(text);
      const beaconEl = $(beacon);

      if (nodeEl) {
        nodeEl.classList.remove("state-warning", "state-critical");
        if (status === "WARNING") nodeEl.classList.add("state-warning");
        if (status === "CRITICAL") nodeEl.classList.add("state-critical");
      }
      if (textEl) {
        textEl.textContent = status;
        textEl.style.color = conditionColor(status);
      }
      if (beaconEl) {
        beaconEl.setAttribute("fill", conditionColor(status));
      }
    });
  }

  function renderDiagnosticLists(abnormalId, causesId, actionsId, prediction) {
    const abnormalEl = $(abnormalId);
    const causesEl = $(causesId);
    const actionsEl = $(actionsId);

    if (abnormalEl) {
      const items = prediction.abnormal_parameters || [];
      abnormalEl.innerHTML = items.length
        ? items
            .map(
              (p) =>
                `<li class="sev-${p.severity.toLowerCase()}"><strong>${escapeHtml(
                  p.label
                )}:</strong> ${escapeHtml(p.value)} ${escapeHtml(p.unit)} (${escapeHtml(
                  p.severity
                )}) — normal ${escapeHtml(p.normal_range)}</li>`
            )
            .join("")
        : `<li>All 7 sensors within documented operating thresholds.</li>`;
    }

    if (causesEl) {
      causesEl.innerHTML = (prediction.possible_causes || [])
        .map((c) => `<li>${escapeHtml(c)}</li>`)
        .join("");
    }

    if (actionsEl) {
      actionsEl.innerHTML = (prediction.recommended_actions || [])
        .map((a) => `<li>${escapeHtml(a)}</li>`)
        .join("");
    }
  }

  function renderPredictiveMaintenance(prediction, sensors) {
    const grid = $("maintenanceSubsystemGrid");
    const badge = $("maintConditionBadge");
    const actionsList = $("maintActionsDetailed");
    if (!grid || !actionsList) return;

    const sub = prediction.subsystem_status || {};
    const cards = [
      {
        title: "Cooling System",
        status: sub.cooling || "NORMAL",
        reading: `Coolant: ${sensors.coolant_temp.toFixed(1)} °C · Engine: ${sensors.engine_temp.toFixed(1)} °C`,
        guidance:
          sub.cooling === "NORMAL"
            ? "Thermal levels are stable. Continue routine coolant level checks during scheduled service."
            : "Inspect cooling system, check coolant reservoir level (when engine is cool), verify radiator fan operation, and check hoses for leaks.",
      },
      {
        title: "Battery & Charging",
        status: sub.battery || "NORMAL",
        reading: `Voltage: ${sensors.battery_voltage.toFixed(2)} V`,
        guidance:
          sub.battery === "NORMAL"
            ? "Charging voltage is within normal operating range (12.6 – 14.6 V)."
            : "Check battery health, inspect terminal cleanliness/tightness, and verify alternator charging output under load.",
      },
      {
        title: "Engine Mechanical & Vibration",
        status: sub.engine || "NORMAL",
        reading: `Vibration: ${sensors.engine_vibration.toFixed(2)} mm/s · RPM: ${Math.round(sensors.engine_rpm)}`,
        guidance:
          sub.engine === "NORMAL"
            ? "Vibration and RPM stability remain nominal across current simulated load."
            : "Inspect engine vibration sources, check engine mounts, accessory drive belt tension, and ignition/combustion balance.",
      },
      {
        title: "Lubrication & Oil System",
        status: sub.oil || "NORMAL",
        reading: `Oil Pressure: ${sensors.oil_pressure.toFixed(1)} PSI`,
        guidance:
          sub.oil === "NORMAL"
            ? "Oil pressure tracks normally. Follow regular oil and filter inspection intervals."
            : "Verify oil pressure reading, check engine oil level and condition, and inspect oil pump/filter or pressure sender.",
      },
    ];

    grid.innerHTML = cards
      .map(
        (card) => `
        <article class="card">
          <div class="maint-card-status">
            <span class="card-title">${escapeHtml(card.title.toUpperCase())}</span>
            <span class="condition-badge ${badgeClass(card.status)}">${escapeHtml(card.status)}</span>
          </div>
          <div class="mono meta-sub" style="margin-bottom:8px;">${escapeHtml(card.reading)}</div>
          <p class="muted-text" style="margin:0;color:var(--text-primary);">${escapeHtml(card.guidance)}</p>
        </article>
      `
      )
      .join("");

    if (badge) {
      badge.textContent = prediction.condition;
      badge.className = `condition-badge ${badgeClass(prediction.condition)}`;
    }

    actionsList.innerHTML = (prediction.recommended_actions || [])
      .map((a) => `<li>${escapeHtml(a)}</li>`)
      .join("");
  }

  /* ==================== LIVE POLLING & SCENARIO SIMULATION ==================== */

  function setConnectionStatus(online) {
    const pill = $("connectionStatus");
    const label = $("connectionLabel");
    if (!pill || !label) return;
    pill.classList.remove("status-online", "status-offline", "status-connecting");
    if (online) {
      pill.classList.add("status-online");
      label.textContent = "API ONLINE";
    } else {
      pill.classList.add("status-offline");
      label.textContent = "API OFFLINE";
    }
  }

  async function pollLiveTelemetry() {
    if (state.pollInFlight) return;
    state.pollInFlight = true;
    try {
      const endpoint =
        state.telemetryMode === "hil_simulation"
          ? `/api/vehicle/live?scenario=${encodeURIComponent(state.scenario)}`
          : "/api/vehicle/live";
      const data = await apiFetch(endpoint);
      state.connectionFailures = 0;
      if (state.connectionLostBanner) {
        hideBanner();
        state.connectionLostBanner = false;
      }
      setConnectionStatus(true);
      renderTelemetryData(data, true);
    } catch (err) {
      state.connectionFailures += 1;
      if (state.connectionFailures >= 2) {
        setConnectionStatus(false);
        state.connectionLostBanner = true;
        showBanner(`Unable to reach backend telemetry API: ${err.message}`, true);
      }
    } finally {
      state.pollInFlight = false;
    }
  }

  function startPolling() {
    if (state.pollTimerId) {
      clearInterval(state.pollTimerId);
      state.pollTimerId = null;
    }
    if (!state.isStreaming) return;
    state.pollTimerId = setInterval(pollLiveTelemetry, state.pollingIntervalMs);
  }

  function updateStreamButtonUI() {
    const label = $("toggleStreamLabel");
    const settingsBtn = $("settingsToggleStreamBtn");
    const intervalSec = (state.pollingIntervalMs / 1000).toFixed(1).replace(/\.0$/, "");
    if ($("streamIntervalDisplay")) {
      $("streamIntervalDisplay").textContent = `${intervalSec}s`;
    }
    if (label) {
      label.textContent = state.isStreaming ? `Pause Live (${intervalSec}s)` : "Resume Live";
    }
    if (settingsBtn) {
      settingsBtn.textContent = state.isStreaming ? "Pause Live Telemetry" : "Resume Live Telemetry";
    }
  }

  async function triggerScenarioSimulation(scenario, showToast = true) {
    try {
      const data = await apiFetch("/api/vehicle/simulate", {
        method: "POST",
        body: JSON.stringify({ scenario, save_to_history: true }),
      });
      setConnectionStatus(true);
      renderTelemetryData(data, true);
      if (showToast) {
        showBanner(
          `HIL scenario "${scenario}" applied — Predicted: ${data.prediction.condition} (Score: ${data.prediction.health_score}/100, saved as Report #${data.report_id}).`
        );
      }
      if (state.activeView === "history") loadHistoryView();
      if (state.activeView === "analytics") loadAnalyticsView();
    } catch (err) {
      showBanner(`Simulation error: ${err.message}`, true);
    }
  }

  async function loadReplayOptions() {
    const select = $("replaySelect");
    if (!select) return;
    try {
      const data = await apiFetch("/api/vehicle/replays");
      if (Array.isArray(data.logs) && data.logs.length) {
        select.innerHTML = data.logs
          .map(
            (log) =>
              `<option value="${escapeHtml(log.name)}">${escapeHtml(log.description)} (${log.frames}f)</option>`
          )
          .join("");
      }
    } catch {
      // Keep default HTML fallback options
    }
  }

  async function startBuiltInReplay() {
    const select = $("replaySelect");
    const logName = select?.value;
    if (!logName) return;
    try {
      const data = await apiFetch("/api/vehicle/replay/start", {
        method: "POST",
        body: JSON.stringify({ log_name: logName }),
      });
      setConnectionStatus(true);
      resetTelemetryBuffers();
      renderTelemetryData(data, true);
      if (!state.isStreaming) {
        state.isStreaming = true;
        updateStreamButtonUI();
        startPolling();
      }
      showBanner(
        `Drive-Log Replay started: ${logName} (${data.replay_info?.total_frames || 0} frames streaming live).`
      );
    } catch (err) {
      showBanner(`Drive replay error: ${err.message}`, true);
    }
  }

  async function handleCsvUpload(event) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    try {
      const csvText = await file.text();
      const data = await apiFetch("/api/vehicle/replay/upload", {
        method: "POST",
        body: JSON.stringify({ filename: file.name, csv_content: csvText }),
      });
      setConnectionStatus(true);
      resetTelemetryBuffers();
      renderTelemetryData(data, true);
      if (!state.isStreaming) {
        state.isStreaming = true;
        updateStreamButtonUI();
        startPolling();
      }
      showBanner(
        `Custom CSV Drive Log loaded: ${file.name} (${data.replay_info?.total_frames || 0} frames streaming).`
      );
    } catch (err) {
      showBanner(`CSV upload error: ${err.message}`, true);
    }
  }

  async function saveCurrentSnapshot() {
    try {
      const data = await apiFetch("/api/vehicle/snapshot", { method: "POST" });
      setConnectionStatus(true);
      showBanner(
        `Diagnostic snapshot saved as Report #${data.report_id} (${data.prediction.condition}, Score: ${data.prediction.health_score}/100).`
      );
      if (state.activeView === "history") loadHistoryView();
      if (state.activeView === "analytics") loadAnalyticsView();
    } catch (err) {
      showBanner(`Snapshot error: ${err.message}`, true);
    }
  }

  /* ==================== MANUAL DIAGNOSTICS ==================== */

  function validateManualInputs(payload) {
    const errors = [];
    for (const [field, spec] of Object.entries(SENSOR_RANGES)) {
      const val = payload[field];
      if (Number.isNaN(val) || val === null || val === undefined) {
        errors.push(`${spec.label} is required.`);
      } else if (val < spec.min || val > spec.max) {
        errors.push(`${spec.label} must be between ${spec.min} and ${spec.max} ${spec.unit}.`);
      }
    }
    return errors;
  }

  function renderManualResult(data) {
    const { prediction, report_id } = data;
    const badge = $("manualResultBadge");
    badge.textContent = report_id ? `REPORT #${report_id} · ${prediction.condition}` : prediction.condition;
    badge.className = `condition-badge ${badgeClass(prediction.condition)}`;

    $("manualConditionText").textContent = prediction.condition;
    $("manualConditionText").style.color = conditionColor(prediction.condition);
    $("manualConfidenceText").textContent = `ML Confidence: ${Number(prediction.confidence).toFixed(1)}% (Normal ${(prediction.probabilities.NORMAL * 100).toFixed(1)}% | Warn ${(prediction.probabilities.WARNING * 100).toFixed(1)}% | Crit ${(prediction.probabilities.CRITICAL * 100).toFixed(1)}%)`;

    $("manualScoreNumber").textContent = `${prediction.health_score} / 100`;
    $("manualScoreGrade").textContent = prediction.health_grade;
    $("manualScoreGrade").style.color = conditionColor(prediction.condition);
    $("manualScoreExplanation").textContent = prediction.score_explanation;
    $("manualModelDisclaimer").textContent = prediction.model_disclaimer;

    const bdList = $("manualBreakdownList");
    if (bdList) {
      const items = prediction.score_breakdown || [];
      bdList.innerHTML = items.length
        ? items
            .map(
              (item) =>
                `<li><span><strong>${escapeHtml(item.label)}:</strong> ${escapeHtml(
                  item.reason
                )}</span><strong class="mono text-warning">-${Number(item.penalty).toFixed(1)}</strong></li>`
            )
            .join("")
        : `<li><span>All parameters nominal</span><strong class="mono text-normal">-0.0</strong></li>`;
    }

    renderDiagnosticLists(
      "manualAbnormalList",
      "manualCausesList",
      "manualActionsList",
      prediction
    );
  }

  async function handleManualSubmit(event) {
    event.preventDefault();
    const errorBox = $("formValidationError");
    errorBox.classList.add("hidden");
    errorBox.textContent = "";

    const payload = {
      engine_temp: parseFloat($("input_engine_temp").value),
      engine_rpm: parseFloat($("input_engine_rpm").value),
      battery_voltage: parseFloat($("input_battery_voltage").value),
      engine_vibration: parseFloat($("input_engine_vibration").value),
      oil_pressure: parseFloat($("input_oil_pressure").value),
      coolant_temp: parseFloat($("input_coolant_temp").value),
      vehicle_speed: parseFloat($("input_vehicle_speed").value),
    };

    const errors = validateManualInputs(payload);
    if (errors.length) {
      errorBox.textContent = errors.join(" ");
      errorBox.classList.remove("hidden");
      return;
    }

    const submitBtn = $("analyzeVehicleBtn");
    submitBtn.disabled = true;
    try {
      const result = await apiFetch("/api/vehicle/analyze", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setConnectionStatus(true);
      renderManualResult(result);
      renderPredictiveMaintenance(result.prediction, result.sensors);
      showBanner(
        `Manual diagnostic complete — ${result.prediction.condition} (Score: ${result.prediction.health_score}/100, saved as Report #${result.report_id}).`
      );
      if (state.activeView === "history") loadHistoryView();
    } catch (err) {
      errorBox.textContent = `Analysis failed: ${err.message}`;
      errorBox.classList.remove("hidden");
    } finally {
      submitBtn.disabled = false;
    }
  }

  /* ==================== ANALYTICS & ML METRICS ==================== */

  function renderAnalyticsCharts(stats, metrics) {
    if (typeof Chart === "undefined") return;

    // 1. Outcome Distribution Doughnut
    const distCanvas = $("analyticsDistributionChart");
    if (distCanvas) {
      if (state.charts.distribution) state.charts.distribution.destroy();
      const counts = [stats.normal_count, stats.warning_count, stats.critical_count];
      const hasData = counts.some((c) => c > 0);
      state.charts.distribution = new Chart(distCanvas.getContext("2d"), {
        type: "doughnut",
        data: {
          labels: hasData ? ["NORMAL", "WARNING", "CRITICAL"] : ["No Reports Yet"],
          datasets: [
            {
              data: hasData ? counts : [1],
              backgroundColor: hasData
                ? ["#2CE59B", "#FFB347", "#FF5468"]
                : ["rgba(148, 163, 184, 0.2)"],
              borderColor: document.body.classList.contains("theme-light") ? "#FFFFFF" : "#15192E",
              borderWidth: 2,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: "64%",
          plugins: {
            legend: {
              position: "bottom",
              labels: {
                color: document.body.classList.contains("theme-light") ? "#0F172A" : "#F8FAFC",
                padding: 14,
              },
            },
          },
        },
      });
    }

    // 2. Feature Importances Bar Chart
    const impCanvas = $("analyticsImportanceChart");
    if (impCanvas && metrics?.feature_importances) {
      if (state.charts.importance) state.charts.importance.destroy();
      const entries = Object.entries(metrics.feature_importances).sort((a, b) => b[1] - a[1]);
      const barColors = ["#FF7849", "#2DD4BF", "#2CE59B", "#F472B6", "#FFB347", "#38BDF8", "#7B7CFF"];
      state.charts.importance = new Chart(impCanvas.getContext("2d"), {
        type: "bar",
        data: {
          labels: entries.map(([k]) => SENSOR_RANGES[k]?.label || k),
          datasets: [
            {
              label: "Feature Importance",
              data: entries.map(([, v]) => Number((v * 100).toFixed(2))),
              backgroundColor: entries.map((_, idx) => `${barColors[idx % barColors.length]}CC`),
              borderColor: entries.map((_, idx) => barColors[idx % barColors.length]),
              borderWidth: 1,
              borderRadius: 6,
            },
          ],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: (ctx) => `${ctx.raw}% importance`,
              },
            },
          },
          scales: {
            x: {
              ticks: {
                color: document.body.classList.contains("theme-light") ? "#475569" : "#94A3B8",
                callback: (v) => `${v}%`,
              },
              grid: { color: "rgba(148, 163, 184, 0.08)" },
            },
            y: {
              ticks: {
                color: document.body.classList.contains("theme-light") ? "#0F172A" : "#F8FAFC",
                font: { size: 11 },
              },
              grid: { display: false },
            },
          },
        },
      });
    }
  }

  async function loadAnalyticsView() {
    try {
      const [stats, metrics] = await Promise.all([
        apiFetch("/api/vehicle/stats"),
        apiFetch("/api/model/metrics"),
      ]);

      $("statTotalChecks").textContent = String(stats.total_checks);
      $("statNormalCount").textContent = String(stats.normal_count);
      $("statWarningCount").textContent = String(stats.warning_count);
      $("statCriticalCount").textContent = String(stats.critical_count);
      $("statAvgScore").textContent =
        stats.average_health_score !== null ? `${stats.average_health_score}/100` : "--";

      $("modelSamplesTag").textContent = `${metrics.total_samples} SAMPLES (${metrics.train_samples} TRAIN / ${metrics.test_samples} TEST)`;
      $("metricAccuracy").textContent = `${(metrics.accuracy * 100).toFixed(2)}%`;
      $("metricPrecision").textContent = `${(metrics.precision_weighted * 100).toFixed(2)}%`;
      $("metricRecall").textContent = `${(metrics.recall_weighted * 100).toFixed(2)}%`;
      $("metricF1").textContent = `${(metrics.f1_weighted * 100).toFixed(2)}%`;
      $("analyticsModelDisclaimer").textContent = `${metrics.dataset_type}. ${metrics.disclaimer}`;

      const perClassBody = $("perClassTableBody");
      if (perClassBody) {
        perClassBody.innerHTML = metrics.class_labels
          .map((label) => {
            const m = metrics.per_class_metrics[label] || {};
            return `
              <tr>
                <td><span class="condition-badge ${badgeClass(label)}">${escapeHtml(label)}</span></td>
                <td class="mono">${((m.precision || 0) * 100).toFixed(2)}%</td>
                <td class="mono">${((m.recall || 0) * 100).toFixed(2)}%</td>
                <td class="mono">${((m.f1_score || 0) * 100).toFixed(2)}%</td>
                <td class="mono">${m.support ?? 0}</td>
              </tr>
            `;
          })
          .join("");
      }

      const cmBody = $("confusionMatrixBody");
      if (cmBody && Array.isArray(metrics.confusion_matrix)) {
        cmBody.innerHTML = metrics.confusion_matrix
          .map((row, idx) => {
            const rowLabel = metrics.class_labels[idx];
            return `
              <tr>
                <th>${escapeHtml(rowLabel)}</th>
                ${row
                  .map(
                    (val, colIdx) =>
                      `<td class="mono" style="${
                        idx === colIdx
                          ? "color:var(--accent-cyan);font-weight:700;"
                          : "color:var(--text-secondary);"
                      }">${val}</td>`
                  )
                  .join("")}
              </tr>
            `;
          })
          .join("");
      }

      renderAnalyticsCharts(stats, metrics);
    } catch (err) {
      showBanner(`Failed to load analytics: ${err.message}`, true);
    }
  }

  /* ==================== DIAGNOSTIC HISTORY & MODAL ==================== */

  async function loadHistoryView() {
    const tbody = $("historyTableBody");
    const filter = $("historyFilterSelect")?.value || "";
    try {
      const query = filter ? `?limit=100&condition=${encodeURIComponent(filter)}` : "?limit=100";
      const records = await apiFetch(`/api/vehicle/history${query}`);
      state.historyRecords = records;

      if (!records.length) {
        tbody.innerHTML = `
          <tr>
            <td colspan="7" class="empty-cell">
              No diagnostic reports saved yet. Run a Manual Diagnostic or click a Simulation Scenario to persist reports.
            </td>
          </tr>
        `;
        return;
      }

      tbody.innerHTML = records
        .map((rec) => {
          const sourceLabel =
            rec.source === "manual_input"
              ? "Manual Input"
              : rec.source === "drive_replay"
              ? `Drive Replay (${rec.scenario || "CSV"})`
              : `HIL Sim (${rec.scenario || "DEMO"})`;
          const abnormalSummary = rec.abnormal_parameters?.length
            ? rec.abnormal_parameters
                .map((a) => `${a.label}: ${a.value}${a.unit}`)
                .join(", ")
            : "None (All normal)";
          return `
            <tr>
              <td class="mono">#${rec.id}</td>
              <td class="mono">${escapeHtml(formatTimestamp(rec.timestamp))}</td>
              <td>${escapeHtml(sourceLabel)}</td>
              <td class="mono"><strong>${rec.health_score}</strong>/100 (${escapeHtml(rec.health_grade)})</td>
              <td><span class="condition-badge ${badgeClass(rec.condition)}">${escapeHtml(rec.condition)}</span></td>
              <td>${escapeHtml(abnormalSummary)}</td>
              <td>
                <button class="btn btn-outline btn-sm view-report-btn" data-report-id="${rec.id}" type="button">
                  View Report
                </button>
              </td>
            </tr>
          `;
        })
        .join("");
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">Error loading history: ${escapeHtml(err.message)}</td></tr>`;
    }
  }

  function openReportModal(reportId) {
    const rec = state.historyRecords.find((r) => r.id === Number(reportId));
    if (!rec) return;

    $("modalTitle").textContent = `DIAGNOSTIC REPORT #${rec.id} · ${rec.condition}`;
    const s = rec.sensors;
    const sensorCells = [
      ["Engine Temp", `${s.engine_temp} °C`],
      ["Engine RPM", `${s.engine_rpm} RPM`],
      ["Battery Voltage", `${s.battery_voltage} V`],
      ["Engine Vibration", `${s.engine_vibration} mm/s`],
      ["Oil Pressure", `${s.oil_pressure} PSI`],
      ["Coolant Temp", `${s.coolant_temp} °C`],
      ["Vehicle Speed", `${s.vehicle_speed} km/h`],
    ];

    $("modalBody").innerHTML = `
      <div class="meta-row"><span>Timestamp</span><strong class="mono">${escapeHtml(formatTimestamp(rec.timestamp))}</strong></div>
      <div class="meta-row"><span>Source</span><strong>${escapeHtml(rec.source === "manual_input" ? "Manual Diagnostic Input" : rec.source === "drive_replay" ? `Drive Replay (${rec.scenario || "CSV"})` : `HIL Fault Simulation (${rec.scenario || "DEMO"})`)}</strong></div>
      <div class="meta-row"><span>Health Score</span><strong class="mono">${rec.health_score}/100 (${escapeHtml(rec.health_grade)})</strong></div>
      <div class="meta-row"><span>ML Confidence</span><strong class="mono">${Number(rec.confidence).toFixed(1)}%</strong></div>

      <h3 style="margin:14px 0 6px;font-size:12px;color:var(--accent-cyan);">SENSOR SNAPSHOT</h3>
      <div class="modal-sensor-grid">
        ${sensorCells
          .map(
            ([k, v]) => `
            <div class="modal-sensor-item">
              <span class="meta-label">${escapeHtml(k)}</span>
              <strong class="mono">${escapeHtml(v)}</strong>
            </div>`
          )
          .join("")}
      </div>

      <h3 style="margin:14px 0 6px;font-size:12px;color:var(--accent-cyan);">ABNORMAL PARAMETERS</h3>
      <ul class="diag-list">
        ${
          rec.abnormal_parameters.length
            ? rec.abnormal_parameters
                .map((p) => `<li><strong>${escapeHtml(p.label)}:</strong> ${escapeHtml(p.message)}</li>`)
                .join("")
            : "<li>None — all sensors within documented normal operating ranges.</li>"
        }
      </ul>

      <h3 style="margin:14px 0 6px;font-size:12px;color:var(--accent-cyan);">POSSIBLE CAUSES</h3>
      <ul class="diag-list">
        ${rec.possible_causes.map((c) => `<li>${escapeHtml(c)}</li>`).join("")}
      </ul>

      <h3 style="margin:14px 0 6px;font-size:12px;color:var(--accent-cyan);">RECOMMENDED PREVENTIVE ACTIONS</h3>
      <ul class="diag-list">
        ${rec.recommended_actions.map((a) => `<li>${escapeHtml(a)}</li>`).join("")}
      </ul>
    `;

    $("reportModal").classList.remove("hidden");
  }

  function closeReportModal() {
    $("reportModal")?.classList.add("hidden");
  }

  /* ==================== SETTINGS & SYSTEM CHECK ==================== */

  async function checkBackendStatus() {
    if ($("settingsApiBase")) {
      $("settingsApiBase").textContent = API_BASE || window.location.origin;
    }
    try {
      const status = await apiFetch("/");
      setConnectionStatus(true);
      if ($("settingsBackendStatus")) {
        $("settingsBackendStatus").textContent = String(status.status).toUpperCase();
      }
      if ($("settingsModelLoaded")) {
        $("settingsModelLoaded").textContent = status.model_loaded ? "YES (CACHED)" : "NO";
      }
      if ($("settingsModelType")) {
        $("settingsModelType").textContent = status.model_type || "RandomForestClassifier";
      }
    } catch (err) {
      setConnectionStatus(false);
      if ($("settingsBackendStatus")) {
        $("settingsBackendStatus").textContent = `OFFLINE (${err.message})`;
      }
    }
  }

  async function handleClearHistory() {
    const btn = $("btnClearHistory");
    if (!state.clearConfirmPending) {
      state.clearConfirmPending = true;
      btn.textContent = "Click Again to Confirm Clear";
      clearTimeout(state.clearConfirmTimer);
      state.clearConfirmTimer = setTimeout(() => {
        state.clearConfirmPending = false;
        btn.innerHTML = '<i data-lucide="trash-2"></i> Clear History';
        if (window.lucide) window.lucide.createIcons();
      }, 4000);
      return;
    }

    clearTimeout(state.clearConfirmTimer);
    state.clearConfirmPending = false;
    try {
      const res = await apiFetch("/api/vehicle/history", { method: "DELETE" });
      btn.innerHTML = '<i data-lucide="trash-2"></i> Clear History';
      if (window.lucide) window.lucide.createIcons();
      showBanner(`Cleared ${res.deleted_records} diagnostic report(s) from SQLite history.`);
      loadHistoryView();
      loadAnalyticsView();
    } catch (err) {
      showBanner(`Failed to clear history: ${err.message}`, true);
    }
  }

  /* ==================== EVENT WIRING & INIT ==================== */

  function bindEvents() {
    // Sidebar navigation
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    // Quick view links
    document.querySelectorAll("[data-goto]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.goto));
    });

    // Mobile drawer
    $("mobileMenuBtn")?.addEventListener("click", () => {
      $("sidebar")?.classList.toggle("open");
      $("sidebarBackdrop")?.classList.toggle("open");
    });
    $("sidebarBackdrop")?.addEventListener("click", closeMobileMenu);

    // Scenario simulation buttons
    document.querySelectorAll(".scenario-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        triggerScenarioSimulation(btn.dataset.scenario, true);
      });
    });

    // Save snapshot button on Overview
    $("btnLogSnapshot")?.addEventListener("click", saveCurrentSnapshot);

    // Drive-Log Replay & CSV Upload
    $("btnStartReplay")?.addEventListener("click", startBuiltInReplay);
    $("btnUploadCsv")?.addEventListener("click", () => $("csvUploadInput")?.click());
    $("csvUploadInput")?.addEventListener("change", handleCsvUpload);

    // Stream Play / Pause
    const toggleStream = () => {
      state.isStreaming = !state.isStreaming;
      updateStreamButtonUI();
      startPolling();
      if (state.isStreaming) pollLiveTelemetry();
    };
    $("toggleStreamBtn")?.addEventListener("click", toggleStream);
    $("settingsToggleStreamBtn")?.addEventListener("click", toggleStream);

    // Live view buttons
    $("btnClearCharts")?.addEventListener("click", resetTelemetryBuffers);
    $("btnPollNow")?.addEventListener("click", pollLiveTelemetry);

    // Manual form preset fill buttons
    document.querySelectorAll(".preset-fill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = PRESET_SAMPLES[btn.dataset.preset];
        if (!preset) return;
        for (const [k, v] of Object.entries(preset)) {
          const input = $(`input_${k}`);
          if (input) input.value = v;
        }
        $("formValidationError")?.classList.add("hidden");
      });
    });

    // Manual diagnostic submit
    $("manualDiagnosticForm")?.addEventListener("submit", handleManualSubmit);

    // Analytics & History controls
    $("btnRefreshAnalytics")?.addEventListener("click", loadAnalyticsView);
    $("btnRefreshHistory")?.addEventListener("click", loadHistoryView);
    $("historyFilterSelect")?.addEventListener("change", loadHistoryView);

    // History row View Report delegation
    $("historyTableBody")?.addEventListener("click", (e) => {
      const btn = e.target.closest(".view-report-btn");
      if (btn) openReportModal(btn.dataset.reportId);
    });

    // Modal close
    $("closeModalBtn")?.addEventListener("click", closeReportModal);
    $("modalBackdrop")?.addEventListener("click", closeReportModal);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeReportModal();
    });

    // Settings
    $("pollingIntervalSelect")?.addEventListener("change", (e) => {
      state.pollingIntervalMs = Number(e.target.value) || 2500;
      updateStreamButtonUI();
      startPolling();
    });
    $("btnCheckBackend")?.addEventListener("click", checkBackendStatus);
    $("btnClearHistory")?.addEventListener("click", handleClearHistory);
    $("closeAlertBanner")?.addEventListener("click", hideBanner);
    $("themeToggleBtn")?.addEventListener("click", () => {
      const next = document.body.classList.contains("theme-light") ? "dark" : "light";
      applyTheme(next);
    });
  }

  async function init() {
    if (window.lucide) {
      window.lucide.createIcons();
    }
    updateDriverGreeting();
    startClock();
    initCharts();
    try {
      const savedTheme = localStorage.getItem("autosense_theme");
      if (savedTheme === "light" || savedTheme === "dark") applyTheme(savedTheme);
    } catch {
      // Ignore storage error
    }
    bindEvents();
    updateStreamButtonUI();
    await loadReplayOptions();
    await checkBackendStatus();
    await pollLiveTelemetry();
    startPolling();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
