const STATE = {
  init: null,
  currentSampleData: null,
  simBaseId: "",
  simOverrides: {},
  simGlobalShift: 0.0,
  simTimer: null,
};

const MODEL_COLORS = {
  elastic_net_5000: "#1d4ed8",
  elastic_net_50: "#3b82f6",
  svr_500: "#7c3aed",
  gb_500: "#dc2626",
  rf_50: "#059669",
};

function fmtSigned(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return "--";
  const sign = val > 0 ? "+" : "";
  return `${sign}${val.toFixed(2)}`;
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

function setupTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab").forEach((t) => {
        t.classList.toggle("active", t === btn);
        t.setAttribute("aria-selected", t === btn ? "true" : "false");
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });
    });
  });
}

function fmtInt(n) {
  return Number(n).toLocaleString("en-US");
}

function renderModelRuler(containerId, models, referenceAge, refLabel = "vs actual") {
  const container = document.getElementById(containerId);
  container.innerHTML = "";
  const maxAge = 108;

  models.forEach((m) => {
    const row = document.createElement("div");
    row.className = "ruler-row";

    const pct = Math.max(0, Math.min(100, (m.predicted_age / maxAge) * 100));
    const refPct =
      referenceAge !== null && referenceAge !== undefined
        ? Math.max(0, Math.min(100, (referenceAge / maxAge) * 100))
        : null;
    const errText =
      referenceAge !== null && referenceAge !== undefined
        ? `${fmtSigned(m.predicted_age - referenceAge)} y ${refLabel}`
        : `Test MAE ${m.test_mae.toFixed(2)} y`;

    const color = MODEL_COLORS[m.key] || "#1d4ed8";

    row.innerHTML = `
      <div class="ruler-name">
        ${m.short_label}
        <small>${fmtInt(m.cpg_count)} CpGs · Test R² ${m.test_r2.toFixed(3)}</small>
      </div>
      <div class="ruler-track">
        <div class="ruler-fill" style="width:${pct}%; background:${color}; opacity:0.86;"></div>
        ${refPct !== null ? `<div class="ruler-actual-line" style="left:${refPct}%;" title="Reference age: ${referenceAge} y"></div>` : ""}
      </div>
      <div class="ruler-val">
        ${m.predicted_age.toFixed(1)} y
        <span class="ruler-err">${errText}</span>
      </div>
    `;
    container.appendChild(row);
  });
}

function renderContribChart(containerId, contributors, limit = 12) {
  const container = document.getElementById(containerId);
  container.innerHTML = "";
  const items = contributors.slice(0, limit);
  const maxAbs = Math.max(0.25, ...items.map((c) => Math.abs(c.contribution_years)));

  items.forEach((c) => {
    const isPos = c.contribution_years >= 0;
    const halfPct = Math.min(48, (Math.abs(c.contribution_years) / maxAbs) * 48);
    const leftPct = isPos ? 50 : 50 - halfPct;

    const row = document.createElement("div");
    row.className = "contrib-row";
    row.innerHTML = `
      <div class="contrib-info">
        <span class="contrib-gene">${c.gene_symbol}</span>
        <span class="contrib-probe">${c.probe_id}</span>
        ${c.in_hannum_71 ? `<span class="hannum-tag">Hannum</span>` : ""}
        <span class="contrib-beta">beta ${c.beta_value.toFixed(3)} (median ${c.cohort_median.toFixed(3)}) · r=${c.dev_r.toFixed(2)}</span>
      </div>
      <div class="diverging-track">
        <div class="diverging-zero"></div>
        <div class="diverging-bar ${isPos ? "pos" : "neg"}" style="left:${leftPct}%; width:${halfPct}%;"></div>
      </div>
      <div class="contrib-num ${isPos ? "pos" : "neg"}">${fmtSigned(c.contribution_years)} y</div>
    `;
    container.appendChild(row);
  });
}

function renderPredictionResult(data) {
  STATE.currentSampleData = data;
  const s = data.sample;

  document.getElementById("pred-age-value").textContent = data.primary_predicted_age.toFixed(1);
  document.getElementById("pred-base-note").textContent = `Cohort intercept: ${data.baseline_intercept.toFixed(1)} y`;

  const actualEl = document.getElementById("actual-age-value");
  const groupEl = document.getElementById("actual-group-note");
  const accelEl = document.getElementById("accel-value");
  const accelNote = document.getElementById("accel-note");

  if (s.age_years !== null && s.age_years !== undefined) {
    actualEl.textContent = s.age_years.toFixed(1);
    groupEl.textContent = `Age bracket: ${s.age_group}`;
    accelEl.textContent = fmtSigned(data.age_acceleration);
    accelEl.className = "metric-big " + (
      Math.abs(data.age_acceleration) <= 2.0
        ? "accel-neutral"
        : data.age_acceleration > 0
          ? "accel-pos"
          : "accel-neg"
    );
    accelNote.textContent =
      data.age_acceleration > 2.0
        ? "Biologically older than chronological age"
        : data.age_acceleration < -2.0
          ? "Biologically younger than chronological age"
          : "Closely aligned with chronological age";
  } else {
    actualEl.textContent = "N/A";
    groupEl.textContent = "Unlabeled uploaded sample";
    accelEl.textContent = "N/A";
    accelEl.className = "metric-big secondary-num";
    accelNote.textContent = "Provide age_years column to compute acceleration";
  }

  const metaEl = document.getElementById("donor-meta");
  metaEl.innerHTML = `
    <dt>Accession</dt><dd>${s.sample_id}</dd>
    <dt>Source</dt><dd>${data.source === "held_out_test" ? "Locked Hold-Out (n=132)" : "Uploaded CSV"}</dd>
    <dt>Sex</dt><dd>${s.sex}</dd>
    <dt>Ethnicity</dt><dd>${s.ethnicity}</dd>
    <dt>Matched CpGs</dt><dd>${fmtInt(s.matched_cpgs)} / ${fmtInt(s.total_clock_cpgs)}</dd>
  `;

  renderModelRuler("model-ruler", data.models, s.age_years);
  renderContribChart("contrib-chart", data.top_contributors, 12);
}

async function loadHeldOutSample(sampleId) {
  const select = document.getElementById("sample-select");
  select.value = sampleId;
  const data = await fetchJson(`/api/sample?id=${encodeURIComponent(sampleId)}`);
  renderPredictionResult(data);
}

/* Simulator */
function buildSimulatorSliders(markers, currentValues) {
  const container = document.getElementById("sim-sliders");
  container.innerHTML = "";

  markers.forEach((m) => {
    const val = currentValues && currentValues[m.probe_id] !== undefined ? currentValues[m.probe_id] : m.median;
    const card = document.createElement("div");
    card.className = "slider-card";
    const trend = m.dev_r >= 0 ? `r = +${m.dev_r.toFixed(2)} (increases with age)` : `r = ${m.dev_r.toFixed(2)} (decreases with age)`;
    card.innerHTML = `
      <div class="slider-header">
        <div>
          <strong>${m.gene_symbol}</strong>
          <span class="contrib-probe">${m.probe_id}</span>
          ${m.in_hannum_71 ? `<span class="hannum-tag">Hannum</span>` : ""}
        </div>
        <span class="mono-val" id="val-${m.probe_id}">${val.toFixed(3)}</span>
      </div>
      <div class="slider-meta">${trend} · Cohort 5th–95th: ${m.q05.toFixed(2)}–${m.q95.toFixed(2)}</div>
      <input type="range" data-probe="${m.probe_id}" min="0" max="1" step="0.005" value="${val.toFixed(3)}" />
    `;
    const input = card.querySelector("input");
    input.addEventListener("input", () => {
      const num = parseFloat(input.value);
      document.getElementById(`val-${m.probe_id}`).textContent = num.toFixed(3);
      STATE.simOverrides[m.probe_id] = num;
      scheduleSimulate();
    });
    container.appendChild(card);
  });
}

function scheduleSimulate() {
  if (STATE.simTimer) clearTimeout(STATE.simTimer);
  STATE.simTimer = setTimeout(runSimulation, 45);
}

async function runSimulation() {
  const payload = {
    base_sample_id: STATE.simBaseId || null,
    overrides: STATE.simOverrides,
    global_shift: STATE.simGlobalShift,
  };
  const data = await fetchJson("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  document.getElementById("sim-pred-age").textContent = data.primary_predicted_age.toFixed(1);
  document.getElementById("sim-base-age").textContent = `${data.baseline_predicted_age.toFixed(1)} y (${data.base_label})`;

  const pill = document.getElementById("sim-delta-badge");
  pill.textContent = `${fmtSigned(data.delta_years)} y`;
  pill.className = "delta-pill " + (data.delta_years > 0.05 ? "pos" : data.delta_years < -0.05 ? "neg" : "");

  renderModelRuler("sim-model-bars", data.models, data.baseline_predicted_age, "vs baseline");
  renderContribChart("sim-contrib-chart", data.top_contributors, 8);
}

async function resetSimulatorToBase(baseSampleId) {
  STATE.simBaseId = baseSampleId || "";
  STATE.simOverrides = {};
  STATE.simGlobalShift = 0.0;
  document.getElementById("sim-base-select").value = STATE.simBaseId;
  document.getElementById("global-shift-slider").value = "0";
  document.getElementById("global-shift-readout").textContent = "0.0%";

  const data = await fetchJson("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ base_sample_id: STATE.simBaseId || null, overrides: {}, global_shift: 0.0 }),
  });
  buildSimulatorSliders(STATE.init.simulator_markers, data.simulator_values);
  document.getElementById("sim-pred-age").textContent = data.primary_predicted_age.toFixed(1);
  document.getElementById("sim-base-age").textContent = `${data.baseline_predicted_age.toFixed(1)} y (${data.base_label})`;
  const pill = document.getElementById("sim-delta-badge");
  pill.textContent = "0.00 y";
  pill.className = "delta-pill";
  renderModelRuler("sim-model-bars", data.models, data.baseline_predicted_age, "vs baseline");
  renderContribChart("sim-contrib-chart", data.top_contributors, 8);
}

/* Benchmarks & Figures */
function renderBenchmarks(initData) {
  const tbody = document.querySelector("#benchmark-table tbody");
  tbody.innerHTML = "";
  const pairedLookup = {};
  (initData.tables.paired || []).forEach((row) => {
    pairedLookup[row.compared_model] = row.wilcoxon_p_value;
  });

  const rows = (initData.tables.bootstrap || []).slice().sort((a, b) => a.mae_years - b.mae_years);
  rows.forEach((r) => {
    const tr = document.createElement("tr");
    const isWinner = r.model === "Elastic Net";
    if (isWinner) tr.className = "highlight-row";
    const pVal = pairedLookup[r.model];
    const pStr = isWinner
      ? "Reference"
      : pVal !== undefined
        ? pVal < 0.0001
          ? "p < 0.0001"
          : `p = ${pVal.toFixed(4)}`
        : "--";

    tr.innerHTML = `
      <td>${r.model}</td>
      <td class="num">${r.cpg_count === 0 ? "—" : fmtInt(r.cpg_count)}</td>
      <td class="num">${r.mae_years.toFixed(2)} (${r.mae_ci_low.toFixed(2)}–${r.mae_ci_high.toFixed(2)})</td>
      <td class="num">${r.rmse_years.toFixed(2)} (${r.rmse_ci_low.toFixed(2)}–${r.rmse_ci_high.toFixed(2)})</td>
      <td class="num">${r.r2.toFixed(3)} (${r.r2_ci_low.toFixed(3)}–${r.r2_ci_high.toFixed(3)})</td>
      <td class="num">${pStr}</td>
    `;
    tbody.appendChild(tr);
  });

  const pills = document.getElementById("figure-pills");
  pills.innerHTML = "";
  const figs = initData.figures || [];
  function showFigure(index) {
    if (!figs[index]) return;
    document.getElementById("figure-caption").textContent = figs[index].title;
    document.getElementById("figure-img").src = figs[index].url;
    pills.querySelectorAll(".fig-pill").forEach((p, idx) => p.classList.toggle("active", idx === index));
  }
  figs.forEach((f, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "fig-pill" + (idx === 0 ? " active" : "");
    btn.textContent = f.title.split("(")[0].trim();
    btn.addEventListener("click", () => showFigure(idx));
    pills.appendChild(btn);
  });
  if (figs.length > 0) showFigure(0);
}

/* CSV Upload */
function setupUpload() {
  const input = document.getElementById("csv-file-input");
  const dropzone = document.getElementById("upload-dropzone");
  const statusEl = document.getElementById("upload-status");

  async function handleFile(file) {
    if (!file) return;
    statusEl.textContent = `Reading ${file.name}...`;
    try {
      const text = await file.text();
      const data = await fetchJson("/api/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csv_text: text, filename: file.name }),
      });
      statusEl.textContent = `Loaded ${file.name} (${fmtInt(data.sample.matched_cpgs)} CpGs matched)`;
      renderPredictionResult(data);
    } catch (err) {
      statusEl.textContent = `Error: ${err.message}`;
    }
  }

  input.addEventListener("change", () => handleFile(input.files[0]));
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    handleFile(e.dataTransfer.files[0]);
  });
}

async function boot() {
  setupTabs();
  setupUpload();

  const init = await fetchJson("/api/init");
  STATE.init = init;

  const select = document.getElementById("sample-select");
  const simSelect = document.getElementById("sim-base-select");
  simSelect.innerHTML = `<option value="">Cohort median methylome (~64.0 y)</option>`;

  init.samples.forEach((s) => {
    const label = `${s.sample_id} — ${s.age_years.toFixed(0)} y (${s.sex}, ${s.ethnicity.split(" ")[0]})`;
    const opt = document.createElement("option");
    opt.value = s.sample_id;
    opt.textContent = label;
    select.appendChild(opt);

    const opt2 = opt.cloneNode(true);
    simSelect.appendChild(opt2);
  });

  select.addEventListener("change", () => loadHeldOutSample(select.value));

  document.getElementById("btn-random-sample").addEventListener("click", () => {
    const pick = init.samples[Math.floor(Math.random() * init.samples.length)];
    loadHeldOutSample(pick.sample_id);
  });

  document.getElementById("btn-send-to-sim").addEventListener("click", async () => {
    const sid = STATE.currentSampleData?.source === "held_out_test" ? STATE.currentSampleData.sample.sample_id : "";
    await resetSimulatorToBase(sid);
    document.querySelector('.tab[data-tab="simulate"]').click();
  });

  const spotlightBox = document.getElementById("spotlight-list");
  init.spotlights.forEach((sp) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "spotlight-btn";
    btn.innerHTML = `<span class="sp-tag">${sp.tag}</span><span class="sp-meta">${sp.sample_id} · ${sp.age_years.toFixed(0)} y</span>`;
    btn.addEventListener("click", () => loadHeldOutSample(sp.sample_id));
    spotlightBox.appendChild(btn);
  });

  // Simulator controls
  simSelect.addEventListener("change", () => resetSimulatorToBase(simSelect.value));
  const globalSlider = document.getElementById("global-shift-slider");
  globalSlider.addEventListener("input", () => {
    STATE.simGlobalShift = parseFloat(globalSlider.value);
    const pct = Math.round(STATE.simGlobalShift * 100);
    document.getElementById("global-shift-readout").textContent = `${pct > 0 ? "+" : ""}${pct}%`;
    scheduleSimulate();
  });
  document.getElementById("btn-sim-younger").addEventListener("click", () => {
    globalSlider.value = "-0.15";
    globalSlider.dispatchEvent(new Event("input"));
  });
  document.getElementById("btn-sim-older").addEventListener("click", () => {
    globalSlider.value = "0.15";
    globalSlider.dispatchEvent(new Event("input"));
  });
  document.getElementById("btn-sim-reset").addEventListener("click", () => resetSimulatorToBase(STATE.simBaseId));

  renderBenchmarks(init);

  // Load initial spotlight (Centenarian or Median) and initialize simulator
  const initialId = init.spotlights[1]?.sample_id || init.samples[0].sample_id;
  await loadHeldOutSample(initialId);
  await resetSimulatorToBase("");
}

boot().catch((err) => {
  console.error(err);
  document.body.insertAdjacentHTML(
    "afterbegin",
    `<div style="background:#fee2e2;color:#991b1b;padding:12px 24px;font-weight:600;">Failed to initialize demo: ${err.message}</div>`
  );
});
