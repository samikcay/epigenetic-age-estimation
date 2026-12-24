const STATE = {
  init: null,
  currentSampleData: null,
  activePresetId: null,
  simBaseId: "",
  simOverrides: {},
  simGlobalShift: 0.0,
  simTimer: null,
};

function fmtSigned(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return "--";
  return `${val > 0 ? "+" : ""}${val.toFixed(1)}`;
}

function fmtInt(n) {
  return Number(n).toLocaleString("en-US");
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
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

function renderTopClues(containerId, contributors) {
  const container = document.getElementById(containerId);
  container.innerHTML = "";
  const items = contributors.slice(0, 5);
  const maxAbs = Math.max(0.25, ...items.map((c) => Math.abs(c.contribution_years)));

  items.forEach((c) => {
    const isPos = c.contribution_years >= 0;
    const halfPct = Math.min(48, (Math.abs(c.contribution_years) / maxAbs) * 48);
    const leftPct = isPos ? 50 : 50 - halfPct;
    const directionText = isPos ? "pushes older" : "pushes younger";

    const row = document.createElement("div");
    row.className = "clue-row";
    row.title = `${c.probe_id} (${c.gene_symbol}) · beta=${c.beta_value.toFixed(3)} vs cohort median ${c.cohort_median.toFixed(3)}`;
    row.innerHTML = `
      <div>
        <span class="clue-gene">${c.gene_symbol}</span>
        <span class="clue-sub">${c.probe_id} · ${directionText}</span>
      </div>
      <div class="clue-track">
        <div class="clue-zero"></div>
        <div class="clue-bar ${isPos ? "pos" : "neg"}" style="left:${leftPct}%; width:${halfPct}%;"></div>
      </div>
      <div class="clue-val ${isPos ? "pos" : "neg"}">${fmtSigned(c.contribution_years)} y</div>
    `;
    container.appendChild(row);
  });
}

function renderModelCompare(containerId, models, refAge, refWord = "from real") {
  const container = document.getElementById(containerId);
  container.innerHTML = "";
  // Show the 4 distinct core models (skip duplicate 50-CpG Elastic Net to keep it ultra-clean).
  const shown = models.filter((m) => m.key !== "elastic_net_50");
  const friendlyDesc = {
    elastic_net_5000: "Our best model (linear, 5,000 DNA sites)",
    svr_500: "Kernel model (500 DNA sites)",
    gb_500: "Boosted trees (500 DNA sites)",
    rf_50: "Random Forest trees (50 DNA sites)",
  };

  shown.forEach((m) => {
    const isWinner = m.key === "elastic_net_5000";
    const diffText =
      refAge !== null && refAge !== undefined
        ? `${fmtSigned(m.predicted_age - refAge)} y ${refWord}`
        : `Avg error ${m.test_mae.toFixed(1)} y`;

    const row = document.createElement("div");
    row.className = "model-row" + (isWinner ? " winner" : "");
    row.innerHTML = `
      <div>
        <span class="model-title">${m.short_label}</span>
        <span class="model-desc">${friendlyDesc[m.key] || `${fmtInt(m.cpg_count)} DNA sites`}</span>
      </div>
      <div class="model-score">
        <span class="model-age">${m.predicted_age.toFixed(1)} y</span>
        <span class="model-diff">${diffText}</span>
      </div>
    `;
    container.appendChild(row);
  });
}

function updateTimeline(actualAge, predAge) {
  const maxAge = 105;
  const clampPct = (v) => Math.max(2, Math.min(98, (v / maxAge) * 100));
  const predPct = clampPct(predAge);
  const pinActual = document.getElementById("pin-actual");
  const pinPred = document.getElementById("pin-pred");
  const span = document.getElementById("timeline-span");

  pinPred.style.left = `${predPct}%`;
  document.getElementById("pin-pred-text").textContent = `${predAge.toFixed(1)} y`;

  if (actualAge !== null && actualAge !== undefined) {
    const actPct = clampPct(actualAge);
    pinActual.style.display = "block";
    pinActual.style.left = `${actPct}%`;
    document.getElementById("pin-actual-text").textContent = `${actualAge.toFixed(0)} y`;
    span.style.display = "block";
    span.style.left = `${Math.min(actPct, predPct)}%`;
    span.style.width = `${Math.max(1, Math.abs(predPct - actPct))}%`;
  } else {
    pinActual.style.display = "none";
    span.style.display = "none";
  }
}

function renderPredictionResult(data) {
  STATE.currentSampleData = data;
  const s = data.sample;

  document.getElementById("pred-age-value").textContent = data.primary_predicted_age.toFixed(1);

  const actualEl = document.getElementById("actual-age-value");
  const donorLine = document.getElementById("donor-line");
  const verdict = document.getElementById("verdict-pill");

  const sexLabel = s.sex === "F" ? "Female" : s.sex === "M" ? "Male" : "Uploaded sample";
  donorLine.textContent = `${s.sample_id} · ${sexLabel}`;

  if (s.age_years !== null && s.age_years !== undefined) {
    actualEl.textContent = s.age_years.toFixed(0);
    const diff = data.age_acceleration;
    if (Math.abs(diff) <= 2.5) {
      verdict.className = "verdict-pill good";
      verdict.textContent = `Spot on — within ${Math.abs(diff).toFixed(1)} years of real age`;
    } else if (diff > 0) {
      verdict.className = "verdict-pill older";
      verdict.textContent = `DNA looks ${diff.toFixed(1)} years older than real age`;
    } else {
      verdict.className = "verdict-pill younger";
      verdict.textContent = `DNA looks ${Math.abs(diff).toFixed(1)} years younger than real age`;
    }
  } else {
    actualEl.textContent = "?";
    verdict.className = "verdict-pill good";
    verdict.textContent = "Estimated from uploaded blood DNA";
  }

  updateTimeline(s.age_years, data.primary_predicted_age);
  renderTopClues("contrib-chart", data.top_contributors);
  renderModelCompare("model-compare", data.models, s.age_years, "vs real");

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.sampleId === s.sample_id);
  });
}

async function loadHeldOutSample(sampleId) {
  document.getElementById("sample-select").value = sampleId;
  const data = await fetchJson(`/api/sample?id=${encodeURIComponent(sampleId)}`);
  renderPredictionResult(data);
}

/* Simulator */
function buildGeneSliders(markers, currentValues) {
  const container = document.getElementById("sim-sliders");
  container.innerHTML = "";
  // Show only the 4 clearest named aging genes (skip Intergenic for simplicity).
  const named = markers.filter((m) => m.gene_symbol !== "Intergenic").slice(0, 4);

  named.forEach((m) => {
    const val = currentValues && currentValues[m.probe_id] !== undefined ? currentValues[m.probe_id] : m.median;
    const item = document.createElement("div");
    item.className = "gene-slider-item";
    const explain =
      m.dev_r >= 0
        ? "Higher methylation = older biological age"
        : "Lower methylation = older biological age";
    item.innerHTML = `
      <div class="gene-slider-head">
        <strong>${m.gene_symbol}</strong>
        <span class="gene-val" id="val-${m.probe_id}">${Math.round(val * 100)}%</span>
      </div>
      <div class="gene-note">${explain} (${m.probe_id})</div>
      <input type="range" min="0" max="1" step="0.01" value="${val.toFixed(2)}" />
    `;
    const input = item.querySelector("input");
    input.addEventListener("input", () => {
      const num = parseFloat(input.value);
      document.getElementById(`val-${m.probe_id}`).textContent = `${Math.round(num * 100)}%`;
      STATE.simOverrides[m.probe_id] = num;
      scheduleSimulate();
    });
    container.appendChild(item);
  });
}

function scheduleSimulate() {
  if (STATE.simTimer) clearTimeout(STATE.simTimer);
  STATE.simTimer = setTimeout(runSimulation, 45);
}

async function runSimulation() {
  const data = await fetchJson("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      base_sample_id: STATE.simBaseId || null,
      overrides: STATE.simOverrides,
      global_shift: STATE.simGlobalShift,
    }),
  });

  document.getElementById("sim-pred-age").textContent = data.primary_predicted_age.toFixed(1);
  document.getElementById("sim-base-age").textContent = `${data.base_label} (${data.baseline_predicted_age.toFixed(1)} y)`;

  const pill = document.getElementById("sim-delta-badge");
  pill.textContent = `${fmtSigned(data.delta_years)} y`;
  pill.className = "delta-pill " + (data.delta_years > 0.1 ? "pos" : data.delta_years < -0.1 ? "neg" : "");

  renderModelCompare("sim-model-compare", data.models, data.baseline_predicted_age, "change");
}

async function resetSimulatorToBase(baseSampleId) {
  STATE.simBaseId = baseSampleId || "";
  STATE.simOverrides = {};
  STATE.simGlobalShift = 0.0;
  document.getElementById("sim-base-select").value = STATE.simBaseId;
  document.getElementById("global-shift-slider").value = "0";
  document.getElementById("global-shift-readout").textContent = "No change (0%)";

  const data = await fetchJson("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ base_sample_id: STATE.simBaseId || null, overrides: {}, global_shift: 0.0 }),
  });
  buildGeneSliders(STATE.init.simulator_markers, data.simulator_values);
  document.getElementById("sim-pred-age").textContent = data.primary_predicted_age.toFixed(1);
  document.getElementById("sim-base-age").textContent = `${data.base_label} (${data.baseline_predicted_age.toFixed(1)} y)`;
  const pill = document.getElementById("sim-delta-badge");
  pill.textContent = "0.0 y";
  pill.className = "delta-pill";
  renderModelCompare("sim-model-compare", data.models, data.baseline_predicted_age, "change");
}

/* Benchmarks */
function renderBenchmarks(initData) {
  const tbody = document.querySelector("#benchmark-table tbody");
  tbody.innerHTML = "";
  const rows = (initData.tables.bootstrap || []).slice().sort((a, b) => a.mae_years - b.mae_years);

  rows.forEach((r) => {
    const tr = document.createElement("tr");
    if (r.model === "Elastic Net") tr.className = "highlight-row";
    tr.innerHTML = `
      <td>${r.model === "Mean age" ? "Average Age Guess (Baseline)" : r.model}</td>
      <td class="num">${r.cpg_count === 0 ? "None" : fmtInt(r.cpg_count)}</td>
      <td class="num">${r.mae_years.toFixed(2)} years</td>
      <td class="num">${Math.max(0, r.r2).toFixed(3)}</td>
    `;
    tbody.appendChild(tr);
  });

  const pills = document.getElementById("figure-pills");
  pills.innerHTML = "";
  const figs = initData.figures || [];
  function showFigure(index) {
    if (!figs[index]) return;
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

/* Upload */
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
      statusEl.textContent = `Loaded ${file.name} (${fmtInt(data.sample.matched_cpgs)} DNA sites read)`;
      renderPredictionResult(data);
    } catch (err) {
      statusEl.textContent = `Error: ${err.message}`;
    }
  }

  input.addEventListener("change", () => handleFile(input.files[0]));
  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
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
  simSelect.innerHTML = `<option value="">Average Adult (~63 y)</option>`;

  init.samples.forEach((s) => {
    const label = `${s.age_years.toFixed(0)} y · ${s.sex === "F" ? "Female" : "Male"} (${s.sample_id})`;
    const opt = document.createElement("option");
    opt.value = s.sample_id;
    opt.textContent = label;
    select.appendChild(opt);
    simSelect.appendChild(opt.cloneNode(true));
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
  const simpleLabels = ["Young (26 y)", "Middle-Aged (66 y)", "Exact Hit", "101-Year-Old"];
  init.spotlights.forEach((sp, i) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-btn";
    btn.dataset.sampleId = sp.sample_id;
    btn.textContent = i === 2 ? `Exact Hit (${sp.age_years.toFixed(0)} y)` : simpleLabels[i] || `${sp.age_years.toFixed(0)} y`;
    btn.addEventListener("click", () => loadHeldOutSample(sp.sample_id));
    spotlightBox.appendChild(btn);
  });

  // Simulator events
  simSelect.addEventListener("change", () => resetSimulatorToBase(simSelect.value));
  const globalSlider = document.getElementById("global-shift-slider");
  globalSlider.addEventListener("input", () => {
    STATE.simGlobalShift = parseFloat(globalSlider.value);
    const pct = Math.round(STATE.simGlobalShift * 100);
    document.getElementById("global-shift-readout").textContent =
      pct === 0 ? "No change (0%)" : pct > 0 ? `Older shift (+${pct}%)` : `Younger shift (${pct}%)`;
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

  // Start on the clean Middle-Aged donor
  const startId = init.spotlights[1]?.sample_id || init.samples[0].sample_id;
  await loadHeldOutSample(startId);
  await resetSimulatorToBase("");
}

boot().catch((err) => {
  console.error(err);
  document.body.insertAdjacentHTML(
    "afterbegin",
    `<div style="background:#fee2e2;color:#991b1b;padding:12px 24px;font-weight:600;">Failed to load demo: ${err.message}</div>`
  );
});
