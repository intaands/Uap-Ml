const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const quickUploadBtn = document.getElementById("quick-upload-btn");
const sideUploadBtn = document.getElementById("side-upload-btn");
const sideGradcamBtn = document.getElementById("side-gradcam-btn");

const previewImg = document.getElementById("preview-img");
const previewName = document.getElementById("preview-name");
const previewInfo = document.getElementById("preview-info");
const modelSelect = document.getElementById("model-select");
const predictBtn = document.getElementById("predict-btn");

const mapBackdrop = document.getElementById("map-backdrop");
const mapActiveImg = document.getElementById("map-active-img");
const mapThumbBar = document.getElementById("map-thumb-bar");
const loader = document.getElementById("loader");
const emptyState = document.getElementById("empty-state");
const resultsStack = document.getElementById("results-stack");

const hudCard = document.getElementById("hud-card");
const hudToggleBtn = document.getElementById("hud-toggle-btn");
const hudRestoreBtn = document.getElementById("hud-restore-btn");
const hudClassName = document.getElementById("hud-class-name");
const hudSubtitle = document.getElementById("hud-subtitle");
const hudScore = document.getElementById("hud-score");
const hudScoreLabel = document.getElementById("hud-score-label");
const hudStat1 = document.getElementById("hud-stat-1");
const hudStat2 = document.getElementById("hud-stat-2");
const hudStat3 = document.getElementById("hud-stat-3");
const hudAgreement = document.getElementById("hud-agreement");
const hudFarmCat = document.getElementById("hud-farm-cat");

const agreementBanner = document.getElementById("agreement-banner");
const agreementText = document.getElementById("agreement-text");
const agreementSub = document.getElementById("agreement-sub");
const modelCardsGrid = document.getElementById("model-cards-grid");
const farmTitle = document.getElementById("farm-title");
const farmCategory = document.getElementById("farm-category");
const farmDesc = document.getElementById("farm-desc");
const gradcamGrid = document.getElementById("gradcam-grid");

const classSearch = document.getElementById("class-search");
const tableFilter = document.getElementById("table-filter");

let selectedFile = null;
let selectedSample = null;
let evalCache = null;
let currentZoom = 1;
let currentLayers = {};

const FARM_CLASSES = new Set([
  "AnnualCrop",
  "PermanentCrop",
  "Pasture",
  "HerbaceousVegetation",
  "Forest",
  "River",
  "SeaLake",
]);

function activateTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabId);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === tabId);
  });
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => activateTab(btn.dataset.tab));
});

document.querySelectorAll("[data-jump-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    activateTab(btn.dataset.jumpTab);
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
});

function triggerUploadDialog() {
  activateTab("tab-predict");
  fileInput.click();
}

if (quickUploadBtn) {
  quickUploadBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    triggerUploadDialog();
  });
}
if (sideUploadBtn) {
  sideUploadBtn.addEventListener("click", triggerUploadDialog);
}
if (sideGradcamBtn) {
  sideGradcamBtn.addEventListener("click", () => {
    activateTab("tab-predict");
    if (currentLayers.cnn) {
      setActiveMapLayer("cnn");
    } else if (resultsStack.classList.contains("visible")) {
      resultsStack.scrollIntoView({ behavior: "smooth" });
    } else {
      activateTab("tab-eval");
    }
  });
}

// Prevent clicking toolbar controls from opening dropzone unexpectedly
document.querySelectorAll(".map-top-actions, .hud-card, .map-thumb-bar, .map-zoom-controls").forEach((el) => {
  el.addEventListener("click", (e) => e.stopPropagation());
});

// Map Zoom Controls
function applyMapZoom() {
  mapBackdrop.style.transform = `scale(${currentZoom})`;
  mapActiveImg.style.transform = `scale(${currentZoom})`;
}

document.getElementById("zoom-in-btn").addEventListener("click", () => {
  currentZoom = Math.min(2.2, +(currentZoom + 0.2).toFixed(2));
  applyMapZoom();
});
document.getElementById("zoom-out-btn").addEventListener("click", () => {
  currentZoom = Math.max(1, +(currentZoom - 0.2).toFixed(2));
  applyMapZoom();
});
document.getElementById("zoom-reset-btn").addEventListener("click", () => {
  currentZoom = 1;
  applyMapZoom();
});

hudToggleBtn.addEventListener("click", () => hudCard.classList.add("hidden"));
hudRestoreBtn.addEventListener("click", () => hudCard.classList.toggle("hidden"));

// Drag & drop on hero map canvas
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    setUploadedFile(e.dataTransfer.files[0]);
  }
});

fileInput.addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) {
    setUploadedFile(e.target.files[0]);
  }
});

function setUploadedFile(file) {
  selectedFile = file;
  selectedSample = null;
  const reader = new FileReader();
  reader.onload = (ev) => {
    const src = ev.target.result;
    previewImg.src = src;
    previewName.textContent = file.name;
    previewInfo.textContent = `${(file.size / 1024).toFixed(1)} KB • Siap dianalisis`;
    currentLayers = { original: src };
    showMapImage(src);
    renderMapThumbnails();
    predictBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

function setSampleFile(sample) {
  selectedFile = null;
  selectedSample = sample.filename;
  previewImg.src = sample.url;
  previewName.textContent = sample.label;
  previewInfo.textContent = `Sampel bawaan (${sample.filename})`;
  currentLayers = { original: sample.url };
  showMapImage(sample.url);
  renderMapThumbnails();
  predictBtn.disabled = false;
  runPrediction();
}

function showMapImage(src) {
  if (!src) return;
  mapActiveImg.src = src;
  mapActiveImg.classList.add("visible");
  mapBackdrop.style.opacity = "0";
}

function setActiveMapLayer(layerKey) {
  const url = currentLayers[layerKey];
  if (!url) return;
  showMapImage(url);
  mapThumbBar.querySelectorAll(".map-thumb").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.layer === layerKey);
  });
}

function renderMapThumbnails() {
  const origThumb = document.getElementById("thumb-original");
  mapThumbBar.querySelectorAll(".map-thumb.dynamic-thumb").forEach((n) => n.remove());

  origThumb.onclick = () => setActiveMapLayer("original");
  origThumb.classList.add("active");

  [
    { key: "cnn", label: "CNN CAM" },
    { key: "mobilenetv2", label: "MNV2 CAM" },
  ].forEach((item) => {
    if (currentLayers[item.key]) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "map-thumb dynamic-thumb";
      btn.dataset.layer = item.key;
      btn.innerHTML = `<img src="${currentLayers[item.key]}" alt="${item.label}" /><span class="thumb-tag">${item.label}</span>`;
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        setActiveMapLayer(item.key);
      });
      mapThumbBar.appendChild(btn);
    }
  });
}

// Draw Semi-Circular Segmented Dot-Arc Gauge (Matching Reference HUD)
function drawHudDotArc(percent) {
  const group = document.getElementById("hud-arc-dots");
  if (!group) return;
  group.innerHTML = "";

  const cx = 110;
  const cy = 108;
  const radii = [90, 81, 72];
  const cols = 28;
  const activeCols = Math.round((Math.max(0, Math.min(100, percent)) / 100) * cols);

  radii.forEach((r, rowIdx) => {
    for (let i = 0; i < cols; i++) {
      const t = i / (cols - 1);
      const angle = Math.PI + t * Math.PI; // 180deg -> 360deg
      const x = cx + r * Math.cos(angle);
      const y = cy + r * Math.sin(angle);
      const isFilled = i < activeCols;

      const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("cx", x.toFixed(1));
      dot.setAttribute("cy", y.toFixed(1));
      dot.setAttribute("r", rowIdx === 0 ? "2.4" : "2.1");

      if (isFilled) {
        const progressRatio = i / Math.max(1, activeCols - 1);
        const color = progressRatio < 0.45 ? "#22c55e" : progressRatio < 0.8 ? "#84cc16" : "#bef264";
        dot.setAttribute("fill", color);
      } else {
        dot.setAttribute("fill", "rgba(255, 255, 255, 0.22)");
      }
      group.appendChild(dot);
    }
  });
}

predictBtn.addEventListener("click", runPrediction);

async function runPrediction() {
  if (!selectedFile && !selectedSample) return;

  resultsStack.classList.remove("visible");
  loader.classList.add("active");
  predictBtn.disabled = true;

  const formData = new FormData();
  formData.append("mode", modelSelect.value);
  if (selectedFile) {
    formData.append("file", selectedFile);
  } else if (selectedSample) {
    formData.append("sample_name", selectedSample);
  }

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Gagal memproses citra.");
    }
    renderPredictionResults(data);
  } catch (err) {
    alert("Error: " + err.message);
    if (emptyState) emptyState.style.display = "none";
  } finally {
    loader.classList.remove("active");
    predictBtn.disabled = false;
  }
}

function renderPredictionResults(data) {
  const preds = data.predictions || [];
  modelCardsGrid.innerHTML = "";
  gradcamGrid.innerHTML = "";

  if (data.original_image) {
    previewImg.src = data.original_image;
    currentLayers.original = data.original_image;
  }
  preds.forEach((p) => {
    if (p.gradcam_image) {
      currentLayers[p.model_key] = p.gradcam_image;
    }
  });
  renderMapThumbnails();
  if (currentLayers.cnn) {
    setActiveMapLayer("cnn");
  } else if (currentLayers.mobilenetv2) {
    setActiveMapLayer("mobilenetv2");
  }

  // Update floating HUD card with live prediction
  const primaryPred = preds[0];
  const cnnPred = preds.find((p) => p.model_key === "cnn");
  const mnv2Pred = preds.find((p) => p.model_key === "mobilenetv2");

  if (primaryPred) {
    const confPct = primaryPred.confidence * 100;
    hudCard.classList.remove("hidden");
    hudClassName.textContent = data.primary_class || primaryPred.predicted_class;
    hudSubtitle.textContent = `${primaryPred.model_name} • Farm Telemetry`;
    hudScore.textContent = `${confPct.toFixed(1)}%`;
    hudScoreLabel.textContent = "Confidence Score";
    drawHudDotArc(confPct);

    hudStat1.textContent = cnnPred ? `${(cnnPred.confidence * 100).toFixed(1)}%` : "-";
    hudStat2.textContent = mnv2Pred ? `${(mnv2Pred.confidence * 100).toFixed(1)}%` : "-";
    hudStat3.textContent = `${primaryPred.inference_ms.toFixed(1)} ms`;
    hudFarmCat.textContent = data.farm_advisory?.kategori || "Tutupan Lahan";

    if (preds.length === 2) {
      hudAgreement.textContent =
        preds[0].predicted_class === preds[1].predicted_class ? "Sepakat" : "Berbeda";
    } else {
      hudAgreement.textContent = primaryPred.model_name;
    }
  }

  // Agreement banner
  if (preds.length === 2) {
    const [p1, p2] = preds;
    if (p1.predicted_class === p2.predicted_class) {
      agreementBanner.className = "agreement-banner agree";
      agreementText.textContent = `Kedua model sepakat: ${p1.predicted_class}`;
      agreementSub.textContent = `CNN ${(p1.confidence * 100).toFixed(1)}% vs MobileNetV2 ${(p2.confidence * 100).toFixed(1)}%`;
    } else {
      agreementBanner.className = "agreement-banner disagree";
      agreementText.textContent = `Prediksi berbeda — CNN: ${p1.predicted_class} | MobileNetV2: ${p2.predicted_class}`;
      agreementSub.textContent = "Custom CNN memiliki akurasi uji lebih tinggi (96.96%)";
    }
    agreementBanner.style.display = "flex";
  } else if (preds.length === 1) {
    agreementBanner.className = "agreement-banner agree";
    agreementText.textContent = `Prediksi ${preds[0].model_name}: ${preds[0].predicted_class}`;
    agreementSub.textContent = `Confidence ${(preds[0].confidence * 100).toFixed(2)}%`;
    agreementBanner.style.display = "flex";
  } else {
    agreementBanner.style.display = "none";
  }

  // Model cards
  preds.forEach((p) => {
    const isMnv2 = p.model_key === "mobilenetv2";
    const topBarsHtml = p.top_k
      .map(
        (item) => `
        <div class="prob-row">
          <div class="prob-row-head">
            <span>${item.class_name}</span>
            <span>${(item.probability * 100).toFixed(2)}%</span>
          </div>
          <div class="prob-track">
            <div class="prob-fill ${isMnv2 ? "mnv2" : ""}" style="width: ${Math.max(item.probability * 100, 1.5)}%"></div>
          </div>
        </div>`
      )
      .join("");

    const card = document.createElement("div");
    card.className = "model-pred-card";
    card.innerHTML = `
      <div class="model-pred-header">
        <span class="model-tag ${isMnv2 ? "mnv2" : "cnn"}">${p.model_name}</span>
        <span class="latency-tag">${p.inference_ms.toFixed(1)} ms</span>
      </div>
      <div class="pred-class">${p.predicted_class}</div>
      <div class="pred-conf">Confidence: <strong>${(p.confidence * 100).toFixed(2)}%</strong></div>
      <div class="prob-list">${topBarsHtml}</div>
    `;
    modelCardsGrid.appendChild(card);
  });

  // Farm advisory
  if (data.farm_advisory) {
    farmTitle.textContent = `Rekomendasi Farm — ${data.primary_class}`;
    farmCategory.textContent = data.farm_advisory.kategori || "Tutupan Lahan";
    farmDesc.textContent = data.farm_advisory.rekomendasi || "";
  }

  // Grad-CAM images
  if (data.original_image) {
    const origEl = document.createElement("div");
    origEl.className = "gradcam-item";
    origEl.innerHTML = `
      <img src="${data.original_image}" alt="Original" />
      <div class="caption">Citra Input (96&times;96)</div>
      <div class="subcap">Klik untuk tampil di peta</div>
    `;
    origEl.addEventListener("click", () => setActiveMapLayer("original"));
    gradcamGrid.appendChild(origEl);
  }

  preds.forEach((p) => {
    if (p.gradcam_image) {
      const el = document.createElement("div");
      el.className = "gradcam-item";
      el.innerHTML = `
        <img src="${p.gradcam_image}" alt="Grad-CAM ${p.model_name}" />
        <div class="caption">Grad-CAM ${p.model_name}</div>
        <div class="subcap">Fokus kelas: ${p.predicted_class}</div>
      `;
      el.addEventListener("click", () => setActiveMapLayer(p.model_key));
      gradcamGrid.appendChild(el);
    }
  });

  resultsStack.classList.add("visible");
}

// Multi-segment Donut Chart (Matches Resource Monitoring Card)
function renderResourceDonut(modeKey = "cnn") {
  if (!evalCache) return;
  const perClass = evalCache.summary?.per_class_f1 || [];
  const legendEl = document.getElementById("resource-legend");
  const svgEl = document.getElementById("multi-donut-svg");
  if (!legendEl || !svgEl || !perClass.length) return;

  const palette = ["#135d3b", "#278556", "#8fd460", "#f4a62a", "#ef5350"];
  let items = [];

  if (modeKey === "farm") {
    items = perClass.filter((r) => FARM_CLASSES.has(r.ClassName)).slice(0, 5);
  } else {
    const field = modeKey === "mnv2" ? "MobileNetV2" : "Custom CNN";
    items = [...perClass].sort((a, b) => Number(b[field]) - Number(a[field])).slice(0, 5);
  }

  const metricKey = modeKey === "mnv2" ? "MobileNetV2" : "Custom CNN";
  const values = items.map((r) => Number(r[metricKey] || 0));
  const total = values.reduce((acc, v) => acc + v, 0) || 1;

  legendEl.innerHTML = items
    .map(
      (r, idx) => `
      <li>
        <span class="leg-sq" style="background: ${palette[idx % palette.length]}"></span>
        <span>${r.ClassName} (${(Number(r[metricKey]) * 100).toFixed(1)}%)</span>
      </li>`
    )
    .join("");

  const rRadius = 46;
  const circ = 2 * Math.PI * rRadius;
  let offset = 0;
  const gap = 3;

  svgEl.innerHTML = items
    .map((_, idx) => {
      const segLen = Math.max(4, (values[idx] / total) * circ - gap);
      const circle = `<circle cx="65" cy="65" r="${rRadius}" fill="none" stroke="${palette[idx % palette.length]}" stroke-width="17" stroke-dasharray="${segLen.toFixed(2)} ${circ.toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" />`;
      offset += segLen + gap;
      return circle;
    })
    .join("");
}

document.querySelectorAll("#donut-seg-tabs .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#donut-seg-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    renderResourceDonut(btn.dataset.modelView);
  });
});

// Green Heatmap Grid (Matches Weekly Performance Card)
function renderF1Heatmap(perClass) {
  const grid = document.getElementById("f1-heatmap-grid");
  if (!grid || !perClass.length) return;

  grid.innerHTML = perClass
    .map((row) => {
      const f1 = Number(row["Custom CNN"] || 0);
      let level = "heat-l1";
      if (f1 >= 0.985) level = "heat-l5";
      else if (f1 >= 0.97) level = "heat-l4";
      else if (f1 >= 0.96) level = "heat-l3";
      else if (f1 >= 0.953) level = "heat-l2";
      const shortName = row.ClassName.replace("HerbaceousVegetation", "HerbVeg").replace("PermanentCrop", "PermCrop").replace("Residential", "Resid").replace("Industrial", "Indust").replace("AnnualCrop", "Annual");
      return `<div class="heat-cell ${level}" title="${row.ClassName}: ${(f1 * 100).toFixed(2)}% F1">${shortName}<span>${(f1 * 100).toFixed(1)}%</span></div>`;
    })
    .join("");
}

// Render Center Bottom Monitoring Overview Table
function renderMonitoringTable() {
  if (!evalCache) return;
  const tbody = document.getElementById("monitoring-tbody");
  if (!tbody) return;

  const perClass = evalCache.summary?.per_class_f1 || [];
  const recs = evalCache.farm_recommendations || {};
  const query = (classSearch?.value || "").trim().toLowerCase();
  const filterMode = tableFilter?.value || "all";

  const filtered = perClass.filter((row) => {
    const nameMatch = !query || row.ClassName.toLowerCase().includes(query);
    if (!nameMatch) return false;
    if (filterMode === "farm") return FARM_CLASSES.has(row.ClassName);
    if (filterMode === "infra") return !FARM_CLASSES.has(row.ClassName);
    return true;
  });

  tbody.innerHTML = filtered
    .map((row) => {
      const cnnF1 = Number(row["Custom CNN"] || 0) * 100;
      const mnv2F1 = Number(row["MobileNetV2"] || 0) * 100;
      const diff = Number(row["Selisih (MNV2 - CNN)"] || 0) * 100;
      const cat = recs[row.ClassName]?.kategori || "Tutupan Lahan";
      const isStrong = cnnF1 >= 96;
      const diffPrefix = diff >= 0 ? "+" : "";
      return `
        <tr>
          <td><span class="check-box checked">&#10003;</span></td>
          <td><strong>${row.ClassName}</strong></td>
          <td>${cat}</td>
          <td><span class="status-pill ${isStrong ? "healthy" : "stable"}">${isStrong ? "Optimal" : "Stable"}</span></td>
          <td><strong>${cnnF1.toFixed(2)}%</strong></td>
          <td>${mnv2F1.toFixed(2)}%</td>
          <td style="font-weight: 700; color: ${diff >= 0 ? "#135d3b" : "#b91c1c"}">${diffPrefix}${diff.toFixed(2)}%</td>
        </tr>`;
    })
    .join("");
}

if (classSearch) classSearch.addEventListener("input", renderMonitoringTable);
if (tableFilter) tableFilter.addEventListener("change", renderMonitoringTable);

// Load initial evaluation summary & samples
async function initDashboard() {
  drawHudDotArc(96.96);

  try {
    const [evalRes, samplesRes] = await Promise.all([
      fetch("/api/evaluation"),
      fetch("/api/samples"),
    ]);

    if (evalRes.ok) {
      evalCache = await evalRes.json();
      renderEvaluationTab(evalCache);
      renderResourceDonut("cnn");
      renderF1Heatmap(evalCache.summary?.per_class_f1 || []);
      renderMonitoringTable();
    }

    if (samplesRes.ok) {
      const samplesData = await samplesRes.json();
      const samples = samplesData.samples || [];
      if (samples.length > 0) {
        const section = document.getElementById("samples-section");
        const chipsWrap = document.getElementById("sample-chips");
        section.style.display = "block";
        samples.forEach((s) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "sample-chip";
          btn.innerHTML = `<img src="${s.url}" alt="${s.label}" /><span>${s.label}</span>`;
          btn.addEventListener("click", () => setSampleFile(s));
          chipsWrap.appendChild(btn);
        });
      }
    }
  } catch (err) {
    console.error("Gagal memuat data awal dashboard:", err);
  }
}

function renderEvaluationTab(evalData) {
  const summary = evalData.summary || {};
  const models = summary.models || [];
  const perClass = summary.per_class_f1 || [];
  const plots = evalData.plots || [];

  const cnn = models.find((m) => m.Model === "Custom CNN") || {};
  const mnv2 = models.find((m) => m.Model === "MobileNetV2") || {};

  if (cnn["Test Accuracy"]) {
    const accPct = (cnn["Test Accuracy"] * 100).toFixed(2);
    document.getElementById("hero-cnn-acc").textContent = `${accPct}%`;
    hudScore.textContent = `${accPct}%`;
    hudStat1.textContent = `${accPct}%`;
    drawHudDotArc(Number(accPct));
  }
  if (cnn["F1-Score (Macro)"]) {
    document.getElementById("hero-cnn-f1").textContent = Number(cnn["F1-Score (Macro)"]).toFixed(4);
  }
  if (cnn["Inference (ms/img)"]) {
    const lat = `${cnn["Inference (ms/img)"]}ms`;
    document.getElementById("hero-cnn-lat").textContent = lat;
    hudStat3.textContent = `${cnn["Inference (ms/img)"]} ms`;
  }
  if (mnv2["Test Accuracy"]) {
    const mAcc = `${(mnv2["Test Accuracy"] * 100).toFixed(2)}%`;
    document.getElementById("hero-mnv2-acc").textContent = mAcc;
    hudStat2.textContent = mAcc;
  }

  // KPI cards
  const kpiGrid = document.getElementById("kpi-grid");
  const kpis = [
    {
      title: "Custom CNN Accuracy",
      val: cnn["Test Accuracy"] ? `${(cnn["Test Accuracy"] * 100).toFixed(2)}%` : "-",
      sub: `Macro F1: ${cnn["F1-Score (Macro)"] ?? "-"} | ${cnn["Model Size (MB)"] ?? "-"} MB`,
    },
    {
      title: "MobileNetV2 Accuracy",
      val: mnv2["Test Accuracy"] ? `${(mnv2["Test Accuracy"] * 100).toFixed(2)}%` : "-",
      sub: `Macro F1: ${mnv2["F1-Score (Macro)"] ?? "-"} | ${mnv2["Model Size (MB)"] ?? "-"} MB`,
    },
    {
      title: "Keunggulan Inferensi",
      val: cnn["Inference (ms/img)"] ? `${cnn["Inference (ms/img)"]} ms` : "-",
      sub: `vs MobileNetV2 ${mnv2["Inference (ms/img)"] ?? "-"} ms/citra`,
    },
    {
      title: "Naive Baseline",
      val: summary.naive_baseline ? `${(summary.naive_baseline.accuracy * 100).toFixed(2)}%` : "11.11%",
      sub: `Macro F1: ${summary.naive_baseline ? summary.naive_baseline.macro_f1 : "0.02"}`,
    },
  ];
  kpiGrid.innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-card">
        <div class="k-title">${k.title}</div>
        <div class="k-val">${k.val}</div>
        <div class="k-sub">${k.sub}</div>
      </div>`
    )
    .join("");

  // Metrics table
  const mBody = document.querySelector("#metrics-table tbody");
  mBody.innerHTML = models
    .map(
      (m) => `
      <tr>
        <td><strong>${m.Model}</strong></td>
        <td>${(m["Test Accuracy"] * 100).toFixed(2)}%</td>
        <td>${m["Acc 95% CI"]}</td>
        <td>${(m["Precision (Macro)"] * 100).toFixed(2)}%</td>
        <td>${(m["Recall (Macro)"] * 100).toFixed(2)}%</td>
        <td>${(m["F1-Score (Macro)"] * 100).toFixed(2)}%</td>
        <td>${Number(m["Total Params"]).toLocaleString("id-ID")}</td>
        <td>${m["Model Size (MB)"]} MB</td>
        <td>${m["Train Time (s)"]} s</td>
        <td>${m["Inference (ms/img)"]} ms</td>
      </tr>`
    )
    .join("");

  // Per-class F1 table
  const fBody = document.querySelector("#f1-class-table tbody");
  fBody.innerHTML = perClass
    .map((row) => {
      const diff = Number(row["Selisih (MNV2 - CNN)"]);
      const diffColor = diff >= 0 ? "#135d3b" : "#b91c1c";
      const diffPrefix = diff >= 0 ? "+" : "";
      return `
        <tr>
          <td><strong>${row.ClassName}</strong></td>
          <td>${(row["Custom CNN"] * 100).toFixed(2)}%</td>
          <td>${(row["MobileNetV2"] * 100).toFixed(2)}%</td>
          <td style="color: ${diffColor}; font-weight: 700;">${diffPrefix}${(diff * 100).toFixed(2)}%</td>
        </tr>`;
    })
    .join("");

  // Plots gallery
  const gallery = document.getElementById("plots-gallery");
  gallery.innerHTML = plots
    .map(
      (p) => `
      <div class="plot-card">
        <h3>${p.title}</h3>
        <img src="${p.url}" alt="${p.title}" onclick="openModal('${p.url}')" />
      </div>`
    )
    .join("");
}

window.openModal = function (src) {
  document.getElementById("modal-img").src = src;
  document.getElementById("img-modal").classList.add("open");
};

initDashboard();
