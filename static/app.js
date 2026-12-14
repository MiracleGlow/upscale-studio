import { CompareStudio } from "/static/compare.js";

const state = {
  stagedFiles: [], // [{ id, file, url, width, height }]
  scale: 4,
  mode: "turbo",
  faceEnhance: false,
  faceWeight: 0.75,
  outputFormat: "png",
  quality: 92,
  stripMetadata: true,
  modelsData: null,
  health: null,
  currentJob: null,
  selectedItemId: null,
  eventSource: null,
  pollTimer: null,
};

const els = {
  serverDot: document.getElementById("serverDot"),
  serverStatusText: document.getElementById("serverStatusText"),
  limitsInfo: document.getElementById("limitsInfo"),

  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("fileInput"),
  stagedPanel: document.getElementById("stagedPanel"),
  stagedCountTitle: document.getElementById("stagedCountTitle"),
  stagedGrid: document.getElementById("stagedGrid"),
  btnAddMore: document.getElementById("btnAddMore"),
  btnClearAll: document.getElementById("btnClearAll"),

  processingPanel: document.getElementById("processingPanel"),
  procTitle: document.getElementById("procTitle"),
  procSubtitle: document.getElementById("procSubtitle"),
  overallProgressFill: document.getElementById("overallProgressFill"),
  overallProgressLabel: document.getElementById("overallProgressLabel"),
  overallItemCounter: document.getElementById("overallItemCounter"),
  processingItemsList: document.getElementById("processingItemsList"),
  btnCancelJob: document.getElementById("btnCancelJob"),

  resultPanel: document.getElementById("resultPanel"),
  btnDownloadSingle: document.getElementById("btnDownloadSingle"),
  btnDownloadZip: document.getElementById("btnDownloadZip"),
  btnNewBatch: document.getElementById("btnNewBatch"),
  labelAfter: document.getElementById("labelAfter"),
  statsBar: document.getElementById("statsBar"),
  batchFilmstrip: document.getElementById("batchFilmstrip"),

  scaleSelector: document.getElementById("scaleSelector"),
  modelCards: document.getElementById("modelCards"),
  faceEnhanceToggle: document.getElementById("faceEnhanceToggle"),
  faceModelHint: document.getElementById("faceModelHint"),
  faceWeightGroup: document.getElementById("faceWeightGroup"),
  faceWeightSlider: document.getElementById("faceWeightSlider"),
  faceWeightVal: document.getElementById("faceWeightVal"),
  formatSelector: document.getElementById("formatSelector"),
  qualityGroup: document.getElementById("qualityGroup"),
  qualitySlider: document.getElementById("qualitySlider"),
  qualityVal: document.getElementById("qualityVal"),
  stripMetadataCheck: document.getElementById("stripMetadataCheck"),

  errorBanner: document.getElementById("errorBanner"),
  btnStartUpscale: document.getElementById("btnStartUpscale"),
};

const compareStudio = new CompareStudio({
  stage: document.getElementById("compareStage"),
  canvas: document.getElementById("compareCanvas"),
  beforeClip: document.getElementById("beforeClip"),
  divider: document.getElementById("compareDivider"),
  imgBefore: document.getElementById("imgBefore"),
  imgAfter: document.getElementById("imgAfter"),
  zoomReadout: document.getElementById("zoomReadout"),
  zoomButtons: document.querySelectorAll(".zoom-controls .btn-chip"),
});

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function showError(msg) {
  if (!msg) {
    els.errorBanner.classList.add("hidden");
    els.errorBanner.textContent = "";
    return;
  }
  els.errorBanner.textContent = msg;
  els.errorBanner.classList.remove("hidden");
}

function switchView(view) {
  els.dropzone.classList.toggle("hidden", view !== "upload");
  els.stagedPanel.classList.toggle("hidden", view !== "staged");
  els.processingPanel.classList.toggle("hidden", view !== "processing");
  els.resultPanel.classList.toggle("hidden", view !== "result");
}

async function fetchHealthAndModels() {
  try {
    const [hRes, mRes] = await Promise.all([fetch("/api/health"), fetch("/api/models")]);
    if (hRes.ok) {
      state.health = await hRes.json();
      els.serverDot.className = "status-dot online";
      els.serverStatusText.textContent = `${state.health.device} • ${state.health.threads} Thread • Siap`;
      const lim = state.health.limits;
      els.limitsInfo.innerHTML = `
        <span>Format: JPG, PNG, WebP</span><span>•</span>
        <span>Maks ${lim.max_file_mb} MB / file</span><span>•</span>
        <span>Maks ${lim.max_input_px}px sisi</span><span>•</span>
        <span>Batch hingga ${lim.max_batch} gambar</span>
      `;
    }
    if (mRes.ok) {
      state.modelsData = await mRes.json();
      renderModelCards();
      const fe = state.modelsData.face_enhance;
      els.faceModelHint.textContent = fe.ready
        ? "Model GFPGAN v1.4 siap digunakan"
        : `Auto-unduh ~${fe.size_mb} MB saat pertama diaktifkan`;
    }
  } catch {
    els.serverDot.className = "status-dot offline";
    els.serverStatusText.textContent = "Server tidak terjangkau";
  }
}

function renderModelCards() {
  if (!state.modelsData) return;
  els.modelCards.innerHTML = "";
  for (const m of state.modelsData.modes) {
    const ready = state.scale === 2 ? m.ready_2x : m.ready_4x;
    const sizeMb = state.scale === 2 ? m.size_2x_mb : m.size_4x_mb;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `model-card ${state.mode === m.id ? "active" : ""}`;
    btn.innerHTML = `
      <div class="model-card-top">
        <span>${m.name}</span>
        <div class="model-badges">
          <span class="pill-mini">${m.badge_speed}</span>
          <span class="pill-mini ${ready ? "ready" : ""}">${ready ? "Siap" : `~${sizeMb.toFixed(1)} MB`}</span>
        </div>
      </div>
      <p class="model-card-sub">${m.subtitle}</p>
    `;
    btn.addEventListener("click", () => {
      state.mode = m.id;
      renderModelCards();
    });
    els.modelCards.appendChild(btn);
  }
}

function readImageDimensions(file) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => resolve({ url, width: img.naturalWidth, height: img.naturalHeight });
    img.onerror = () => resolve({ url, width: 0, height: 0 });
    img.src = url;
  });
}

async function addFiles(fileList) {
  showError(null);
  const maxBatch = state.health?.limits?.max_batch || 10;
  const maxMb = state.health?.limits?.max_file_mb || 20;
  const incoming = Array.from(fileList).filter((f) => f.type.startsWith("image/"));

  if (!incoming.length) {
    showError("Pilih file gambar yang valid (JPG, PNG, WebP).");
    return;
  }

  for (const file of incoming) {
    if (state.stagedFiles.length >= maxBatch) {
      showError(`Maksimal ${maxBatch} gambar per batch.`);
      break;
    }
    if (file.size > maxMb * 1024 * 1024) {
      showError(`File "${file.name}" melebihi batas ${maxMb} MB.`);
      continue;
    }
    const meta = await readImageDimensions(file);
    state.stagedFiles.push({
      id: Math.random().toString(36).slice(2, 9),
      file,
      url: meta.url,
      width: meta.width,
      height: meta.height,
    });
  }
  renderStaged();
}

function renderStaged() {
  if (!state.stagedFiles.length) {
    switchView("upload");
    els.btnStartUpscale.disabled = true;
    els.btnStartUpscale.textContent = "Upscale Sekarang";
    return;
  }

  switchView("staged");
  const n = state.stagedFiles.length;
  els.stagedCountTitle.textContent = `${n} Gambar Siap Diproses`;
  els.btnStartUpscale.disabled = false;
  els.btnStartUpscale.textContent = n === 1 ? "Upscale Sekarang" : `Upscale ${n} Gambar`;

  els.stagedGrid.innerHTML = "";
  for (const item of state.stagedFiles) {
    const card = document.createElement("div");
    card.className = "staged-card";
    card.innerHTML = `
      <img class="staged-thumb" src="${item.url}" alt="${item.file.name}" />
      <button type="button" class="btn-remove-item" title="Hapus">×</button>
      <div class="staged-meta">
        <div class="staged-name" title="${item.file.name}">${item.file.name}</div>
        <div class="staged-dims">${item.width}×${item.height} • ${formatBytes(item.file.size)}</div>
      </div>
    `;
    card.querySelector(".btn-remove-item").addEventListener("click", () => {
      URL.revokeObjectURL(item.url);
      state.stagedFiles = state.stagedFiles.filter((x) => x.id !== item.id);
      renderStaged();
    });
    els.stagedGrid.appendChild(card);
  }
}

function clearStaged() {
  state.stagedFiles.forEach((x) => URL.revokeObjectURL(x.url));
  state.stagedFiles = [];
  renderStaged();
}

async function startUpscaleJob() {
  if (!state.stagedFiles.length) return;
  showError(null);
  els.btnStartUpscale.disabled = true;

  const form = new FormData();
  for (const item of state.stagedFiles) {
    form.append("files", item.file);
  }
  form.append("scale", String(state.scale));
  form.append("mode", state.mode);
  form.append("face_enhance", String(state.faceEnhance));
  form.append("face_weight", String(state.faceWeight));
  form.append("output_format", state.outputFormat);
  form.append("quality", String(state.quality));
  form.append("strip_metadata", String(state.stripMetadata));

  try {
    const res = await fetch("/api/jobs", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Gagal memulai proses upscale.");
    }
    state.currentJob = data;
    switchView("processing");
    renderProcessing(data);
    subscribeJobEvents(data.job_id);
  } catch (err) {
    showError(err.message);
    els.btnStartUpscale.disabled = false;
  }
}

function closeEventStreams() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function subscribeJobEvents(jobId) {
  closeEventStreams();
  const es = new EventSource(`/api/jobs/${jobId}/events`);
  state.eventSource = es;

  es.onmessage = (ev) => {
    try {
      const job = JSON.parse(ev.data);
      handleJobUpdate(job);
    } catch {}
  };

  es.onerror = () => {
    es.close();
    state.eventSource = null;
    // Fallback polling if SSE drops
    if (!state.pollTimer) {
      state.pollTimer = setInterval(async () => {
        try {
          const r = await fetch(`/api/jobs/${jobId}`);
          if (r.ok) {
            const job = await r.json();
            handleJobUpdate(job);
          }
        } catch {}
      }, 900);
    }
  };
}

function handleJobUpdate(job) {
  state.currentJob = job;
  if (["done", "partial", "error", "cancelled"].includes(job.status)) {
    closeEventStreams();
    fetchHealthAndModels();

    const firstDone = job.items.find((i) => i.status === "done");
    if (firstDone) {
      state.selectedItemId = firstDone.item_id;
      showResultStudio(job);
    } else {
      const firstErr = job.items.find((i) => i.error)?.error || "Proses dibatalkan atau gagal.";
      showError(firstErr);
      els.btnStartUpscale.disabled = false;
      switchView("staged");
    }
    return;
  }
  renderProcessing(job);
}

function renderProcessing(job) {
  const total = job.items.length;
  const activeIdx = Math.max(0, job.items.findIndex((i) => i.status === "processing"));
  const activeItem = job.items[activeIdx] || job.items[0];

  els.overallProgressFill.style.width = `${job.progress}%`;
  els.overallProgressLabel.textContent = `${job.progress}%`;
  els.overallItemCounter.textContent = `Gambar ${Math.min(total, activeIdx + 1)} dari ${total}`;
  els.procTitle.textContent = job.status === "queued" ? "Menunggu Antrian..." : `Memproses (${job.settings.scale}x)...`;
  els.procSubtitle.textContent = activeItem ? activeItem.message : "Menyiapkan...";

  els.processingItemsList.innerHTML = "";
  for (const it of job.items) {
    const row = document.createElement("div");
    row.className = "proc-item-row";
    row.innerHTML = `
      <span class="proc-item-name">${it.filename}</span>
      <span class="proc-item-status">${it.status === "done" ? "Selesai ✓" : `${it.progress}% • ${it.message}`}</span>
    `;
    els.processingItemsList.appendChild(row);
  }
}

function showResultStudio(job) {
  switchView("result");
  els.btnStartUpscale.disabled = false;

  if (job.download_all_url && job.items.filter((i) => i.status === "done").length > 1) {
    els.btnDownloadZip.href = job.download_all_url;
    els.btnDownloadZip.classList.remove("hidden");
  } else {
    els.btnDownloadZip.classList.add("hidden");
  }

  renderFilmstrip(job);
  selectResultItem(job, state.selectedItemId);
}

function selectResultItem(job, itemId) {
  const item = job.items.find((i) => i.item_id === itemId) || job.items.find((i) => i.status === "done");
  if (!item) return;
  state.selectedItemId = item.item_id;

  els.labelAfter.textContent = `Sesudah (${job.settings.scale}x)`;
  els.btnDownloadSingle.href = item.download_url;
  compareStudio.loadImages(item.original_url, item.result_url, item.out_width, item.out_height);

  const facePart = item.faces_enhanced > 0 ? `<span>•</span><span><strong>${item.faces_enhanced}</strong> wajah diperjelas</span>` : "";
  els.statsBar.innerHTML = `
    <span>Asli: <strong>${item.orig_width}×${item.orig_height}</strong> (${formatBytes(item.orig_size_bytes)})</span>
    <span>→</span>
    <span>Hasil: <strong>${item.out_width}×${item.out_height}</strong> (${formatBytes(item.out_size_bytes)})</span>
    <span>•</span>
    <span>Waktu: <strong>${item.elapsed_sec} dtk</strong></span>
    ${facePart}
  `;

  document.querySelectorAll(".film-thumb").forEach((el) => {
    el.classList.toggle("active", el.dataset.itemId === item.item_id);
  });
}

function renderFilmstrip(job) {
  if (job.items.length <= 1) {
    els.batchFilmstrip.classList.add("hidden");
    return;
  }
  els.batchFilmstrip.classList.remove("hidden");
  els.batchFilmstrip.innerHTML = "";
  for (const it of job.items) {
    const thumb = document.createElement("div");
    thumb.className = `film-thumb ${it.item_id === state.selectedItemId ? "active" : ""}`;
    thumb.dataset.itemId = it.item_id;
    const imgUrl = it.result_url || it.original_url || "";
    thumb.innerHTML = `
      ${imgUrl ? `<img src="${imgUrl}" alt="${it.filename}" />` : ""}
      <span class="film-badge ${it.status}">${it.status === "done" ? "✓" : "✕"}</span>
    `;
    if (it.status === "done") {
      thumb.addEventListener("click", () => selectResultItem(job, it.item_id));
    }
    els.batchFilmstrip.appendChild(thumb);
  }
}

// Event bindings
els.dropzone.addEventListener("click", () => els.fileInput.click());
els.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    els.fileInput.click();
  }
});

["dragenter", "dragover"].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
  });
});
els.dropzone.addEventListener("drop", (e) => {
  if (e.dataTransfer?.files?.length) addFiles(e.dataTransfer.files);
});

els.fileInput.addEventListener("change", () => {
  if (els.fileInput.files?.length) {
    addFiles(els.fileInput.files);
    els.fileInput.value = "";
  }
});

window.addEventListener("paste", (e) => {
  const files = [];
  for (const item of e.clipboardData?.items || []) {
    if (item.type.startsWith("image/")) {
      const f = item.getAsFile();
      if (f) files.push(f);
    }
  }
  if (files.length) addFiles(files);
});

els.btnAddMore.addEventListener("click", () => els.fileInput.click());
els.btnClearAll.addEventListener("click", clearStaged);
els.btnStartUpscale.addEventListener("click", startUpscaleJob);

els.btnCancelJob.addEventListener("click", async () => {
  if (!state.currentJob) return;
  await fetch(`/api/jobs/${state.currentJob.job_id}/cancel`, { method: "POST" });
});

els.btnNewBatch.addEventListener("click", () => {
  clearStaged();
  state.currentJob = null;
  switchView("upload");
});

els.scaleSelector.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.scale = parseInt(btn.dataset.scale, 10);
    els.scaleSelector.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    renderModelCards();
  });
});

els.faceEnhanceToggle.addEventListener("change", () => {
  state.faceEnhance = els.faceEnhanceToggle.checked;
  els.faceWeightGroup.classList.toggle("hidden", !state.faceEnhance);
});

els.faceWeightSlider.addEventListener("input", () => {
  const val = parseInt(els.faceWeightSlider.value, 10);
  state.faceWeight = val / 100;
  els.faceWeightVal.textContent = `${val}%`;
});

els.formatSelector.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.outputFormat = btn.dataset.format;
    els.formatSelector.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    els.qualityGroup.classList.toggle("hidden", state.outputFormat === "png");
  });
});

els.qualitySlider.addEventListener("input", () => {
  state.quality = parseInt(els.qualitySlider.value, 10);
  els.qualityVal.textContent = `${state.quality}%`;
});

els.stripMetadataCheck.addEventListener("change", () => {
  state.stripMetadata = els.stripMetadataCheck.checked;
});

fetchHealthAndModels();
