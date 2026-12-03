const state = {
  selectedImageFile: null,
  selectedSampleName: null,
  selectedVideoFile: null,
  videoPollTimer: null,

  // Tiempo real (navegador)
  rtStream: null,
  rtSocket: null,
  rtRafId: null,
  rtBusy: false,
  rtLastSentAt: 0,
  rtDetections: [],
  rtCount: 0,
  rtInferenceMs: 0,
  rtFpsEma: 0,
  rtLastFrameTs: 0,
  rtRecorder: null,
  rtRecordedChunks: [],
  rtRecTimer: null,
  rtRecStartedAt: 0,
  rtRecBlobUrl: null,

  // Tiempo real (servidor)
  srvPollTimer: null,
};

const BOX_COLORS = ["#22e874", "#38c8ff", "#ffaf50", "#ff82eb", "#d2ff78", "#6e91ff"];

const $ = (id) => document.getElementById(id);

function getGlobalConfig() {
  return {
    model: $("model-select").value || "vision_model.pth",
    conf: Number($("conf-range").value) / 100,
    imgsz: Number($("imgsz-select").value) || 640,
  };
}

function setFeedback(el, msg, ok = false) {
  el.textContent = msg || "";
  el.classList.toggle("ok", Boolean(ok));
}

async function loadHealthAndSamples() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const select = $("model-select");
    select.innerHTML = "";
    (data.models || []).forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.size_mb ? `${m.label} (${m.size_mb} MB)` : m.label;
      if (m.id === data.default_model) opt.selected = true;
      select.appendChild(opt);
    });
    $("server-status").classList.add("online");
    $("status-text").textContent = `Uvicorn activo · ${data.engine || "VisionModel"} (PyTorch ${data.torch_version})`;
  } catch {
    $("status-text").textContent = "Error conectando con el servidor";
  }

  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    const list = $("samples-list");
    list.innerHTML = "";
    (data.samples || []).forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-chip";
      btn.textContent = s.name;
      btn.addEventListener("click", () => {
        state.selectedImageFile = null;
        state.selectedSampleName = s.name;
        document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));
        btn.classList.add("active");
        $("detect-image-btn").disabled = false;
        setFeedback($("image-feedback"), `Ejemplo seleccionado: ${s.name}`, true);
        runImageDetection();
      });
      list.appendChild(btn);
    });
  } catch {
    // Opcional si no hay ejemplos
  }
}

/* -------------------- TABS -------------------- */
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", b === btn ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${target}`);
    });
  });
});

$("conf-range").addEventListener("input", () => {
  $("conf-value").textContent = `${$("conf-range").value}%`;
  pushRealtimeConfig();
});
$("model-select").addEventListener("change", pushRealtimeConfig);
$("imgsz-select").addEventListener("change", pushRealtimeConfig);
$("rt-track").addEventListener("change", pushRealtimeConfig);

/* -------------------- IMAGENES -------------------- */
const imgDrop = $("image-dropzone");
const imgInput = $("image-input");

$("image-browse-btn").addEventListener("click", (e) => {
  e.stopPropagation();
  imgInput.click();
});
imgDrop.addEventListener("click", () => imgInput.click());
imgDrop.addEventListener("dragover", (e) => {
  e.preventDefault();
  imgDrop.classList.add("dragover");
});
imgDrop.addEventListener("dragleave", () => imgDrop.classList.remove("dragover"));
imgDrop.addEventListener("drop", (e) => {
  e.preventDefault();
  imgDrop.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) selectImageFile(file);
});
imgInput.addEventListener("change", () => {
  if (imgInput.files?.[0]) selectImageFile(imgInput.files[0]);
});

function selectImageFile(file) {
  state.selectedImageFile = file;
  state.selectedSampleName = null;
  document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));
  $("detect-image-btn").disabled = false;
  setFeedback($("image-feedback"), `Archivo listo: ${file.name}`, true);
}

$("detect-image-btn").addEventListener("click", runImageDetection);

async function runImageDetection() {
  if (!state.selectedImageFile && !state.selectedSampleName) return;
  const cfg = getGlobalConfig();
  const form = new FormData();
  if (state.selectedImageFile) {
    form.append("file", state.selectedImageFile);
  } else {
    form.append("sample_name", state.selectedSampleName);
  }
  form.append("model_name", cfg.model);
  form.append("conf", String(cfg.conf));
  form.append("imgsz", String(cfg.imgsz));
  form.append("show_labels", String($("img-show-labels").checked));
  form.append("show_conf", String($("img-show-conf").checked));

  $("detect-image-btn").disabled = true;
  setFeedback($("image-feedback"), "Procesando imagen con VisionModel...", true);

  try {
    const res = await fetch("/api/detect/image", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Error procesando imagen");

    $("img-kpi-count").textContent = String(data.person_count);
    $("img-kpi-ms").textContent = `${data.inference_ms} ms`;
    $("img-kpi-res").textContent = `${data.width}×${data.height}`;
    $("img-kpi-model").textContent = data.model;

    const imgEl = $("image-result-img");
    imgEl.src = data.annotated_image;
    imgEl.classList.remove("hidden");
    $("image-preview-box").querySelector(".placeholder-text").classList.add("hidden");

    const dl = $("image-download-btn");
    dl.href = data.download_url;
    dl.download = `personas_${data.filename}`;
    dl.classList.remove("hidden");

    const tbody = $("image-table-body");
    tbody.innerHTML = "";
    data.detections.forEach((d) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>Persona #${d.index}</td>
        <td>${(d.confidence * 100).toFixed(1)}%</td>
        <td>[${d.bbox.join(", ")}]</td>
        <td>${Math.round(d.area_px)}</td>
      `;
      tbody.appendChild(tr);
    });
    $("image-table-wrap").classList.toggle("hidden", data.detections.length === 0);
    setFeedback($("image-feedback"), `Detección completada: ${data.person_count} persona(s).`, true);
  } catch (err) {
    setFeedback($("image-feedback"), err.message || "Error inesperado");
  } finally {
    $("detect-image-btn").disabled = false;
  }
}

/* -------------------- VIDEOS -------------------- */
const vidDrop = $("video-dropzone");
const vidInput = $("video-input");

$("video-browse-btn").addEventListener("click", (e) => {
  e.stopPropagation();
  vidInput.click();
});
vidDrop.addEventListener("click", () => vidInput.click());
vidDrop.addEventListener("dragover", (e) => {
  e.preventDefault();
  vidDrop.classList.add("dragover");
});
vidDrop.addEventListener("dragleave", () => vidDrop.classList.remove("dragover"));
vidDrop.addEventListener("drop", (e) => {
  e.preventDefault();
  vidDrop.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) selectVideoFile(file);
});
vidInput.addEventListener("change", () => {
  if (vidInput.files?.[0]) selectVideoFile(vidInput.files[0]);
});

function selectVideoFile(file) {
  state.selectedVideoFile = file;
  $("video-selected-name").textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
  $("detect-video-btn").disabled = false;
  setFeedback($("video-feedback"), "");
}

$("detect-video-btn").addEventListener("click", async () => {
  if (!state.selectedVideoFile) return;
  if (state.videoPollTimer) clearInterval(state.videoPollTimer);

  const cfg = getGlobalConfig();
  const form = new FormData();
  form.append("file", state.selectedVideoFile);
  form.append("model_name", cfg.model);
  form.append("conf", String(cfg.conf));
  form.append("imgsz", String(cfg.imgsz));
  form.append("stride", $("video-stride").value);
  form.append("track", String($("video-track").checked));

  $("detect-video-btn").disabled = true;
  $("video-progress-wrap").classList.remove("hidden");
  $("video-progress-fill").style.width = "0%";
  $("video-progress-pct").textContent = "0%";
  $("video-progress-label").textContent = "Subiendo video...";
  setFeedback($("video-feedback"), "");

  try {
    const res = await fetch("/api/detect/video", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "No se pudo iniciar el procesamiento");

    pollVideoJob(data.job_id);
  } catch (err) {
    setFeedback($("video-feedback"), err.message || "Error subiendo video");
    $("detect-video-btn").disabled = false;
  }
});

function pollVideoJob(jobId) {
  state.videoPollTimer = setInterval(async () => {
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      const job = await res.json();

      const pct = Math.round(job.progress || 0);
      $("video-progress-fill").style.width = `${pct}%`;
      $("video-progress-pct").textContent = `${pct}%`;
      $("video-progress-label").textContent =
        job.total_frames > 0
          ? `Procesando frame ${job.processed_frames} / ${job.total_frames}`
          : "Analizando video...";

      if (job.status === "completed") {
        clearInterval(state.videoPollTimer);
        state.videoPollTimer = null;
        $("detect-video-btn").disabled = false;
        $("video-progress-label").textContent = `Completado en ${job.elapsed_sec}s`;

        $("vid-kpi-max").textContent = String(job.max_persons);
        $("vid-kpi-avg").textContent = String(job.avg_persons);
        $("vid-kpi-ids").textContent = job.track
          ? `${job.unique_track_ids} IDs / ${job.total_frames} f`
          : `${job.total_frames} frames`;
        $("vid-kpi-time").textContent = `${job.duration_sec}s / ${job.elapsed_sec}s`;

        const player = $("video-result-player");
        player.src = job.output_url;
        player.classList.remove("hidden");
        $("video-preview-box").querySelector(".placeholder-text").classList.add("hidden");

        const dl = $("video-download-btn");
        dl.href = job.output_url;
        dl.download = `personas_${job.filename.replace(/\.[^.]+$/, "")}.webm`;
        dl.classList.remove("hidden");

        drawTimelineChart(job.timeline || []);
        setFeedback($("video-feedback"), "Video anotado listo para reproducir y descargar.", true);
      } else if (job.status === "failed") {
        clearInterval(state.videoPollTimer);
        state.videoPollTimer = null;
        $("detect-video-btn").disabled = false;
        setFeedback($("video-feedback"), job.error || "Falló el procesamiento del video");
      }
    } catch {
      clearInterval(state.videoPollTimer);
      state.videoPollTimer = null;
      $("detect-video-btn").disabled = false;
      setFeedback($("video-feedback"), "Error consultando el estado del video");
    }
  }, 500);
}

function drawTimelineChart(timeline) {
  const card = $("video-timeline-card");
  if (!timeline.length) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");
  const canvas = $("video-timeline-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  const pad = { l: 34, r: 16, t: 14, b: 24 };
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;
  const maxVal = Math.max(1, ...timeline.map((p) => p.persons));

  ctx.strokeStyle = "#27344f";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, pad.t + plotH);
  ctx.lineTo(pad.l + plotW, pad.t + plotH);
  ctx.stroke();

  ctx.fillStyle = "#93a4c3";
  ctx.font = "11px sans-serif";
  ctx.fillText(String(maxVal), 6, pad.t + 8);
  ctx.fillText("0", 12, pad.t + plotH);

  ctx.beginPath();
  timeline.forEach((pt, idx) => {
    const x = pad.l + (idx / Math.max(1, timeline.length - 1)) * plotW;
    const y = pad.t + plotH - (pt.persons / maxVal) * plotH;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#38e58d";
  ctx.lineWidth = 2.5;
  ctx.stroke();

  ctx.lineTo(pad.l + plotW, pad.t + plotH);
  ctx.lineTo(pad.l, pad.t + plotH);
  ctx.closePath();
  ctx.fillStyle = "rgba(56, 229, 141, 0.14)";
  ctx.fill();
}

/* -------------------- TIEMPO REAL -------------------- */
document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.rtMode;
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
    $("rt-browser-panel").classList.toggle("hidden", mode !== "browser");
    $("rt-server-panel").classList.toggle("hidden", mode !== "server");
  });
});

function buildWsUrl() {
  const cfg = getGlobalConfig();
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const qs = new URLSearchParams({
    model: cfg.model,
    conf: String(cfg.conf),
    imgsz: String(cfg.imgsz),
    track: String($("rt-track").checked),
  });
  return `${proto}://${location.host}/ws/detect?${qs.toString()}`;
}

function pushRealtimeConfig() {
  if (!state.rtSocket || state.rtSocket.readyState !== WebSocket.OPEN) return;
  const cfg = getGlobalConfig();
  state.rtSocket.send(
    JSON.stringify({
      model: cfg.model,
      conf: cfg.conf,
      imgsz: cfg.imgsz,
      track: $("rt-track").checked,
    })
  );
}

$("rt-start-cam").addEventListener("click", () => startBrowserRealtime("camera"));
$("rt-start-screen").addEventListener("click", () => startBrowserRealtime("screen"));
$("rt-stop-cam").addEventListener("click", stopBrowserRealtime);
$("rt-record-btn").addEventListener("click", toggleBrowserRecording);

async function startBrowserRealtime(kind) {
  stopBrowserRealtime();
  setFeedback($("rt-feedback"), "");

  try {
    const stream =
      kind === "screen"
        ? await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false })
        : await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" },
            audio: false,
          });

    state.rtStream = stream;
    const video = $("rt-source-video");
    video.srcObject = stream;
    await video.play();

    stream.getVideoTracks()[0]?.addEventListener("ended", stopBrowserRealtime);

    const canvas = $("rt-output-canvas");
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    canvas.classList.remove("hidden");
    $("rt-placeholder").classList.add("hidden");

    const ws = new WebSocket(buildWsUrl());
    state.rtSocket = ws;
    $("rt-kpi-state").textContent = "Conectando...";

    ws.onopen = () => {
      $("rt-kpi-state").textContent = "En vivo";
      $("rt-stop-cam").disabled = false;
      $("rt-record-btn").disabled = false;
      $("rt-start-cam").disabled = true;
      $("rt-start-screen").disabled = true;
      renderRealtimeLoop();
    };

    ws.onmessage = (ev) => {
      state.rtBusy = false;
      const msg = JSON.parse(ev.data);
      if (msg.type === "detections") {
        state.rtDetections = msg.detections || [];
        state.rtCount = msg.person_count || 0;
        state.rtInferenceMs = msg.inference_ms || 0;
        $("rt-kpi-count").textContent = String(state.rtCount);
        $("rt-kpi-ms").textContent = `${state.rtInferenceMs} ms`;
      }
    };

    ws.onerror = () => {
      $("rt-kpi-state").textContent = "Error WS";
      setFeedback($("rt-feedback"), "Error en la conexión WebSocket.");
    };

    ws.onclose = () => {
      $("rt-kpi-state").textContent = "Desconectado";
    };
  } catch (err) {
    setFeedback($("rt-feedback"), `No se pudo acceder a la fuente de video: ${err.message}`);
    stopBrowserRealtime();
  }
}

const offscreenCanvas = document.createElement("canvas");
const offscreenCtx = offscreenCanvas.getContext("2d");

function renderRealtimeLoop() {
  if (!state.rtStream) return;
  const video = $("rt-source-video");
  const canvas = $("rt-output-canvas");
  const ctx = canvas.getContext("2d");

  if (video.readyState >= 2) {
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    drawOverlayDetections(ctx, canvas.width, canvas.height, state.rtDetections, state.rtCount);

    const now = performance.now();
    if (state.rtLastFrameTs > 0) {
      const inst = 1000 / Math.max(1, now - state.rtLastFrameTs);
      state.rtFpsEma = state.rtFpsEma ? state.rtFpsEma * 0.85 + inst * 0.15 : inst;
      $("rt-kpi-fps").textContent = state.rtFpsEma.toFixed(1);
    }
    state.rtLastFrameTs = now;

    if (
      state.rtSocket &&
      state.rtSocket.readyState === WebSocket.OPEN &&
      !state.rtBusy &&
      now - state.rtLastSentAt >= 65
    ) {
      state.rtBusy = true;
      state.rtLastSentAt = now;
      offscreenCanvas.width = canvas.width;
      offscreenCanvas.height = canvas.height;
      offscreenCtx.drawImage(video, 0, 0, canvas.width, canvas.height);
      offscreenCanvas.toBlob(
        (blob) => {
          if (blob && state.rtSocket && state.rtSocket.readyState === WebSocket.OPEN) {
            state.rtSocket.send(blob);
          } else {
            state.rtBusy = false;
          }
        },
        "image/jpeg",
        0.75
      );
    }
  }

  state.rtRafId = requestAnimationFrame(renderRealtimeLoop);
}

function drawOverlayDetections(ctx, w, h, detections, count) {
  ctx.save();
  const scale = Math.max(w, h);
  const lineW = Math.max(2, Math.round(scale / 380));
  const fontSize = Math.max(13, Math.round(scale / 52));
  ctx.font = `700 ${fontSize}px Inter, system-ui, sans-serif`;

  detections.forEach((d) => {
    const [x1, y1, x2, y2] = d.bbox;
    const idx = d.track_id !== null && d.track_id !== undefined ? d.track_id : d.index;
    const color = BOX_COLORS[idx % BOX_COLORS.length];

    ctx.strokeStyle = color;
    ctx.lineWidth = lineW;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const text =
      d.track_id !== null && d.track_id !== undefined
        ? `ID ${d.track_id} · ${Math.round(d.confidence * 100)}%`
        : `Persona #${d.index} · ${Math.round(d.confidence * 100)}%`;
    const metrics = ctx.measureText(text);
    const padX = 7;
    const boxH = fontSize + 10;
    const boxW = metrics.width + padX * 2;
    const ly = y1 - boxH >= 0 ? y1 - boxH : Math.min(h - boxH, y1);
    const lx = Math.max(0, Math.min(w - boxW, x1));

    ctx.fillStyle = color;
    ctx.fillRect(lx, ly, boxW, boxH);
    ctx.fillStyle = "#081018";
    ctx.fillText(text, lx + padX, ly + fontSize + 2);
  });

  // HUD en esquina superior izquierda (incluido también en la grabación)
  const hud = `Personas: ${count}`;
  const hw = ctx.measureText(hud).width + 22;
  ctx.fillStyle = "rgba(11, 16, 27, 0.85)";
  ctx.fillRect(14, 14, hw, fontSize + 16);
  ctx.strokeStyle = "#38e58d";
  ctx.lineWidth = 2;
  ctx.strokeRect(14, 14, hw, fontSize + 16);
  ctx.fillStyle = "#eef3fb";
  ctx.fillText(hud, 25, 14 + fontSize + 4);

  ctx.restore();
}

function toggleBrowserRecording() {
  if (state.rtRecorder && state.rtRecorder.state === "recording") {
    stopBrowserRecording();
  } else {
    startBrowserRecording();
  }
}

function startBrowserRecording() {
  const canvas = $("rt-output-canvas");
  if (!canvas.captureStream) {
    setFeedback($("rt-feedback"), "Tu navegador no soporta MediaRecorder sobre canvas.");
    return;
  }
  state.rtRecordedChunks = [];
  if (state.rtRecBlobUrl) {
    URL.revokeObjectURL(state.rtRecBlobUrl);
    state.rtRecBlobUrl = null;
  }
  $("rt-rec-download").classList.add("hidden");

  const stream = canvas.captureStream(20);
  const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp8")
    ? "video/webm;codecs=vp8"
    : "video/webm";
  const recorder = new MediaRecorder(stream, { mimeType });

  recorder.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) state.rtRecordedChunks.push(ev.data);
  };
  recorder.onstop = () => {
    const blob = new Blob(state.rtRecordedChunks, { type: "video/webm" });
    state.rtRecBlobUrl = URL.createObjectURL(blob);
    const dl = $("rt-rec-download");
    dl.href = state.rtRecBlobUrl;
    dl.download = `grabacion_personas_${Date.now()}.webm`;
    dl.classList.remove("hidden");
    setFeedback($("rt-feedback"), "Grabación en tiempo real lista para descargar.", true);
  };

  recorder.start(250);
  state.rtRecorder = recorder;
  state.rtRecStartedAt = Date.now();
  $("rt-record-btn").classList.add("recording");
  $("rt-record-btn").textContent = "Detener grabación";
  $("rt-rec-badge").classList.remove("hidden");
  state.rtRecTimer = setInterval(() => {
    const sec = Math.floor((Date.now() - state.rtRecStartedAt) / 1000);
    const mm = String(Math.floor(sec / 60)).padStart(2, "0");
    const ss = String(sec % 60).padStart(2, "0");
    $("rt-rec-badge").textContent = `REC ${mm}:${ss}`;
  }, 500);
}

function stopBrowserRecording() {
  if (state.rtRecTimer) {
    clearInterval(state.rtRecTimer);
    state.rtRecTimer = null;
  }
  if (state.rtRecorder && state.rtRecorder.state === "recording") {
    state.rtRecorder.stop();
  }
  state.rtRecorder = null;
  $("rt-record-btn").classList.remove("recording");
  $("rt-record-btn").textContent = "Grabar detección";
  $("rt-rec-badge").classList.add("hidden");
}

function stopBrowserRealtime() {
  stopBrowserRecording();
  if (state.rtRafId) {
    cancelAnimationFrame(state.rtRafId);
    state.rtRafId = null;
  }
  if (state.rtSocket) {
    state.rtSocket.close();
    state.rtSocket = null;
  }
  if (state.rtStream) {
    state.rtStream.getTracks().forEach((t) => t.stop());
    state.rtStream = null;
  }
  state.rtBusy = false;
  state.rtDetections = [];
  state.rtCount = 0;
  state.rtFpsEma = 0;
  state.rtLastFrameTs = 0;
  $("rt-start-cam").disabled = false;
  $("rt-start-screen").disabled = false;
  $("rt-stop-cam").disabled = true;
  $("rt-record-btn").disabled = true;
  $("rt-kpi-state").textContent = "Inactivo";
  $("rt-kpi-fps").textContent = "0.0";
}

/* -------------------- CAMARA SERVIDOR / RTSP -------------------- */
$("srv-start-btn").addEventListener("click", async () => {
  const cfg = getGlobalConfig();
  setFeedback($("srv-feedback"), "");
  try {
    const res = await fetch("/api/camera/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source: $("srv-source-input").value.trim() || "0",
        model_name: cfg.model,
        conf: cfg.conf,
        imgsz: cfg.imgsz,
        track: $("rt-track").checked,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Error iniciando cámara");

    const img = $("srv-stream-img");
    img.src = `/api/camera/stream?t=${Date.now()}`;
    img.classList.remove("hidden");
    $("srv-placeholder").classList.add("hidden");
    $("srv-start-btn").disabled = true;
    $("srv-stop-btn").disabled = false;
    $("srv-rec-btn").disabled = false;

    if (state.srvPollTimer) clearInterval(state.srvPollTimer);
    state.srvPollTimer = setInterval(pollServerCamera, 450);
  } catch (err) {
    setFeedback($("srv-feedback"), err.message || "Error iniciando stream");
  }
});

$("srv-stop-btn").addEventListener("click", async () => {
  await fetch("/api/camera/stop", { method: "POST" });
  resetServerCameraUi();
});

$("srv-rec-btn").addEventListener("click", async () => {
  const isRec = $("srv-rec-btn").classList.contains("recording");
  const endpoint = isRec ? "/api/camera/record/stop" : "/api/camera/record/start";
  const res = await fetch(endpoint, { method: "POST" });
  const data = await res.json();
  updateServerCameraStats(data);
});

async function pollServerCamera() {
  try {
    const res = await fetch("/api/camera/status");
    const data = await res.json();
    updateServerCameraStats(data);
    if (!data.running) {
      resetServerCameraUi();
      if (data.error) setFeedback($("srv-feedback"), data.error);
    }
  } catch {
    resetServerCameraUi();
  }
}

function updateServerCameraStats(data) {
  $("srv-kpi-count").textContent = String(data.person_count ?? 0);
  $("srv-kpi-fps").textContent = String(data.fps ?? 0);
  $("srv-kpi-ms").textContent = `${data.inference_ms ?? 0} ms`;
  if (data.recording) {
    $("srv-rec-btn").classList.add("recording");
    $("srv-rec-btn").textContent = "Detener grabación";
    $("srv-kpi-rec").textContent = `REC ${data.recording_sec || 0}s`;
    $("srv-rec-download").classList.add("hidden");
  } else {
    $("srv-rec-btn").classList.remove("recording");
    $("srv-rec-btn").textContent = "Grabar en servidor";
    $("srv-kpi-rec").textContent = "Inactiva";
    if (data.recording_url) {
      const dl = $("srv-rec-download");
      dl.href = data.recording_url;
      dl.classList.remove("hidden");
    }
  }
}

function resetServerCameraUi() {
  if (state.srvPollTimer) {
    clearInterval(state.srvPollTimer);
    state.srvPollTimer = null;
  }
  $("srv-stream-img").removeAttribute("src");
  $("srv-stream-img").classList.add("hidden");
  $("srv-placeholder").classList.remove("hidden");
  $("srv-start-btn").disabled = false;
  $("srv-stop-btn").disabled = true;
  $("srv-rec-btn").disabled = true;
  $("srv-rec-btn").classList.remove("recording");
  $("srv-rec-btn").textContent = "Grabar en servidor";
}

loadHealthAndSamples();
