"""农机可通行道路分割与导航中心线本地可视化 Web 检验工具（零额外依赖）。

基于 Python 标准库 ThreadingHTTPServer + 已有 RoadSegmenter/process_frame，打开浏览器即可：
  - 切换“拖入/选择图片检测”与“摄像头实时检测”两种模式（支持 Ctrl+V 粘贴图片）
  - 实时切换已训练权重（默认 exp1/last.pt，可切换 ONNX 或 exp2/best.pt）
  - 拖动阈值滑块 τ 与开关黄色原始中线对照，即时查看分割掩码、中心线与推理耗时/FPS
"""
import argparse
import base64
import json
import os
import sys
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.infer_demo import RoadSegmenter, process_frame

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 单张图片上传上限 25 MB


def discover_models():
    """扫描仓库内可用权重并按推荐顺序排布，防止前端传入任意路径。"""
    candidates = [
        ("exp1_pt", "exp1 第30轮 last.pt（推荐 · BCE+Dice · PyTorch GPU）", REPO_ROOT / "runs" / "exp1_lite_bcedice_all" / "last.pt"),
        ("exp1_onnx", "exp1 第30轮 ONNX（Jetson Nano 导出校验版）", REPO_ROOT / "weights" / "road_unet_lite_bcedice_ep30_320x192.onnx"),
        ("exp2_pt", "exp2 第20轮 best.pt（纯 BCE · 农田高敏版）", REPO_ROOT / "runs" / "exp2_lite_bce_all" / "best.pt"),
        ("exp1_best", "exp1 第3轮 best.pt（早停对照）", REPO_ROOT / "runs" / "exp1_lite_bcedice_all" / "best.pt"),
    ]
    models = {}
    seen_paths = set()
    for key, label, p in candidates:
        if p.exists():
            models[key] = {"id": key, "label": label, "path": str(p)}
            seen_paths.add(str(p.resolve()))

    # 补充发现 weights/ 下用户后续导出的其他 .onnx / .pt
    weights_dir = REPO_ROOT / "weights"
    if weights_dir.exists():
        for p in sorted(weights_dir.iterdir()):
            if p.suffix.lower() in (".onnx", ".pt", ".pth") and str(p.resolve()) not in seen_paths:
                key = f"w_{p.stem}"
                models[key] = {"id": key, "label": f"weights/{p.name}", "path": str(p)}
                seen_paths.add(str(p.resolve()))
    return models


class AppState:
    """线程安全的模型缓存与摄像头流控制状态。"""

    def __init__(self, models_map: dict):
        self.models_map = models_map
        self.default_model_id = next(iter(models_map.keys()))
        self._segmenters = {}
        self._model_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._cam_stop = threading.Event()
        self._cam_lock = threading.Lock()
        self.cam_stats = {"running": False, "infer_ms": 0.0, "post_ms": 0.0, "fps": 0.0, "road_pct": 0.0, "valid": False, "backend": "-"}

    def get_segmenter(self, model_id: str) -> RoadSegmenter:
        mid = model_id if model_id in self.models_map else self.default_model_id
        with self._model_lock:
            if mid not in self._segmenters:
                self._segmenters[mid] = RoadSegmenter(self.models_map[mid]["path"])
            return self._segmenters[mid]

    def stop_camera(self):
        self._cam_stop.set()

    def open_capture(self, cam_id: int):
        # Windows 优先使用 CAP_DSHOW 避免摄像头打开缓慢与释放卡死
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(cam_id, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap = cv2.VideoCapture(cam_id)
        return cap


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>农机可通行道路分割与中心线检测</title>
<style>
  :root {
    --bg: #f6f7f5;
    --surface: #ffffff;
    --surface-subtle: #f1f3ef;
    --text: #141915;
    --muted: #5a655c;
    --accent: #1b7f4b;
    --accent-hover: #14663b;
    --accent-soft: #e7f5ed;
    --danger: #c6362f;
    --border: rgba(20, 25, 21, 0.09);
    --shadow-card: 0 1px 2px rgba(0,0,0,0.04), 0 8px 24px rgba(18, 28, 20, 0.06);
    --shadow-btn: 0 1px 2px rgba(0,0,0,0.06);
    --r-outer: 16px;
    --r-inner: 10px;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 20px 20px 32px; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    gap: 16px; flex-wrap: wrap; margin-bottom: 18px;
  }
  .title-block h1 {
    margin: 0; font-size: 20px; font-weight: 600; letter-spacing: -0.01em;
    text-wrap: balance; display: flex; align-items: center; gap: 10px;
  }
  .title-block p {
    margin: 4px 0 0; font-size: 13px; color: var(--muted); text-wrap: pretty;
  }
  .badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px;
    background: var(--accent-soft); color: var(--accent);
    font-size: 12px; font-weight: 600; font-variant-numeric: tabular-nums;
  }
  .tabs {
    display: inline-flex; padding: 4px; border-radius: 12px;
    background: var(--surface-subtle); border: 1px solid var(--border); gap: 4px;
  }
  .tab-btn {
    display: inline-flex; align-items: center; gap: 7px;
    height: 36px; padding: 0 16px; border: 0; border-radius: 8px;
    background: transparent; color: var(--muted);
    font-size: 14px; font-weight: 500; cursor: pointer;
    transition-property: background-color, color, transform, box-shadow;
    transition-duration: 140ms; transition-timing-function: ease-out;
  }
  .tab-btn:active { transform: scale(0.96); }
  .tab-btn.active {
    background: var(--surface); color: var(--text);
    box-shadow: 0 1px 3px rgba(0,0,0,0.08);
  }
  .grid {
    display: grid; grid-template-columns: 300px 1fr; gap: 16px; align-items: start;
  }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--surface); border-radius: var(--r-outer);
    box-shadow: var(--shadow-card); border: 1px solid var(--border); padding: 16px;
  }
  .panel-title {
    margin: 0 0 12px; font-size: 13px; font-weight: 600; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.04em;
  }
  .field { margin-bottom: 14px; }
  .field:last-child { margin-bottom: 0; }
  .field label {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 13px; font-weight: 500; margin-bottom: 6px; color: var(--text);
  }
  .mono { font-variant-numeric: tabular-nums; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
  select, input[type="range"] { width: 100%; }
  select {
    height: 40px; padding: 0 10px; border-radius: var(--r-inner);
    border: 1px solid var(--border); background: var(--surface);
    color: var(--text); font-size: 13px; outline: none;
  }
  select:focus { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); }
  input[type="range"] { accent-color: var(--accent); cursor: pointer; }
  .toggle-row {
    display: flex; align-items: center; justify-content: space-between;
    min-height: 40px; padding: 6px 10px; border-radius: var(--r-inner);
    background: var(--surface-subtle); font-size: 13px; cursor: pointer; user-select: none;
  }
  .toggle-row input { width: 17px; height: 17px; accent-color: var(--accent); cursor: pointer; }
  .stats-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 14px;
    padding-top: 14px; border-top: 1px solid var(--border);
  }
  .stat-box {
    padding: 10px; border-radius: var(--r-inner); background: var(--surface-subtle);
  }
  .stat-label { font-size: 11px; color: var(--muted); }
  .stat-val {
    margin-top: 2px; font-size: 18px; font-weight: 600;
    font-variant-numeric: tabular-nums; color: var(--text);
  }
  .legend {
    margin-top: 12px; display: flex; flex-wrap: wrap; gap: 10px;
    font-size: 12px; color: var(--muted);
  }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }

  /* 右侧展示与交互区 */
  .stage-card { padding: 14px; }
  .dropzone {
    border: 2px dashed rgba(27, 127, 75, 0.35); border-radius: var(--r-inner);
    background: var(--surface-subtle); padding: 36px 20px; text-align: center;
    cursor: pointer;
    transition-property: border-color, background-color;
    transition-duration: 140ms; transition-timing-function: ease-out;
  }
  .dropzone.dragover {
    border-color: var(--accent); background: var(--accent-soft);
  }
  .dropzone h2 { margin: 10px 0 4px; font-size: 16px; font-weight: 600; }
  .dropzone p { margin: 0; font-size: 13px; color: var(--muted); }
  .toolbar {
    display: flex; align-items: center; justify-content: space-between;
    gap: 10px; flex-wrap: wrap; margin-bottom: 12px;
  }
  .btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    height: 40px; padding: 0 16px; border-radius: var(--r-inner); border: 1px solid transparent;
    font-size: 13px; font-weight: 600; cursor: pointer; text-decoration: none;
    box-shadow: var(--shadow-btn);
    transition-property: background-color, transform, opacity, border-color;
    transition-duration: 140ms; transition-timing-function: ease-out;
  }
  .btn:active { transform: scale(0.96); }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-primary { background: var(--accent); color: #fff; }
  .btn-primary:hover:not(:disabled) { background: var(--accent-hover); }
  .btn-danger { background: var(--danger); color: #fff; }
  .btn-ghost { background: var(--surface); color: var(--text); border-color: var(--border); }
  .btn-ghost:hover:not(:disabled) { background: var(--surface-subtle); }

  .preview-wrap {
    position: relative; border-radius: var(--r-inner); overflow: hidden;
    background: #101411; min-height: 360px; display: flex; align-items: center; justify-content: center;
    outline: 1px solid oklch(0 0 0 / 0.1);
  }
  .preview-wrap img {
    display: block; max-width: 100%; max-height: 68vh; width: auto; height: auto;
  }
  .placeholder-msg {
    color: rgba(255,255,255,0.62); font-size: 14px; text-align: center; padding: 24px;
  }
  .error-banner {
    display: none; margin-bottom: 10px; padding: 10px 12px; border-radius: var(--r-inner);
    background: #fdeceb; color: var(--danger); font-size: 13px; border: 1px solid rgba(198,54,47,0.2);
  }
  .hidden { display: none !important; }
  svg.ico { width: 16px; height: 16px; stroke: currentColor; fill: none; stroke-width: 1.75; stroke-linecap: round; stroke-linejoin: round; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title-block">
      <h1>
        农机行间可通行道路分割与中心线检验
        <span class="badge" id="backendBadge">就绪</span>
      </h1>
      <p>U-Net 语义分割 + 近场连通域筛选 + 距离加权二次导航中心线拟合（支持拖图与实时摄像头）</p>
    </div>
    <div class="tabs" role="tablist">
      <button class="tab-btn active" id="tabImage" type="button">
        <svg class="ico" viewBox="0 0 24 24"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>
        拖入图片检测
      </button>
      <button class="tab-btn" id="tabCamera" type="button">
        <svg class="ico" viewBox="0 0 24 24"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>
        摄像头实时检测
      </button>
    </div>
  </header>

  <div class="grid">
    <!-- 左侧参数与实时指标面板 -->
    <aside class="card">
      <h2 class="panel-title">检测参数</h2>
      <div class="field">
        <label for="modelSelect">模型权重</label>
        <select id="modelSelect"></select>
      </div>
      <div class="field">
        <label for="tauRange">
          <span>二值化阈值 τ</span>
          <span class="mono" id="tauVal">0.30</span>
        </label>
        <input id="tauRange" type="range" min="0.10" max="0.90" step="0.05" value="0.30">
      </div>
      <div class="field">
        <label class="toggle-row" for="showRawCheck">
          <span>叠加黄色原始中线对照</span>
          <input id="showRawCheck" type="checkbox" checked>
        </label>
      </div>
      <div class="field hidden" id="camSelectWrap">
        <label for="camIdSelect">摄像头设备编号</label>
        <select id="camIdSelect">
          <option value="0">摄像头 0（默认主摄）</option>
          <option value="1">摄像头 1（外接 USB）</option>
          <option value="2">摄像头 2</option>
        </select>
      </div>

      <div class="stats-grid">
        <div class="stat-box">
          <div class="stat-label">模型推理</div>
          <div class="stat-val mono" id="stInfer">-- ms</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">中心线拟合</div>
          <div class="stat-val mono" id="stPost">-- ms</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">端到端帧率</div>
          <div class="stat-val mono" id="stFps">-- FPS</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">可通行路面占比</div>
          <div class="stat-val mono" id="stRoad">-- %</div>
        </div>
      </div>

      <div class="legend">
        <span><i class="dot" style="background:#00d200"></i>可通行道路掩码</span>
        <span><i class="dot" style="background:#00ff00"></i>约束拟合中心线</span>
        <span><i class="dot" style="background:#ffff00"></i>原始中线</span>
      </div>
    </aside>

    <!-- 右侧主工作区 -->
    <main class="card stage-card">
      <div class="error-banner" id="errorBox"></div>

      <!-- 模式 1：图片拖拽检测 -->
      <section id="imageSection">
        <div class="toolbar">
          <div style="display:flex; gap:8px; flex-wrap:wrap;">
            <button class="btn btn-primary" id="pickBtn" type="button">选择图片文件</button>
            <input id="fileInput" type="file" accept="image/*" class="hidden">
            <a class="btn btn-ghost hidden" id="downloadBtn" download="road_seg_result.jpg">下载结果图</a>
          </div>
          <span style="font-size:12px; color:var(--muted);" id="fileLabel">支持拖拽、点击上传或 Ctrl+V 粘贴图片</span>
        </div>

        <div class="dropzone" id="dropzone">
          <svg class="ico" style="width:32px;height:32px;color:var(--accent);" viewBox="0 0 24 24">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
            <polyline points="17 8 12 3 7 8"/>
            <line x1="12" y1="3" x2="12" y2="15"/>
          </svg>
          <h2>将农田/道路图片拖到此处，或点击选择</h2>
          <p>支持 JPG / PNG / BMP / WebP，调整左侧权重或阈值 τ 后自动重算</p>
        </div>

        <div class="preview-wrap hidden" id="imgPreviewWrap" style="margin-top:12px;">
          <img id="imgResult" alt="检测结果预览">
        </div>
      </section>

      <!-- 模式 2：摄像头实时检测 -->
      <section id="cameraSection" class="hidden">
        <div class="toolbar">
          <div style="display:flex; gap:8px;">
            <button class="btn btn-primary" id="startCamBtn" type="button">开启摄像头检测</button>
            <button class="btn btn-danger" id="stopCamBtn" type="button" disabled>停止摄像头</button>
          </div>
          <span style="font-size:12px; color:var(--muted);">流式模式自动启用帧间跳变抑制（prev_coeffs）</span>
        </div>

        <div class="preview-wrap" id="camPreviewWrap">
          <div class="placeholder-msg" id="camPlaceholder">点击「开启摄像头检测」开始实时分割与导航中心线提取</div>
          <img id="camStream" class="hidden" alt="摄像头实时画面">
        </div>
      </section>
    </main>
  </div>
</div>

<script>
const el = (id) => document.getElementById(id);
let currentMode = "image";
let lastFile = null;
let camRunning = false;
let statsTimer = null;

function showError(msg) {
  const box = el("errorBox");
  if (!msg) { box.style.display = "none"; box.textContent = ""; return; }
  box.textContent = msg; box.style.display = "block";
}

function updateStats(s) {
  el("stInfer").textContent = s.infer_ms != null ? `${s.infer_ms.toFixed(1)} ms` : "-- ms";
  el("stPost").textContent = s.post_ms != null ? `${s.post_ms.toFixed(1)} ms` : "-- ms";
  el("stFps").textContent = s.fps != null ? `${s.fps.toFixed(0)} FPS` : "-- FPS";
  el("stRoad").textContent = s.road_pct != null ? `${s.road_pct.toFixed(1)} %` : "-- %";
  if (s.backend) el("backendBadge").textContent = s.backend;
}

async function initModels() {
  const res = await fetch("/api/models");
  const data = await res.json();
  const sel = el("modelSelect");
  sel.innerHTML = "";
  for (const m of data.models) {
    const opt = document.createElement("option");
    opt.value = m.id; opt.textContent = m.label;
    sel.appendChild(opt);
  }
  sel.value = data.default;
}

async function runImagePredict(file) {
  if (!file) return;
  lastFile = file;
  showError("");
  el("fileLabel").textContent = `正在推理：${file.name} ...`;
  const params = new URLSearchParams({
    model: el("modelSelect").value,
    tau: el("tauRange").value,
    show_raw: el("showRawCheck").checked ? "1" : "0",
  });
  try {
    const res = await fetch(`/api/predict?${params}`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: await file.arrayBuffer(),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "推理失败");
    const dataUrl = "data:image/jpeg;base64," + data.image_b64;
    el("imgResult").src = dataUrl;
    el("imgPreviewWrap").classList.remove("hidden");
    el("downloadBtn").href = dataUrl;
    el("downloadBtn").download = `${file.name.replace(/\.[^.]+$/, "")}_pred.jpg`;
    el("downloadBtn").classList.remove("hidden");
    el("fileLabel").textContent = `${file.name} (${data.orig_w}×${data.orig_h})`;
    updateStats(data);
  } catch (err) {
    showError(err.message);
    el("fileLabel").textContent = "检测失败，请重试";
  }
}

async function startCamera() {
  showError("");
  const camId = el("camIdSelect").value;
  const chk = await fetch(`/api/camera/check?cam=${camId}`);
  const chkData = await chk.json();
  if (!chk.ok || !chkData.ok) {
    showError(chkData.error || `无法打开摄像头 ${camId}，请检查连接或权限`);
    return;
  }
  camRunning = true;
  el("startCamBtn").disabled = true;
  el("stopCamBtn").disabled = false;
  el("camPlaceholder").classList.add("hidden");
  const img = el("camStream");
  img.classList.remove("hidden");
  const params = new URLSearchParams({
    cam: camId,
    model: el("modelSelect").value,
    tau: el("tauRange").value,
    show_raw: el("showRawCheck").checked ? "1" : "0",
    t: Date.now().toString(),
  });
  img.src = `/api/camera/stream?${params}`;
  clearInterval(statsTimer);
  statsTimer = setInterval(async () => {
    if (!camRunning) return;
    try {
      const r = await fetch("/api/camera/stats");
      const s = await r.json();
      if (s.running) updateStats(s);
    } catch (_) {}
  }, 400);
}

async function stopCamera() {
  camRunning = false;
  clearInterval(statsTimer);
  el("camStream").src = "";
  el("camStream").classList.add("hidden");
  el("camPlaceholder").classList.remove("hidden");
  el("startCamBtn").disabled = false;
  el("stopCamBtn").disabled = true;
  try { await fetch("/api/camera/stop", { method: "POST" }); } catch (_) {}
}

function switchMode(mode) {
  if (mode === currentMode) return;
  showError("");
  if (currentMode === "camera" && camRunning) stopCamera();
  currentMode = mode;
  el("tabImage").classList.toggle("active", mode === "image");
  el("tabCamera").classList.toggle("active", mode === "camera");
  el("imageSection").classList.toggle("hidden", mode !== "image");
  el("cameraSection").classList.toggle("hidden", mode !== "camera");
  el("camSelectWrap").classList.toggle("hidden", mode !== "camera");
}

function onParamChanged() {
  if (currentMode === "image" && lastFile) runImagePredict(lastFile);
  if (currentMode === "camera" && camRunning) { stopCamera().then(startCamera); }
}

// 事件绑定
el("tabImage").addEventListener("click", () => switchMode("image"));
el("tabCamera").addEventListener("click", () => switchMode("camera"));
el("pickBtn").addEventListener("click", () => el("fileInput").click());
el("dropzone").addEventListener("click", () => el("fileInput").click());
el("fileInput").addEventListener("change", (e) => { if (e.target.files[0]) runImagePredict(e.target.files[0]); });

const dz = el("dropzone");
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("dragover"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("dragover"); }));
dz.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files && e.dataTransfer.files[0];
  if (f) runImagePredict(f);
});
window.addEventListener("paste", (e) => {
  if (currentMode !== "image") return;
  const item = Array.from(e.clipboardData?.items || []).find((i) => i.type.startsWith("image/"));
  if (item) runImagePredict(item.getAsFile());
});

el("tauRange").addEventListener("input", () => { el("tauVal").textContent = Number(el("tauRange").value).toFixed(2); });
el("tauRange").addEventListener("change", onParamChanged);
el("modelSelect").addEventListener("change", onParamChanged);
el("showRawCheck").addEventListener("change", onParamChanged);
el("camIdSelect").addEventListener("change", () => { if (camRunning) stopCamera().then(startCamera); });
el("startCamBtn").addEventListener("click", startCamera);
el("stopCamBtn").addEventListener("click", stopCamera);
window.addEventListener("beforeunload", () => { if (camRunning) navigator.sendBeacon("/api/camera/stop"); });

initModels();
</script>
</body>
</html>
"""


def make_handler(state: AppState):
    class DemoHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # 仅保留关键报错日志，避免轮询刷屏
            pass

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _parse_params(self, query: str):
            qs = urllib.parse.parse_qs(query)
            model_id = qs.get("model", [state.default_model_id])[0]
            try:
                tau = float(qs.get("tau", ["0.3"])[0])
            except ValueError:
                tau = 0.3
            tau = max(0.05, min(0.95, tau))
            show_raw = qs.get("show_raw", ["1"])[0] == "1"
            try:
                cam_id = int(qs.get("cam", ["0"])[0])
            except ValueError:
                cam_id = 0
            cam_id = max(0, min(8, cam_id))
            return model_id, tau, show_raw, cam_id

        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/models":
                self._send_json({
                    "default": state.default_model_id,
                    "models": [{"id": v["id"], "label": v["label"]} for v in state.models_map.values()],
                })
                return

            if parsed.path == "/api/camera/stats":
                self._send_json(state.cam_stats)
                return

            if parsed.path == "/api/camera/check":
                _, _, _, cam_id = self._parse_params(parsed.query)
                with state._cam_lock:
                    cap = state.open_capture(cam_id)
                    ok = cap.isOpened()
                    if ok:
                        ok, _ = cap.read()
                    cap.release()
                if ok:
                    self._send_json({"ok": True, "cam": cam_id})
                else:
                    self._send_json({"ok": False, "error": f"未能打开摄像头 {cam_id}，请确认设备已连接且未被其他程序占用"}, HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/camera/stream":
                model_id, tau, show_raw, cam_id = self._parse_params(parsed.query)
                self._handle_camera_stream(model_id, tau, show_raw, cam_id)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path == "/api/camera/stop":
                state.stop_camera()
                self._send_json({"ok": True})
                return

            if parsed.path == "/api/predict":
                model_id, tau, show_raw, _ = self._parse_params(parsed.query)
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_UPLOAD_BYTES:
                    self._send_json({"error": "上传文件为空或超过 25 MB 上限"}, HTTPStatus.BAD_REQUEST)
                    return
                raw = self.rfile.read(length)
                bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    self._send_json({"error": "无法解码该图片，请确认是有效的 JPG/PNG/BMP 图像"}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    seg = state.get_segmenter(model_id)
                    with state._infer_lock:
                        vis, _, info = process_frame(seg, bgr, tau, prev_coeffs=None, show_raw=show_raw)
                    ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if not ok:
                        raise RuntimeError("结果图编码失败")
                    total_ms = info["infer_ms"] + info["post_ms"]
                    self._send_json({
                        "image_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                        "infer_ms": round(info["infer_ms"], 2),
                        "post_ms": round(info["post_ms"], 2),
                        "fps": round(1000.0 / max(total_ms, 1e-3), 1),
                        "road_pct": round(info["road_pct"], 2),
                        "valid": bool(info["valid"]),
                        "backend": seg.backend,
                        "orig_w": int(bgr.shape[1]),
                        "orig_h": int(bgr.shape[0]),
                    })
                except Exception as ex:
                    self._send_json({"error": str(ex)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def _handle_camera_stream(self, model_id: str, tau: float, show_raw: bool, cam_id: int):
            # 停止旧摄像头流，等待释放后再占用设备
            state.stop_camera()
            with state._cam_lock:
                state._cam_stop.clear()
                seg = state.get_segmenter(model_id)
                cap = state.open_capture(cam_id)
                if not cap.isOpened():
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, f"Camera {cam_id} unavailable")
                    return

                self.send_response(HTTPStatus.OK)
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()

                prev_coeffs = None
                try:
                    while not state._cam_stop.is_set():
                        ok, frame = cap.read()
                        if not ok:
                            time.sleep(0.02)
                            continue
                        with state._infer_lock:
                            vis, prev_coeffs, info = process_frame(seg, frame, tau, prev_coeffs=prev_coeffs, show_raw=show_raw)
                        total_ms = info["infer_ms"] + info["post_ms"]
                        state.cam_stats = {
                            "running": True,
                            "infer_ms": round(info["infer_ms"], 2),
                            "post_ms": round(info["post_ms"], 2),
                            "fps": round(1000.0 / max(total_ms, 1e-3), 1),
                            "road_pct": round(info["road_pct"], 2),
                            "valid": bool(info["valid"]),
                            "backend": seg.backend,
                        }
                        ok_enc, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if not ok_enc:
                            continue
                        jpg = buf.tobytes()
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode("ascii")
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                finally:
                    cap.release()
                    state.cam_stats["running"] = False

    return DemoHandler


def main():
    ap = argparse.ArgumentParser(description="启动农机道路分割本地可视化 Web 检验页面")
    ap.add_argument("--host", default="127.0.0.1", help="监听地址（默认仅本机 127.0.0.1）")
    ap.add_argument("--port", type=int, default=7860, help="监听端口（默认 7860）")
    ap.add_argument("--no-browser", action="store_true", help="启动时不自动弹出浏览器")
    args = ap.parse_args()

    models = discover_models()
    if not models:
        raise RuntimeError("未在 runs/ 或 weights/ 下找到任何 .pt / .onnx 权重文件")

    state = AppState(models)
    # 启动前预加载默认主模型，避免打开网页首张图等待初始化
    default_seg = state.get_segmenter(state.default_model_id)
    print(f"默认模型已预热：{models[state.default_model_id]['label']} | 后端：{default_seg.backend}", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    url = f"http://{args.host}:{args.port}"
    print(f"可视化检测页面已启动：{url}（按 Ctrl+C 退出）", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭服务...")
    finally:
        state.stop_camera()
        server.server_close()


if __name__ == "__main__":
    main()
