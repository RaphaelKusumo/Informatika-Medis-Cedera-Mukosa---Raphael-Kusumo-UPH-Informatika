# step3_labeling.py

"""
Interactive Report - Final: Unified Cluster + Noise with Image Zoom

Features:
- Single main view: 3 buckets (Bleeding, Normal, Skip) for clusters
- Thumbnails in clusters can be zoomed (click or Ctrl+click)
- Multi-select clusters & noise frames (click, Ctrl, Shift)
- Drag & drop multiple items
- Save to labels.csv → persistent after refresh
"""

import os
import yaml
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, render_template_string, abort

# ========================================
# 🔧 CONFIGURATION FROM YAML (single-source, unique keys)
# ========================================
script_dir = Path(__file__).resolve().parent
config_path = script_dir / "config.yaml"
if not config_path.exists():
    print(f"[ERROR] config.yaml not found: {config_path}")
    exit(1)

with open(config_path, "r") as f:
    config = yaml.safe_load(f) or {}

paths_config = config.get("paths", {})
step3_config = config.get("step3", {})

# required unique keys in config.yaml
# - paths.base_output_dir
# - paths.step2_clustered_frames
# - paths.labels_csv
# - paths.cluster_labels_map_csv
# - paths.manual_noise_labels_csv

base_output_dir = str(paths_config.get("base_output_dir", str(script_dir / "output" / "bleeding04"))).rstrip("/")

# resolve step2 clustered frames (must be present)
step2_template = paths_config.get("step2_clustered_frames")
if not step2_template:
    print("[ERROR] config.yaml: missing required key 'paths.step2_clustered_frames'")
    exit(1)
STEP2_DIR = str(step2_template).replace("{{paths.base_output_dir}}", base_output_dir).rstrip("/")

# STEP2_DIR sudah dibuat di atas

def _resolve_base(tmpl: str):
    """Only expand {{paths.base_output_dir}} — keep other placeholders as-is."""
    if not tmpl:
        return ""
    return str(tmpl).replace("{{paths.base_output_dir}}", base_output_dir)

# required unique path entries (fail fast if missing)
CLUSTER_DIR = _resolve_base(paths_config.get("step2_clustered_frames"))
if not CLUSTER_DIR:
    print("[ERROR] config.yaml: 'paths.step2_clustered_frames' resolved to empty")
    exit(1)

FINAL_LABELS_CSV = _resolve_base(paths_config.get("labels_csv"))
if not FINAL_LABELS_CSV:
    print("[ERROR] config.yaml: missing required key 'paths.labels_csv'")
    exit(1)

# Resolve cluster_labels_map and manual_noise by also expanding step2 placeholder
raw_manual_noise = paths_config.get("manual_noise_labels_csv", "")
MANUAL_NOISE_CSV = _resolve_base(raw_manual_noise).replace("{{paths.step2_clustered_frames}}", STEP2_DIR)
# manual noise CSV is optional; warn if absent
if not MANUAL_NOISE_CSV:
    print("[WARN] config.yaml: 'paths.manual_noise_labels_csv' not set; noise manual labeling disabled")

cluster_dir = Path(CLUSTER_DIR).resolve()
final_csv = Path(FINAL_LABELS_CSV)
manual_noise_csv = Path(MANUAL_NOISE_CSV)

print(f"[DEBUG] cluster_dir={cluster_dir}, final_csv={final_csv}, manual_noise_csv={manual_noise_csv}")

if not cluster_dir.exists():
    print(f"[ERROR] Cluster folder not found: {cluster_dir}")
    exit(1)

# --- Read runtime UI / server params from config.yaml (no hardcode) ---
# step3_config already loaded above
STEP3_HOST = step3_config.get("host", "127.0.0.1")
STEP3_PORT = int(step3_config.get("port", step3_config.get("port", 5000)))
STEP3_DEBUG = bool(step3_config.get("debug", False))

# UI params
THUMB_COUNT = int(step3_config.get("thumb_count", 4))            # thumbnails per cluster card
IMAGE_EXTS = [e.lower() for e in step3_config.get("image_exts", [".jpg", ".jpeg", ".png"])]  # allowed image suffixes
MAX_NOISE_PER_BUCKET = int(step3_config.get("max_noise_per_bucket", 100)) # Diubah ke 100 agar browser tidak lag

print(f"[DEBUG] step3 params: host={STEP3_HOST}, port={STEP3_PORT}, debug={STEP3_DEBUG}, thumb_count={THUMB_COUNT}, exts={IMAGE_EXTS}")

app = Flask(__name__)

def get_clusters():
    clusters = []
    for item in cluster_dir.iterdir():
        if item.is_dir() and item.name.startswith("cluster_"):
            # gather image files using configured extensions
            frames = sorted([f for f in item.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS], key=lambda p: p.name)
            if not frames:
                continue
            cluster_id = item.name.replace("cluster_", "")
            if item.name == "cluster_noise":
                cluster_id = "-1"
            all_paths = [f"/serve/{item.name}/{img.name}" for img in frames]
            clusters.append({
                "id": cluster_id,
                "name": item.name,
                "count": len(frames),
                "frames_all": all_paths,
                "frame_names": [img.name for img in frames],
                "type": "noise" if item.name == "cluster_noise" else "valid"
            })
    clusters.sort(key=lambda x: (x["type"] == "valid", int(x["id"]) if x["id"] != "-1" else -1))
    return clusters

def load_cluster_labels():
    # cluster_labels_map removed: default all clusters -> "normal"
    return {}

def load_manual_noise_labels():
    if manual_noise_csv.exists():
        try:
            import pandas as pd
            df = pd.read_csv(manual_noise_csv)
            return dict(zip(df["frame"].astype(str), df["label"].astype(str)))
        except Exception as e:
            print(f"[WARNING] Failed to read {manual_noise_csv}: {e}")
    return {}

@app.route("/serve/<path:filename>")
def serve_images(filename):
    file_path = (cluster_dir / filename).resolve()
    if file_path.exists() and file_path.is_file() and str(file_path).startswith(str(cluster_dir)):
        return send_from_directory(cluster_dir, filename)
    abort(404)

@app.route("/")
def index():
    clusters = get_clusters()
    saved_cluster_labels = load_cluster_labels()
    saved_manual_labels = load_manual_noise_labels()

    cluster_by_label = {"bleeding": [], "normal": [], "skip": []}
    for c in clusters:
        if c["type"] != "noise":
            label = saved_cluster_labels.get(c["id"], "normal")
            if label not in cluster_by_label:
                label = "normal"
            c_safe = c.copy()
            # use configured thumb count
            c_safe["thumb_count"] = min(len(c["frames_all"]), THUMB_COUNT)
            cluster_by_label[label].append(c_safe)

    noise_frames_by_label = {"bleeding": [], "normal": [], "skip": []}
    for c in clusters:
        if c["name"] == "cluster_noise":
            for i, fname in enumerate(c["frame_names"]):
                if i >= MAX_NOISE_PER_BUCKET:
                    break
                img_src = c["frames_all"][i] if i < len(c["frames_all"]) else ""
                current_label = saved_manual_labels.get(fname, "normal")
                if current_label not in noise_frames_by_label:
                    current_label = "normal"
                noise_frames_by_label[current_label].append({
                    "frame": fname,
                    "src": img_src,
                })
            break

    html = '''
<!DOCTYPE html>
<html>
<head>
  <title>Unified Cluster Manager</title>
  <style>
    body { font-family: -apple-system, Arial, sans-serif; margin: 20px; background: #f4f6f9; }
    h1 { color: #2c3e50; }
    .tab-buttons {
      display: flex; gap: 10px; margin-bottom: 20px; flex-wrap: wrap;
    }
    .tab-btn {
      padding: 12px 16px; background: #ecf0f1; border: none; border-radius: 6px;
      cursor: pointer; font-size: 15px;
    }
    .tab-btn.active {
      background: #3498db; color: white; font-weight: bold;
    }
    .tab-content { display: none; }
    .tab-content.active { display: block; }

    .cluster-card {
      width: 220px; margin: 10px;
      background: white; border-radius: 8px;
      box-shadow: 0 2px 5px rgba(0,0,0,0.1);
      cursor: pointer;
      user-select: none;
      position: relative;
      padding: 10px;
    }
    .cluster-card.selected {
      box-shadow: 0 0 0 3px #3498db;
      transform: scale(1.02);
    }
    .cluster-card.dragging {
      opacity: 0.6;
    }
    .cluster-card h4 {
      margin: 0 0 8px 0;
      font-size: 14px;
      color: #2c3e50;
    }
    .cluster-card .count {
      font-size: 0.9em; color: #7f8c8d; margin-bottom: 8px;
    }
    .cluster-card .thumbnails {
      display: flex; gap: 4px;
    }
    .cluster-card .thumbnails img {
      width: 40px; height: 30px; object-fit: cover;
      border-radius: 3px;
      border: 1px solid #eee;
      cursor: zoom-in;
    }
    .cluster-card .thumbnails img:hover {
      border-color: #3498db;
    }

    .noise-frame-card {
      width: 100px; margin: 8px;
      background: white; border-radius: 6px;
      box-shadow: 0 1px 2px rgba(0,0,0,0.1);
      cursor: pointer;
      user-select: none;
      display: inline-block;
      position: relative;
    }
    .noise-frame-card.selected {
      box-shadow: 0 0 0 3px #3498db;
      transform: scale(1.03);
    }
    .noise-frame-card.dragging {
      opacity: 0.5;
    }
    .noise-frame-card img {
      width: 100%; height: 80px; object-fit: cover;
      border-radius: 4px 4px 0 0;
      display: block;
      cursor: zoom-in;
    }
    .noise-frame-card img:hover {
      border-color: #3498db;
    }
    .noise-frame-card .frame-name {
      font-size: 0.75em; color: #555; text-align: center;
      padding: 4px 2px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .drop-zones {
      display: flex; gap: 20px; margin: 20px 0 30px;
      flex-wrap: wrap;
    }
    .drop-zone {
      flex: 1; min-width: 280px; padding: 20px;
      border: 2px dashed #ccc; border-radius: 10px;
      background: #fafafa; transition: all 0.3s;
    }
    .drop-zone.bleeding { border-color: #e74c3c; background-color: #fdf2f2; }
    .drop-zone.normal { border-color: #27ae60; background-color: #f2fdf5; }
    .drop-zone.skip { border-color: #f39c12; background-color: #fff9f2; }
    .drop-zone.drag-over {
      background: #e8f4fc; transform: scale(1.02);
      border-color: #3498db;
    }
    .drop-zone h3 {
      margin-top: 0;
      display: flex; justify-content: space-between;
    }
    .drop-zone .count {
      background: rgba(0,0,0,0.1); padding: 2px 8px; border-radius: 10px;
    }

    button.save-btn {
      background: #27ae60; color: white; border: none; padding: 12px 20px;
      border-radius: 6px; cursor: pointer; font-weight: bold;
      margin-top: 10px;
    }

    .controls {
      background: white; padding: 18px; border-radius: 8px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.1); margin-bottom: 20px;
    }
    .search-box {
      padding: 8px; width: 300px; border: 1px solid #ddd; border-radius: 4px;
    }
    .stats { margin-top: 10px; color: #7f8c8d; font-size: 0.9em; }
  </style>
</head>
<body>
  <h1>📋 Unified Cluster & Noise Manager</h1>

  <div class="controls">
    <div class="tab-buttons">
      <button class="tab-btn active" onclick="openTab('clusters')">📊 Clusters</button>
      <button class="tab-btn" onclick="openTab('noise')">🧩 Noise</button>
    </div>
    <input type="text" id="search" class="search-box" placeholder="🔍 Search cluster">
    <button class="save-btn" onclick="saveLabels()">💾 SAVE ALL LABELS</button>
    <div id="stats" class="stats">Loading statistics...</div>
  </div>

  <!-- Tab: Clusters -->
  <div id="tab-clusters" class="tab-content active">
    <h2>🟥🟩⚪ Drag & Drop Clusters Between Buckets</h2>
    <p>• Click cluster (outside image) → select<br>
       • Ctrl/Cmd + Click → add to selection<br>
       • Shift + Click → select range<br>
       • Click image → zoom</p>

    <div class="drop-zones">
      <div class="drop-zone bleeding"
           id="cluster-drop-bleeding"
           ondragover="allowDrop(event)"
           ondragenter="dragEnter(event)"
           ondragleave="dragLeave(event)"
           ondrop="dropCluster(event, 'bleeding')">
        <h3>🟥 Bleeding Clusters <span class="count">{{ cluster_by_label.bleeding|length }}</span></h3>
        <div class="cluster-container" data-label="bleeding">
          {% for c in cluster_by_label.bleeding %}
          <div class="cluster-card"
               draggable="true"
               data-cluster-id="{{ c.id }}"
               data-name="{{ c.name }}"
               data-count="{{ c.count }}"
               data-frames="{{ c.frames_all | join(',') }}"
               onclick="selectCluster(event, this)"
               ondragstart="dragStartCluster(event)"
               ondragend="dragEndCluster(event)">
            <h4>{{ c.name }}</h4>
            <div class="count">n = {{ c.count }}</div>
            <div class="thumbnails">
              {% for i in range(c.thumb_count) %}
              <img src="{{ c.frames_all[i] }}" alt="Thumb"
                   onclick="zoomImage(event, '{{ c.frames_all[i] }}')">
              {% endfor %}
            </div>
          </div>
          {% endfor %}
        </div>
      </div>

      <div class="drop-zone normal"
           id="cluster-drop-normal"
           ondragover="allowDrop(event)"
           ondragenter="dragEnter(event)"
           ondragleave="dragLeave(event)"
           ondrop="dropCluster(event, 'normal')">
        <h3>🟩 Normal Clusters <span class="count">{{ cluster_by_label.normal|length }}</span></h3>
        <div class="cluster-container" data-label="normal">
          {% for c in cluster_by_label.normal %}
          <div class="cluster-card"
               draggable="true"
               data-cluster-id="{{ c.id }}"
               data-name="{{ c.name }}"
               data-count="{{ c.count }}"
               data-frames="{{ c.frames_all | join(',') }}"
               onclick="selectCluster(event, this)"
               ondragstart="dragStartCluster(event)"
               ondragend="dragEndCluster(event)">
            <h4>{{ c.name }}</h4>
            <div class="count">n = {{ c.count }}</div>
            <div class="thumbnails">
              {% for i in range(c.thumb_count) %}
              <img src="{{ c.frames_all[i] }}" alt="Thumb"
                   onclick="zoomImage(event, '{{ c.frames_all[i] }}')">
              {% endfor %}
            </div>
          </div>
          {% endfor %}
        </div>
      </div>

      <div class="drop-zone skip"
           id="cluster-drop-skip"
           ondragover="allowDrop(event)"
           ondragenter="dragEnter(event)"
           ondragleave="dragLeave(event)"
           ondrop="dropCluster(event, 'skip')">
        <h3>⚪ Skip Clusters <span class="count">{{ cluster_by_label.skip|length }}</span></h3>
        <div class="cluster-container" data-label="skip">
          {% for c in cluster_by_label.skip %}
          <div class="cluster-card"
               draggable="true"
               data-cluster-id="{{ c.id }}"
               data-name="{{ c.name }}"
               data-count="{{ c.count }}"
               data-frames="{{ c.frames_all | join(',') }}"
               onclick="selectCluster(event, this)"
               ondragstart="dragStartCluster(event)"
               ondragend="dragEndCluster(event)">
            <h4>{{ c.name }}</h4>
            <div class="count">n = {{ c.count }}</div>
            <div class="thumbnails">
              {% for i in range(c.thumb_count) %}
              <img src="{{ c.frames_all[i] }}" alt="Thumb"
                   onclick="zoomImage(event, '{{ c.frames_all[i] }}')">
              {% endfor %}
            </div>
          </div>
          {% endfor %}
        </div>
      </div>
    </div>
  </div>

  <!-- Tab: Noise -->
  <div id="tab-noise" class="tab-content">
    <h2>🧩 Noise Frames - Select & Drag</h2>

    <div class="drop-zones">
      <div class="drop-zone bleeding"
           id="drop-bleeding"
           ondragover="allowDrop(event)"
           ondragenter="dragEnter(event)"
           ondragleave="dragLeave(event)"
           ondrop="drop(event, 'bleeding')">
        <h3>🟥 Bleeding <span class="count">{{ noise_frames_by_label.bleeding|length }}</span></h3>
        <div class="noise-frames" data-label="bleeding">
          {% for f in noise_frames_by_label.bleeding %}
          <div class="noise-frame-card"
               draggable="true"
               data-frame="{{ f.frame }}"
               data-src="{{ f.src }}"
               onclick="selectFrame(event, this)"
               ondragstart="dragStart(event)"
               ondragend="dragEnd(event)">
            <img src="{{ f.src }}" alt="{{ f.frame }}"
                 onclick="zoomImage(event, '{{ f.src }}')">
            <div class="frame-name">{{ f.frame }}</div>
          </div>
          {% endfor %}
        </div>
      </div>

      <div class="drop-zone normal"
           id="drop-normal"
           ondragover="allowDrop(event)"
           ondragenter="dragEnter(event)"
           ondragleave="dragLeave(event)"
           ondrop="drop(event, 'normal')">
        <h3>🟩 Normal <span class="count">{{ noise_frames_by_label.normal|length }}</span></h3>
        <div class="noise-frames" data-label="normal">
          {% for f in noise_frames_by_label.normal %}
          <div class="noise-frame-card"
               draggable="true"
               data-frame="{{ f.frame }}"
               data-src="{{ f.src }}"
               onclick="selectFrame(event, this)"
               ondragstart="dragStart(event)"
               ondragend="dragEnd(event)">
            <img src="{{ f.src }}" alt="{{ f.frame }}"
                 onclick="zoomImage(event, '{{ f.src }}')">
            <div class="frame-name">{{ f.frame }}</div>
          </div>
          {% endfor %}
        </div>
      </div>

      <div class="drop-zone skip"
           id="drop-skip"
           ondragover="allowDrop(event)"
           ondragenter="dragEnter(event)"
           ondragleave="dragLeave(event)"
           ondrop="drop(event, 'skip')">
        <h3>🟨 Skip <span class="count">{{ noise_frames_by_label.skip|length }}</span></h3>
        <div class="noise-frames" data-label="skip">
          {% for f in noise_frames_by_label.skip %}
          <div class="noise-frame-card"
               draggable="true"
               data-frame="{{ f.frame }}"
               data-src="{{ f.src }}"
               onclick="selectFrame(event, this)"
               ondragstart="dragStart(event)"
               ondragend="dragEnd(event)">
            <img src="{{ f.src }}" alt="{{ f.frame }}"
                 onclick="zoomImage(event, '{{ f.src }}')">
            <div class="frame-name">{{ f.frame }}</div>
          </div>
          {% endfor %}
        </div>
      </div>
    </div>
  </div>

  <!-- Zoom Modal -->
  <div id="zoom-overlay" onclick="closeZoom()"
       style="display:none;position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,0.9);justify-content:center;align-items:center;z-index:1000;">
    <img id="zoom-img" style="max-width:90%;max-height:90%;border:6px solid white;border-radius:8px;">
  </div>

  <script>
    let clusterLabels = {};
    let frameLabels = {};
    window.selectedClusters = new Set();
    window.selectedFrames = new Set();
    let lastSelectedCluster = null;
    let lastSelectedFrame = null;

    document.querySelectorAll('.cluster-card').forEach(card => {
      const id = card.dataset.clusterId;
      const zone = card.closest('.drop-zone');
      let label = 'normal';
      if (zone) {
        if (zone.classList.contains('bleeding')) label = 'bleeding';
        else if (zone.classList.contains('skip')) label = 'skip';
      }
      clusterLabels[id] = label;
    });

    document.querySelectorAll('.noise-frame-card').forEach(card => {
      const frame = card.dataset.frame;
      const zone = card.closest('.drop-zone');
      let label = 'normal';
      if (zone) {
        if (zone.classList.contains('bleeding')) label = 'bleeding';
        else if (zone.classList.contains('skip')) label = 'skip';
      }
      frameLabels[frame] = label;
    });

    // === ZOOM ===
    function zoomImage(event, src) {
      event.stopPropagation();
      document.getElementById('zoom-img').src = src;
      document.getElementById('zoom-overlay').style.display = 'flex';
    }

    function closeZoom() {
      document.getElementById('zoom-overlay').style.display = 'none';
    }

    // === CLUSTERS ===
    function selectCluster(event, card) {
      if (event.target.tagName === 'IMG') {
        return;
      }

      const id = card.dataset.clusterId;
      const isMac = navigator.platform.toUpperCase().indexOf('MAC') >= 0;
      const ctrlKey = event.ctrlKey || (isMac && event.metaKey);
      const shiftKey = event.shiftKey;

      if (shiftKey && lastSelectedCluster) {
        const all = Array.from(document.querySelectorAll('.cluster-card'));
        const start = all.indexOf(lastSelectedCluster);
        const end = all.indexOf(card);
        const [min, max] = start < end ? [start, end] : [end, start];
        for (let i = min; i <= max; i++) {
          const cid = all[i].dataset.clusterId;
          window.selectedClusters.add(cid);
          all[i].classList.add('selected');
        }
      } else if (ctrlKey) {
        if (window.selectedClusters.has(id)) {
          window.selectedClusters.delete(id);
          card.classList.remove('selected');
        } else {
          window.selectedClusters.add(id);
          card.classList.add('selected');
        }
      } else {
        clearClusterSelection();
        window.selectedClusters.add(id);
        card.classList.add('selected');
      }
      lastSelectedCluster = card;
    }

    function clearClusterSelection() {
      document.querySelectorAll('.cluster-card').forEach(c => c.classList.remove('selected'));
      window.selectedClusters.clear();
    }

    function dragStartCluster(e) {
      const card = e.target.closest('.cluster-card');
      if (!card) return;
      if (e.target.tagName === 'IMG') {
        e.preventDefault();
        return;
      }
      const id = card.dataset.clusterId;
      let toDrag = [id];

      if (window.selectedClusters.has(id)) {
        toDrag = Array.from(window.selectedClusters);
      } else {
        clearClusterSelection();
        window.selectedClusters.add(id);
        card.classList.add('selected');
        toDrag = [id];
      }

      e.dataTransfer.setData('text/plain', JSON.stringify({ clusterIds: toDrag }));
      e.dataTransfer.effectAllowed = 'move';
      card.classList.add('dragging');
    }

    function dragEndCluster(e) {
      const card = e.target.closest('.cluster-card');
      if (card) card.classList.remove('dragging');
    }

    function dropCluster(e, targetLabel) {
      e.preventDefault();
      const zone = e.target.closest('.drop-zone');
      if (zone) zone.classList.remove('drag-over');

      const data = e.dataTransfer.getData('text/plain');
      if (!data) return;

      const payload = JSON.parse(data);
      const clusterIds = payload.clusterIds;

      clusterIds.forEach(id => {
        const card = document.querySelector(`.cluster-card[data-cluster-id="${id}"]`);
        if (!card) return;
        clusterLabels[id] = targetLabel;
        const targetZone = document.getElementById(`cluster-drop-${targetLabel}`);
        if (targetZone) {
          targetZone.querySelector('.cluster-container').appendChild(card);
          card.classList.remove('selected');
          window.selectedClusters.delete(id);
        }
      });

      lastSelectedCluster = null;
      updateClusterCounts();
      updateStats();
    }

    // === NOISE FRAMES ===
    function selectFrame(event, card) {
      if (event.target.tagName === 'IMG') {
        return;
      }

      const frame = card.dataset.frame;
      const isMac = navigator.platform.toUpperCase().indexOf('MAC') >= 0;
      const ctrlKey = event.ctrlKey || (isMac && event.metaKey);
      const shiftKey = event.shiftKey;

      if (shiftKey && lastSelectedFrame) {
        const all = Array.from(document.querySelectorAll('.noise-frame-card'));
        const start = all.indexOf(lastSelectedFrame);
        const end = all.indexOf(card);
        const [min, max] = start < end ? [start, end] : [end, start];
        for (let i = min; i <= max; i++) {
          const f = all[i].dataset.frame;
          window.selectedFrames.add(f);
          all[i].classList.add('selected');
        }
      } else if (ctrlKey) {
        if (window.selectedFrames.has(frame)) {
          window.selectedFrames.delete(frame);
          card.classList.remove('selected');
        } else {
          window.selectedFrames.add(frame);
          card.classList.add('selected');
        }
      } else {
        clearFrameSelection();
        window.selectedFrames.add(frame);
        card.classList.add('selected');
      }
      lastSelectedFrame = card;
    }

    function clearFrameSelection() {
      document.querySelectorAll('.noise-frame-card').forEach(c => c.classList.remove('selected'));
      window.selectedFrames.clear();
    }

    function dragStart(e) {
      const card = e.target.closest('.noise-frame-card');
      if (!card) return;
      if (e.target.tagName === 'IMG') {
        e.preventDefault();
        return;
      }
      const frame = card.dataset.frame;
      let toDrag = [frame];

      if (window.selectedFrames.has(frame)) {
        toDrag = Array.from(window.selectedFrames);
      } else {
        clearFrameSelection();
        window.selectedFrames.add(frame);
        card.classList.add('selected');
        toDrag = [frame];
      }

      e.dataTransfer.setData('text/plain', JSON.stringify({ frames: toDrag }));
      e.dataTransfer.effectAllowed = 'move';
      card.classList.add('dragging');
    }

    function dragEnd(e) {
      const card = e.target.closest('.noise-frame-card');
      if (card) card.classList.remove('dragging');
    }

    function drop(e, targetLabel) {
      e.preventDefault();
      const zone = e.target.closest('.drop-zone');
      if (zone) zone.classList.remove('drag-over');

      const data = e.dataTransfer.getData('text/plain');
      if (!data) return;

      const payload = JSON.parse(data);
      const frames = payload.frames;

      frames.forEach(frame => {
        const card = document.querySelector(`.noise-frame-card[data-frame="${frame}"]`);
        if (!card) return;
        frameLabels[frame] = targetLabel;
        const targetZone = document.getElementById(`drop-${targetLabel}`);
        if (targetZone) {
          targetZone.querySelector('.noise-frames').appendChild(card);
          card.classList.remove('selected');
          window.selectedFrames.delete(frame);
        }
      });

      lastSelectedFrame = null;
      updateFrameCounts();
      updateStats();
    }

    function allowDrop(e) {
      e.preventDefault();
      const zone = e.target.closest('.drop-zone');
      if (zone) zone.classList.add('drag-over');
    }

    function dragEnter(e) {
      const zone = e.target.closest('.drop-zone');
      if (zone) zone.classList.add('drag-over');
    }

    function dragLeave(e) {
      const zone = e.target.closest('.drop-zone');
      if (zone) zone.classList.remove('drag-over');
    }

    function updateClusterCounts() {
      document.querySelectorAll('.drop-zone').forEach(zone => {
        const label = zone.dataset.label;
        const countElem = zone.querySelector('.count');
        if (countElem) {
          const clusterCards = zone.querySelectorAll('.cluster-card');
          countElem.textContent = clusterCards.length;
        }
      });
    }

    function updateFrameCounts() {
      document.querySelectorAll('.drop-zone').forEach(zone => {
        const label = zone.dataset.label;
        const countElem = zone.querySelector('.count');
        if (countElem) {
          const frameCards = zone.querySelectorAll('.noise-frame-card');
          countElem.textContent = frameCards.length;
        }
      });
    }

    function updateStats() {
      const totalClusters = document.querySelectorAll('.cluster-card').length;
      const totalFrames = document.querySelectorAll('.noise-frame-card').length;
      const labeledClusters = Object.keys(clusterLabels).filter(id => clusterLabels[id] !== "normal").length;
      const labeledFrames = Object.keys(frameLabels).filter(frame => frameLabels[frame] !== "normal").length;

      document.getElementById('stats').innerHTML = `
        Total Clusters: ${totalClusters} (Labeled: ${labeledClusters})<br>
        Total Noise Frames: ${totalFrames} (Labeled: ${labeledFrames})
      `;
    }

    function saveLabels() {
      const clusterData = [];
      const frameData = [];

      document.querySelectorAll('.cluster-card').forEach(card => {
        const id = card.dataset.clusterId;
        const label = clusterLabels[id] || "normal";
        clusterData.push({ cluster: id, label });
      });

      document.querySelectorAll('.noise-frame-card').forEach(card => {
        const frame = card.dataset.frame;
        const label = frameLabels[frame] || "normal";
        frameData.push({ frame, label });
      });

      const payload = {
        clusters: clusterData,
        frames: frameData,
      };

      fetch('/save_labels', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload),
      })
      .then(response => response.json())
      .then(result => {
        if (result.success) {
          alert("Labels saved successfully!");
        } else {
          alert("Error saving labels: " + result.error);
        }
      })
      .catch(error => {
        alert("Error saving labels: " + error);
      });
    }

    function openTab(tab) {
      document.querySelectorAll('.tab-content').forEach(t => {
        t.classList.remove('active');
      });
      document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('active');
      });
      document.getElementById('tab-' + tab).classList.add('active');
      document.querySelector('.tab-btn.' + tab).classList.add('active');
    }

    window.addEventListener('beforeunload', (event) => {
      const warningMessage = "You have unsaved changes. Are you sure you want to leave this page?";
      event.returnValue = warningMessage;
      return warningMessage;
    });
  </script>
</body>
</html>
'''
    return render_template_string(html, clusters=clusters, cluster_by_label=cluster_by_label, noise_frames_by_label=noise_frames_by_label)

@app.route("/save_labels", methods=["POST"])
def save_labels():
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "error": "No data received"}), 400

    cluster_data = data.get("clusters", [])
    frame_data = data.get("frames", []);

    try:
        import pandas as pd

        # cluster_labels_map removed: don't write mapping file
        cluster_df = pd.DataFrame(cluster_data) if cluster_data else pd.DataFrame(columns=["cluster","label"])

        # Save frame labels (manual noise labels)
        if frame_data:
            frame_df = pd.DataFrame(frame_data)
            frame_df = frame_df.astype({"frame": str, "label": str})
            frame_df.to_csv(manual_noise_csv, index=False)

        # Rebuild final labels.csv to keep everything in sync:
        # For each image in cluster dirs, assign label = cluster label (or manual override for noise)
        all_rows = []
        # prepare lookups
        cluster_map = dict(zip(cluster_df["cluster"].astype(str), cluster_df["label"].str.strip().str.lower())) if not cluster_df.empty else {}
        manual_map = {}
        if frame_data:
            manual_map = dict(zip(frame_df["frame"].astype(str), frame_df["label"].str.strip().str.lower()))

        for item in cluster_dir.iterdir():
            if not item.is_dir():
                continue
            # accept cluster_*, cluster_noise
            if item.name == "cluster_noise":
                cluster_id = "-1"
            elif item.name.startswith("cluster_"):
                cluster_id = item.name.replace("cluster_", "")
            else:
                continue

            cluster_label = cluster_map.get(str(cluster_id), "normal")
            for img in sorted(item.iterdir()):
                if not img.is_file():
                    continue
                if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                fname = img.name
                # manual override only for noise frames
                if cluster_id == "-1" and fname in manual_map:
                    final_label = manual_map[fname]
                else:
                    final_label = cluster_label
                all_rows.append({"frame": fname, "label": final_label})

        if all_rows:
            pd.DataFrame(all_rows).to_csv(final_csv, index=False)

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

    return jsonify({"success": True}), 200

if __name__ == "__main__":
    # respect config.yaml runtime params
    app.run(host=STEP3_HOST, port=STEP3_PORT, debug=STEP3_DEBUG)