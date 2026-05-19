"""
Step 3: Interactive Frame Labeling with Stable Scrolling

Features:
- No scroll jump when selecting frames
- Real-time counts: Bleeding / Normal / Skip / Unlabeled
- Independent scrolling per cluster (including -1)
- Fully editable labeled frames
- English UI
- Multi-select support everywhere
"""

import os
import sys
import pandas as pd
import yaml
from flask import Flask, request, jsonify, send_file

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Step 3: Interactive Frame Labeling</title>
    <meta charset="utf-8">
    <style>
        body { 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; 
            margin: 0; 
            padding: 20px;
            background: #f9f9f9;
        }
        .sticky-controls {
            position: sticky;
            top: 0;
            background: white;
            padding: 16px;
            border-radius: 8px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.1);
            z-index: 100;
            margin-bottom: 20px;
        }
        .stats { 
            background: #f0f8ff; 
            padding: 12px; 
            border-radius: 6px; 
            margin-bottom: 15px;
            font-size: 14px;
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
        }
        .stat-item { font-weight: bold; }
        .section { 
            background: white; 
            border-radius: 8px; 
            margin: 20px 0; 
            padding: 15px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
        .section-title {
            font-size: 18px;
            font-weight: bold;
            margin-bottom: 12px;
            color: #333;
        }
        .scroll-container {
            max-height: 400px;
            overflow-y: auto;
            padding: 8px;
            border: 1px solid #eee;
            border-radius: 6px;
            background: #fafafa;
        }
        .frame-grid { 
            display: grid; 
            grid-template-columns: repeat(auto-fill, minmax(130px, 1fr)); 
            gap: 12px; 
        }
        .frame-item { 
            border: 2px solid #ddd; 
            border-radius: 6px; 
            padding: 4px; 
            text-align: center;
            cursor: pointer;
            background: white;
        }
        .frame-item.selected { 
            border-color: #28a745; 
            background: #e6f9e6; 
        }
        .frame-label { 
            margin-top: 4px; 
            font-size: 11px;
            font-weight: bold;
            color: #555;
        }
        img { width: 100%; height: auto; border-radius: 4px; }
        button { 
            padding: 8px 12px; 
            margin: 4px; 
            border: none; 
            border-radius: 4px; 
            cursor: pointer;
            font-weight: bold;
        }
        .btn-primary { background: #007bff; color: white; }
        .btn-danger { background: #ffcccc; color: #cc0000; }
        .btn-success { background: #ccffcc; color: #006600; }
        .btn-warning { background: #ffeeba; color: #856404; }
        .btn-info { background: #d1ecf1; color: #0c5460; }
        .btn-secondary { background: #eeeeee; color: #555; }
    </style>
</head>
<body>
    <h1>🩺 Step 3: Interactive Frame Labeling</h1>
    
    <div class="sticky-controls">
        <div class="stats">
            <div class="stat-item">Total Frames: <span id="total-count">0</span></div>
            <div class="stat-item">Bleeding: <span id="bleeding-count">0</span></div>
            <div class="stat-item">Normal: <span id="normal-count">0</span></div>
            <div class="stat-item">Tear: <span id="tear-count">0</span></div>
            <div class="stat-item">Cut: <span id="cut-count">0</span></div>
            <div class="stat-item">Skip: <span id="skip-count">0</span></div>
            <div class="stat-item">Unlabeled: <span id="unlabeled-count">0</span></div>
        </div>
        <strong>Selected Frames:</strong> <span id="selected-count">0</span>
        <button class="btn-danger" onclick="bulkLabel('bleeding')">Label Selected as Bleeding</button>
        <button class="btn-success" onclick="bulkLabel('normal')">Label Selected as Normal</button>
        <button class="btn-warning" onclick="bulkLabel('tear')">Label Selected as Tear</button>
        <button class="btn-info" onclick="bulkLabel('cut')">Label Selected as Cut</button>
        <button class="btn-secondary" onclick="bulkLabel('skip')">Label Selected as Skip</button>
        <button class="btn-primary" onclick="clearSelection()">Clear Selection</button>
        <button class="btn-primary" onclick="saveLabels()">💾 Save All Labels</button>
    </div>

    <!-- Labeled Sections -->
    <div class="section">
        <div class="section-title">✅ Labeled Frames (Editable)</div>
        <div id="labeled-section"></div>
    </div>

    <!-- Unlabeled Clusters -->
    <div class="section">
        <div class="section-title">🔍 Unlabeled Clusters (Scroll Individually)</div>
        <div id="unlabeled-section"></div>
    </div>

    <script>
        let frameLabels = {{ frame_labels | tojson }};
        const clusterOfFrame = {{ cluster_of_frame | tojson }};
        let selectedFrames = new Set();
        let lastSelected = null;
        let scrollPositions = {};

        function saveScrollPositions() {
            scrollPositions = {};
            document.querySelectorAll('.scroll-container').forEach(el => {
                const heading = el.previousElementSibling?.textContent || 'default';
                scrollPositions[heading] = el.scrollTop;
            });
        }

        function restoreScrollPositions() {
            setTimeout(() => {
                document.querySelectorAll('.scroll-container').forEach(el => {
                    const heading = el.previousElementSibling?.textContent || 'default';
                    if (scrollPositions[heading] !== undefined) {
                        el.scrollTop = scrollPositions[heading];
                    }
                });
            }, 10);
        }

        function render() {
            // Group frames
            const labeled = { bleeding: [], normal: [], tear: [], cut: [], skip: [] };
            const unlabeled = {};
            
            for (const [frame, label] of Object.entries(frameLabels)) {
                if (label === 'bleeding') labeled.bleeding.push(frame);
                else if (label === 'normal') labeled.normal.push(frame);
                else if (label === 'tear') labeled.tear.push(frame);
                else if (label === 'cut') labeled.cut.push(frame);
                else if (label === 'skip') labeled.skip.push(frame);
                else {
                    const cid = clusterOfFrame[frame];
                    if (!unlabeled[cid]) unlabeled[cid] = [];
                    unlabeled[cid].push(frame);
                }
            }

            // Update stats
            const total = Object.keys(frameLabels).length;
            const b = labeled.bleeding.length;
            const n = labeled.normal.length;
            const t = labeled.tear.length;
            const c = labeled.cut.length;
            const s = labeled.skip.length;
            const u = total - (b + n + t + c + s);
            
            document.getElementById('total-count').textContent = total;
            document.getElementById('bleeding-count').textContent = b;
            document.getElementById('normal-count').textContent = n;
            document.getElementById('tear-count').textContent = t;
            document.getElementById('cut-count').textContent = c;
            document.getElementById('skip-count').textContent = s;
            document.getElementById('unlabeled-count').textContent = u;
            document.getElementById('selected-count').textContent = selectedFrames.size;

            // Render labeled sections
            const labeledDiv = document.getElementById('labeled-section');
            labeledDiv.innerHTML = '';
            for (const [label, frames] of Object.entries(labeled)) {
                if (frames.length === 0) continue;
                const container = document.createElement('div');
                container.innerHTML = `<h3>${label.charAt(0).toUpperCase() + label.slice(1)} (${frames.length})</h3>`;
                const scrollBox = document.createElement('div');
                scrollBox.className = 'scroll-container';
                scrollBox.appendChild(createFrameGrid(frames, true));
                container.appendChild(scrollBox);
                labeledDiv.appendChild(container);
            }

            // Render unlabeled clusters
            const unlabeledDiv = document.getElementById('unlabeled-section');
            unlabeledDiv.innerHTML = '';
            const sortedClusters = Object.keys(unlabeled).sort((a, b) => {
                const na = a === '-1' ? -999 : parseInt(a);
                const nb = b === '-1' ? -999 : parseInt(b);
                return na - nb;
            });
            
            for (const cid of sortedClusters) {
                const frames = unlabeled[cid];
                const container = document.createElement('div');
                container.innerHTML = `<h3>Cluster ${cid} (${frames.length})</h3>`;
                const scrollBox = document.createElement('div');
                scrollBox.className = 'scroll-container';
                scrollBox.appendChild(createFrameGrid(frames, false));
                container.appendChild(scrollBox);
                unlabeledDiv.appendChild(container);
            }
        }

        function createFrameGrid(frames, isLabeled) {
            const grid = document.createElement('div');
            grid.className = 'frame-grid';
            frames.forEach(frame => {
                const item = document.createElement('div');
                item.className = 'frame-item ' + (selectedFrames.has(frame) ? 'selected' : '');
                item.dataset.frame = frame;
                item.innerHTML = `
                    <img src="/frames/${frame}" loading="lazy">
                    ${isLabeled ? `<div class="frame-label">${frameLabels[frame]}</div>` : ''}
                `;
                item.onclick = (e) => handleFrameClick(e, frame);
                grid.appendChild(item);
            });
            return grid;
        }

        function handleFrameClick(e, frame) {
            e.preventDefault();
            e.stopPropagation();
            saveScrollPositions();
            
            if (e.ctrlKey || e.metaKey) {
                if (selectedFrames.has(frame)) {
                    selectedFrames.delete(frame);
                } else {
                    selectedFrames.add(frame);
                }
                lastSelected = frame;
            } else if (e.shiftKey && lastSelected) {
                let candidateFrames = [];
                if (["bleeding","normal","tear","cut","skip"].includes(frameLabels[frame])) {
                    for (const f in frameLabels) {
                        if (frameLabels[f] === frameLabels[frame]) candidateFrames.push(f);
                    }
                } else {
                    const cid = clusterOfFrame[frame];
                    for (const f in clusterOfFrame) {
                        if (clusterOfFrame[f] == cid && !["bleeding","normal","tear","cut","skip"].includes(frameLabels[f])) {
                            candidateFrames.push(f);
                        }
                    }
                }
                candidateFrames.sort();
                const start = candidateFrames.indexOf(lastSelected);
                const end = candidateFrames.indexOf(frame);
                if (start !== -1 && end !== -1) {
                    const [min, max] = [Math.min(start, end), Math.max(start, end)];
                    for (let i = min; i <= max; i++) {
                        selectedFrames.add(candidateFrames[i]);
                    }
                }
                lastSelected = frame;
            } else {
                selectedFrames.clear();
                selectedFrames.add(frame);
                lastSelected = frame;
            }
            
            render();
            restoreScrollPositions();
        }

        function bulkLabel(label) {
            if (selectedFrames.size === 0) {
                alert("Please select at least one frame!");
                return;
            }
            saveScrollPositions();
            for (const frame of selectedFrames) {
                frameLabels[frame] = label;
            }
            selectedFrames.clear();
            render();
            restoreScrollPositions();
        }

        function clearSelection() {
            saveScrollPositions();
            selectedFrames.clear();
            render();
            restoreScrollPositions();
        }

        function saveLabels() {
            fetch('/save_labels', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(frameLabels)
            }).then(() => alert('✅ Labels saved successfully!'));
        }

        render();
    </script>
</body>
</html>
'''

# --- Backend Python ---
app = Flask(__name__)
state = {
    "frames_dir": "",
    "labels_csv": "",
    "df_labels": None,
    "cluster_of_frame": {}
}

def load_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    paths = config.get("paths", {})
    
    def resolve_str(s):
        if not isinstance(s, str): return s
        for _ in range(3):
            for k, v in paths.items():
                if isinstance(v, str):
                    s = s.replace(f"{{{{paths.{k}}}}}", v)
        return s

    def traverse(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, str):
                    d[k] = resolve_str(v)
                elif isinstance(v, (dict, list)):
                    traverse(v)
        elif isinstance(d, list):
            for i, v in enumerate(d):
                if isinstance(v, str):
                    d[i] = resolve_str(v)
                elif isinstance(v, (dict, list)):
                    traverse(v)
                    
    traverse(config)
    return config

def load_data():
    config_path = os.path.join(SCRIPT_DIR, "config.yaml")
    config = load_config(config_path)
    paths = config["paths"]
    step3 = config["step3"]
    state["frames_dir"] = os.path.abspath(os.path.join(PROJECT_ROOT, step3["frames_dir_subdir"]))
    state["labels_csv"] = os.path.abspath(os.path.join(PROJECT_ROOT, paths["labels_csv"]))
    df = pd.read_csv(state["labels_csv"])
    state["df_labels"] = df
    state["cluster_of_frame"] = dict(zip(df["frame"], df["cluster"]))

@app.route('/')
def index():
    load_data()
    frame_labels = {frame: "" for frame in state["df_labels"]["frame"]}
    manual_csv = os.path.join(os.path.dirname(state["labels_csv"]), "manual_labels_noise.csv")
    if os.path.exists(manual_csv):
        manual_df = pd.read_csv(manual_csv)
        for _, row in manual_df.iterrows():
            if row["frame"] in frame_labels:
                frame_labels[row["frame"]] = row["label"]
    html = HTML_TEMPLATE \
        .replace("{{ frame_labels | tojson }}", str(frame_labels).replace("'", '"')) \
        .replace("{{ cluster_of_frame | tojson }}", str(state["cluster_of_frame"]).replace("'", '"'))
    return html

@app.route('/frames/<path:filename>')
def serve_frame(filename):
    if ".." in filename or not filename.endswith(('.jpg', '.jpeg')):
        return "Invalid", 403
    full_path = os.path.join(state["frames_dir"], filename)
    return send_file(full_path) if os.path.exists(full_path) else ("Not found", 404)

@app.route('/save_labels', methods=['POST'])
def save_labels():
    labels_dict = request.get_json()
    manual_csv = os.path.join(os.path.dirname(state["labels_csv"]), "manual_labels_noise.csv")
    df_manual = pd.DataFrame([
        {"frame": frame, "label": label}
        for frame, label in labels_dict.items()
        if label in ["bleeding", "normal", "tear", "cut", "skip"]
    ])
    df_manual.to_csv(manual_csv, index=False)
    return jsonify({"status": "saved"})

if __name__ == "__main__":
    config = load_config(os.path.join(SCRIPT_DIR, "config.yaml"))
    step3 = config["step3"]
    print(f"\n-> Open in browser: http://127.0.0.1:{step3['port']}")
    print("Features:")
    print("   - No scroll jump when selecting frames")
    print("   - Real-time label counts")
    print("   - Each cluster scrolls independently")
    print("   - Fully editable labeled frames")
    print("   - Output: manual_labels_noise.csv\n")
    app.run(host=step3["host"], port=step3["port"], debug=step3["debug"])