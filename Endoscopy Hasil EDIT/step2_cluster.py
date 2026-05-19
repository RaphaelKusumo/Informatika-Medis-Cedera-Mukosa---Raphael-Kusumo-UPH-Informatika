"""
Step 2: Klasterisasi + Pre-Labeling Berbasis Warna

Workflow:
1. Ekstrak semua frame.
2. Deteksi frame berdarah berdasarkan HSV → langsung label "bleeding".
3. Sisanya: ekstrak fitur HSV → UMAP → HDBSCAN.
4. Simpan:
   - labels.csv: frame → cluster (untuk step3)
   - cluster_labels_map.csv: cluster → label placeholder
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
import yaml
from glob import glob
from sklearn.preprocessing import StandardScaler
import umap
import hdbscan

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

def evaluate_frame(image_path, config):
    """
    Evaluasi kualitas frame (QC) dan deteksi darah.
    Return:
      'blurry', 'underexposed', 'overexposed', 'bleeding', atau 'ok'
    """
    img = cv2.imread(image_path)
    if img is None:
        return 'error'
    
    step2_cfg = config.get("step2", {})
    
    # 1. Blur & Exposure Check (menggunakan Grayscale)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    qc_cfg = step2_cfg.get("qc", {})
    
    if qc_cfg.get("blur", {}).get("enabled", False):
        var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if var < qc_cfg["blur"].get("threshold", 100.0):
            return 'blurry'
            
    if qc_cfg.get("exposure", {}).get("enabled", False):
        mean_val = np.mean(gray)
        if mean_val < qc_cfg["exposure"].get("min_mean", 40.0):
            return 'underexposed'
        if mean_val > qc_cfg["exposure"].get("max_mean", 215.0):
            return 'overexposed'

    # 2. Blood Check (menggunakan HSV)
    color_cfg = step2_cfg.get("color_filtering", {})
    if color_cfg.get("enabled", False):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        bleeding_cfg = color_cfg.get("bleeding", {})
        
        total_pixels = hsv.shape[0] * hsv.shape[1]
        blood_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        
        for h_range in bleeding_cfg.get("hue_ranges", [[0, 10], [160, 180]]):
            lower = np.array([h_range[0], bleeding_cfg.get("min_saturation", 100), bleeding_cfg.get("min_value", 50)])
            upper = np.array([h_range[1], 255, 255])
            mask = cv2.inRange(hsv, lower, upper)
            blood_mask = cv2.bitwise_or(blood_mask, mask)
        
        blood_ratio = np.count_nonzero(blood_mask) / total_pixels
        if blood_ratio >= bleeding_cfg.get("min_red_ratio", 0.7):
            return 'bleeding'
    
    return 'ok'

def extract_hsv_histogram(image_path, bins=(8, 8, 8), ranges=((0, 180), (0, 256), (0, 256)), resize=(64, 64)):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    img = cv2.resize(img, resize)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, ranges[0] + ranges[1] + ranges[2])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

def load_config(config_path):
    """Muat file konfigurasi YAML dan resolve template {{paths.x}}."""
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

def main():
    config_path = os.path.join(SCRIPT_DIR, "config.yaml")
    config = load_config(config_path)
    
    paths = config["paths"]
    step2 = config["step2"]
    
    frames_dir = os.path.join(PROJECT_ROOT, step2["frames_dir_subdir"].lstrip("/\\"))
    labels_csv = os.path.join(PROJECT_ROOT, paths["labels_csv"].lstrip("/\\"))
    cluster_map_csv = os.path.join(PROJECT_ROOT, paths["cluster_labels_map_csv"].lstrip("/\\"))
    
    frame_paths = sorted(glob(os.path.join(frames_dir, "*.jpg")))
    if not frame_paths:
        raise FileNotFoundError(f"No frames found in: {frames_dir}")
    
    print(f"[INFO] Found {len(frame_paths)} frames.")
    
    # === Tahap 1: Quality Control (QC) & Pre-labeling (Rinci) ===
    bleeding_frames = []
    qc_failed_blur = []
    qc_failed_under = []
    qc_failed_over = []
    to_cluster_paths = []
    
    print("[INFO] Running Quality Control & color-based pre-labeling...")
    for fp in frame_paths:
        status = evaluate_frame(fp, config)
        if status == 'blurry':
            qc_failed_blur.append(fp)
        elif status == 'underexposed':
            qc_failed_under.append(fp)
        elif status == 'overexposed':
            qc_failed_over.append(fp)
        elif status == 'bleeding':
            bleeding_frames.append(fp)
        elif status == 'ok':
            to_cluster_paths.append(fp)
            
    qc_cfg = step2.get("qc", {})
    print(f"[INFO] QC Failed - Blurry (< {qc_cfg.get('blur', {}).get('threshold', 15.0)}): {len(qc_failed_blur)} frames.")
    print(f"[INFO] QC Failed - Underexposed: {len(qc_failed_under)} frames.")
    print(f"[INFO] QC Failed - Overexposed: {len(qc_failed_over)} frames.")
    print(f"[INFO] Pre-labeled as 'bleeding' (>70% blood): {len(bleeding_frames)} frames.")
    print(f"[INFO] Passed to clustering: {len(to_cluster_paths)} frames.")
    
    # === Tahap 2: Klasterisasi untuk sisa frame ===
    if to_cluster_paths:
        print("[INFO] Extracting HSV features for clustering...")
        hsv_config = step2["hsv"]
        features = []
        valid_paths = []
        
        for fp in to_cluster_paths:
            try:
                feat = extract_hsv_histogram(
                    fp,
                    bins=tuple(hsv_config["bins"]),
                    ranges=[tuple(r) for r in hsv_config["ranges"]],
                    resize=tuple(hsv_config["resize"])
                )
                features.append(feat)
                valid_paths.append(fp)
            except Exception as e:
                print(f"[WARNING] Skip {fp}: {e}")
        
        features = np.array(features)
        print(f"[INFO] Feature shape: {features.shape}")
        
        # Jika gambar lolos QC sangat sedikit, hindari ERROR UMAP/HDBSCAN dengan pengaman dinamis
        if len(features) < 2:
            print("[WARNING] Terlalu sedikit frame lolos QC. Melewati UMAP & HDBSCAN.")
            cluster_labels = [0] * len(features)
            n_noise = 0
        else:
            # Normalisasi + UMAP + HDBSCAN
            scaler = StandardScaler()
            features_scaled = scaler.fit_transform(features)
            
            umap_cfg = step2["umap"]
            # PENGAMAN UMAP: n_neighbors tidak boleh melebihi jumlah total gambar dikurangi 1
            actual_n_neighbors = max(2, min(umap_cfg["n_neighbors"], len(features_scaled) - 1))
            
            reducer = umap.UMAP(
                n_components=umap_cfg["n_components"],
                n_neighbors=actual_n_neighbors,
                min_dist=umap_cfg["min_dist"],
                metric=umap_cfg["metric"],
                random_state=umap_cfg["random_state"]
            )
            embeddings = reducer.fit_transform(features_scaled)
            
            hdbscan_cfg = step2["hdbscan"]
            # PENGAMAN HDBSCAN
            actual_min_cluster_size = max(2, min(hdbscan_cfg["min_cluster_size"], len(features_scaled)))
            actual_min_samples = min(hdbscan_cfg["min_samples"], actual_min_cluster_size)
            
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=actual_min_cluster_size,
                min_samples=actual_min_samples,
                cluster_selection_method=hdbscan_cfg["cluster_selection_method"],
                gen_min_span_tree=hdbscan_cfg["gen_min_span_tree"],
                core_dist_n_jobs=-1
            )
            cluster_labels = clusterer.fit_predict(embeddings)
            
            n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
            n_noise = list(cluster_labels).count(-1)
            print(f"[INFO] HDBSCAN: {n_clusters} clusters, {n_noise} noise points")
    else:
        valid_paths = []
        cluster_labels = []
        n_noise = 0
    
    # === Gabungkan hasil ===
    all_frame_names = []
    all_clusters = []
    
    # Tambahkan frame bleeding sebagai klaster khusus (misalnya: cluster = 999)
    BLEEDING_CLUSTER_ID = 999
    for fp in bleeding_frames:
        all_frame_names.append(os.path.basename(fp))
        all_clusters.append(BLEEDING_CLUSTER_ID)
        
    # Tambahkan frame gagal QC sebagai noise (skip)
    for fp in qc_failed_blur + qc_failed_under + qc_failed_over:
        all_frame_names.append(os.path.basename(fp))
        all_clusters.append(-1)
    
    # Tambahkan hasil klasterisasi
    for fp, cl in zip(valid_paths, cluster_labels):
        all_frame_names.append(os.path.basename(fp))
        all_clusters.append(int(cl))
    
    # Simpan labels.csv
    os.makedirs(os.path.dirname(labels_csv), exist_ok=True)
    df_labels = pd.DataFrame({
        "frame": all_frame_names,
        "cluster": all_clusters
    })
    df_labels.to_csv(labels_csv, index=False)
    print(f"[INFO] Saved labels to: {labels_csv}")
    
    # Simpan cluster map
    unique_clusters = sorted(set(all_clusters))
    cluster_map = []
    for cl in unique_clusters:
        if cl == BLEEDING_CLUSTER_ID:
            label = "bleeding"
        elif cl == -1:
            label = "skip"  # noise dianggap skip
        else:
            label = "normal"  # default; bisa diubah di step3
        cluster_map.append({"cluster": cl, "label": label})
    
    df_map = pd.DataFrame(cluster_map)
    df_map.to_csv(cluster_map_csv, index=False)
    print(f"[INFO] Saved cluster map to: {cluster_map_csv}")
    
    print("\n✅ STEP 2 SELESAI: Pre-labeling + klasterisasi berhasil.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)