"""
Step 1: Ekstraksi Frame dari Video Endoskopi

Workflow:
- Baca path video dari config['step1']['video_path']
- Ekstrak frame pada FPS tertentu
- Simpan sebagai JPG di direktori output

Catatan: Tidak ada clustering atau ekstraksi fitur di sini.
"""

import os
import sys
import cv2
import yaml

# Lokasi script dan root proyek
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

import re

def load_config(config_path):
    """Muat file konfigurasi YAML dan resolve template {{paths.x}}."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    paths = config.get("paths", {})
    
    def resolve_str(s):
        if not isinstance(s, str): return s
        # Lakukan resolusi beberapa kali untuk nested template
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

def extract_frames(video_path, output_dir, fps_target=5, prefix=""):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise IOError(f"Tidak dapat membuka video: {video_path}")
    
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if actual_fps <= 0:
        print(f"[WARNING] FPS video tidak valid ({actual_fps}). Asumsikan 30 FPS.")
        actual_fps = 30.0
    
    frame_interval = max(1, round(actual_fps / fps_target))
    print(f"[INFO] Video FPS: {actual_fps:.2f} -> Ekstrak tiap {frame_interval} frame (target: {fps_target} FPS)")
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            frame_name = f"{prefix}frame_{frame_count:06d}.jpg"
            frame_path = os.path.join(output_dir, frame_name)
            cv2.imwrite(frame_path, frame)
            saved_count += 1
        frame_count += 1
    
    cap.release()
    print(f"[INFO] Selesai! {saved_count} frame disimpan ke: {output_dir}")
    print(f"[INFO] Total frame video: {total_frames} -> Rasio ekstraksi: {saved_count}/{total_frames}")

def main():
    # Muat konfigurasi
    config_path = os.path.join(SCRIPT_DIR, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"File konfigurasi tidak ditemukan: {config_path}")
    
    config = load_config(config_path)
    
    # Ambil konfigurasi step1
    if "step1" not in config:
        raise KeyError("Bagian 'step1' tidak ditemukan di config.yaml")
    
    step1 = config["step1"]
    if "video_path" not in step1:
        raise KeyError("Konfigurasi 'step1.video_path' wajib diisi di config.yaml")
    
    # =========================================================================
    # OPSI PEMILIHAN VIDEO
    # =========================================================================
    # Jika ingin mengekstrak SEMUA video di dalam folder, biarkan list kosong [].
    # Jika hanya ingin video tertentu, ubah/hapus tanda # dan masukkan nama filenya.
    SELECTED_VIDEOS = ["subject2c.mp4", "subject1c.mp4"]
    # SELECTED_VIDEOS = ["subject2c.mp4", "subject1c.mp4"]
    # =========================================================================

    # Bangun path absolut
    input_rel_path = step1.get("video_dir", step1.get("video_path", ""))
    input_abs_path = os.path.join(PROJECT_ROOT, input_rel_path.lstrip("/\\"))
    output_abs_path = os.path.join(PROJECT_ROOT, config["paths"]["step1_extract_dir"].lstrip("/\\"))
    
    # Validasi path input
    if not os.path.exists(input_abs_path):
        raise FileNotFoundError(
            f"Path video tidak ditemukan: {input_abs_path}\n"
            f"Pastikan file/folder ada di: {input_rel_path} (relatif terhadap root proyek)"
        )
    
    fps_target = step1.get("fps", 5)
    
    if os.path.isdir(input_abs_path):
        print(f"[INFO] Memproses video dalam direktori: {input_abs_path}")
        
        if SELECTED_VIDEOS:
            print(f"[INFO] Filter aktif. Hanya memproses video: {SELECTED_VIDEOS}")
        else:
            print(f"[INFO] Filter tidak aktif. Memproses SEMUA video.")
            
        valid_extensions = ('.mp4', '.avi', '.mov', '.mkv')
        for filename in os.listdir(input_abs_path):
            if filename.lower().endswith(valid_extensions):
                if SELECTED_VIDEOS and filename not in SELECTED_VIDEOS:
                    continue  # Skip video jika tidak ada di dalam daftar SELECTED_VIDEOS
                
                video_file_path = os.path.join(input_abs_path, filename)
                print(f"\n[INFO] Mengekstrak video: {filename}")
                extract_frames(
                    video_path=video_file_path,
                    output_dir=output_abs_path,
                    fps_target=fps_target,
                    prefix=f"{os.path.splitext(filename)[0]}_"
                )
    else:
        print(f"\n[INFO] Mengekstrak single video: {os.path.basename(input_abs_path)}")
        extract_frames(
            video_path=input_abs_path,
            output_dir=output_abs_path,
            fps_target=fps_target
        )

if __name__ == "__main__":
    try:
        main()
        print("\n✅ STEP 1 SELESAI: Ekstraksi frame berhasil.")
    except Exception as e:
        print(f"\n❌ ERROR: {e}", file=sys.stderr)
        sys.exit(1)