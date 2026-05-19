import os
import sys
import shutil
import pandas as pd
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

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

def main():
    print("="*60)
    print(" 📂 Alat Review Hasil Labeling (Eksport ke Folder)")
    print("="*60)
    
    config_path = os.path.join(SCRIPT_DIR, "config.yaml")
    if not os.path.exists(config_path):
        print(f"Error: {config_path} tidak ditemukan.")
        sys.exit(1)
        
    config = load_config(config_path)
    paths = config.get("paths", {})
    
    # Resolusi path sama persis dengan step3_labeling.py
    base_output_dir = os.path.abspath(os.path.join(PROJECT_ROOT, paths.get("base_output_dir", "")))
    frames_dir = os.path.abspath(os.path.join(PROJECT_ROOT, paths.get("step1_extract_dir", "")))
    manual_csv = os.path.abspath(os.path.join(PROJECT_ROOT, paths.get("manual_noise_labels_csv", "")))
    
    if not os.path.exists(manual_csv):
        print(f"Error: {manual_csv} belum ada. Silakan selesaikan pelabelan di GUI terlebih dahulu.")
        sys.exit(1)
        
    df = pd.read_csv(manual_csv)
    
    # Folder tujuan untuk review
    review_dir = os.path.join(base_output_dir, "review_hasil_label")
    
    print(f"Ditemukan {len(df)} gambar yang sudah dilabeli.")
    print(f"Membuat folder review di: {review_dir}...\n")
    
    # Buat folder untuk setiap label dan bersihkan isinya jika ada sisa sebelumnya
    for label in df["label"].unique():
        label_dir = os.path.join(review_dir, str(label))
        os.makedirs(label_dir, exist_ok=True)
        for f in os.listdir(label_dir):
            os.remove(os.path.join(label_dir, f))
            
    # Salin file gambar
    success_count = 0
    for _, row in df.iterrows():
        frame_name = str(row["frame"])
        label = str(row["label"])
        
        src_path = os.path.join(frames_dir, frame_name)
        dst_path = os.path.join(review_dir, label, frame_name)
        
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            success_count += 1
            
    print(f"✅ Berhasil menyalin {success_count} gambar ke dalam folder masing-masing.")
    print(f"\nSilakan buka File Explorer dan navigasikan ke:")
    print(f"👉 {review_dir}")
    print("="*60)

if __name__ == "__main__":
    main()