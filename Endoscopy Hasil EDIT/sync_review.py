import os
import sys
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
    print(" 🔄 Alat Sinkronisasi Label (Dari Folder ke CSV)")
    print("="*60)
    
    config_path = os.path.join(SCRIPT_DIR, "config.yaml")
    config = load_config(config_path)
    paths = config.get("paths", {})
    
    base_output_dir = os.path.abspath(os.path.join(PROJECT_ROOT, paths.get("base_output_dir", "")))
    manual_csv = os.path.abspath(os.path.join(PROJECT_ROOT, paths.get("manual_noise_labels_csv", "")))
    review_dir = os.path.join(base_output_dir, "review_hasil_label")
    
    if not os.path.exists(manual_csv) or not os.path.exists(review_dir):
        print("Error: CSV atau folder review tidak ditemukan.")
        sys.exit(1)
        
    df = pd.read_csv(manual_csv)
    label_map = dict(zip(df["frame"], df["label"]))
    
    valid_labels = ["cedera", "no", "skip"]
    changes_made = 0
    
    for folder_name in os.listdir(review_dir):
        if folder_name in valid_labels:
            folder_path = os.path.join(review_dir, folder_name)
            for filename in os.listdir(folder_path):
                if filename in label_map:
                    old_label = label_map[filename]
                    if old_label != folder_name:
                        print(f" 🔄 Koreksi: {filename} ({old_label}  ->  {folder_name})")
                        label_map[filename] = folder_name
                        changes_made += 1
                        
    if changes_made > 0:
        new_df = pd.DataFrame([{"frame": k, "label": v} for k, v in label_map.items()])
        new_df.to_csv(manual_csv, index=False)
        print(f"\n✅ Berhasil menyimpan {changes_made} ralat ke dalam CSV!")
    else:
        print("\n✅ Tidak ada gambar yang berpindah folder. Semua sudah sesuai.")

if __name__ == "__main__":
    main()