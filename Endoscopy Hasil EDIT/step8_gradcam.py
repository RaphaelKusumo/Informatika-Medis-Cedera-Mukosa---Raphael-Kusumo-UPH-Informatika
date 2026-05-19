"""
Step 8: Generate YOLOv8 Feature Visualizations (Grad-CAM Alternative)

Input:
  - Model YOLOv8 fine-tuned dari Step 6
  - Gambar sampel dari Validation set (Step 4)
  
Output:
  - Saliency / Feature Maps disimpan di output/step8_visualization/
"""

import os
import sys
import yaml
import glob
from ultralytics import YOLO

# Lokasi script dan root proyek
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

def load_config():
    """Memuat file konfigurasi YAML dan me-resolve template {{paths.x}}."""
    config_path = os.path.join(SCRIPT_DIR, "config.yaml")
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
    print("==================================================")
    print(" Step 8: Visualisasi Fitur & Heatmap YOLOv8")
    print("==================================================")
    
    config = load_config()
    
    # 1. Setup Paths
    base_output_dir = os.path.abspath(os.path.join(PROJECT_ROOT, config["paths"]["base_output_dir"]))
    
    # Path ke model terbaik dari Step 6
    step6_output_dir = os.path.join(base_output_dir, "step6_finetune")
    model_path = os.path.join(step6_output_dir, 'yolo_finetuned_model', 'weights', 'best.pt')
    
    if not os.path.exists(model_path):
        print(f"❌ Error: Model tidak ditemukan di '{model_path}'.")
        print("   Jalankan Step 6 terlebih dahulu.")
        sys.exit(1)
        
    # Path ke gambar validasi (dari Step 4) untuk disampel
    dataset_dir = os.path.join(base_output_dir, "step4_dataset")
    val_images_dir = os.path.join(dataset_dir, "images", "val")
    
    if not os.path.exists(val_images_dir):
        print(f"❌ Error: Direktori validasi tidak ditemukan: '{val_images_dir}'")
        sys.exit(1)
        
    # Ambil maksimal 5 sampel gambar dari folder validation untuk di-visualisasi
    sample_images = sorted(glob.glob(os.path.join(val_images_dir, "*.jpg")))[:5]
    if not sample_images:
        print("❌ Error: Tidak ada gambar di folder validasi.")
        sys.exit(1)
        
    # Output direktori
    step8_output_dir = os.path.join(base_output_dir, "step8_visualization")
    os.makedirs(step8_output_dir, exist_ok=True)
    
    print(f"▶ Memuat model YOLOv8 dari: {model_path}")
    model = YOLO(model_path)
    
    print(f"▶ Menghasilkan visualisasi fitur/heatmap untuk {len(sample_images)} gambar sampel...")
    print("  (Menggunakan parameter 'visualize=True' bawaan Ultralytics)")
    
    # 2. Prediksi dan Visualisasi
    for img_path in sample_images:
        img_name = os.path.basename(img_path)
        print(f"   Menganalisis: {img_name}")
        
        # YOLOv8 otomatis mengekstrak Feature Maps dan menyimpannya 
        # sebagai kumpulan gambar 'stage_*.png' di dalam folder project/name
        model.predict(
            source=img_path,
            conf=0.25,
            visualize=True,  # Ini adalah kunci utama pengganti Grad-CAM
            save=True,
            project=step8_output_dir,
            name=f"heatmap_{os.path.splitext(img_name)[0]}",
            exist_ok=True
        )
    
    print(f"\n✅ STEP 8 SELESAI!")
    print(f"   Visualisasi Fitur dan Heatmap telah disimpan di:\n   👉 {step8_output_dir}")
    print("   (Masuk ke folder tersebut dan buka gambar bernama 'stage_*.png' di dalam masing-masing folder)")
    print("   Gambar ini menampilkan sekumpulan peta fitur warna-warni yang menunjukkan area fokus piksel dari AI.")
    print("==================================================")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ ERROR: {e}", file=sys.stderr)
        sys.exit(1)