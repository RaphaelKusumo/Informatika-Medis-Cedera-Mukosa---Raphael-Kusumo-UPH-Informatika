"""
Step 4: Create YOLO format Train/Validation Dataset 

Input:
  - manual_labels_noise.csv (from step3)
  - Pseudo-labels from step3.5 (pseudo_labels/)
  - Original frames and bounding box text files in step1_extract/

Output:
  - step4_dataset/
    ├── images/
    │   ├── train/
    │   └── val/
    ├── labels/
    │   ├── train/
    │   └── val/
    └── data.yaml
"""

import os
import sys
import shutil
import yaml
import pandas as pd
import random
from pathlib import Path
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

def load_config():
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

config = load_config()
BASE_OUTPUT_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, config["paths"]["base_output_dir"]))
FRAMES_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, config["paths"]["step1_extract_dir"]))

# ==============================================================================
# 1. CONFIGURABLE VARIABLES
# ==============================================================================
# Define the 3 input directories containing your YOLO .txt labels (and images).
# The script has built-in fallbacks to extract from the original pipeline's 
# native structure if these specific directories are empty/missing.

STEP3_LABELING_DIR = os.path.join(BASE_OUTPUT_DIR, "step3_labeling_dir")
STEP3_5_PSEUDOLABELING_DIR = os.path.join(BASE_OUTPUT_DIR, "pseudo_labels")
STEP3_6_MANUAL_LABELING_DIR = os.path.join(BASE_OUTPUT_DIR, "step3_6_manual_labeling_dir")

OUTPUT_BASE_DIR = os.path.join(BASE_OUTPUT_DIR, "step4_dataset")

SAMPLE_SIZE = 8000
TRAIN_SPLIT_RATIO = 0.8
RANDOM_SEED = 42

TARGET_CLASSES = ["cedera"]
# ==============================================================================

def get_image_path(txt_path, search_dirs):
    """Find the corresponding image for a given .txt label."""
    base_name = txt_path.stem
    valid_exts = ['.jpg', '.jpeg', '.png']
    
    # 1. Search in the same directory as the txt file
    for ext in valid_exts:
        img_path = txt_path.with_suffix(ext)
        if img_path.exists():
            return img_path
            
    # 2. Search in fallback directories (e.g. FRAMES_DIR)
    for search_dir in search_dirs:
        for ext in valid_exts:
            img_path = Path(search_dir) / (base_name + ext)
            if img_path.exists():
                return img_path
                
    return None

def get_pairs_from_dir(directory):
    """Get all valid txt and image pairs from a directory."""
    pairs = []
    dir_path = Path(directory)
    if not dir_path.exists():
        return pairs
        
    for txt_path in dir_path.rglob("*.txt"):
        if txt_path.name == "classes.txt" or txt_path.name.startswith("temp"):
            continue
            
        img_path = get_image_path(txt_path, [FRAMES_DIR])
        if img_path:
            pairs.append({'txt': str(txt_path), 'img': str(img_path)})
    return pairs

def get_step3_from_native():
    """Fallback: extract Step 3 manual labels directly from the pipeline's CSV output."""
    pairs = []
    csv_path = os.path.join(BASE_OUTPUT_DIR, "manual_labels_noise.csv")
    if not os.path.exists(csv_path):
        return pairs
        
    df = pd.read_csv(csv_path)
    df_labeled = df[df["label"].isin(TARGET_CLASSES)]
    class_map = {name: idx for idx, name in enumerate(TARGET_CLASSES)}
    
    fallback_dir = Path(BASE_OUTPUT_DIR) / "step3_labeling_dir_fallback"
    fallback_dir.mkdir(parents=True, exist_ok=True)
    
    for _, row in df_labeled.iterrows():
        frame_name = row["frame"]
        label_name = row["label"]
        class_id = class_map[label_name]
        
        img_path = Path(FRAMES_DIR) / frame_name
        if not img_path.exists():
            continue
            
        txt_name = os.path.splitext(frame_name)[0] + ".txt"
        src_txt = Path(FRAMES_DIR) / txt_name
        dst_txt = fallback_dir / txt_name
        
        # If user provided a bbox in step1, use it. Else create a full-frame bbox.
        if src_txt.exists():
            shutil.copy2(src_txt, dst_txt)
        else:
            with open(dst_txt, "w") as f:
                f.write(f"{class_id} 0.5 0.5 1.0 1.0\n")
                
        pairs.append({'txt': str(dst_txt), 'img': str(img_path)})    
    return pairs

def copy_files(pairs, split_name):
    """Copy images and labels to the respective split directories."""
    img_dir = Path(OUTPUT_BASE_DIR) / "images" / split_name
    lbl_dir = Path(OUTPUT_BASE_DIR) / "labels" / split_name
    
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    
    for p in tqdm(pairs, desc=f"Copying {split_name} data"):
        shutil.copy2(p['img'], img_dir / Path(p['img']).name)
        shutil.copy2(p['txt'], lbl_dir / Path(p['txt']).name)

def main():
    print("="*60)
    print("🚀 Starting Step 4: Final YOLOv8 Dataset Creation")
    print("   (Sequential Split to Prevent Data Leakage)")
    print("="*60)
    
    # ---------------------------------------------------------
    # 2. Data Sampling & Merging
    # ---------------------------------------------------------
    
    # --- A) Step 3: Pure Ground Truth ---
    step3_pairs = get_pairs_from_dir(STEP3_LABELING_DIR)
    if not step3_pairs:
        print(f" [INFO] '{Path(STEP3_LABELING_DIR).name}' empty. Falling back to pipeline's native manual_labels_noise.csv...")
        step3_pairs = get_step3_from_native()
        
    # --- B) Step 3.6: Yellow Zone Manual Labels ---
    step3_6_pairs = get_pairs_from_dir(STEP3_6_MANUAL_LABELING_DIR)

    # --- C) Step 3.5: Green Zone Pseudolabels (Downsampled) ---
    step3_5_pairs = get_pairs_from_dir(STEP3_5_PSEUDOLABELING_DIR)
    
    if not step3_5_pairs:
        print(f" [INFO] '{Path(STEP3_5_PSEUDOLABELING_DIR).name}' empty. No Green Zone pseudo-labels found.")
        
    # Sample step3_5
    if len(step3_5_pairs) > SAMPLE_SIZE:
        random.seed(RANDOM_SEED)
        step3_5_sampled = random.sample(step3_5_pairs, SAMPLE_SIZE)
    else:
        step3_5_sampled = step3_5_pairs
        
    # Merge and Deduplicate (Priority: Step 3 > Step 3.6 > Step 3.5)
    unique_pairs = {}
    
    # Lowest Priority: Step 3.5
    for p in step3_5_sampled:
        unique_pairs[Path(p['img']).name] = p
        
    # Middle Priority: Step 3.6
    for p in step3_6_pairs:
        unique_pairs[Path(p['img']).name] = p
        
    # Highest Priority: Step 3 Pure Ground Truth
    for p in step3_pairs:
        unique_pairs[Path(p['img']).name] = p
        
    merged_pairs = list(unique_pairs.values())
    if not merged_pairs:
        print("\n ❌ ERROR: No dataset items found. Please check your directories.")
        sys.exit(1)
        
    print(f"\n [INFO] Total merged & deduplicated dataset size: {len(merged_pairs)} images.")

    # ---------------------------------------------------------
    # 3. Sequential Split (Crucial!)
    # ---------------------------------------------------------
    # Sort alphanumerically to maintain video frame sequence. NO random shuffling!
    merged_pairs.sort(key=lambda x: Path(x['img']).name)
    
    split_index = int(len(merged_pairs) * TRAIN_SPLIT_RATIO)
    train_pairs = merged_pairs[:split_index]
    val_pairs = merged_pairs[split_index:]
    
    print(f"\n [INFO] Sequential Split Applied (80/20):")
    print(f"        Train: {len(train_pairs)} | Validation: {len(val_pairs)}")

    # ---------------------------------------------------------
    # 4. Output Generation
    # ---------------------------------------------------------
    print(f"\n [INFO] Generating YOLO dataset at '{OUTPUT_BASE_DIR}'...")
    
    # Clear output directory if exists
    if os.path.exists(OUTPUT_BASE_DIR):
        shutil.rmtree(OUTPUT_BASE_DIR)
    
    copy_files(train_pairs, 'train')
    copy_files(val_pairs, 'val')

    # Create data.yaml
    yaml_path = Path(OUTPUT_BASE_DIR) / "data.yaml"
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(OUTPUT_BASE_DIR)}\n")
        f.write(f"train: images/train\n")
        f.write(f"val: images/val\n")
        f.write(f"nc: {len(TARGET_CLASSES)}\n")
        f.write(f"names: {TARGET_CLASSES}\n")

    # ---------------------------------------------------------
    # Final Summary
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print("✅ YOLOv8 DATASET PREPARATION COMPLETE ")
    print("="*60)
    print(" 📊 Source Breakdown:")
    print(f"   - Step 3 (Initial Manual)      : {len(step3_pairs)}")
    print(f"   - Step 3.5 (Green Zone Sample) : {len(step3_5_sampled)}")
    print(f"   - Step 3.6 (Yellow Zone Manual): {len(step3_6_pairs)}")
    print("-" * 60)
    print(" 📂 Output Configuration:")
    print(f"   - Split Type : Sequential (No Shuffle)")
    print(f"   - Train set  : {len(train_pairs)} images")
    print(f"   - Val set    : {len(val_pairs)} images")
    print(f"   - Config file: {yaml_path}")
    print("="*60)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ ERROR: {e}", file=sys.stderr)
        sys.exit(1)