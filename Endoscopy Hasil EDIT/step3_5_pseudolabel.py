import os
import sys
import yaml
import shutil
import pandas as pd
from tqdm import tqdm
import gc
from pathlib import Path
from ultralytics import YOLO
import torch

# Fix for PyTorch CUDA OOM (Out Of Memory) Fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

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

def path_generator(paths):
    """Generator to yield paths one by one to save memory."""
    for p in paths:
        yield p

def main():
    print(" Starting Step 3.5: Active Learning & Pseudo-Labeling Pipeline")
    config_path = os.path.join(SCRIPT_DIR, "config.yaml")
    config = load_config(config_path)
    
    # 1. Setup Paths
    base_output_dir = os.path.abspath(os.path.join(PROJECT_ROOT, config["paths"]["base_output_dir"]))
    frames_dir = os.path.abspath(os.path.join(PROJECT_ROOT, config["paths"]["step1_extract_dir"]))
    manual_labels_csv = os.path.join(base_output_dir, "manual_labels_noise.csv")
    
    if not os.path.exists(manual_labels_csv):
        print(f" Error: {manual_labels_csv} not found. Please label some images in Step 3 first.")
        sys.exit(1)
        
    df_manual = pd.read_csv(manual_labels_csv)
    
    # Classes of interest
    target_classes = ["cedera"]
    class_map = {name: idx for idx, name in enumerate(target_classes)}
    
    # Filter dataset
    df_labeled = df_manual[df_manual["label"].isin(target_classes)]
    if len(df_labeled) == 0:
        print(" Error: No 'cedera' labels found in the manual dataset.")
        sys.exit(1)
        
    print(f" Found {len(df_labeled)} manually labeled images for {target_classes}")

    # 2. Prepare YOLO Training Directory
    yolo_base = os.path.join(base_output_dir, "yolo_dataset")
    
    print(" Cleaning up old training data...")
    if os.path.exists(yolo_base):
        shutil.rmtree(yolo_base)
        
    os.makedirs(os.path.join(yolo_base, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(yolo_base, "labels", "train"), exist_ok=True)
    
    print(" Formatting data for YOLOv8...")
    labeled_frames = set()
    for _, row in df_labeled.iterrows():
        frame_name = row["frame"]
        label_name = row["label"]
        labeled_frames.add(frame_name)
        
        src_img = os.path.join(frames_dir, frame_name)
        if not os.path.exists(src_img):
            continue
            
        dst_img = os.path.join(yolo_base, "images", "train", frame_name)
        shutil.copy2(src_img, dst_img)
        
        # Check if the user already provided bounding boxes (e.g. frame1.txt)
        txt_name = os.path.splitext(frame_name)[0] + ".txt"
        src_txt = os.path.join(frames_dir, txt_name)
        dst_txt = os.path.join(yolo_base, "labels", "train", txt_name)
        
        class_id = class_map[label_name]
        
        if os.path.exists(src_txt):
            # User already has bbox labels
            shutil.copy2(src_txt, dst_txt)
        else:
            # Fallback: Generate a full-frame bounding box if no bbox is provided
            with open(dst_txt, "w") as f:
                f.write(f"{class_id} 0.5 0.5 1.0 1.0\n")

    # 3. Create YOLO data.yaml
    yaml_path = os.path.join(yolo_base, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"train: {os.path.abspath(os.path.join(yolo_base, 'images', 'train'))}\n")
        f.write(f"val: {os.path.abspath(os.path.join(yolo_base, 'images', 'train'))}\n") # Using train as val for simplicity
        f.write(f"nc: {len(target_classes)}\n")
        f.write(f"names: {target_classes}\n")

    # Determine device: Force GPU if available, fallback to CPU only if driver is missing
    device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print(" WARNING: CUDA is not available. PyTorch cannot detect your GPU. Defaulting to CPU.")
    else:
        print(f" GPU Detected! Forcing device={device} for blazing fast training and inference.")

    # 4. Train YOLOv8-nano (Faster for intermediate Active Learning)
    print(" Initializing YOLOv8-nano for Transfer Learning...")
    model = YOLO("yolov8n.pt")
    
    print(" Starting fast training with optimized dataloader...")
    model.train(
        data=yaml_path,
        epochs=50,       # Rapid Active Learning cycles
        patience=10,     # Stop early if no improvement
        imgsz=320,       # Reduced from 640. Speeds up training by ~4x
        batch=16,        # Increased batch size (fits easily in 8GB VRAM with imgsz=320)
        workers=0,       # Must remain 0 on Windows
        cache=True,      # MAGIC BULLET: Loads all ~100-300 images into RAM. Bypasses disk I/O!
        amp=True,        # Enable Mixed Precision
        project=os.path.join(base_output_dir, "step3_5_training"),
        name="yolo_finetune",
        exist_ok=True,
        device=device,
        # Simplified Augmentations to prevent severe CPU bottleneck on Windows with workers=0
        mosaic=0.0,      # Disabled mosaic (massive CPU bottleneck)
        mixup=0.0,       # Disabled mixup (massive CPU bottleneck)
        degrees=10.0,
        flipud=0.5,
        fliplr=0.5,
    )

    # 5. Confidence-based Active Learning Filter
    print("\n Running Inference & Pseudo-labeling on Unlabeled Images (Active Learning)...")
    
    # --- ACTIVE LEARNING DIRECTORIES ---
    # Auto-dataset (Green Zone) - Fixed to output to 'pseudo_labels' so Step 4 can find it!
    pseudo_labels_dir = os.path.join(base_output_dir, "pseudo_labels")
    os.makedirs(pseudo_labels_dir, exist_ok=True)
    
    # Manual Review (Yellow Zone)
    review_manual_dir = os.path.join(base_output_dir, "review_manual_dir")
    os.makedirs(review_manual_dir, exist_ok=True)
    # --------------------------------
    
    # All images in frames_dir that are NOT in df_manual
    all_frames = [f for f in os.listdir(frames_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    unlabeled_frames = [f for f in all_frames if f not in labeled_frames]
    
    print(f" Found {len(unlabeled_frames)} unlabeled images to process.")
    
    unlabeled_paths = [os.path.join(frames_dir, f) for f in unlabeled_frames]
    
    green_zone_count = 0
    needs_review = 0
    discarded_noise = 0
    
    # Free memory before inference to prevent CUDA OOM after training
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    print("\n Loading the best trained model for inference...")
    best_model_path = os.path.join(base_output_dir, "step3_5_training", "yolo_finetune", "weights", "best.pt")
    if os.path.exists(best_model_path):
        model = YOLO(best_model_path)
    else:
        print(" WARNING: best.pt not found. Fallback to base model.")
        model = YOLO("yolov8n.pt")

    # Process in chunks to prevent memory overload when passing 60k paths to predict
    batch_size = 16
    
    with tqdm(total=len(unlabeled_paths), desc="Filtering 60k Frames") as pbar:
        for i in range(0, len(unlabeled_paths), batch_size):
            batch_paths = unlabeled_paths[i:i + batch_size]
            
            results = model.predict(
                source=batch_paths,
                conf=0.25,
                stream=False,
                device=device,
                verbose=False,
                half=True
            )
            
            for result, full_src_path in zip(results, batch_paths):
                frame_name = os.path.basename(full_src_path)
                
                has_yellow = False
                valid_boxes = []
                
                for box in result.boxes:
                    conf = box.conf[0].item()
                    # Yellow Zone check (0.25 - 0.75)
                    if 0.25 <= conf <= 0.75:
                        has_yellow = True
                        break  # One yellow box is enough to redirect the entire image
                    elif conf > 0.75:
                        # Green Zone box
                        cls_id = int(box.cls[0].item())
                        x_c, y_c, w, h = box.xywhn[0].tolist()
                        valid_boxes.append(f"{cls_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")
                
                if has_yellow:
                    # Yellow Zone: Move/copy image to manual review dir, DO NOT generate labels
                    shutil.copy2(full_src_path, os.path.join(review_manual_dir, frame_name))
                    needs_review += 1
                elif len(valid_boxes) > 0:
                    # Green Zone: All valid boxes (>=0.25) are high confidence (>0.75)
                    
                    txt_name = os.path.splitext(frame_name)[0] + ".txt"
                    dst_txt = os.path.join(pseudo_labels_dir, txt_name)
                    with open(dst_txt, "w") as f_lbl:
                        f_lbl.write("\n".join(valid_boxes) + "\n")
                    
                    green_zone_count += 1
                else:
                    # No boxes >= 0.25 (Only Red Zone noise) -> Discard Frame
                    discarded_noise += 1
            
            pbar.update(len(batch_paths))

    print("\n Active Learning Pipeline Complete!")
    print(" Summary of Filters:")
    print(f"   🟢 Auto-labeled (Green Zone) : {green_zone_count} images (Labels saved to {pseudo_labels_dir})")
    print(f"   🟡 Manual Review (Yellow Zone): {needs_review} images (Moved to {review_manual_dir})")
    print(f"   🔴 Discarded (Red Zone / No Detections) : {discarded_noise} images")

if __name__ == "__main__":
    main()