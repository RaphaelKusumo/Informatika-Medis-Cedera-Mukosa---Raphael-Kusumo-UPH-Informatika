import os
import sys
import yaml
from ultralytics import YOLO
import torch
import shutil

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

def main():
    print(" Starting Step 7: Comprehensive Model Evaluation")
    config = load_config()
    
    # 1. Setup Paths
    base_output_dir = os.path.abspath(os.path.join(PROJECT_ROOT, config["paths"]["base_output_dir"]))
    dataset_dir = os.path.join(base_output_dir, "step4_dataset")
    data_yaml = os.path.join(dataset_dir, "data.yaml")
    
    step6_output_dir = os.path.join(base_output_dir, "step6_finetune")
    # Grab the best model from Step 6 (Fine-Tuning)
    best_model_path = os.path.join(step6_output_dir, 'yolo_finetuned_model', 'weights', 'best.pt')
    
    if not os.path.exists(data_yaml):
        print(f" Error: {data_yaml} not found. Please run Step 4 first.")
        sys.exit(1)
        
    if not os.path.exists(best_model_path):
        print(f" Error: {best_model_path} not found. Please complete Step 6 fine-tuning first.")
        sys.exit(1)
        
    # --- FIX for copied datasets ---
    # Update the absolute path in data.yaml to match the current machine
    print(f" Checking and fixing absolute paths in {data_yaml}...")
    with open(data_yaml, 'r') as f:
        lines = f.readlines()
        
    with open(data_yaml, 'w') as f:
        for line in lines:
            if line.startswith('path:'):
                f.write(f"path: {os.path.abspath(dataset_dir)}\n")
            else:
                f.write(line)
    # -------------------------------

    # Output directory for step 7
    step7_output_dir = os.path.join(base_output_dir, "step7_evaluation")
    os.makedirs(step7_output_dir, exist_ok=True)
    
    # Determine device
    device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print(" WARNING: CUDA is not available. Defaulting to CPU.")
    else:
        print(f" GPU Detected! Forcing device={device}.")

    # Load the absolutely best, fine-tuned model
    print(f" Loading fine-tuned model from Step 6: {best_model_path}")
    model = YOLO(best_model_path) 
    
    # Evaluate the model on the Validation set
    print(f" Starting Evaluation on the Validation Dataset...")
    
    # YOLO's .val() automatically calculates mAP, Precision, Recall, and generates Confusion Matrices
    metrics = model.val(
        data=data_yaml,
        split='val',
        imgsz=640,
        batch=32,              # INCREASED: Evaluation uses very little VRAM, 32 is extremely safe
        workers=0,             # CRITICAL: Must be 0 for stability on Windows
        half=True,             # ENABLED: Use FP16 (half precision) for much faster inference
        device=device,
        project=step7_output_dir,
        name="yolo_evaluation_results",
        exist_ok=True,
        # Save confidence and bounding box predictions to a text file for deep analysis
        save_txt=True,
        save_conf=True,
        save_json=True 
    )
    
    eval_folder = os.path.join(step7_output_dir, 'yolo_evaluation_results')
    
    print("\n" + "="*60)
    print(" HASIL EVALUASI MODEL AKHIR (YOLOv8 Object Detection)")
    print("="*60)
    
    # YOLO Object Detection Metrics
    print(f"  mAP50 (Mean Average Precision @ 50% IoU) : {metrics.box.map50:.4f}")
    print(f"  mAP50-95 (Strict Average Precision)      : {metrics.box.map:.4f}")
    
    # Class-specific metrics
    for i, class_name in enumerate(model.names.values()):
        # metrics.box.maps contains precision metrics for each class
        print(f"\n  Class: {class_name.upper()}")
        # We index into the class metrics using the index i
        if len(metrics.box.ap_class_index) > 0 and i in metrics.box.ap_class_index:
            idx = list(metrics.box.ap_class_index).index(i)
            print(f"    mAP50      : {metrics.box.ap50[idx]:.4f}")
            print(f"    mAP50-95   : {metrics.box.ap[idx]:.4f}")
        else:
            print("    (No objects of this class found in the validation set)")

    print(f"\n STEP 7 SELESAI!")
    print(f"Comprehensive evaluation results (Graphs, Confusion Matrices, and Predictions) saved to:")
    print(f" -> {eval_folder}")
    print("Please check that folder to view visual performance charts!")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n ERROR: {e}", file=sys.stderr)
        sys.exit(1)