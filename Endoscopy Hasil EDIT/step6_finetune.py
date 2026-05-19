import os
import sys
import yaml
from ultralytics import YOLO
import torch

# os.environ["CUDA_LAUNCH_BLOCKING"] = "1" # DISABLED: This causes severe slowdowns. Only use for debugging.
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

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
    print(" Starting Step 6: Fine-tuning YOLOv8 Model")
    config = load_config()
    
    # 1. Setup Paths
    base_output_dir = os.path.abspath(os.path.join(PROJECT_ROOT, config["paths"]["base_output_dir"]))
    dataset_dir = os.path.join(base_output_dir, "step4_dataset")
    data_yaml = os.path.join(dataset_dir, "data.yaml")
    
    step5_output_dir = os.path.join(base_output_dir, "step5_training")
    best_model_path = os.path.join(step5_output_dir, 'yolo_final_model', 'weights', 'best.pt')
    
    if not os.path.exists(data_yaml):
        print(f" Error: {data_yaml} not found. Please run Step 4 first.")
        sys.exit(1)
        
    if not os.path.exists(best_model_path):
        print(f" Error: {best_model_path} not found. Please complete Step 5 training first.")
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

    # Output directory for step 6
    step6_output_dir = os.path.join(base_output_dir, "step6_finetune")
    os.makedirs(step6_output_dir, exist_ok=True)
    
    # Determine device
    device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print(" WARNING: CUDA is not available. Defaulting to CPU.")
    else:
        print(f" GPU Detected! Forcing device={device}.")

    # Load the best model from Step 5
    print(f" Loading best model from Step 5: {best_model_path}")
    model = YOLO(best_model_path) 
    
    # Fine-Tune the model
    print(f" Starting Fine-Tuning Phase 2...")
    
    # Fine-tuning typically uses lower learning rates and turns off severe augmentations (like Mosaic)
    # to let the model settle on realistic bounding box coordinates.
    results = model.train(
        data=data_yaml,
        epochs=20,             # Reduced to 20 to speed up the fine-tuning phase
        imgsz=640,             # Fine-tune on higher resolution
        batch=8,               # Adjusted to a safer value for 640px images on consumer GPUs
        workers=0,             # CRITICAL: Must be 0 for stability on Windows
        project=step6_output_dir,
        name="yolo_finetuned_model",
        exist_ok=True,
        device=device,
        amp=False,             # DISABLED: Kept consistent with Step 5 for max stability
        patience=15,
        
        # --- Fine Tuning Hyperparameters ---
        lr0=0.0001,            # Start with a very small learning rate
        lrf=0.01,              # Final learning rate
        mosaic=0.0,            # Turn off mosaic to let it train on real un-merged images
        mixup=0.0,             # Turn off mixup
        close_mosaic=0         # Disable YOLO's auto close mosaic because we are turning it off entirely
    )
    
    print("\n STEP 6 SELESAI!")
    final_best_pt = os.path.join(step6_output_dir, 'yolo_finetuned_model', 'weights', 'best.pt')
    print(f"Fine-tuned model saved in: {final_best_pt}")
    print("You can now evaluate this absolute best model in Step 7.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n ERROR: {e}", file=sys.stderr)
        sys.exit(1)