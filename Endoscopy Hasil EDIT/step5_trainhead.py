import os
import sys
import yaml
from ultralytics import YOLO
import torch

# Fix for PyTorch CUDA OOM (Out Of Memory) Fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"  # DISABLED: This causes severe slowdowns. Only use for debugging.

torch.backends.cudnn.benchmark = False    # Disable cuDNN benchmark which can pick buggy algorithms
torch.backends.cudnn.deterministic = True # Force deterministic algorithms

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
    print(" Starting Step 5: Train Main YOLO Model")
    config = load_config()
    
    # 1. Setup Paths
    base_output_dir = os.path.abspath(os.path.join(PROJECT_ROOT, config["paths"]["base_output_dir"]))
    dataset_dir = os.path.join(base_output_dir, "step4_dataset")
    data_yaml = os.path.join(dataset_dir, "data.yaml")
    
    if not os.path.exists(data_yaml):
        print(f" Error: {data_yaml} not found. Please run Step 4 first.")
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

    # Output directory for step 5
    step5_output_dir = os.path.join(base_output_dir, "step5_training")
    os.makedirs(step5_output_dir, exist_ok=True)
    
    # Determine device
    device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print(" WARNING: CUDA is not available. Defaulting to CPU.")
    else:
        print(f" GPU Detected! Forcing device={device}.")

    # Load a pre-trained YOLOv8 model
    print(" Initializing YOLOv8 model for final training...")
    model = YOLO("yolov8n.pt") 
    
    # Train the model
    print(f" Starting training using dataset: {data_yaml}")
    # Using optimized parameters for a massive 67k dataset to speed up training
    results = model.train(
        data=data_yaml,
        epochs=30,             # Reduced from 100. With 67,000 images, 30 epochs is plenty of learning.
        imgsz=320,             # Halved resolution. This will speed up training by roughly 4x!
        batch=8,               # Decreased batch size to 8 to be extremely safe with VRAM
        workers=0,             # Reverted to 0. Windows multiprocessing with CUDA can cause illegal instruction errors.
        project=step5_output_dir,
        name="yolo_final_model",
        exist_ok=True,
        device=device,
        amp=False,             # Disable AMP (Mixed Precision) to prevent illegal instruction errors
        patience=10,           # Stop early if no improvement for 10 epochs
        # Simplified augmentations to reduce the severe CPU bottleneck on Windows
        mosaic=0.5,            # Reduced complex mosaic stitching
        mixup=0.0,             # Disabled Mixup (it takes a lot of CPU power to calculate)
        degrees=5.0,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4
    )
    
    print("\n STEP 5 SELESAI!")
    print(f"Final model saved in: {os.path.join(step5_output_dir, 'yolo_final_model', 'weights', 'best.pt')}")
    print("You can use this 'best.pt' file for inference or evaluation in the next steps.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n ERROR: {e}", file=sys.stderr)
        sys.exit(1)