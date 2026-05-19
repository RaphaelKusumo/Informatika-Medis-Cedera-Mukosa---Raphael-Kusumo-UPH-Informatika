import os
import sys
import yaml
import cv2
from ultralytics import YOLO
import torch

# --- Constants ---
# Pengguna dapat mengubah ini
# <<< PENTING: Ganti dengan path video endoskopi DCR Anda (relatif terhadap root proyek)
# Contoh: "videos/input/subject1.mp4"
INPUT_VIDEO_PATH = r"C:\Users\renba\Downloads\Langsung hapus EL\Endoscopy\Endoscopy Hasil EDIT\Video Inferensi\subject3c.mp4"
CONF_THRESHOLD = 0.70

# --- Script Setup ---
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
    print(" Step 8: Inference on Video for Mucosal Injury")
    print("==================================================")
    
    config = load_config()
    
    # 1. Setup Paths
    base_output_dir = os.path.abspath(os.path.join(PROJECT_ROOT, config["paths"]["base_output_dir"]))
    
    # Path to the best model from Step 6 (Fine-Tuning)
    step6_output_dir = os.path.join(base_output_dir, "step6_finetune")
    model_path = os.path.join(step6_output_dir, 'yolo_finetuned_model', 'weights', 'best.pt')
    
    # Output directory for this script
    step8_output_dir = os.path.join(base_output_dir, "step8_inference")
    os.makedirs(step8_output_dir, exist_ok=True)
    
    # Construct output video path based on input video name
    input_video_filename = os.path.basename(INPUT_VIDEO_PATH)
    output_video_filename = f"{os.path.splitext(input_video_filename)[0]}_result.mp4"
    output_video_path = os.path.join(step8_output_dir, output_video_filename)

    # 2. Load Model
    if not os.path.exists(model_path):
        print(f"❌ Error: Model file not found at '{model_path}'.")
        print("   Please run Step 6 to fine-tune the model first.")
        sys.exit(1)
        
    print(f"▶ Loading model from: {model_path}")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"❌ Error loading YOLO model: {e}")
        sys.exit(1)

    # 3. Input Video
    if INPUT_VIDEO_PATH == "path/to/your/video.mp4":
        print(f"❌ Error: Please change the 'INPUT_VIDEO_PATH' variable inside the script.")
        sys.exit(1)

    input_video_abs_path = os.path.join(PROJECT_ROOT, INPUT_VIDEO_PATH)
    if not os.path.exists(input_video_abs_path):
        print(f"❌ Error: Input video not found at '{input_video_abs_path}'.")
        print(f"   Please make sure the 'INPUT_VIDEO_PATH' variable is correct.")
        sys.exit(1)

    cap = cv2.VideoCapture(input_video_abs_path)
    if not cap.isOpened():
        print(f"❌ Error: Could not open video file '{input_video_abs_path}'.")
        sys.exit(1)

    # 4. Setup Video Writer
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

    print("\n▶ Starting frame-by-frame processing...")
    print(f"  - Input Video: {input_video_abs_path}")
    print(f"  - Output Video: {output_video_path}")
    print("  - Press 'q' on the video window to stop.")
    print("  - Press 'p' or Space on the video window to pause/resume.")

    # 5. Process Frame-by-Frame
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(frame, conf=CONF_THRESHOLD, verbose=False)
            annotated_frame = results[0].plot()

            cv2.imshow('YOLO Inference - Cedera Mukosa', annotated_frame)
            video_writer.write(annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n'q' pressed. Stopping processing.")
                break
            elif key == ord('p') or key == ord(' '):
                print("\nVideo paused. Press 'p' or Space to resume, 'q' to stop.")
                stop_processing = False
                while True:
                    pause_key = cv2.waitKey(0) & 0xFF
                    if pause_key == ord('p') or pause_key == ord(' '):
                        print("Resuming video...")
                        break
                    elif pause_key == ord('q'):
                        print("\n'q' pressed. Stopping processing.")
                        stop_processing = True
                        break
                if stop_processing:
                    break
    finally:
        # 6. Cleanup
        print("\n▶ Processing finished. Releasing resources...")
        cap.release()
        video_writer.release()
        cv2.destroyAllWindows()
    
    print("\n✅ STEP 8 SELESAI!")
    print(f"   Video hasil deteksi telah disimpan di:\n   👉 {output_video_path}")
    print("==================================================")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ ERROR: {e}", file=sys.stderr)
        sys.exit(1)