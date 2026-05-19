import os
import shutil
import cv2
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import pandas as pd
from pathlib import Path
import yaml

# --- CONFIGURABLE DIRECTORIES ---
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

# Target directories dynamically loaded from config.yaml
MANUAL_CSV = os.path.abspath(os.path.join(PROJECT_ROOT, config["paths"]["manual_noise_labels_csv"]))
FRAMES_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, config["paths"]["step1_extract_dir"]))

# Directories for Step 3.5 (Yellow Zone)
REVIEW_DIR = os.path.join(BASE_OUTPUT_DIR, "review_manual_dir")
MANUAL_YELLOW_DIR = os.path.join(BASE_OUTPUT_DIR, "step3_6_manual_labeling_dir")

# Directories for Step 3 (Initial Manual Bounding Boxes)
OUT_STEP3_DIR = os.path.join(BASE_OUTPUT_DIR, "step3_labeling_dir")

CLASSES = ["cedera"]
CLASS_COLORS = {0: "red"}

class ManualLabelingGUI:
    def __init__(self, master):
        self.master = master
        self.master.title("Universal Bounding Box Labeling GUI")
        self.master.geometry("1200x1000")
        try:
            self.master.state('zoomed')
        except tk.TclError:
            pass
        
        self.mode = None
        self.image_data = []
        self.current_index = 0
        self.active_class = 0
        self.boxes = []
        self.start_x = None
        self.start_y = None
        self.rect_id = None
        
        self.show_menu()

    def clear_window(self):
        for widget in self.master.winfo_children():
            widget.destroy()

    def show_menu(self):
        self.clear_window()
        self.master.title("Main Menu - Bounding Box GUI")
        
        # --- Kalkulasi Statistik ---
        step3_total = 0
        step3_done = 0
        if os.path.exists(MANUAL_CSV):
            df = pd.read_csv(MANUAL_CSV)
            cedera_frames = df[df["label"] == "cedera"]["frame"].tolist()
            step3_total = len(cedera_frames)
            os.makedirs(OUT_STEP3_DIR, exist_ok=True)
            step3_done = sum(1 for f in cedera_frames if os.path.exists(os.path.join(OUT_STEP3_DIR, os.path.splitext(f)[0] + ".txt")))
            
        yellow_total = 0
        if os.path.exists(REVIEW_DIR):
            yellow_total = len([f for f in os.listdir(REVIEW_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

        # --- Menu UI ---
        tk.Label(self.master, text="Pilih Mode Pelabelan Bounding Box", font=("Arial", 20, "bold")).pack(pady=40)
        
        btn_frame = tk.Frame(self.master)
        btn_frame.pack(pady=20)
        
        # Mode 1: Step 3 Manual
        tk.Button(btn_frame, text=f"📦 MODE 1: Anotasi Label Step 3\n(Progress: {step3_done} / {step3_total} Selesai)", 
                  font=("Arial", 14, "bold"), bg="#cce5ff", width=45, height=3, 
                  command=self.start_step3_mode).pack(pady=15)
                  
        # Mode 2: Yellow Zone
        tk.Button(btn_frame, text=f"🟡 MODE 2: Review Yellow Zone (Step 3.5)\n(Sisa antrean: {yellow_total} Gambar)", 
                  font=("Arial", 14, "bold"), bg="#fff3cd", width=45, height=3, 
                  command=self.start_yellow_mode).pack(pady=15)

    def start_step3_mode(self):
        self.mode = "step3"
        self.image_data = []
        if not os.path.exists(MANUAL_CSV):
            messagebox.showerror("Error", f"File tidak ditemukan: {MANUAL_CSV}")
            return
            
        df = pd.read_csv(MANUAL_CSV)
        cedera_frames = df[df["label"] == "cedera"]["frame"].tolist()
        
        os.makedirs(OUT_STEP3_DIR, exist_ok=True)
        for f in cedera_frames:
            self.image_data.append({
                "filename": f,
                "source_path": os.path.join(FRAMES_DIR, f),
                "out_txt_path": os.path.join(OUT_STEP3_DIR, os.path.splitext(f)[0] + ".txt")
            })
            
        if not self.image_data:
            messagebox.showinfo("Info", "Tidak ada gambar dengan label 'cedera' di Step 3.")
            return
            
        # Langsung lompat ke gambar pertama yang belum ada bounding box-nya
        self.current_index = 0
        for i, data in enumerate(self.image_data):
            if not os.path.exists(data["out_txt_path"]):
                self.current_index = i
                break
                
        self.master.title("📦 Mode 1: Manual Step 3 Labeling")
        self.setup_ui()
        self.load_image()

    def start_yellow_mode(self):
        self.mode = "yellow"
        self.image_data = []
        
        os.makedirs(REVIEW_DIR, exist_ok=True)
        os.makedirs(MANUAL_YELLOW_DIR, exist_ok=True)
        
        yellow_frames = [f for f in os.listdir(REVIEW_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        for f in yellow_frames:
            self.image_data.append({
                "filename": f,
                "source_path": os.path.join(REVIEW_DIR, f),
                "out_txt_path": os.path.join(MANUAL_YELLOW_DIR, os.path.splitext(f)[0] + ".txt")
            })
            
        if not self.image_data:
            messagebox.showinfo("Info", "Antrean Yellow Zone kosong! Anda sudah menyelesaikannya.")
            return
            
        self.current_index = 0
        self.master.title("🟡 Mode 2: Yellow Zone Review")
        self.setup_ui()
        self.load_image()

    def setup_ui(self):
        self.clear_window()
        control_frame = tk.Frame(self.master, padx=10, pady=10)
        control_frame.pack(fill=tk.X)
        
        btn_back = tk.Button(control_frame, text="⬅ Menu", font=("Arial", 10, "bold"), command=self.show_menu)
        btn_back.pack(side=tk.LEFT, padx=10)
        
        self.info_label = tk.Label(control_frame, text="", font=("Arial", 12, "bold"))
        self.info_label.pack(side=tk.LEFT)
        
        self.class_label = tk.Label(control_frame, text=f"Active Class: {CLASSES[self.active_class]}", font=("Arial", 12), fg=CLASS_COLORS[self.active_class])
        self.class_label.pack(side=tk.LEFT, padx=30)
        
        btn_prev = tk.Button(control_frame, text="Prev Image (B / \u2190)", font=("Arial", 10), command=self.undo_previous_image)
        btn_prev.pack(side=tk.LEFT, padx=5)
        
        btn_next = tk.Button(control_frame, text="Save & Next (N / Enter)", bg="green", fg="white", font=("Arial", 11, "bold"), command=self.save_and_next)
        btn_next.pack(side=tk.RIGHT, padx=5)
        
        btn_undo = tk.Button(control_frame, text="Undo Box (Z)", font=("Arial", 10), command=self.undo_last)
        btn_undo.pack(side=tk.RIGHT, padx=5)
        
        btn_discard = tk.Button(control_frame, text="Bukan Cedera (X)", bg="red", fg="white", font=("Arial", 11, "bold"), command=self.discard_image)
        btn_discard.pack(side=tk.RIGHT, padx=5)
        
        self.canvas = tk.Canvas(self.master, cursor="cross")
        self.canvas.pack(expand=True)
        
        # Mouse bindings
        self.canvas.bind("<ButtonPress-1>", self.on_button_press)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_button_release)
        
        # Keyboard bindings
        self.master.bind('0', lambda e: self.set_class(0))
        self.master.bind('n', lambda e: self.save_and_next())
        self.master.bind('<Return>', lambda e: self.save_and_next())
        self.master.bind('z', lambda e: self.undo_last())
        self.master.bind('x', lambda e: self.discard_image())
        self.master.bind('<Delete>', lambda e: self.discard_image())
        self.master.bind('b', lambda e: self.undo_previous_image())
        self.master.bind('<Left>', lambda e: self.undo_previous_image())

    def load_image(self):
        if self.current_index >= len(self.image_data):
            messagebox.showinfo("Done", "Semua gambar dalam daftar ini telah diproses!")
            self.show_menu()
            return
            
        self.boxes.clear()
        current_data = self.image_data[self.current_index]
        
        self.info_label.config(text=f"Image {self.current_index + 1} / {len(self.image_data)} | {current_data['filename']}")
        
        img = cv2.imread(current_data["source_path"])
        if img is None:
            print(f"Error loading {current_data['source_path']}. Skipping.")
            self.current_index += 1
            self.load_image()
            return
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.orig_h, self.orig_w = img.shape[:2]
        
        # Resize to max height of 1000px for a larger view
        max_size = 1000.0
        scale = min(max_size / self.orig_w, max_size / self.orig_h)
        
        self.canvas_w = int(self.orig_w * scale)
        self.canvas_h = int(self.orig_h * scale)
        
        img_resized = cv2.resize(img, (self.canvas_w, self.canvas_h))
        self.tk_img = ImageTk.PhotoImage(image=Image.fromarray(img_resized))
        
        self.canvas.config(width=self.canvas_w, height=self.canvas_h)
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)

    def set_class(self, cls_id):
        if cls_id < len(CLASSES):
            self.active_class = cls_id
            self.class_label.config(text=f"Active Class: {CLASSES[self.active_class]}", fg=CLASS_COLORS[self.active_class])

    def on_button_press(self, event):
        self.start_x = event.x
        self.start_y = event.y
        color = CLASS_COLORS[self.active_class]
        self.rect_id = self.canvas.create_rectangle(self.start_x, self.start_y, self.start_x, self.start_y, outline=color, width=3)

    def on_mouse_drag(self, event):
        if self.rect_id:
            self.canvas.coords(self.rect_id, self.start_x, self.start_y, event.x, event.y)

    def on_button_release(self, event):
        if self.rect_id is None:
            return
            
        end_x, end_y = event.x, event.y
        
        if abs(end_x - self.start_x) < 5 or abs(end_y - self.start_y) < 5:
            self.canvas.delete(self.rect_id)
            self.rect_id = None
            return

        x_center = ((self.start_x + end_x) / 2.0) / self.canvas_w
        y_center = ((self.start_y + end_y) / 2.0) / self.canvas_h
        width = abs(end_x - self.start_x) / self.canvas_w
        height = abs(end_y - self.start_y) / self.canvas_h
        
        x_center, y_center = max(0.0, min(1.0, x_center)), max(0.0, min(1.0, y_center))
        width, height = max(0.0, min(1.0, width)), max(0.0, min(1.0, height))
        
        color = CLASS_COLORS[self.active_class]
        text_id = self.canvas.create_text(min(self.start_x, end_x), min(self.start_y, end_y) - 10, 
                                          text=CLASSES[self.active_class], fill=color, anchor="w", font=("Arial", 10, "bold"))
        
        self.boxes.append({
            "class_id": self.active_class,
            "x_center": x_center, "y_center": y_center,
            "width": width, "height": height,
            "rect_id": self.rect_id,
            "text_id": text_id
        })
        self.rect_id = None

    def undo_last(self):
        if self.boxes:
            last_box = self.boxes.pop()
            self.canvas.delete(last_box["rect_id"])
            self.canvas.delete(last_box["text_id"])

    def save_and_next(self):
        current_data = self.image_data[self.current_index]
        
        os.makedirs(os.path.dirname(current_data["out_txt_path"]), exist_ok=True)
        
        if not self.boxes:
            if not messagebox.askyesno("No Boxes", "Tidak ada kotak yang digambar. Simpan sebagai gambar background/kosong?"):
                return
            # Simpan file txt kosong (Background)
            open(current_data["out_txt_path"], 'w').close()
        else:
            with open(current_data["out_txt_path"], 'w') as f:
                for b in self.boxes:
                    f.write(f"{b['class_id']} {b['x_center']:.6f} {b['y_center']:.6f} {b['width']:.6f} {b['height']:.6f}\n")

        # Jika di mode Yellow, kita hapus gambarnya dari antrean review
        if self.mode == "yellow" and os.path.exists(current_data["source_path"]):
            os.remove(current_data["source_path"])
            
        self.current_index += 1
        self.load_image()
        
    def discard_image(self):
        current_data = self.image_data[self.current_index]
        
        if self.mode == "yellow" and os.path.exists(current_data["source_path"]):
            os.remove(current_data["source_path"])
        elif self.mode == "step3":
            # Buat file kosong agar YOLO menganggapnya sebagai Background
            open(current_data["out_txt_path"], 'w').close()
            
        self.current_index += 1
        self.load_image()
        
    def undo_previous_image(self):
        if self.current_index > 0:
            self.current_index -= 1
            current_data = self.image_data[self.current_index]
            
            # Pulihkan gambar ke Yellow Zone jika terhapus
            if self.mode == "yellow" and not os.path.exists(current_data["source_path"]):
                orig_path = os.path.join(FRAMES_DIR, current_data["filename"])
                if os.path.exists(orig_path):
                    shutil.copy2(orig_path, current_data["source_path"])
            
            # Hapus file txt agar bisa digambar ulang
            if os.path.exists(current_data["out_txt_path"]):
                os.remove(current_data["out_txt_path"])
                
            self.load_image()
        else:
            messagebox.showinfo("Info", "Ini adalah gambar pertama, tidak bisa kembali lagi.")

if __name__ == "__main__":
    root = tk.Tk()
    app = ManualLabelingGUI(root)
    root.mainloop()