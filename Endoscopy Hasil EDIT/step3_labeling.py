"""
Step 3: Fast Desktop Labeling (Tkinter GUI)

Features:
- Anti-Lag: Memuat gambar murni SATU-PERSATU ke memori
- Menggunakan hasil dari step2_cluster.py untuk memilih cluster terlebih dahulu.
- Interface GUI: Panel kiri untuk memilih cluster, panel kanan untuk melabeli gambar.
- Keyboard Input: 
    [1] Cedera Mukosa
    [0] Tidak Ada Cedera Mukosa (No)
    [S] Skip
    [Left] Back
    [Right] Next
- Auto-Next: Otomatis pindah ke cluster berikutnya jika satu cluster selesai.
- Auto-Save: Setiap label langsung disimpan ke CSV bersinergi dengan step selanjutnya.
"""

import os
import sys
import cv2
import re
import pandas as pd
import yaml
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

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

class Step3LabelingGUI:
    def __init__(self, master):
        self.master = master
        self.master.title("🩺 Step 3: Fast Cluster Labeling GUI")
        self.master.geometry("1200x800")
        try:
            self.master.state('zoomed')
        except tk.TclError:
            pass

        self.config_path = os.path.join(SCRIPT_DIR, "config.yaml")
        self.config = load_config(self.config_path)
        
        paths = self.config.get("paths", {})
        step3 = self.config.get("step3", {})
        
        self.frames_dir = os.path.abspath(os.path.join(PROJECT_ROOT, step3.get("frames_dir_subdir", paths.get("step1_extract_dir", ""))))
        self.labels_csv = os.path.abspath(os.path.join(PROJECT_ROOT, paths.get("labels_csv", "output/labels.csv")))
        self.manual_csv = os.path.abspath(os.path.join(PROJECT_ROOT, paths.get("manual_noise_labels_csv", "output/manual_labels_noise.csv")))
        
        if not os.path.exists(self.labels_csv):
            messagebox.showerror("Error", f"labels.csv tidak ditemukan:\n{self.labels_csv}\nJalankan Step 2 dulu.")
            self.master.destroy()
            return
            
        self.df_all = pd.read_csv(self.labels_csv)
        self.clusters = sorted(self.df_all['cluster'].unique())
        
        self.existing_labels = {}
        if os.path.exists(self.manual_csv):
            df_manual = pd.read_csv(self.manual_csv)
            for _, row in df_manual.iterrows():
                self.existing_labels[row["frame"]] = row["label"]
                
        self.current_cluster = None
        self.cluster_frames = []
        self.current_idx = 0
        
        self.setup_ui()
        self.populate_clusters()

    def setup_ui(self):
        # Left Panel for Clusters
        left_frame = tk.Frame(self.master, width=250, bg="#f0f0f0")
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        
        tk.Label(left_frame, text="Daftar Cluster", font=("Arial", 14, "bold"), bg="#f0f0f0").pack(pady=5)
        
        # Stats Label
        self.stats_label = tk.Label(left_frame, text="Menghitung statistik...", font=("Arial", 11), bg="#f0f0f0", justify=tk.LEFT)
        self.stats_label.pack(pady=5, anchor="w", padx=5)
        
        # Scrollable listbox for clusters
        self.cluster_listbox = tk.Listbox(left_frame, font=("Arial", 12), selectbackground="#007bff", selectforeground="white")
        self.cluster_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.cluster_listbox.bind("<<ListboxSelect>>", self.on_cluster_select)
        
        scrollbar = tk.Scrollbar(left_frame, orient="vertical", command=self.cluster_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.cluster_listbox.config(yscrollcommand=scrollbar.set)
        
        # Right Panel for Image and Controls
        right_frame = tk.Frame(self.master)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Top Info
        self.info_label = tk.Label(right_frame, text="Pilih cluster dari panel kiri untuk memulai.", font=("Arial", 14, "bold"))
        self.info_label.pack(pady=5)
        
        # Canvas for Image
        self.canvas = tk.Canvas(right_frame, bg="black")
        self.canvas.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Bottom Controls
        control_frame = tk.Frame(right_frame)
        control_frame.pack(fill=tk.X, pady=10)
        
        # Keyboard shortcuts mapping info
        tk.Label(control_frame, text="Shortcut: [1] Cedera Mukosa | [0] Tidak Ada Cedera Mukosa (No) | [S] Skip | [\u2190] Prev | [\u2192] Next", font=("Arial", 11, "italic")).pack(pady=5)
        
        btn_frame = tk.Frame(control_frame)
        btn_frame.pack()
        
        tk.Button(btn_frame, text="Cedera Mukosa (1)", bg="#ffcccc", width=20, font=("Arial", 11, "bold"), command=lambda: self.set_label("cedera")).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Tidak Ada Cedera (0)", bg="#d4edda", width=20, font=("Arial", 11, "bold"), command=lambda: self.set_label("no")).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Skip (S)", bg="#d1ecf1", width=12, font=("Arial", 11, "bold"), command=lambda: self.set_label("skip")).pack(side=tk.LEFT, padx=5)
        
        nav_frame = tk.Frame(control_frame)
        nav_frame.pack(pady=10)
        tk.Button(nav_frame, text="<< Prev", width=12, font=("Arial", 10), command=self.prev_image).pack(side=tk.LEFT, padx=10)
        tk.Button(nav_frame, text="Next >>", width=12, font=("Arial", 10), command=self.next_image).pack(side=tk.LEFT, padx=10)
        
        # Key bindings
        self.master.bind('1', lambda e: self.set_label("cedera"))
        self.master.bind('0', lambda e: self.set_label("no"))
        self.master.bind('s', lambda e: self.set_label("skip"))
        self.master.bind('S', lambda e: self.set_label("skip"))
        self.master.bind('<Left>', lambda e: self.prev_image())
        self.master.bind('<Right>', lambda e: self.next_image())
        
    def populate_clusters(self):
        self.cluster_listbox.delete(0, tk.END)
        self.cluster_indices = []
        for c in self.clusters:
            frames_in_c = self.df_all[self.df_all['cluster'] == c]['frame'].tolist()
            labeled_count = sum(1 for f in frames_in_c if f in self.existing_labels)
            total_count = len(frames_in_c)
            
            desc = f"Cluster {c}"
            if c == 999: desc = "Bleeding (999)"
            elif c == -1: desc = "Noise (-1)"
            
            status = f"{desc} ({labeled_count}/{total_count})"
            self.cluster_listbox.insert(tk.END, status)
            
            # Color code if completed
            if labeled_count == total_count:
                self.cluster_listbox.itemconfig(tk.END, {'bg': '#d4edda'})
                
            self.cluster_indices.append(c)
        self.update_stats()

    def on_cluster_select(self, event):
        selection = self.cluster_listbox.curselection()
        if not selection:
            return
            
        index = selection[0]
        self.current_cluster = self.cluster_indices[index]
        self.cluster_frames = self.df_all[self.df_all['cluster'] == self.current_cluster]['frame'].tolist()
        
        # Auto resume
        self.current_idx = 0
        for i, fname in enumerate(self.cluster_frames):
            if fname not in self.existing_labels:
                self.current_idx = i
                break
                
        self.load_image()

    def load_image(self):
        if self.current_cluster is None or not self.cluster_frames:
            return
            
        if self.current_idx >= len(self.cluster_frames):
            # Auto next cluster logic
            current_list_idx = self.cluster_indices.index(self.current_cluster)
            if current_list_idx + 1 < len(self.cluster_indices):
                self.cluster_listbox.selection_clear(0, tk.END)
                self.cluster_listbox.selection_set(current_list_idx + 1)
                self.cluster_listbox.event_generate("<<ListboxSelect>>")
                return
            else:
                self.info_label.config(text="✅ SEMUA CLUSTER TELAH SELESAI DILABELI!", fg="green")
                self.canvas.delete("all")
                return
                
        frame_name = self.cluster_frames[self.current_idx]
        img_path = os.path.join(self.frames_dir, frame_name)
        
        current_label = self.existing_labels.get(frame_name, "Belum dilabeli")
        current_label_raw = self.existing_labels.get(frame_name, "belum dilabeli")
        if current_label_raw == "cedera":
            display_label = "CEDERA MUKOSA"
            fg_color = "red"
        elif current_label_raw == "no":
            display_label = "TIDAK ADA CEDERA MUKOSA (NO)"
            fg_color = "green"
        elif current_label_raw == "skip":
            display_label = "SKIP"
            fg_color = "blue"
        else:
            display_label = "BELUM DILABELI"
            fg_color = "black"
            
        # Kalkulasi estimasi waktu di video berdasarkan nama file
        timestamp_str = ""
        match = re.search(r'frame_(\d+)', frame_name)
        if match:
            frame_num = int(match.group(1))
            fps = 30.0  # Asumsi FPS video asli adalah 30. Ubah jika video Anda 25 atau 60 FPS.
            total_seconds = frame_num / fps
            minutes = int(total_seconds // 60)
            seconds = int(total_seconds % 60)
            timestamp_str = f" [~{minutes:02d}:{seconds:02d}]"
            
        self.info_label.config(text=f"Cluster {self.current_cluster} | Image {self.current_idx + 1}/{len(self.cluster_frames)} | {frame_name}{timestamp_str} | Status: {display_label}", fg=fg_color)
        
        if not os.path.exists(img_path):
            self.canvas.delete("all")
            self.canvas.create_text(400, 300, text="Image not found!", fill="red", font=("Arial", 20))
            return
            
        img = cv2.imread(img_path)
        if img is None:
            return
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        
        self.canvas.update()
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        
        if canvas_w < 10: canvas_w = 800
        if canvas_h < 10: canvas_h = 600
        
        scale = min(canvas_w / w, canvas_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        img_resized = cv2.resize(img, (new_w, new_h))
        self.tk_img = ImageTk.PhotoImage(image=Image.fromarray(img_resized))
        
        self.canvas.delete("all")
        self.canvas.create_image(canvas_w//2, canvas_h//2, anchor=tk.CENTER, image=self.tk_img)

    def set_label(self, label):
        if self.current_cluster is None or self.current_idx >= len(self.cluster_frames):
            return
            
        frame_name = self.cluster_frames[self.current_idx]
        self.existing_labels[frame_name] = label
        
        self.save_labels()
        
        # Update listbox status without scrolling jump
        current_list_idx = self.cluster_indices.index(self.current_cluster)
        frames_in_c = self.cluster_frames
        labeled_count = sum(1 for f in frames_in_c if f in self.existing_labels)
        total_count = len(frames_in_c)
        desc = f"Cluster {self.current_cluster}"
        if self.current_cluster == 999: desc = "Bleeding (999)"
        elif self.current_cluster == -1: desc = "Noise (-1)"
        status = f"{desc} ({labeled_count}/{total_count})"
        
        top_item = self.cluster_listbox.yview()[0]
        self.cluster_listbox.delete(current_list_idx)
        self.cluster_listbox.insert(current_list_idx, status)
        if labeled_count == total_count:
            self.cluster_listbox.itemconfig(current_list_idx, {'bg': '#d4edda'})
            
        self.cluster_listbox.selection_set(current_list_idx)
        self.cluster_listbox.yview_moveto(top_item)
            
        self.next_image()
        self.update_stats()
        
    def update_stats(self):
        total = len(self.df_all)
        cedera = sum(1 for v in self.existing_labels.values() if v == "cedera")
        no = sum(1 for v in self.existing_labels.values() if v == "no")
        skip = sum(1 for v in self.existing_labels.values() if v == "skip")
        unlabeled = total - (cedera + no + skip)
        
        stat_text = (
            f"📊 Statistik Pelabelan:\n"
            f"Total Gambar: {total}\n"
            f"🔴 Cedera Mukosa: {cedera}\n"
            f"🟢 Tidak Ada (No): {no}\n"
            f"🔵 Skip: {skip}\n"
            f"⚪ Belum Dilabeli: {unlabeled}"
        )
        self.stats_label.config(text=stat_text)

    def next_image(self):
        if self.current_cluster is None: return
        if self.current_idx < len(self.cluster_frames):
            self.current_idx += 1
            self.load_image()

    def prev_image(self):
        if self.current_cluster is None: return
        if self.current_idx > 0:
            self.current_idx -= 1
            self.load_image()

    def save_labels(self):
        # Auto-save
        save_list = [{"frame": k, "label": v} for k, v in self.existing_labels.items()]
        df_save = pd.DataFrame(save_list)
        os.makedirs(os.path.dirname(self.manual_csv), exist_ok=True)
        df_save.to_csv(self.manual_csv, index=False)

if __name__ == "__main__":
    try:
        root = tk.Tk()
        app = Step3LabelingGUI(root)
        root.mainloop()
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)