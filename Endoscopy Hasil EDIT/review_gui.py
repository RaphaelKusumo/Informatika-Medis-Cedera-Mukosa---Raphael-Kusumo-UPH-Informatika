import os
import sys
import pandas as pd
import yaml
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# --- Config Loading (Standard) ---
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

# --- Main GUI Application ---
class ReviewApp:
    def __init__(self, master):
        self.master = master
        self.master.title("Visual Label Review & Correction GUI")
        self.master.geometry("1000x800")
        try:
            self.master.state('zoomed')
        except tk.TclError:
            pass

        # --- Load Config and Paths ---
        config = load_config(os.path.join(SCRIPT_DIR, "config.yaml"))
        paths = config.get("paths", {})
        self.frames_dir = os.path.abspath(os.path.join(PROJECT_ROOT, paths.get("step1_extract_dir", "")))
        self.manual_csv = os.path.abspath(os.path.join(PROJECT_ROOT, paths.get("manual_noise_labels_csv", "")))

        self.image_labels = {} 

        # --- Load Initial Data ---
        if not self.load_data():
            self.master.destroy()
            return

        self.main_frame = tk.Frame(self.master)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        self.current_category = None
        self.current_list = []
        self.current_index = 0

        self.show_menu()

    def load_data(self):
        if not os.path.exists(self.manual_csv):
            messagebox.showerror("Error", f"File tidak ditemukan: {self.manual_csv}\nSilakan jalankan step pelabelan terlebih dahulu.")
            return False
        
        df = pd.read_csv(self.manual_csv)
        self.image_labels = dict(zip(df["frame"], df["label"]))
        return True

    def show_menu(self):
        # Matikan shortcut keyboard jika sedang di menu
        for key in ['<Left>', '<Right>', '1', '0', 's', 'S']:
            self.master.unbind(key)

        for widget in self.main_frame.winfo_children():
            widget.destroy()
            
        counts = {"cedera": 0, "no": 0, "skip": 0}
        for label in self.image_labels.values():
            if label in counts: counts[label] += 1
            
        tk.Label(self.main_frame, text="Pilih Kategori untuk Direview:", font=("Arial", 20, "bold")).pack(pady=40)
        
        btn_frame = tk.Frame(self.main_frame)
        btn_frame.pack(pady=20)
        
        tk.Button(btn_frame, text=f"🔴 Cedera Mukosa ({counts['cedera']})", font=("Arial", 14, "bold"), bg="#ffcccc", width=35, height=3, command=lambda: self.show_viewer("cedera")).pack(pady=10)
        tk.Button(btn_frame, text=f"🟢 Tidak Ada Cedera (No) ({counts['no']})", font=("Arial", 14, "bold"), bg="#d4edda", width=35, height=3, command=lambda: self.show_viewer("no")).pack(pady=10)
        tk.Button(btn_frame, text=f"🔵 Skip ({counts['skip']})", font=("Arial", 14, "bold"), bg="#d1ecf1", width=35, height=3, command=lambda: self.show_viewer("skip")).pack(pady=10)
        
        tk.Button(self.main_frame, text="💾 Simpan Manual ke CSV", font=("Arial", 14, "bold"), bg="#28a745", fg="white", command=self.save_changes).pack(pady=40)

    def show_viewer(self, category):
        self.current_category = category
        self.current_list = sorted([img for img, lbl in self.image_labels.items() if lbl == category])
        self.current_index = 0
        
        if not self.current_list:
            messagebox.showinfo("Info", f"Tidak ada gambar di kategori {category}.")
            return
            
        for widget in self.main_frame.winfo_children():
            widget.destroy()
            
        top_frame = tk.Frame(self.main_frame, pady=10)
        top_frame.pack(fill=tk.X)
        
        tk.Button(top_frame, text="⬅ Kembali ke Menu", font=("Arial", 11, "bold"), command=self.show_menu).pack(side=tk.LEFT, padx=10)
        self.lbl_info = tk.Label(top_frame, text="", font=("Arial", 12, "bold"))
        self.lbl_info.pack(side=tk.LEFT, expand=True)
        
        self.canvas = tk.Canvas(self.main_frame, bg="black")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        nav_frame = tk.Frame(self.main_frame, pady=5)
        nav_frame.pack()
        
        tk.Button(nav_frame, text="<< Prev", font=("Arial", 12, "bold"), width=15, command=self.prev_image).pack(side=tk.LEFT, padx=10)
        tk.Button(nav_frame, text="Next >>", font=("Arial", 12, "bold"), width=15, command=self.next_image).pack(side=tk.LEFT, padx=10)
        
        action_frame = tk.Frame(self.main_frame, pady=10)
        action_frame.pack()
        
        tk.Label(action_frame, text="Pindahkan gambar ini ke (Shortcut: 1 / 0 / S):", font=("Arial", 12, "italic")).pack(side=tk.LEFT, padx=10)
        tk.Button(action_frame, text="🔴 Cedera (1)", font=("Arial", 12, "bold"), bg="#ffcccc", command=lambda: self.change_label("cedera")).pack(side=tk.LEFT, padx=5)
        tk.Button(action_frame, text="🟢 No (0)", font=("Arial", 12, "bold"), bg="#d4edda", command=lambda: self.change_label("no")).pack(side=tk.LEFT, padx=5)
        tk.Button(action_frame, text="🔵 Skip (S)", font=("Arial", 12, "bold"), bg="#d1ecf1", command=lambda: self.change_label("skip")).pack(side=tk.LEFT, padx=5)

        self.master.bind('<Left>', lambda e: self.prev_image())
        self.master.bind('<Right>', lambda e: self.next_image())
        self.master.bind('1', lambda e: self.change_label("cedera"))
        self.master.bind('0', lambda e: self.change_label("no"))
        self.master.bind('s', lambda e: self.change_label("skip"))
        self.master.bind('S', lambda e: self.change_label("skip"))
        
        self.load_image()

    def load_image(self):
        if not self.current_list:
            messagebox.showinfo("Selesai", "Semua gambar di kategori ini sudah habis dipindahkan.")
            self.show_menu()
            return
            
        if self.current_index >= len(self.current_list):
            self.current_index = len(self.current_list) - 1
        elif self.current_index < 0:
            self.current_index = 0
            
        img_name = self.current_list[self.current_index]
        img_path = os.path.join(self.frames_dir, img_name)
        
        self.lbl_info.config(text=f"Kategori: {self.current_category.upper()} | Gambar {self.current_index + 1} dari {len(self.current_list)} | {img_name}")
        
        if not os.path.exists(img_path):
            self.canvas.delete("all")
            self.canvas.create_text(400, 300, text="Image Not Found", fill="red", font=("Arial", 20))
            return
            
        try:
            img = Image.open(img_path)
            self.canvas.update()
            canvas_w = max(self.canvas.winfo_width(), 800)
            canvas_h = max(self.canvas.winfo_height(), 600)
            
            img.thumbnail((canvas_w, canvas_h))
            
            self.tk_img = ImageTk.PhotoImage(img)
            self.canvas.delete("all")
            self.canvas.create_image(canvas_w//2, canvas_h//2, anchor=tk.CENTER, image=self.tk_img)
        except Exception as e:
            print(f"Error loading image: {e}")

    def prev_image(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.load_image()

    def next_image(self):
        if self.current_index < len(self.current_list) - 1:
            self.current_index += 1
            self.load_image()

    def change_label(self, new_label):
        if self.current_category == new_label:
            self.next_image()
            return
            
        img_name = self.current_list[self.current_index]
        self.image_labels[img_name] = new_label
        
        self.current_list.pop(self.current_index)
        self.auto_save()
        self.load_image()

    def auto_save(self):
        try:
            save_list = [{"frame": k, "label": v} for k, v in self.image_labels.items()]
            df_save = pd.DataFrame(save_list)
            df_save.to_csv(self.manual_csv, index=False)
        except Exception as e:
            print(f"Auto-save error: {e}")

    def save_changes(self):
        self.auto_save()
        messagebox.showinfo("Sukses", "Perubahan label berhasil disimpan!")

if __name__ == "__main__":
    root = tk.Tk()
    app = ReviewApp(root)
    root.mainloop()