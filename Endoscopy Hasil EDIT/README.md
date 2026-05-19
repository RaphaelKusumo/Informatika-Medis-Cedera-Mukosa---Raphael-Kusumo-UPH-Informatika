# Endoscopy Mucosal Injury Detection Pipeline

Pipeline lengkap untuk mendeteksi cedera mukosa (Mucosal Injury) melalui video endoskopi menggunakan YOLOv8, teknik Clustering (UMAP + HDBSCAN), dan Active Learning.

## Persiapan Lingkungan (Setup)

Pastikan Anda menggunakan Python 3.8+ dan menginstall seluruh kebutuhan *library*:

```bash
pip install -r requirements.txt
```

## Cara Penggunaan

Konfigurasi seluruh path direktori (Input/Output) terdapat di file `config.yaml`.
Setelah menaruh video target di dalam folder `Input/`, jalankan script secara berurutan:

1. `python step1_extract.py` - Ekstraksi frame dari video (FPS ditentukan di config).
2. `python step2_cluster.py` - Melakukan filter warna dan *clustering* pada frame.
3. `python step3_labeling.py` (atau versi web/GUI lainnya) - Proses pelabelan manual interaktif.
4. `python step3_5_pseudolabel.py` - *Active learning* untuk membuat *pseudo-labels*.
5. `python step4_dataset.py` - Pembuatan formasi Train/Valid YOLOv8.
6. `python step5_trainhead.py` - Inisiasi training model dasar.
7. `python step6_finetune.py` - *Fine-tuning* model terbaik.
8. `python step7_evaluation.py` - Mengukur performa (mAP, dsb).
9. `python step8_inference.py` / `step8_gradcam.py` - Melakukan deteksi langsung ke video inferensi atau visualisasi heatmap.

**Catatan:** Proyek ini menyimpan beban pemrosesan berat di dalam folder `output/` yang diabaikan (*ignored*) oleh Git agar tidak membebani repositori.