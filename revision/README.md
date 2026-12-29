# Revision artifacts — YOLOv8n

Corrected, reproducible experiments for the revised manuscript. All runs use the fixed 80:10:10 split (seed 42; 816/102/102 images), validation for monitoring/checkpoint selection, the test subset for final evaluation, SGD (momentum 0.9, weight decay 5e-4), batch 16 without gradient accumulation, and one shared evaluator (101-point AP from confidence 0.001; operating point confidence 0.25, NMS IoU 0.50, max 300 detections; mAP50:95 over 10 IoU thresholds 0.50--0.95).

## Contents

- `notebooks/` — eight revised YOLOv8n notebooks (grid, repeated-seed reference, resolution ablation, augmentation ablation).
- `results/<run_name>/` — per-run CSV/JSON outputs: `test_summary.json` (P, R, F1, mAP50, mAP50:95, per-class AP/P/R, confusion matrix, TP IoU statistics, FP reason counts, latency, resources), `test_summary.csv`, `per_class.csv`, `confusion_matrix.csv`, `latency_ms.csv`, `training_log.csv`, `config.json`, `error_examples.json`.
- `results/_reference_seed_aggregate/` — three-seed aggregate tables for the reference configuration (50 epochs, LR 0.01, 640 px, no online augmentation; seeds 42/43/44).
- `summary/` — combined analysis across both models: `semua_run.csv` (all 20 runs), `ringkasan_metrik.csv`, `uji_signifikansi_referensi.csv`, `tabel_evaluasi.tex`.
- `analysis/analisis_hasil.py` — script that regenerates the summary tables from `results/`.

## YOLOv8n runs (seed 42 unless noted)

| run_name | seed | epochs | lr | imgsz | augment | P | R | F1 | mAP50 | mAP50:95 | latency (ms) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `yolo8n_50_0001_img640` | 42 | 50 | 0.001 | 640 | false | 0.876 | 0.943 | 0.908 | 0.951 | 0.674 | 12.67 |
| `yolo8n_50_0005_img640` | 42 | 50 | 0.005 | 640 | false | 0.904 | 0.935 | 0.920 | 0.950 | 0.644 | 12.95 |
| `yolo8n_50_001_img640_seed42` | 42 | 50 | 0.01 | 640 | false | 0.872 | 0.935 | 0.903 | 0.942 | 0.618 | 12.79 |
| `yolo8n_50_001_img640_seed43` | 43 | 50 | 0.01 | 640 | false | 0.884 | 0.932 | 0.907 | 0.919 | 0.632 | 11.80 |
| `yolo8n_50_001_img640_seed44` | 44 | 50 | 0.01 | 640 | false | 0.855 | 0.943 | 0.897 | 0.934 | 0.638 | 11.96 |
| `yolo8n_50_001_img640_ablation_aug` | 42 | 50 | 0.01 | 640 | true | 0.810 | 0.970 | 0.882 | 0.943 | 0.685 | 12.86 |
| `yolo8n_50_001_img800_ablation_res` | 42 | 50 | 0.01 | 800 | false | 0.897 | 0.924 | 0.910 | 0.935 | 0.622 | 15.80 |
| `yolo8n_75_0001_img640` | 42 | 75 | 0.001 | 640 | false | 0.887 | 0.928 | 0.907 | 0.925 | 0.649 | 12.70 |
| `yolo8n_75_0005_img640` | 42 | 75 | 0.005 | 640 | false | 0.904 | 0.928 | 0.916 | 0.936 | 0.644 | 13.66 |
| `yolo8n_75_001_img640` | 42 | 75 | 0.01 | 640 | false | 0.888 | 0.932 | 0.909 | 0.941 | 0.635 | 12.92 |

Reference three-seed mean ± SD (seeds 42/43/44): precision 0.871 ± 0.015, recall 0.937 ± 0.006, F1 0.902 ± 0.005, mAP50 0.932 ± 0.012, mAP50:95 0.629 ± 0.010, latency 12.19 ± 0.53 ms (82.2 FPS).

## Reproduce the summary

```bash
python analysis/analisis_hasil.py results -o analysis_out
```

The single-run grid configurations are seed-42 point estimates; repeated seeds 42/43/44 were run only for the reference configuration listed above.
