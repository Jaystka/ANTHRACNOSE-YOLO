#!/usr/bin/env python3
"""
analisis_hasil.py

Kumpulkan output notebook MOD-YOLO & MOD-FASTER RCNN (CSV/JSON hasil Kaggle/Colab),
normalisasi kolom, lalu:
  1) ringkasan metrik (mean, std, 95% CI) per konfigurasi
  2) uji signifikansi YOLO vs Faster R-CNN pada konfigurasi yang sama (butuh >=2 seed/split)
  3) tabel LaTeX siap tempel

Pemakaian:
  python analisis_hasil.py "path/ke/folder_hasil_download"
  python analisis_hasil.py "path/ke/folder_hasil_download" -o "path/output"

Struktur folder output boleh berantakan (hasil unduhan Kaggle); script mencari rekursif:
  - all_runs_summary.csv (YOLO multi-seed)
  - test_summary*.json / test_summary*.csv (YOLO & Faster R-CNN)
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

try:
    from scipy import stats
except Exception:
    stats = None


RENAME = {
    "lr0": "lr",
    "img_min_size": "imgsz",
    "avg_infer_ms": "avg_infer_ms",
    "avg_inference_ms": "avg_infer_ms",
    "std_inference_ms": "std_infer_ms",
    "f1": "f1",
}

META_COLS = {
    "model", "run_name", "seed", "epochs", "lr", "imgsz", "augment",
    "batch", "optimizer", "conf_thres", "iou_thres", "score_threshold",
    "nms_note", "params", "model_size_mb",
}
METRIC_COLS = ["precision", "recall", "f1", "mAP50", "mAP50_95", "avg_infer_ms", "fps"]
KEEP_COLS = ["model", "run_name", "seed", "epochs", "lr", "imgsz", "augment",
             "params", "model_size_mb"] + METRIC_COLS


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})
    if "model" in df.columns:
        df["model"] = df["model"].astype(str).str.strip()
        df.loc[df["model"].str.contains("YOLO", case=False, na=False), "model"] = "YOLOv8n"
        df.loc[df["model"].str.contains("Faster", case=False, na=False), "model"] = "Faster R-CNN"
    # F1 jika tidak disimpan
    if "f1" not in df.columns and "precision" in df.columns and "recall" in df.columns:
        p = pd.to_numeric(df["precision"], errors="coerce")
        r = pd.to_numeric(df["recall"], errors="coerce")
        df["f1"] = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)
    for c in ["seed", "epochs", "lr", "imgsz", "augment", "params", "model_size_mb"] + METRIC_COLS:
        if c not in df.columns:
            df[c] = np.nan
        if c == "augment":
            df[c] = df[c].map(lambda x: bool(x) if isinstance(x, (bool, np.bool_)) else str(x).strip().lower() in ("true", "1", "yes"))
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # run_name fallback untuk dedupe
    if "run_name" not in df.columns:
        df["run_name"] = df["model"].astype(str)
    else:
        df["run_name"] = df["run_name"].astype(str)
    return df


def load_results(root: str):
    frames = []
    files = sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
                   + glob.glob(os.path.join(root, "**", "*.json"), recursive=True))
    for f in files:
        base = os.path.basename(f).lower()
        try:
            if base.endswith(".csv") and ("summary" in base or "all_runs" in base or "stats" in base):
                df = pd.read_csv(f)
                if "stats" in base:
                    continue
                df["source_file"] = os.path.relpath(f, root)
                frames.append(normalize(df))
            elif base.endswith(".json") and ("summary" in base or "test_summary" in base):
                obj = json.load(open(f, encoding="utf-8"))
                rows = []
                if isinstance(obj, dict):
                    if "overall" in obj and isinstance(obj["overall"], dict):
                        rows.append(obj["overall"])
                    if "summary" in obj and isinstance(obj["summary"], dict):
                        rows.append(obj["summary"])
                if rows:
                    df = pd.DataFrame(rows)
                    df["source_file"] = os.path.relpath(f, root)
                    frames.append(normalize(df))
        except Exception as e:
            print(f"[skip] {f}: {e}", file=sys.stderr)

    if not frames:
        raise SystemExit(f"Tidak ada file hasil ditemukan di: {root}")

    all_df = pd.concat(frames, ignore_index=True, sort=False)
    # dedupe: kombinasi model + run_name + seed + config
    key_cols = ["model", "run_name", "seed", "epochs", "lr", "imgsz", "augment"]
    all_df = all_df.drop_duplicates(subset=key_cols, keep="last")
    # buang baris tanpa metrik
    all_df = all_df.dropna(subset=["precision", "recall"], how="all")
    for c in KEEP_COLS:
        if c not in all_df.columns:
            all_df[c] = np.nan
    return all_df[KEEP_COLS + (["source_file"] if "source_file" in all_df.columns else [])]


def ci95(series: pd.Series):
    n = series.count()
    if n < 2:
        return (np.nan, np.nan)
    if stats is None:
        m = series.mean(); s = series.std(ddof=1)
        h = 1.96 * s / math.sqrt(n)
        return (m - h, m + h)
    m = series.mean(); s = series.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * s / math.sqrt(n)
    return (m - h, m + h)


def summarize(df: pd.DataFrame, group_cols):
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n"] = len(g)
        for c in METRIC_COLS:
            s = pd.to_numeric(g[c], errors="coerce").dropna()
            row[f"{c}_mean"] = s.mean() if len(s) else np.nan
            row[f"{c}_std"] = s.std(ddof=1) if len(s) > 1 else np.nan
            lo, hi = ci95(s)
            row[f"{c}_ci95_lo"] = lo
            row[f"{c}_ci95_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


METRICS_FOR_TEST = ["precision", "recall", "f1", "mAP50", "mAP50_95", "avg_infer_ms", "fps"]


def _paired_metric_rows(merged: pd.DataFrame, base: dict):
    rows = []
    for metric in METRICS_FOR_TEST:
        a = pd.to_numeric(merged[f"{metric}_yolo"], errors="coerce")
        b = pd.to_numeric(merged[f"{metric}_frcnn"], errors="coerce")
        ok = a.notna() & b.notna()
        a, b = a[ok], b[ok]
        if len(a) < 2:
            continue
        diff = a - b
        try:
            t_stat, p_t = stats.ttest_rel(a, b)
        except Exception:
            t_stat, p_t = np.nan, np.nan
        try:
            w_stat, p_w = stats.wilcoxon(a, b)
        except Exception:
            w_stat, p_w = np.nan, np.nan
        rows.append({
            **base, "metric": metric, "n_pairs": len(a),
            "mean_yolo": a.mean(), "mean_frcnn": b.mean(),
            "mean_diff_yolo_minus_frcnn": diff.mean(), "std_diff": diff.std(ddof=1),
            "t_stat": t_stat, "p_ttest": p_t, "wilcoxon_stat": w_stat, "p_wilcoxon": p_w,
        })
    return rows


def reference_significance_table(df: pd.DataFrame):
    """Uji berpasangan untuk config referensi 3-seed (LR referensi tiap model berbeda).

    YOLOv8n: 50 epoch, LR 0.01, 640 px, tanpa augmentasi.
    Faster R-CNN: 50 epoch, LR 0.001, 800 px, tanpa augmentasi.
    Pasangan dibentuk berdasarkan seed (42/43/44).
    """
    main = df[~df["run_name"].astype(str).str.contains("ablation", case=False, na=False)].copy()

    def _pick(model, lr, imgsz):
        sub = main[(main["model"] == model) & (main["epochs"] == 50) &
                   np.isclose(pd.to_numeric(main["lr"], errors="coerce"), lr) &
                   (main["imgsz"] == imgsz) & (main["augment"] == False)]
        return sub.drop_duplicates(subset=["seed"], keep="last").sort_values("seed")

    y = _pick("YOLOv8n", 0.01, 640)
    f = _pick("Faster R-CNN", 0.001, 800)
    if y.empty or f.empty:
        return pd.DataFrame()
    merged = pd.merge(y, f, on="seed", suffixes=("_yolo", "_frcnn"))
    if len(merged) < 2:
        return pd.DataFrame()
    base = {"comparison": "reference_3seed",
            "seeds": ",".join(str(int(s)) for s in merged["seed"])}
    return pd.DataFrame(_paired_metric_rows(merged, base))


def significance_table(df: pd.DataFrame):
    """Paired test YOLO vs FRCNN per (epochs, lr, augment) untuk grid utama (bukan run ablation)."""
    out_rows = []
    main = df[~df["run_name"].astype(str).str.contains("ablation", case=False, na=False)].copy()
    # hanya config grid utama: YOLO 640, FRCNN 800, augmentasi OFF
    is_main_grid = (
        ((main["model"] == "YOLOv8n") & (main["imgsz"] == 640) & (main["augment"] == False)) |
        ((main["model"] == "Faster R-CNN") & (main["imgsz"] == 800) & (main["augment"] == False))
    )
    main = main[is_main_grid]
    group_cols = ["epochs", "lr", "augment"]
    for keys, g in main.groupby(group_cols, dropna=False):
        y = g[g["model"] == "YOLOv8n"].dropna(subset=["seed"]).drop_duplicates(subset=["seed"], keep="last").sort_values("seed")
        f = g[g["model"] == "Faster R-CNN"].dropna(subset=["seed"]).drop_duplicates(subset=["seed"], keep="last").sort_values("seed")
        if y.empty or f.empty:
            continue
        merged = pd.merge(y, f, on="seed", suffixes=("_yolo", "_frcnn"))
        if len(merged) < 2:
            continue
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        out_rows.extend(_paired_metric_rows(merged, base))
    return pd.DataFrame(out_rows)


def raw_table(df: pd.DataFrame):
    return summarize(df, ["model", "epochs", "lr", "imgsz", "augment"])


def latex_eval_table(summary: pd.DataFrame) -> str:
    """Tabel LaTeX ringkas: mean +/- std per konfigurasi (urutan model, epoch, lr)."""
    s = summary.copy()
    s["model_order"] = s["model"].map({"YOLOv8n": 0, "Faster R-CNN": 1}).fillna(2)
    s = s.sort_values(["model_order", "epochs", "lr", "imgsz", "augment"])
    lines = [
        r"\begin{table}[htbp]",
        r"\caption{Evaluation results (mean $\pm$ standard deviation across runs)}",
        r"\centering",
        r"\begin{tabular}{llllrrrr}",
        r"\hline",
        r"\textbf{Model} & \textbf{Epoch} & \textbf{LR} & \textbf{Img} & \textbf{Precision} & \textbf{Recall} & \textbf{mAP50} & \textbf{mAP50:95} \\",
        r"\hline",
    ]
    for _, r in s.iterrows():
        def fmt(metric):
            m = r.get(f"{metric}_mean"); d = r.get(f"{metric}_std")
            if pd.isna(m):
                return "--"
            return f"{m:.2f}" if pd.isna(d) else f"{m:.2f}$\\pm${d:.2f}"
        lines.append(
            f"{r['model']} & {int(r['epochs']) if not pd.isna(r['epochs']) else '--'} & {r['lr']:.3g} & "
            f"{int(r['imgsz']) if not pd.isna(r['imgsz']) else '--'} & "
            f"{fmt('precision')} & {fmt('recall')} & {fmt('mAP50')} & {fmt('mAP50_95')} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\label{tab:eval_rerun}", r"\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Analisis hasil eksperimen YOLO vs Faster R-CNN")
    ap.add_argument("root", help="folder hasil unduhan Kaggle/Colab")
    ap.add_argument("-o", "--out", default="hasil_analisis", help="folder output (default: hasil_analisis)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = load_results(args.root)
    df.to_csv(os.path.join(args.out, "semua_run.csv"), index=False)

    summary = raw_table(df)
    summary.to_csv(os.path.join(args.out, "ringkasan_metrik.csv"), index=False)

    sig_ref = reference_significance_table(df)
    if not sig_ref.empty:
        sig_ref.to_csv(os.path.join(args.out, "uji_signifikansi_referensi.csv"), index=False)

    sig = significance_table(df)
    if not sig.empty:
        sig.to_csv(os.path.join(args.out, "uji_signifikansi.csv"), index=False)

    with open(os.path.join(args.out, "tabel_evaluasi.tex"), "w", encoding="utf-8") as f:
        f.write(latex_eval_table(summary))

    print(f"Runs terbaca : {len(df)}")
    print(f"Model        : {sorted(df['model'].dropna().unique().tolist())}")
    print("Output di    :", os.path.abspath(args.out))
    print("  - semua_run.csv")
    print("  - ringkasan_metrik.csv")
    if not sig_ref.empty:
        print("  - uji_signifikansi_referensi.csv")
    if not sig.empty:
        print("  - uji_signifikansi.csv")
    print("  - tabel_evaluasi.tex")
    if sig.empty:
        print("Catatan: uji signifikansi butuh >=2 seed/split berpasangan per konfigurasi.")
    n_single = (summary["n"] == 1).sum()
    if n_single:
        print(f"Catatan: {n_single} konfigurasi baru 1 run -> std/CI belum bisa dihitung.")


if __name__ == "__main__":
    main()
