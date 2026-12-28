import random
import sys
import time
from pathlib import Path

import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Ensure project root is importable when running `python benchmarks/evaluate.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.PSD import compute_psd_metrics
from src.segmentation import cvseg
from src.yolo_segmentation import load_particle_yolo, touches_border, yoloseg

TEST_IMG_DIR = ROOT / "data" / "emps_yolo" / "images" / "test"
TEST_LBL_DIR = ROOT / "data" / "emps_yolo" / "labels" / "test"
SEGMAPS_DIR = ROOT / "data" / "emps" / "segmaps"

BENCH_DIR = ROOT / "benchmarks"
ASSETS_DIR = ROOT / "assets"

N_BENCHMARK_IMAGES = 30
MIN_GT_PARTICLES = 3
MIN_AREA_PX = 20
BORDER_MARGIN = 2
SEED = 42


def gt_diameters_from_segmap(seg_path: Path) -> list[float]:
    """Extract non-border ground-truth equivalent diameters from an EMPS segmap."""
    seg = cv.imread(str(seg_path), cv.IMREAD_UNCHANGED)
    if seg is None:
        return []
    if seg.ndim == 3:
        seg = (
            seg[:, :, 0].astype(np.int32)
            + seg[:, :, 1].astype(np.int32) * 256
            + seg[:, :, 2].astype(np.int32) * 65536
        )

    diameters = []
    for inst_id in np.unique(seg):
        if inst_id == 0:
            continue
        mask = seg == inst_id
        area = int(np.count_nonzero(mask))
        if area < MIN_AREA_PX:
            continue
        if touches_border(mask, margin=BORDER_MARGIN):
            continue
        diameters.append(float(np.sqrt(4.0 * area / np.pi)))
    return diameters


def gt_diameters_from_yolo_txt(lbl_path: Path, shape: tuple[int, int]) -> list[float]:
    """Fallback: rasterize YOLO polygon labels if raw segmaps are unavailable."""
    h, w = shape
    if not lbl_path.is_file():
        return []

    diameters = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
        pts = np.stack([coords[:, 0] * w, coords[:, 1] * h], axis=1).astype(np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv.fillPoly(mask, [pts], 1)
        mask_bool = mask.astype(bool)

        area = int(np.count_nonzero(mask_bool))
        if area < MIN_AREA_PX:
            continue
        if touches_border(mask_bool, margin=BORDER_MARGIN):
            continue
        diameters.append(float(np.sqrt(4.0 * area / np.pi)))
    return diameters


def build_ground_truth() -> pd.DataFrame:
    """Select 30 unseen test images and compute exact non-border ground-truth PSD."""
    all_imgs = sorted(
        p for p in TEST_IMG_DIR.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    rng = random.Random(SEED)
    rng.shuffle(all_imgs)

    rows = []
    for img_path in all_imgs:
        seg_path = SEGMAPS_DIR / f"{img_path.stem}.png"
        if seg_path.is_file():
            gt_diams = gt_diameters_from_segmap(seg_path)
        else:
            img = cv.imread(str(img_path))
            if img is None:
                continue
            lbl_path = TEST_LBL_DIR / f"{img_path.stem}.txt"
            gt_diams = gt_diameters_from_yolo_txt(lbl_path, img.shape[:2])

        if len(gt_diams) < MIN_GT_PARTICLES:
            continue

        m = compute_psd_metrics(np.array(gt_diams), weighting="number")
        rows.append({
            "filename": img_path.name,
            "gt_count": m["count"],
            "gt_d10": round(m["d10"], 2),
            "gt_d50": round(m["d50"], 2),
            "gt_d90": round(m["d90"], 2),
        })
        if len(rows) >= N_BENCHMARK_IMAGES:
            break

    gt_df = pd.DataFrame(rows)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    gt_df.to_csv(BENCH_DIR / "ground_truth.csv", index=False)
    return gt_df


def infer_light_background(img: np.ndarray) -> bool:
    """Estimate whether particles are darker than the image border background."""
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    return bool(np.median(border) >= np.mean(gray))


def evaluate_models(gt_df: pd.DataFrame) -> pd.DataFrame:
    """Run Watershed and Fine-Tuned YOLOv8n-seg across all benchmark images."""
    yolo_model = load_particle_yolo()
    records = []

    # Warm up YOLO once so the first image isn't penalized by model initialization
    first_img = cv.imread(str(TEST_IMG_DIR / gt_df.iloc[0]["filename"]))
    _ = yoloseg(first_img, model=yolo_model, conf=0.35, iou=0.50, exclude_edges=True)

    for _, row in gt_df.iterrows():
        img = cv.imread(str(TEST_IMG_DIR / row["filename"]))
        light_bg = infer_light_background(img)

        runners = [
            (
                "OpenCV Watershed",
                lambda im, lb=light_bg: cvseg(im, dist_ratio=0.5, light_bg=lb, exclude_edges=True),
            ),
            (
                "YOLOv8n-seg (Fine-Tuned)",
                lambda im: yoloseg(im, model=yolo_model, conf=0.35, iou=0.50, exclude_edges=True),
            ),
        ]

        for method_name, fn in runners:
            t0 = time.perf_counter()
            _, pred_df, _ = fn(img)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            if pred_df.empty:
                pred_count = 0
                pred_d10 = pred_d50 = pred_d90 = np.nan
            else:
                m = compute_psd_metrics(pred_df["Eq Diameter (px)"].values, weighting="number")
                pred_count = m["count"]
                pred_d10, pred_d50, pred_d90 = m["d10"], m["d50"], m["d90"]

            count_abs_err = abs(pred_count - row["gt_count"])
            count_ape = (count_abs_err / row["gt_count"]) * 100.0
            d50_ape = (
                abs(pred_d50 - row["gt_d50"]) / row["gt_d50"] * 100.0
                if np.isfinite(pred_d50) and row["gt_d50"] > 0
                else np.nan
            )

            records.append({
                "method": method_name,
                "filename": row["filename"],
                "gt_count": row["gt_count"],
                "pred_count": pred_count,
                "count_abs_err": count_abs_err,
                "count_ape_pct": count_ape,
                "gt_d50": row["gt_d50"],
                "pred_d50": round(pred_d50, 2) if np.isfinite(pred_d50) else np.nan,
                "d50_ape_pct": d50_ape,
                "latency_ms": latency_ms,
            })

    results_df = pd.DataFrame(records)
    results_df.to_csv(BENCH_DIR / "results.csv", index=False)
    return results_df


def save_parity_plot(results_df: pd.DataFrame, out_path: Path):
    """Save a high-contrast 2-panel Count & D50 parity plot matching the PSD chart."""
    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), dpi=150, facecolor="white")

    styles = {
        "OpenCV Watershed": {"color": "#6E6E6E", "marker": "s", "alpha": 0.78},
        "YOLOv8n-seg (Fine-Tuned)": {"color": "#8B0000", "marker": "o", "alpha": 0.88},
    }

    # Panel A: Particle Count Parity
    ax = axes[0]
    ax.set_facecolor("white")
    for method, grp in results_df.groupby("method"):
        st = styles[method]
        ax.scatter(
            grp["gt_count"],
            grp["pred_count"],
            label=method,
            color=st["color"],
            marker=st["marker"],
            edgecolor="white",
            linewidth=0.6,
            s=52,
            alpha=st["alpha"],
            zorder=4,
        )
    max_cnt = max(results_df["gt_count"].max(), results_df["pred_count"].max()) * 1.08
    ax.plot([0, max_cnt], [0, max_cnt], "--", color="#111111", linewidth=1.3, label="Ideal (y = x)", zorder=3)
    ax.set_xlim(0, max_cnt)
    ax.set_ylim(0, max_cnt)
    ax.set_xlabel("Ground-Truth Particle Count", color="#111111", fontweight="bold")
    ax.set_ylabel("Predicted Particle Count", color="#111111", fontweight="bold")
    ax.set_title("Particle Count Parity (n = 30 Unseen Micrographs)", color="#111111", fontweight="bold", pad=10)
    ax.grid(color="#D6D6D6", linestyle="--", linewidth=0.7, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9)

    # Panel B: Median Diameter (D50) Parity
    ax = axes[1]
    ax.set_facecolor("white")
    valid_d50 = results_df.dropna(subset=["pred_d50"])
    for method, grp in valid_d50.groupby("method"):
        st = styles[method]
        ax.scatter(
            grp["gt_d50"],
            grp["pred_d50"],
            label=method,
            color=st["color"],
            marker=st["marker"],
            edgecolor="white",
            linewidth=0.6,
            s=52,
            alpha=st["alpha"],
            zorder=4,
        )
    max_d50 = max(valid_d50["gt_d50"].max(), valid_d50["pred_d50"].max()) * 1.08
    ax.plot([0, max_d50], [0, max_d50], "--", color="#111111", linewidth=1.3, label="Ideal (y = x)", zorder=3)
    ax.set_xlim(0, max_d50)
    ax.set_ylim(0, max_d50)
    ax.set_xlabel("Ground-Truth D50 (px)", color="#111111", fontweight="bold")
    ax.set_ylabel("Predicted D50 (px)", color="#111111", fontweight="bold")
    ax.set_title("Median Diameter (D50) Parity", color="#111111", fontweight="bold", pad=10)
    ax.grid(color="#D6D6D6", linestyle="--", linewidth=0.7, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def print_markdown_summary(results_df: pd.DataFrame):
    print("\n### Benchmark Summary (30 Unseen EMPS Test Micrographs)\n")
    print("| Method | Valid Images | Count MAE | Count MAPE (%) | D50 MAPE (%) | Mean Latency (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")

    for method, grp in results_df.groupby("method"):
        valid_imgs = int(grp["pred_d50"].notna().sum())
        total_imgs = len(grp)
        cnt_mae = grp["count_abs_err"].mean()
        cnt_mape = grp["count_ape_pct"].mean()
        d50_mape = grp["d50_ape_pct"].mean()
        latency = grp["latency_ms"].mean()
        print(
            f"| {method} | {valid_imgs}/{total_imgs} | {cnt_mae:.2f} | "
            f"{cnt_mape:.1f}% | {d50_mape:.1f}% | {latency:.1f} ms |"
        )


def main():
    print("Building ground truth from unseen EMPS test micrographs...")
    gt_df = build_ground_truth()
    print(f"Selected {len(gt_df)} test micrographs -> saved benchmarks/ground_truth.csv")

    print("Running OpenCV Watershed and Fine-Tuned YOLOv8n-seg...")
    results_df = evaluate_models(gt_df)
    print("Saved per-image results -> benchmarks/results.csv")

    plot_path = ASSETS_DIR / "benchmark_parity.png"
    save_parity_plot(results_df, plot_path)
    print(f"Saved parity plot -> {plot_path.relative_to(ROOT)}")

    print_markdown_summary(results_df)


if __name__ == "__main__":
    main()