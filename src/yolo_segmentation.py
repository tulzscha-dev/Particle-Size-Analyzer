import math
import urllib.request
from pathlib import Path
import cv2 as cv
import numpy as np
import pandas as pd
from ultralytics import YOLO

MODEL_URL = (
    "https://github.com/rajatdarkzole555-blip/Particle-Size-Analyzer/"
    "releases/download/v1.0-weights/particle_yolov8n_seg.pt"
)
MODEL_PATH = Path("weights/particle_yolov8n_seg.pt")


def load_particle_yolo() -> YOLO:
    """Load local fine-tuned weights, downloading from GitHub Releases if absent."""
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return YOLO(str(MODEL_PATH))


def touches_border(mask: np.ndarray, margin: int = 2) -> bool:
    """Return True if any foreground pixel lies within `margin` pixels of the edge."""
    return bool(
        np.any(mask[:margin, :])
        or np.any(mask[-margin:, :])
        or np.any(mask[:, :margin])
        or np.any(mask[:, -margin:])
    )


def yoloseg(
    img,
    model: YOLO | None = None,
    conf: float = 0.35,
    iou: float = 0.50,
    exclude_edges: bool = True,
):
    assert img is not None, "Could not load image"

    if model is None:
        model = load_particle_yolo()

    result = model.predict(
        img,
        conf=conf,
        iou=iou,
        retina_masks=True,
        verbose=False,
    )[0]

    overlay = img.copy()
    valid_fill = np.zeros_like(img)
    excluded_fill = np.zeros_like(img)
    rows = []
    excluded_count = 0

    if result.masks is not None:
        for i, mask_tensor in enumerate(result.masks.data):
            mask = mask_tensor.cpu().numpy().astype(bool)
            ys, xs = mask.nonzero()

            if len(xs) == 0:
                continue

            mask_u8 = mask.astype(np.uint8) * 255
            contours, _ = cv.findContours(mask_u8, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

            if exclude_edges and touches_border(mask, margin=2):
                excluded_count += 1
                excluded_fill[mask] = (255, 195, 135)  # Light sky blue fill (BGR)
                cv.drawContours(overlay, contours, -1, (255, 155, 65), 2)  # Crisp blue outline (BGR)
                continue

            obj_id = len(rows) + 1
            area_px2 = len(xs)
            width_px = int(xs.max() - xs.min() + 1)
            height_px = int(ys.max() - ys.min() + 1)
            aspect_ratio = round(width_px / height_px, 2) if height_px > 0 else 0.0
            equiv_diameter_px = round(2 * math.sqrt(area_px2 / math.pi), 2)

            valid_fill[mask] = (128, 128, 0)  # Teal tint (BGR)
            cv.drawContours(overlay, contours, -1, (47, 107, 85), 2)  # Dark olive outline

            # Label object ID at centroid for Reference Object mode
            cx, cy = int(xs.mean()), int(ys.mean())
            cv.putText(overlay, str(obj_id), (cx - 8, cy + 4), cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv.LINE_AA)
            cv.putText(overlay, str(obj_id), (cx - 8, cy + 4), cv.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv.LINE_AA)

            rows.append({
                "ID": obj_id,
                "Class": result.names[int(result.boxes.cls[i])],
                "Confidence": round(float(result.boxes.conf[i]), 2),
                "Area (px²)": area_px2,
                "Eq Diameter (px)": equiv_diameter_px,
                "Width (px)": width_px,
                "Height (px)": height_px,
                "Aspect Ratio": aspect_ratio,
            })

    # Safely blend fills only where masks exist
    has_valid = np.any(valid_fill > 0, axis=2)
    if np.any(has_valid):
        overlay[has_valid] = (0.72 * overlay[has_valid] + 0.28 * valid_fill[has_valid]).astype(np.uint8)

    has_excl = np.any(excluded_fill > 0, axis=2)
    if np.any(has_excl):
        overlay[has_excl] = (0.60 * overlay[has_excl] + 0.40 * excluded_fill[has_excl]).astype(np.uint8)

    df = pd.DataFrame(rows)
    return overlay, df, excluded_count