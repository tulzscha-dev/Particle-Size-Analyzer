import csv
import random
import shutil
from pathlib import Path
import cv2 as cv
import numpy as np


RAW_DIR = Path("data/emps")
OUT_DIR = Path("data/emps_yolo")
VAL_FRACTION = 0.15
MIN_AREA_PX = 15
SEED = 42


def read_image_names(csv_path: Path, images_dir: Path) -> list[Path]:
    """Read valid image paths listed in train.csv or test.csv."""
    found = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            candidate = row[0].strip()
            p = images_dir / candidate
            if p.is_file():
                found.append(p)
            elif (images_dir / f"{candidate}.png").is_file():
                found.append(images_dir / f"{candidate}.png")
    return found


def segmap_to_yolo_lines(segmap_path: Path) -> list[str]:
    """Convert an integer/color instance segmentation mask into YOLOv8-seg polygon lines."""
    seg = cv.imread(str(segmap_path), cv.IMREAD_UNCHANGED)
    if seg is None:
        return []

    if seg.ndim == 3:
        seg = (
            seg[:, :, 0].astype(np.int32)
            + seg[:, :, 1].astype(np.int32) * 256
            + seg[:, :, 2].astype(np.int32) * 65536
        )

    h, w = seg.shape[:2]
    lines = []

    for inst_id in np.unique(seg):
        if inst_id == 0:
            continue

        binary = (seg == inst_id).astype(np.uint8) * 255
        contours, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        cnt = max(contours, key=cv.contourArea)
        if cv.contourArea(cnt) < MIN_AREA_PX:
            continue

        eps = 0.002 * cv.arcLength(cnt, True)
        approx = cv.approxPolyDP(cnt, eps, True)
        pts = approx if len(approx) >= 3 else cnt
        if len(pts) < 3:
            continue

        coords = []
        for x, y in pts.reshape(-1, 2):
            nx = min(max(x / w, 0.0), 1.0)
            ny = min(max(y / h, 0.0), 1.0)
            coords.append(f"{nx:.6f} {ny:.6f}")

        lines.append("0 " + " ".join(coords))

    return lines


def export_split(image_paths: list[Path], split_name: str, segmaps_dir: Path) -> tuple[int, int]:
    img_out = OUT_DIR / "images" / split_name
    lbl_out = OUT_DIR / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    img_count = 0
    poly_count = 0

    for img_path in image_paths:
        seg_path = segmaps_dir / f"{img_path.stem}.png"
        if not seg_path.is_file():
            seg_path = segmaps_dir / img_path.name
        if not seg_path.is_file():
            continue

        lines = segmap_to_yolo_lines(seg_path)
        shutil.copy2(img_path, img_out / img_path.name)
        (lbl_out / f"{img_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        img_count += 1
        poly_count += len(lines)

    return img_count, poly_count


def save_verification_preview(out_path: Path):
    """Draw parsed YOLO polygons onto one training image to verify label alignment."""
    sample_img = next((OUT_DIR / "images" / "train").iterdir())
    sample_lbl = OUT_DIR / "labels" / "train" / f"{sample_img.stem}.txt"

    img = cv.imread(str(sample_img))
    h, w = img.shape[:2]

    for line in sample_lbl.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        nums = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
        pts = np.stack([nums[:, 0] * w, nums[:, 1] * h], axis=1).astype(np.int32)
        cv.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(out_path), img)


def main():
    images_dir = RAW_DIR / "images"
    segmaps_dir = RAW_DIR / "segmaps"

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    train_all = read_image_names(RAW_DIR / "train.csv", images_dir)
    test_imgs = read_image_names(RAW_DIR / "test.csv", images_dir)

    rng = random.Random(SEED)
    rng.shuffle(train_all)
    n_val = max(1, int(len(train_all) * VAL_FRACTION))
    val_imgs = train_all[:n_val]
    train_imgs = train_all[n_val:]

    for name, paths in [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]:
        n_img, n_poly = export_split(paths, name, segmaps_dir)
        print(f"{name:5s}: {n_img:3d} images | {n_poly:5d} particle masks")

    yaml_text = (
        f"path: {OUT_DIR.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"names:\n"
        f"  0: particle\n"
    )
    (OUT_DIR / "data.yaml").write_text(yaml_text, encoding="utf-8")
    save_verification_preview(Path("training/verify_labels.png"))
    print(f"Saved {OUT_DIR / 'data.yaml'} and training/verify_labels.png")


if __name__ == "__main__":
    main()