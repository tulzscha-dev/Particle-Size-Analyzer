import streamlit as sl
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from src.segmentation import cvseg
from src.yolo_segmentation import yoloseg, load_particle_yolo
from src.PSD import compute_psd_metrics, plot_psd_figure
from src.calibration import compute_scale_from_reference, apply_calibration


@sl.cache_resource
def get_yolo_model():
    return load_particle_yolo()


sl.title("Particle Size And Object Analyzer")

# --- 1. Sidebar: Upload & Detection Controls ---

sample_dir = Path("samples")
sample_files = sorted(
    p for p in sample_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
) if sample_dir.exists() else []

input_mode = sl.sidebar.radio("Image Source", ["Upload Image", "Use Sample Image"])

img = None
if input_mode == "Use Sample Image" and sample_files:
    chosen = sl.sidebar.selectbox("Select a Sample", sample_files, format_func=lambda p: p.name)
    img = cv.imread(str(chosen))
    if img is None: 
        sl.error(f"Could not read sample: {chosen.name}")
        sl.stop()
else:
    uploaded_file = sl.sidebar.file_uploader("Choose an Image", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
        img = cv.imdecode(file_bytes, cv.IMREAD_COLOR)
        if img is None:
            sl.error("Could not decode the uploaded image. The file may be corrupt or unsupported.")
            sl.stop()

method = sl.sidebar.radio("Detection Method", ["YOLOv8-seg", "Watershed"])

if method == "Watershed":
    fg_ratio = sl.sidebar.slider("Watershed Foreground Threshold", 0.1, 0.9, 0.7, 0.05)
    light_bg = sl.sidebar.checkbox("Light background (dark objects)", value=True)
else:
    yolo_conf = sl.sidebar.slider("YOLO Confidence Threshold", 0.10, 0.90, 0.35, 0.05)
    yolo_iou = sl.sidebar.slider("YOLO NMS IoU Threshold", 0.10, 0.90, 0.50, 0.05)

exclude_edges = sl.sidebar.checkbox("Exclude border-touching objects", value=True)

# --- 2. Sidebar: Calibration Mode Selection ---
sl.sidebar.subheader("Spatial Calibration")
cal_mode = sl.sidebar.radio(
    "Calibration Mode",
    ["Pixels (Uncalibrated)", "Known Scale (µm/px or mm/px)", "Reference Object"],
)

unit = "px"
unit_per_px = None
exclude_ref_id = None

if cal_mode == "Known Scale (µm/px or mm/px)":
    unit = sl.sidebar.selectbox("Unit", ["µm", "mm"])
    scale_method = sl.sidebar.radio("Input via", ["Direct factor", "Scale bar"])
    if scale_method == "Direct factor":
        unit_per_px = sl.sidebar.number_input(
            f"{unit} per pixel", min_value=0.0001, value=1.0, format="%.4f"
        )
    else:
        bar_real = sl.sidebar.number_input(f"Scale bar length ({unit})", min_value=0.01, value=100.0)
        bar_px = sl.sidebar.number_input("Scale bar length (pixels)", min_value=1.0, value=200.0)
        unit_per_px = bar_real / bar_px

# --- 3. Main Pipeline (only runs when an image is uploaded) ---

if img is None:
    sl.info("Upload an image from the sidebar to get started.")
    sl.stop()

# Run Segmentation
if method == "Watershed":
    processed_img, raw_df, excluded_count = cvseg(
        img, dist_ratio=fg_ratio, light_bg=light_bg, exclude_edges=exclude_edges
    )
else:
    with sl.spinner("Running fine-tuned YOLOv8-seg..."):
        yolo_model = get_yolo_model()
        processed_img, raw_df, excluded_count = yoloseg(
            img,
            model=yolo_model,
            conf=yolo_conf,
            iou=yolo_iou,
            exclude_edges=exclude_edges,
        )

# Display Original vs Segmented
col1, col2 = sl.columns(2)
with col1:
    sl.subheader("Original Image")
    sl.image(cv.cvtColor(img, cv.COLOR_BGR2RGB))
with col2:
    sl.subheader(f"Segmented ({method})")
    sl.image(cv.cvtColor(processed_img, cv.COLOR_BGR2RGB))

if raw_df.empty:
    if method == "Watershed":
        sl.warning(
            "No valid objects were detected. Try toggling **Light background (dark objects)**, "
            "lowering the **Watershed Foreground Threshold**, or unchecking **Exclude border-touching objects**."
        )
    else:
        sl.warning(
            "No valid objects were detected. Try lowering the **YOLO Confidence Threshold** "
            "or unchecking **Exclude border-touching objects**."
        )
    sl.stop()

# Reference Object Calibration

if cal_mode == "Reference Object":
    unit = sl.sidebar.selectbox("Unit", ["mm", "µm"])
    ref_id = sl.sidebar.selectbox("Reference Object ID (shown on overlay)", raw_df["ID"].tolist())
    known_size = sl.sidebar.number_input(
        f"True diameter of Object #{ref_id} ({unit})", min_value=0.001, value=24.26, format="%.3f"
    )
    drop_ref = sl.sidebar.checkbox("Exclude reference object from stats", value=True)
    unit_per_px = compute_scale_from_reference(
        raw_df, ref_id, known_size, id_col="ID", diam_col="Eq Diameter (px)"
    )
    exclude_ref_id = ref_id if drop_ref else None
    sl.sidebar.caption(f"Computed scale: **{unit_per_px:.4f} {unit}/px**")

# Apply Calibration
output_df = apply_calibration(raw_df, unit_per_px, unit, exclude_ref_id=exclude_ref_id)

if output_df.empty:
    sl.warning("No particles remaining after excluding the reference object.")
    sl.stop()

diam_col = f"Eq Diameter ({unit})"
area_col = f"Area ({unit}²)"

# --- 4. PSD Metrics & Chart ---
sl.subheader("Particle Size Distribution (PSD)")
weighting = sl.radio("PSD Weighting", ["number", "volume"], horizontal=True)
metrics = compute_psd_metrics(output_df[diam_col].values, weighting=weighting)

c1, c2, c3, c4, c5 = sl.columns(5)
c1.metric(
    "Valid Particles",
    f"{metrics['count']}",
    delta=f"-{excluded_count} border" if excluded_count else None,
    delta_color="off",
)
c2.metric("D10", f"{metrics['d10']:.2f} {unit}")
c3.metric("D50 (Median)", f"{metrics['d50']:.2f} {unit}")
c4.metric("D90", f"{metrics['d90']:.2f} {unit}")
c5.metric("Span", f"{metrics['span']:.2f}")

fig = plot_psd_figure(output_df[diam_col].values, metrics, unit=unit, weighting=weighting)
sl.pyplot(fig)
plt.close(fig)

# --- 5. Calibrated Summary, Table & CSV Download ---
m1, m2 = sl.columns(2)
m1.metric(f"Mean Eq Diameter ({unit})", f"{output_df[diam_col].mean():.2f}")
m2.metric(f"Mean Area ({unit}²)", f"{output_df[area_col].mean():.2f}")

sl.subheader("Measurements")
sl.dataframe(output_df)

csv_data = output_df.to_csv(index=False).encode("utf-8")
sl.download_button(
    label="Download CSV",
    data=csv_data,
    file_name=f"measurements_{method.lower()}_{unit}.csv",
    mime="text/csv",
)