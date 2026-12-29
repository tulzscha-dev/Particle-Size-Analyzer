import pandas as pd


def compute_scale_from_reference(
    df: pd.DataFrame,
    ref_id: int,
    known_size: float,
    id_col: str = "ID",
    diam_col: str = "Eq Diameter (px)",
) -> float:
    """Compute physical units per pixel using a detected reference object's diameter."""
    ref_rows = df.loc[df[id_col] == ref_id, diam_col]
    if ref_rows.empty:
        raise ValueError(f"Reference object ID {ref_id} not found.")
    ref_px = float(ref_rows.iloc[0])
    if ref_px <= 0:
        raise ValueError("Reference object diameter must be positive.")
    return float(known_size) / ref_px


def apply_calibration(
    df: pd.DataFrame,
    unit_per_px: float | None,
    unit: str = "px",
    exclude_ref_id: int | None = None,
) -> pd.DataFrame:
    """Return a clean measurement table with unit-labeled calibrated columns (no duplicate Area/Diameter)."""
    out = df.copy()

    if exclude_ref_id is not None and "ID" in out.columns:
        out = out[out["ID"] != exclude_ref_id].copy()

    if out.empty:
        return out

    if unit_per_px is None or unit == "px":
        return out.reset_index(drop=True)

    scale = float(unit_per_px)
    area_col = f"Area ({unit}²)"
    diam_col = f"Eq Diameter ({unit})"
    width_col = f"Width ({unit})"
    height_col = f"Height ({unit})"

    out[area_col] = (out["Area (px²)"] * (scale ** 2)).round(3)
    out[diam_col] = (out["Eq Diameter (px)"] * scale).round(3)
    out[width_col] = (out["Width (px)"] * scale).round(3)
    out[height_col] = (out["Height (px)"] * scale).round(3)

    # Keep clean calibrated columns (drop raw pixel duplicates so the CSV isn't cluttered)
    keep_cols = [c for c in ["ID", "Class", "Confidence"] if c in out.columns]
    keep_cols += [area_col, diam_col, width_col, height_col, "Aspect Ratio"]
    return out[keep_cols].reset_index(drop=True)