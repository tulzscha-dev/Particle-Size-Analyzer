import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe


def weighted_percentiles(values: np.ndarray, weights: np.ndarray, percentiles=(10, 50, 90)) -> np.ndarray:
    """Compute exact weighted percentiles via linear interpolation on cumulative weights."""
    sorter = np.argsort(values)
    v = values[sorter]
    w = weights[sorter]
    cum_w = np.cumsum(w)
    if cum_w[-1] == 0:
        return np.array([np.nan] * len(percentiles))
    cum_pct = 100.0 * (cum_w - 0.5 * w) / cum_w[-1]
    return np.interp(percentiles, cum_pct, v)


def compute_psd_metrics(diameters: np.ndarray, weighting: str = "number") -> dict:
    """Compute D10, D50, D90, Span, Mean, and Std Dev."""
    d = np.asarray(diameters, dtype=float)
    d = d[np.isfinite(d) & (d > 0)]
    if len(d) == 0:
        return {"count": 0, "d10": np.nan, "d50": np.nan, "d90": np.nan, "span": np.nan, "mean": np.nan, "std": np.nan}

    if weighting == "volume":
        weights = d ** 3
        d10, d50, d90 = weighted_percentiles(d, weights, (10, 50, 90))
    else:
        d10, d50, d90 = np.percentile(d, [10, 50, 90])

    span = (d90 - d10) / d50 if d50 > 0 else np.nan
    return {
        "count": int(len(d)),
        "d10": float(d10),
        "d50": float(d50),
        "d90": float(d90),
        "span": float(span),
        "mean": float(np.mean(d)),
        "std": float(np.std(d)),
    }


def plot_psd_figure(diameters: np.ndarray, metrics: dict, unit: str = "µm", weighting: str = "number"):
    """Generate a high-contrast publication-style dual-axis PSD histogram + cumulative curve."""
    d = np.sort(np.asarray(diameters, dtype=float))
    d = d[np.isfinite(d) & (d > 0)]
    weights = (d ** 3) if weighting == "volume" else np.ones_like(d)
    weights_pct = 100.0 * weights / np.sum(weights)

    # Curve points: placed the same way compute_psd_metrics() finds D10/D50/D90,
    # so the red dots always sit on the curve
    if weighting == "volume":
        points_pct = np.cumsum(weights_pct) - 0.5 * weights_pct
    else:
        points_pct = np.linspace(0, 100, len(d))
    curve_x = np.concatenate([d[:1], d, d[-1:]])          # start the curve at 0%
    curve_y = np.concatenate([[0], points_pct, [100]])    # and end it at 100%

    # Color palette: black, dark charcoal gray, subtle grid gray, dark crimson pointers
    bar_color = "#3A3A3A"      # Dark charcoal gray
    curve_color = "#0D0D0D"    # Deep black
    text_color = "#111111"     # Near-black text
    grid_color = "#CFCFCF"     # Subtle neutral gray
    pointer_color = "#8B0000"  # Dark red

    plt.rcParams["font.family"] = "serif"
    fig, ax1 = plt.subplots(figsize=(8.5, 4.8), dpi=150, facecolor="white")
    ax1.set_facecolor("white")
    ax1.set_axisbelow(True)

    # Frequency histogram (left axis)
    bins = max(8, min(30, int(np.sqrt(len(d)) * 1.5)))
    ax1.hist(
        d,
        bins=bins,
        weights=weights_pct,
        color=bar_color,
        alpha=0.85,
        edgecolor="#FFFFFF",
        linewidth=0.9,
        label=f"{weighting.title()}-Weighted Frequency (%)",
    )
    ax1.set_xlabel(f"Equivalent Particle Diameter ({unit})", color=text_color, fontsize=11, fontweight="bold")
    ax1.set_ylabel(f"{weighting.title()} Frequency (%)", color=bar_color, fontsize=11, fontweight="bold")
    ax1.tick_params(axis="x", colors=text_color)
    ax1.tick_params(axis="y", colors=bar_color)
    ax1.grid(axis="y", color=grid_color, linestyle="--", linewidth=0.8, alpha=0.7)

    # Cumulative undersize curve (right axis)
    ax2 = ax1.twinx()
    ax2.plot(
        curve_x,
        curve_y,
        color=curve_color,
        linewidth=2.4,
        path_effects=[pe.Stroke(linewidth=4.0, foreground="white"), pe.Normal()],
        label="Cumulative Undersize (%)",
        zorder=4,
    )
    ax2.set_ylabel("Cumulative Undersize (%)", color=curve_color, fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis="y", colors=curve_color)

    # Clean spines
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        for side in ("bottom", "left", "right"):
            ax.spines[side].set_color("#333333")
            ax.spines[side].set_linewidth(0.9)

    # D10 / D50 / D90 dark-red reference markers
    for pct, key in [(10, "d10"), (50, "d50"), (90, "d90")]:
        val = metrics[key]
        ax2.axvline(val, color=pointer_color, linestyle="--", linewidth=1.3, alpha=0.85, zorder=3)
        ax2.scatter(
            [val],
            [pct],
            color=pointer_color,
            edgecolor="white",
            linewidth=0.9,
            s=46,
            zorder=6,
        )
        ax2.annotate(
            f"{key.upper()} = {val:.2f}",
            xy=(val, pct),
            xytext=(7, -14 if pct == 90 else 7),
            textcoords="offset points",
            fontsize=8.8,
            fontweight="bold",
            color=pointer_color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=7,
        )

    ax1.set_title(
        f"Particle Size Distribution ({weighting.title()}-Weighted, n = {metrics['count']})",
        color=text_color,
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    return fig