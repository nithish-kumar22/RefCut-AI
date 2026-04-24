"""Analyze color properties from video frames."""
import cv2
import numpy as np


def analyze_frame_colors(frame: np.ndarray) -> dict:
    """Extract color metrics from a single BGR frame (HSV + LAB)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    h_hist = cv2.calcHist([hsv], [0], None, [36], [0, 180]).flatten()
    h_hist = h_hist / (h_hist.sum() + 1e-6)

    mean_sat = float(np.mean(s)) / 255.0
    mean_val = float(np.mean(v)) / 255.0

    warm_energy = float(np.sum(h_hist[:6]) + np.sum(h_hist[30:]))
    cool_energy = float(np.sum(h_hist[18:27]))

    peak_bin = int(np.argmax(h_hist))
    hue_labels = [
        "red", "orange", "yellow", "yellow-green", "green",
        "cyan", "teal", "blue", "purple", "magenta",
    ]
    dominant_hue = hue_labels[min(peak_bin // 4, len(hue_labels) - 1)]

    mean_b = float(np.mean(frame[:, :, 0])) / 255.0
    mean_g = float(np.mean(frame[:, :, 1])) / 255.0
    mean_r = float(np.mean(frame[:, :, 2])) / 255.0

    # LAB color space — perceptually uniform
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    # OpenCV LAB: L in [0,255], a/b in [0,255] with 128 = zero
    L_norm = L / 255.0 * 100.0        # 0–100
    a_norm = a - 128.0                 # -128 to +127
    b_norm = b_ch - 128.0

    lab_L_mean  = float(np.mean(L_norm))
    lab_L_std   = float(np.std(L_norm))
    lab_a_mean  = float(np.mean(a_norm))
    lab_a_std   = float(np.std(a_norm))
    lab_b_mean  = float(np.mean(b_norm))
    lab_b_std   = float(np.std(b_norm))
    lab_chroma_mean = float(np.mean(np.sqrt(a_norm**2 + b_norm**2)))

    return {
        "mean_saturation": mean_sat,
        "mean_brightness": mean_val,
        "warm_energy": warm_energy,
        "cool_energy": cool_energy,
        "dominant_hue": dominant_hue,
        "hue_histogram": h_hist.tolist(),
        "mean_r": mean_r,
        "mean_g": mean_g,
        "mean_b": mean_b,
        # LAB perceptual metrics
        "lab_L_mean": lab_L_mean,
        "lab_L_std": lab_L_std,
        "lab_a_mean": lab_a_mean,
        "lab_a_std": lab_a_std,
        "lab_b_mean": lab_b_mean,
        "lab_b_std": lab_b_std,
        "lab_chroma_mean": lab_chroma_mean,
    }


def aggregate_color_metrics(frame_metrics: list[dict]) -> dict:
    """Aggregate per-frame color metrics into a summary."""
    if not frame_metrics:
        return {}

    def _mean(key: str) -> float:
        return float(np.mean([m[key] for m in frame_metrics if key in m]))

    def _std(key: str) -> float:
        return float(np.std([m[key] for m in frame_metrics if key in m]))

    avg_sat   = _mean("mean_saturation")
    avg_bright = _mean("mean_brightness")
    avg_warm  = _mean("warm_energy")
    avg_cool  = _mean("cool_energy")
    avg_r     = _mean("mean_r")
    avg_g     = _mean("mean_g")
    avg_b     = _mean("mean_b")

    # Aggregate hue histogram
    hue_hists = [m["hue_histogram"] for m in frame_metrics if "hue_histogram" in m]
    agg_hue_hist = np.mean(hue_hists, axis=0).tolist() if hue_hists else []

    # Dominant hue by frame count
    hue_counts: dict[str, int] = {}
    for m in frame_metrics:
        hue = m.get("dominant_hue", "none")
        hue_counts[hue] = hue_counts.get(hue, 0) + 1
    top_hue = max(hue_counts, key=lambda k: hue_counts[k]) if hue_counts else "none"

    # LAB aggregates
    lab_L_mean   = _mean("lab_L_mean")
    lab_L_std    = _mean("lab_L_std")       # mean of per-frame stds ≈ scene std
    lab_L_global_std = _std("lab_L_mean")   # std of frame means = temporal variation
    lab_a_mean   = _mean("lab_a_mean")
    lab_a_std    = _mean("lab_a_std")
    lab_b_mean   = _mean("lab_b_mean")
    lab_b_std    = _mean("lab_b_std")
    lab_chroma_mean = _mean("lab_chroma_mean")

    return {
        "avg_saturation": avg_sat,
        "avg_brightness": avg_bright,
        "avg_warm_energy": avg_warm,
        "avg_cool_energy": avg_cool,
        "warm_cool_ratio": avg_warm / (avg_cool + 1e-6),
        "dominant_hue": top_hue,
        "agg_hue_histogram": agg_hue_hist,
        "frame_count_analyzed": len(frame_metrics),
        "avg_r": avg_r,
        "avg_g": avg_g,
        "avg_b": avg_b,
        # LAB perceptual aggregates
        "lab_L_mean": lab_L_mean,
        "lab_L_std": lab_L_std,
        "lab_L_global_std": lab_L_global_std,
        "lab_a_mean": lab_a_mean,
        "lab_a_std": lab_a_std,
        "lab_b_mean": lab_b_mean,
        "lab_b_std": lab_b_std,
        "lab_chroma_mean": lab_chroma_mean,
    }
