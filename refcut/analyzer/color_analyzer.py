"""Analyze color properties from video frames."""
import cv2
import numpy as np


def analyze_frame_colors(frame: np.ndarray) -> dict:
    """Extract color metrics from a single BGR frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Histograms
    h_hist = cv2.calcHist([hsv], [0], None, [36], [0, 180]).flatten()
    h_hist = h_hist / (h_hist.sum() + 1e-6)

    mean_sat = float(np.mean(s)) / 255.0
    mean_val = float(np.mean(v)) / 255.0

    # Warm (reds/oranges: H 0-30, 150-180) vs cool (blues/cyans: H 90-130)
    warm_energy = float(np.sum(h_hist[:6]) + np.sum(h_hist[30:]))
    cool_energy = float(np.sum(h_hist[18:27]))

    # Dominant hue bucket
    peak_bin = int(np.argmax(h_hist))
    hue_labels = [
        "red", "orange", "yellow", "yellow-green", "green",
        "cyan", "teal", "blue", "purple", "magenta",
    ]
    dominant_hue = hue_labels[min(peak_bin // 4, len(hue_labels) - 1)]

    return {
        "mean_saturation": mean_sat,
        "mean_brightness": mean_val,
        "warm_energy": warm_energy,
        "cool_energy": cool_energy,
        "dominant_hue": dominant_hue,
        "hue_histogram": h_hist.tolist(),
    }


def aggregate_color_metrics(frame_metrics: list[dict]) -> dict:
    """Aggregate per-frame color metrics into a summary."""
    if not frame_metrics:
        return {}

    avg_sat = float(np.mean([m["mean_saturation"] for m in frame_metrics]))
    avg_bright = float(np.mean([m["mean_brightness"] for m in frame_metrics]))
    avg_warm = float(np.mean([m["warm_energy"] for m in frame_metrics]))
    avg_cool = float(np.mean([m["cool_energy"] for m in frame_metrics]))

    # Count dominant hues
    hue_counts: dict[str, int] = {}
    for m in frame_metrics:
        hue = m["dominant_hue"]
        hue_counts[hue] = hue_counts.get(hue, 0) + 1
    top_hue = max(hue_counts, key=lambda k: hue_counts[k]) if hue_counts else "none"

    return {
        "avg_saturation": avg_sat,
        "avg_brightness": avg_bright,
        "avg_warm_energy": avg_warm,
        "avg_cool_energy": avg_cool,
        "warm_cool_ratio": avg_warm / (avg_cool + 1e-6),
        "dominant_hue": top_hue,
        "frame_count_analyzed": len(frame_metrics),
    }
