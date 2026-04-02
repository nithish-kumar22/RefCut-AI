"""Analyze camera motion using optical flow."""
import cv2
import numpy as np


def analyze_motion_between_frames(frame_a: np.ndarray, frame_b: np.ndarray) -> dict:
    """Compute optical flow motion metrics between two BGR frames."""
    gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        gray_a, gray_b, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )

    h, w = flow.shape[:2]
    fx, fy = flow[:, :, 0], flow[:, :, 1]

    # Pan: mean horizontal / vertical flow
    mean_fx = float(np.mean(fx))
    mean_fy = float(np.mean(fy))

    # Zoom: divergence from center
    # Create coordinate grids
    cx, cy = w / 2, h / 2
    xs = np.linspace(-cx, cx, w)
    ys = np.linspace(-cy, cy, h)
    gx, gy = np.meshgrid(xs, ys)

    # Project flow onto radial direction from center
    radius = np.sqrt(gx**2 + gy**2) + 1e-6
    radial_flow = (fx * gx + fy * gy) / radius
    mean_radial = float(np.mean(radial_flow))

    magnitude = np.sqrt(fx**2 + fy**2)
    mean_magnitude = float(np.mean(magnitude))

    return {
        "mean_horizontal_flow": mean_fx,
        "mean_vertical_flow": mean_fy,
        "mean_radial_flow": mean_radial,   # positive = zoom in, negative = zoom out
        "mean_magnitude": mean_magnitude,
    }


def aggregate_motion_metrics(motion_samples: list[dict]) -> dict:
    """Aggregate per-pair motion samples into a summary."""
    if not motion_samples:
        return {}

    radials = [m["mean_radial_flow"] for m in motion_samples]
    hflows = [m["mean_horizontal_flow"] for m in motion_samples]
    vflows = [m["mean_vertical_flow"] for m in motion_samples]
    mags = [m["mean_magnitude"] for m in motion_samples]

    avg_radial = float(np.mean(radials))
    avg_mag = float(np.mean(mags))
    max_mag = float(np.max(mags))

    has_zoom_in = avg_radial > 0.3
    has_zoom_out = avg_radial < -0.3
    has_pan = abs(float(np.mean(hflows))) > 0.5 or abs(float(np.mean(vflows))) > 0.5

    # Zoom amount as rough percentage
    zoom_percent = abs(avg_radial) * 10.0

    if avg_mag < 0.5:
        motion_speed = "subtle"
    elif avg_mag < 2.0:
        motion_speed = "moderate"
    else:
        motion_speed = "aggressive"

    return {
        "avg_radial_flow": avg_radial,
        "avg_magnitude": avg_mag,
        "max_magnitude": max_mag,
        "has_zoom_in": has_zoom_in,
        "has_zoom_out": has_zoom_out,
        "has_pan": has_pan,
        "zoom_amount_percent": zoom_percent,
        "motion_speed": motion_speed,
        "sample_count": len(motion_samples),
    }
