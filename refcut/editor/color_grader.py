"""Build FFmpeg color grading filter chains."""
from pathlib import Path
from refcut.models.edit_plan import ColorGrade


def build_color_filter(grade: ColorGrade, luts_dir: str = "luts") -> str:
    """
    Build an FFmpeg filter string for the given ColorGrade.
    Returns an empty string if no grading is needed.
    """
    filters = []

    # Apply LUT if specified
    if grade.lut_file:
        lut_path = Path(luts_dir) / grade.lut_file
        if lut_path.exists():
            safe_path = str(lut_path).replace("\\", "/").replace(":", "\\:")
            filters.append(f"lut3d=file='{safe_path}'")

    # Shadow/highlight control via colorlevels (lift/gain per channel).
    # shadow_lift moves the black point up (lift), highlight_gain scales
    # the white point (gain). Both default to neutral (0 lift, 1 gain).
    needs_levels = (
        abs(grade.shadow_lift_r) > 0.005 or
        abs(grade.shadow_lift_g) > 0.005 or
        abs(grade.shadow_lift_b) > 0.005 or
        abs(grade.highlight_gain_r - 1.0) > 0.005 or
        abs(grade.highlight_gain_g - 1.0) > 0.005 or
        abs(grade.highlight_gain_b - 1.0) > 0.005
    )
    if needs_levels:
        rl = max(0.0, min(0.5, grade.shadow_lift_r))
        gl = max(0.0, min(0.5, grade.shadow_lift_g))
        bl = max(0.0, min(0.5, grade.shadow_lift_b))
        rg = max(0.5, min(2.0, grade.highlight_gain_r))
        gg = max(0.5, min(2.0, grade.highlight_gain_g))
        bg = max(0.5, min(2.0, grade.highlight_gain_b))
        # colorlevels: rimin/gimin/bimin set black point, romax/gomax/bomax set white point
        filters.append(
            f"colorlevels=rimin={rl:.4f}:gimin={gl:.4f}:bimin={bl:.4f}"
            f":romax={min(1.0, rg):.4f}:gomax={min(1.0, gg):.4f}:bomax={min(1.0, bg):.4f}"
        )

    # eq filter for brightness/contrast/saturation
    needs_eq = (
        grade.brightness != 0.0 or
        grade.contrast != 1.0 or
        grade.saturation != 1.0
    )
    if needs_eq:
        brightness = max(-1.0, min(1.0, grade.brightness))
        contrast   = max(0.0, min(2.0, grade.contrast))
        saturation = max(0.0, min(3.0, grade.saturation))
        filters.append(
            f"eq=brightness={brightness:.3f}:contrast={contrast:.3f}:saturation={saturation:.3f}"
        )

    # Hue shift
    if abs(grade.hue_shift) > 0.1:
        hue = grade.hue_shift % 360.0
        filters.append(f"hue=h={hue:.1f}")

    # Per-channel gain via colorchannelmixer
    r = max(0.0, min(4.0, grade.r_gain))
    g = max(0.0, min(4.0, grade.g_gain))
    b = max(0.0, min(4.0, grade.b_gain))
    if abs(r - 1.0) > 0.01 or abs(g - 1.0) > 0.01 or abs(b - 1.0) > 0.01:
        filters.append(
            f"colorchannelmixer=rr={r:.4f}:gg={g:.4f}:bb={b:.4f}"
        )

    return ",".join(filters)
