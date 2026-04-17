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
            # Escape backslashes and colons for FFmpeg filter syntax
            safe_path = str(lut_path).replace("\\", "/").replace(":", "\\:")
            filters.append(f"lut3d=file='{safe_path}'")

    # eq filter for brightness/contrast/saturation
    needs_eq = (
        grade.brightness != 0.0 or
        grade.contrast != 1.0 or
        grade.saturation != 1.0
    )
    if needs_eq:
        brightness = max(-1.0, min(1.0, grade.brightness))
        contrast = max(0.0, min(2.0, grade.contrast))
        saturation = max(0.0, min(3.0, grade.saturation))
        filters.append(
            f"eq=brightness={brightness:.3f}:contrast={contrast:.3f}:saturation={saturation:.3f}"
        )

    # Hue shift
    if abs(grade.hue_shift) > 0.1:
        hue = grade.hue_shift % 360.0
        filters.append(f"hue=h={hue:.1f}")

    # Per-channel gain via colorchannelmixer (applied last so it compounds
    # with any LUT/eq already in the chain)
    r = max(0.0, min(4.0, grade.r_gain))
    g = max(0.0, min(4.0, grade.g_gain))
    b = max(0.0, min(4.0, grade.b_gain))
    if abs(r - 1.0) > 0.01 or abs(g - 1.0) > 0.01 or abs(b - 1.0) > 0.01:
        filters.append(
            f"colorchannelmixer=rr={r:.4f}:gg={g:.4f}:bb={b:.4f}"
        )

    return ",".join(filters)
