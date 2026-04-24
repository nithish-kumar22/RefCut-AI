"""EditPlan — the instruction set that drives FFmpeg rendering."""
from pydantic import BaseModel
from typing import Literal, Optional


class ColorGrade(BaseModel):
    """Color grading instructions for a segment."""
    lut_file: Optional[str] = None
    brightness: float = 0.0       # -1.0 to 1.0
    contrast: float = 1.0
    saturation: float = 1.0
    hue_shift: float = 0.0
    # Per-channel gains for color cast transfer (1.0 = no change)
    r_gain: float = 1.0
    g_gain: float = 1.0
    b_gain: float = 1.0
    # Shadow lift per channel (0.0 = no lift; raises black point)
    shadow_lift_r: float = 0.0
    shadow_lift_g: float = 0.0
    shadow_lift_b: float = 0.0
    # Highlight gain per channel (1.0 = no change; scales white point)
    highlight_gain_r: float = 1.0
    highlight_gain_g: float = 1.0
    highlight_gain_b: float = 1.0


class MotionInstruction(BaseModel):
    """Camera motion animation for a segment."""
    type: Literal["zoom_in", "zoom_out", "pan_left", "pan_right", "static"]
    start_scale: float = 1.0
    end_scale: float = 1.0
    duration_seconds: float


class Transition(BaseModel):
    """Transition between two clips."""
    type: Literal["cut", "fade", "dissolve", "wipe_left", "wipe_right"]
    duration_seconds: float = 0.0  # 0 for hard cut


class EditSegment(BaseModel):
    """A single clip segment in the final edit."""
    clip_path: str
    start_seconds: float
    end_seconds: float
    transition_in: Transition
    color_grade: ColorGrade
    motion: MotionInstruction
    segment_order: int


class EditPlan(BaseModel):
    """Complete edit plan consumed by FFmpegExecutor."""
    segments: list[EditSegment]
    output_resolution: str = "1920x1080"
    output_fps: int = 30
    total_duration_estimate_seconds: float
    style_notes: str
