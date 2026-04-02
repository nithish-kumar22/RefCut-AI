"""StyleProfile — the central data contract describing a video's editing style."""
from pydantic import BaseModel, Field
from typing import Literal


class RhythmProfile(BaseModel):
    """Describes the pacing and cut timing patterns."""
    avg_cut_duration_seconds: float = Field(description="Average duration of each cut/scene in seconds")
    min_cut_duration_seconds: float = Field(description="Shortest cut duration in seconds")
    max_cut_duration_seconds: float = Field(description="Longest cut duration in seconds")
    bpm_equivalent: float = Field(description="Cuts per minute, analogous to music BPM")
    rhythm_style: Literal["fast_paced", "medium", "slow_cinematic"] = Field(
        description="Overall pacing classification"
    )
    has_beat_synced_cuts: bool = Field(
        description="Whether cuts appear to be synchronized to a beat or rhythm"
    )
    cut_pattern: Literal["uniform", "variable", "building", "decreasing"] = Field(
        description="How cut durations change over time"
    )


class ColorProfile(BaseModel):
    """Describes the color grading and visual tone."""
    overall_tone: Literal["warm", "cool", "neutral", "high_contrast", "muted"] = Field(
        description="Dominant color temperature and contrast quality"
    )
    saturation_level: Literal["desaturated", "natural", "vibrant"] = Field(
        description="Color saturation intensity"
    )
    brightness: Literal["dark", "normal", "bright", "overexposed"] = Field(
        description="Overall exposure and brightness level"
    )
    has_color_grade: bool = Field(
        description="Whether a stylized color grade is applied (vs natural/ungraded)"
    )
    dominant_hue: str = Field(
        description="Primary color cast, e.g. 'teal', 'orange', 'none'"
    )
    lut_suggestion: Literal["cinematic", "warm_vintage", "cool_modern", "none"] = Field(
        description="Closest matching built-in LUT preset"
    )


class MotionProfile(BaseModel):
    """Describes camera motion and movement style."""
    has_zoom_in: bool = Field(description="Whether zoom-in effects are present")
    has_zoom_out: bool = Field(description="Whether zoom-out effects are present")
    has_pan: bool = Field(description="Whether horizontal or vertical panning is present")
    motion_speed: Literal["subtle", "moderate", "aggressive"] = Field(
        description="Intensity of camera motion"
    )
    zoom_amount_percent: float = Field(
        description="Approximate zoom percentage applied, e.g. 15.0 means 15% scale increase"
    )
    motion_style: Literal["kinetic", "smooth_cinematic", "static", "handheld"] = Field(
        description="Overall character of camera movement"
    )


class StyleProfile(BaseModel):
    """Complete extracted style of a reference video."""
    rhythm: RhythmProfile
    color: ColorProfile
    motion: MotionProfile
    overall_style_description: str = Field(
        description="Human-readable summary of the editing style, used to guide the edit planner"
    )
    confidence_score: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the extracted style profile (0.0 to 1.0)"
    )
