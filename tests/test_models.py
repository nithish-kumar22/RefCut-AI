"""Tests for Pydantic models."""
import pytest
from refcut.models.style_profile import StyleProfile, RhythmProfile, ColorProfile, MotionProfile
from refcut.models.edit_plan import EditPlan, EditSegment, Transition, ColorGrade, MotionInstruction


def make_style_profile():
    return StyleProfile(
        rhythm=RhythmProfile(
            avg_cut_duration_seconds=2.5,
            min_cut_duration_seconds=1.0,
            max_cut_duration_seconds=5.0,
            bpm_equivalent=24.0,
            rhythm_style="medium",
            has_beat_synced_cuts=False,
            cut_pattern="uniform",
        ),
        color=ColorProfile(
            overall_tone="cool",
            saturation_level="natural",
            brightness="normal",
            has_color_grade=True,
            dominant_hue="teal",
            lut_suggestion="cool_modern",
        ),
        motion=MotionProfile(
            has_zoom_in=True,
            has_zoom_out=False,
            has_pan=False,
            motion_speed="subtle",
            zoom_amount_percent=10.0,
            motion_style="smooth_cinematic",
        ),
        overall_style_description="Smooth cinematic edit with cool color grading.",
        confidence_score=0.85,
    )


def test_style_profile_valid():
    p = make_style_profile()
    assert p.rhythm.rhythm_style == "medium"
    assert p.color.lut_suggestion == "cool_modern"
    assert 0.0 <= p.confidence_score <= 1.0


def test_style_profile_invalid_confidence():
    with pytest.raises(Exception):
        StyleProfile(
            rhythm=make_style_profile().rhythm,
            color=make_style_profile().color,
            motion=make_style_profile().motion,
            overall_style_description="test",
            confidence_score=1.5,  # invalid
        )


def test_edit_plan_valid():
    seg = EditSegment(
        clip_path="/tmp/clip.mp4",
        start_seconds=0.0,
        end_seconds=5.0,
        transition_in=Transition(type="cut", duration_seconds=0.0),
        color_grade=ColorGrade(),
        motion=MotionInstruction(type="zoom_in", start_scale=1.0, end_scale=1.15, duration_seconds=5.0),
        segment_order=0,
    )
    plan = EditPlan(
        segments=[seg],
        total_duration_estimate_seconds=5.0,
        style_notes="Test plan",
    )
    assert len(plan.segments) == 1
    assert plan.output_fps == 30
