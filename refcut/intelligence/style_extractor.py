"""Stage 2: Use Claude to interpret raw analysis into a StyleProfile."""
import json
from rich.console import Console

import anthropic

from refcut.models.style_profile import StyleProfile
from refcut.config import MODEL

console = Console()

SYSTEM_PROMPT = """You are a professional video editor and colorist with 15 years of experience analyzing editing styles.

Given raw analysis data from a reference video, you extract the editing style into a precise, structured profile. You identify:
- Rhythm: cut frequency, pacing patterns, whether cuts feel beat-synced
- Color: overall tone, grading intensity, dominant hues
- Motion: zoom/pan characteristics, motion speed, camera style

Be precise. Use only the allowed enum values. Your analysis directly drives an automated editing pipeline, so accuracy matters."""


def extract_style(raw_analysis: dict) -> StyleProfile:
    """Call Claude to interpret raw video metrics into a StyleProfile."""
    client = anthropic.Anthropic()

    summary = _build_summary(raw_analysis)

    console.print("[cyan]Extracting style profile with Claude...[/cyan]")

    response = client.messages.parse(
        model=MODEL,
        max_tokens=4000,
        thinking={"type": "adaptive"},
        system=[{
            "type": "text",
            "text": SYSTEM_PROMPT,
            "cache_control": {"type": "ephemeral"},
        }],
        messages=[{
            "role": "user",
            "content": f"""Analyze this video editing data and extract the complete style profile.

## Raw Analysis Data

```json
{json.dumps(summary, indent=2)}
```

Extract:
1. **Rhythm** — cut frequency, pacing, pattern (uniform/building/decreasing/variable)
2. **Color** — tone, saturation, brightness, color grade characteristics
3. **Motion** — zoom/pan presence, motion speed, overall style
4. **Style description** — one paragraph summary for a human editor

Return the structured StyleProfile."""
        }],
        output_format=StyleProfile,
    )

    profile = response.parsed_output
    console.print(f"[green]✓ Style extracted:[/green] {profile.rhythm.rhythm_style} | "
                  f"{profile.color.overall_tone} | {profile.motion.motion_style} "
                  f"(confidence: {profile.confidence_score:.2f})")
    return profile


def _build_summary(raw: dict) -> dict:
    """Convert raw analysis into a JSON-safe summary for Claude."""
    rhythm = raw.get("rhythm", {})
    color = raw.get("color", {})
    motion = raw.get("motion", {})

    return {
        "video_duration_seconds": raw.get("duration_seconds"),
        "fps": raw.get("fps"),
        "rhythm": {
            "scene_count": rhythm.get("scene_count"),
            "avg_cut_duration_seconds": rhythm.get("avg_cut_duration"),
            "min_cut_duration_seconds": rhythm.get("min_cut_duration"),
            "max_cut_duration_seconds": rhythm.get("max_cut_duration"),
            "cuts_per_minute": rhythm.get("bpm_equivalent"),
            "cut_duration_sample": rhythm.get("cut_intervals", [])[:20],
        },
        "color": {
            "avg_saturation_0_to_1": color.get("avg_saturation"),
            "avg_brightness_0_to_1": color.get("avg_brightness"),
            "warm_cool_ratio": color.get("warm_cool_ratio"),
            "dominant_hue": color.get("dominant_hue"),
            "frames_analyzed": color.get("frame_count_analyzed"),
        },
        "motion": {
            "avg_radial_flow": motion.get("avg_radial_flow"),
            "avg_motion_magnitude": motion.get("avg_magnitude"),
            "has_zoom_in": motion.get("has_zoom_in"),
            "has_zoom_out": motion.get("has_zoom_out"),
            "has_pan": motion.get("has_pan"),
            "zoom_amount_percent": motion.get("zoom_amount_percent"),
            "motion_speed": motion.get("motion_speed"),
        },
    }
