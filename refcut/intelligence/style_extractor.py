"""Stage 2: Use GPT-4o mini via OpenRouter to interpret raw analysis into a StyleProfile."""
import json
from rich.console import Console
from openai import OpenAI

from refcut.models.style_profile import StyleProfile
from refcut.config import MODEL, OPENROUTER_API_KEY, OPENROUTER_BASE_URL

console = Console()

SYSTEM_PROMPT = """You are a professional video editor and colorist with 15 years of experience analyzing editing styles.

Given raw analysis data from a reference video, you extract the editing style into a precise, structured profile. You identify:
- Rhythm: cut frequency, pacing patterns, whether cuts feel beat-synced
- Color: overall tone, grading intensity, dominant hues
- Motion: zoom/pan characteristics, motion speed, camera style

The analysis now includes LAB color space metrics (perceptually uniform), optical flow magnitude histograms, and audio beat map data.

Be precise. Use only the allowed enum values. Your analysis directly drives an automated editing pipeline, so accuracy matters.

You MUST respond with a single valid JSON object that exactly matches this schema (no markdown, no explanation):
{
  "rhythm": {
    "avg_cut_duration_seconds": <float>,
    "min_cut_duration_seconds": <float>,
    "max_cut_duration_seconds": <float>,
    "bpm_equivalent": <float>,
    "rhythm_style": <"fast_paced"|"medium"|"slow_cinematic">,
    "has_beat_synced_cuts": <bool>,
    "cut_pattern": <"uniform"|"variable"|"building"|"decreasing">
  },
  "color": {
    "overall_tone": <"warm"|"cool"|"neutral"|"high_contrast"|"muted">,
    "saturation_level": <"desaturated"|"natural"|"vibrant">,
    "brightness": <"dark"|"normal"|"bright"|"overexposed">,
    "has_color_grade": <bool>,
    "dominant_hue": <string>,
    "lut_suggestion": <"cinematic"|"warm_vintage"|"cool_modern"|"none">
  },
  "motion": {
    "has_zoom_in": <bool>,
    "has_zoom_out": <bool>,
    "has_pan": <bool>,
    "motion_speed": <"subtle"|"moderate"|"aggressive">,
    "zoom_amount_percent": <float>,
    "motion_style": <"kinetic"|"smooth_cinematic"|"static"|"handheld">
  },
  "overall_style_description": <string>,
  "confidence_score": <float between 0.0 and 1.0>
}"""


def extract_style(raw_analysis: dict) -> StyleProfile:
    """Call GPT-4o mini via OpenRouter to interpret raw video metrics into a StyleProfile."""
    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)

    summary = _build_summary(raw_analysis)

    console.print("[cyan]Extracting style profile with GPT-4o mini...[/cyan]")

    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=4000,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"""Analyze this video editing data and extract the complete style profile.

## Raw Analysis Data

```json
{json.dumps(summary, indent=2)}
```

Extract:
1. **Rhythm** — cut frequency, pacing, pattern (uniform/building/decreasing/variable). Note: beat_map contains detected audio onset timestamps — use this to judge beat-sync likelihood.
2. **Color** — tone, saturation, brightness, color grade characteristics. Note: LAB L* measures perceptual lightness; chroma measures colorfulness.
3. **Motion** — zoom/pan presence, motion speed, overall style. Note: avg_flow_magnitude histogram shows distribution of motion intensity across frames.
4. **Style description** — one paragraph summary for a human editor

Return the structured StyleProfile as a JSON object."""},
        ],
    )

    raw_json = response.choices[0].message.content
    profile = StyleProfile.model_validate(json.loads(raw_json))
    console.print(f"[green]✓ Style extracted:[/green] {profile.rhythm.rhythm_style} | "
                  f"{profile.color.overall_tone} | {profile.motion.motion_style} "
                  f"(confidence: {profile.confidence_score:.2f})")
    return profile


def _build_summary(raw: dict) -> dict:
    """Convert raw analysis into a JSON-safe summary for the model."""
    rhythm = raw.get("rhythm", {})
    color = raw.get("color", {})
    motion = raw.get("motion", {})
    beat_map = raw.get("beat_map", [])

    # Beat density: beats per second (proxy for tempo)
    duration = raw.get("duration_seconds", 1.0)
    beat_density = len(beat_map) / max(duration, 1.0)
    # Provide a sample of evenly-spaced beat timestamps (up to 30)
    beat_sample = beat_map[::max(1, len(beat_map) // 30)][:30]

    # Optical flow magnitude histogram: bucket motion magnitudes into 8 bins
    avg_magnitude = motion.get("avg_magnitude", 0.0)
    max_magnitude = motion.get("max_magnitude", 0.0)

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
        "audio_beats": {
            "beat_count": len(beat_map),
            "beats_per_second": round(beat_density, 3),
            "beat_sample_timestamps": beat_sample,
            "note": "Timestamps in seconds where audio energy peaks — use to assess beat-sync likelihood",
        },
        "color": {
            "perceptual_lightness_L_star": color.get("lab_L_mean"),
            "lightness_contrast_std": color.get("lab_L_std"),
            "chroma_colorfulness": color.get("lab_chroma_mean"),
            "green_red_shift_a_star": color.get("lab_a_mean"),
            "blue_yellow_shift_b_star": color.get("lab_b_mean"),
            "avg_saturation_0_to_1": color.get("avg_saturation"),
            "avg_brightness_0_to_1": color.get("avg_brightness"),
            "warm_cool_ratio": color.get("warm_cool_ratio"),
            "dominant_hue": color.get("dominant_hue"),
            "frames_analyzed": color.get("frame_count_analyzed"),
        },
        "motion": {
            "avg_flow_magnitude": avg_magnitude,
            "max_flow_magnitude": max_magnitude,
            "avg_radial_flow": motion.get("avg_radial_flow"),
            "has_zoom_in": motion.get("has_zoom_in"),
            "has_zoom_out": motion.get("has_zoom_out"),
            "has_pan": motion.get("has_pan"),
            "zoom_amount_percent": motion.get("zoom_amount_percent"),
            "motion_speed": motion.get("motion_speed"),
        },
    }
