"""Stage 4: Use GPT-4o mini via OpenRouter with tools to plan the edit sequence."""
import json
from rich.console import Console
from openai import OpenAI

from refcut.models.style_profile import StyleProfile
from refcut.models.edit_plan import EditPlan, EditSegment, ColorGrade, MotionInstruction, Transition
from refcut.config import MODEL, OPENROUTER_API_KEY, OPENROUTER_BASE_URL, BATCH_SIZE

console = Console()

# ── Tool schemas ──────────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_clip_details",
            "description": (
                "Get detailed analysis for a specific clip to evaluate for inclusion "
                "in the edit. Returns duration, color, motion, scene metrics, "
                "and the best pre-scored window."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "clip_path": {
                        "type": "string",
                        "description": "Path to the clip file to inspect.",
                    }
                },
                "required": ["clip_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_beat_markers",
            "description": (
                "Return the audio beat timestamps (in seconds) for a specific clip. "
                "Use these to align cut points to actual audio beats for rhythm-accurate edits."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "clip_path": {
                        "type": "string",
                        "description": "Path to the clip file.",
                    }
                },
                "required": ["clip_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finalize_batch_plan",
            "description": (
                "Submit the final edit plan for this batch of clips. "
                "plan_json must be a JSON array of segment objects."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "plan_json": {
                        "type": "string",
                        "description": "JSON array of segment objects conforming to the EditSegment schema.",
                    }
                },
                "required": ["plan_json"],
            },
        },
    },
]


# ── Tool execution ────────────────────────────────────────────────────────────

def _execute_tool(
    name: str, input_data: dict, clip_inventory: list[dict]
) -> str:
    if name == "get_clip_details":
        clip_path = input_data.get("clip_path", "")
        for clip in clip_inventory:
            if clip["path"] == clip_path:
                safe: dict = {k: v for k, v in clip.items()
                              if k not in ("color", "motion", "rhythm", "beat_map")}
                safe["color"] = {k: v for k, v in clip.get("color", {}).items()
                                 if not isinstance(v, list)}
                safe["motion"] = clip.get("motion", {})
                safe["rhythm"] = {k: v for k, v in clip.get("rhythm", {}).items()
                                  if k != "cut_intervals"}
                safe["best_window"] = clip.get("best_window", {})
                safe["similarity_score"] = clip.get("similarity_score", 0.0)
                return json.dumps(safe, indent=2)
        return json.dumps({"error": f"Clip not found: {clip_path}"})

    if name == "get_beat_markers":
        clip_path = input_data.get("clip_path", "")
        for clip in clip_inventory:
            if clip["path"] == clip_path:
                beats = clip.get("beat_map", [])
                return json.dumps({
                    "clip_path": clip_path,
                    "beat_count": len(beats),
                    "beat_timestamps_seconds": beats[:50],
                    "note": "Align start_seconds/end_seconds of segments to these values for beat-synced cuts",
                })
        return json.dumps({"error": f"Clip not found: {clip_path}"})

    if name == "finalize_batch_plan":
        plan_json = input_data.get("plan_json", "")
        try:
            data = json.loads(plan_json)
            if not isinstance(data, list):
                return json.dumps({"status": "error", "message": "Expected a JSON array of segments"})
            return json.dumps({"status": "accepted", "segment_count": len(data)})
        except json.JSONDecodeError as e:
            return json.dumps({"status": "error", "message": f"Invalid JSON: {e}"})

    return json.dumps({"error": f"Unknown tool: {name}"})


# ── Main planner ──────────────────────────────────────────────────────────────

def plan_edit(
    style_profile: StyleProfile,
    clip_inventory: list[dict],
    beat_map: list[float] | None = None,
) -> EditPlan:
    """
    Plan the edit using batched AI calls — no hard iteration ceiling.

    Clips are grouped into batches of ≤ BATCH_SIZE. Each batch is planned
    independently, then all segment lists are merged and re-ordered.
    """
    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)
    console.print("[cyan]Planning edit with GPT-4o mini (batched)...[/cyan]")

    batches = _make_batches(clip_inventory, BATCH_SIZE)
    all_segments: list[dict] = []
    order_offset = 0

    for batch_idx, batch in enumerate(batches):
        console.print(
            f"[dim]  Batch {batch_idx + 1}/{len(batches)}: "
            f"{len(batch)} clip(s)[/dim]"
        )
        segments = _plan_batch(
            client, style_profile, batch, beat_map or [], order_offset
        )
        all_segments.extend(segments)
        order_offset += len(segments)

    if not all_segments:
        raise RuntimeError("GPT-4o mini did not finalize any edit segments")

    # Normalise segment_order across merged batches
    for i, seg in enumerate(all_segments):
        seg["segment_order"] = i

    total_duration = sum(
        s.get("end_seconds", 0) - s.get("start_seconds", 0)
        for s in all_segments
    )
    plan = EditPlan.model_validate({
        "segments": all_segments,
        "output_resolution": "1920x1080",
        "output_fps": 30,
        "total_duration_estimate_seconds": total_duration,
        "style_notes": (
            f"Batched plan: {len(batches)} batch(es), "
            f"{len(all_segments)} segments"
        ),
    })
    console.print(
        f"[green]✓ Edit plan created:[/green] {len(plan.segments)} segments, "
        f"~{plan.total_duration_estimate_seconds:.1f}s"
    )
    return plan


def _plan_batch(
    client: OpenAI,
    style_profile: StyleProfile,
    batch: list[dict],
    beat_map: list[float],
    order_offset: int,
) -> list[dict]:
    """Run a single planning conversation for one batch. Returns raw segment dicts."""
    messages = [
        {"role": "system", "content": _build_system_prompt(style_profile, beat_map)},
        {"role": "user",   "content": _build_planning_prompt(style_profile, batch)},
    ]
    finalized_segments: list[dict] | None = None

    # No hard ceiling: loop until the model calls finalize_batch_plan or stops.
    # In practice GPT-4o mini finalises within 3-6 iterations per batch.
    while True:
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=8000,
            tools=TOOLS,
            tool_choice="auto",
            messages=messages,
        )

        choice = response.choices[0]
        message = choice.message

        assistant_msg: dict = {"role": "assistant", "content": message.content or ""}
        if message.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ]
        messages.append(assistant_msg)

        if choice.finish_reason == "stop" or not message.tool_calls:
            break

        for tc in message.tool_calls:
            name = tc.function.name
            input_data = json.loads(tc.function.arguments)
            result = _execute_tool(name, input_data, batch)

            if name == "finalize_batch_plan":
                try:
                    r = json.loads(result)
                    if r.get("status") == "accepted":
                        raw = json.loads(input_data["plan_json"])
                        for i, seg in enumerate(raw):
                            seg["segment_order"] = order_offset + i
                        finalized_segments = raw
                except Exception:
                    pass

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

        if finalized_segments is not None:
            break

    return finalized_segments or []


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_batches(inventory: list[dict], size: int) -> list[list[dict]]:
    return [inventory[i:i + size] for i in range(0, max(len(inventory), 1), size)]


def _build_system_prompt(style_profile: StyleProfile, beat_map: list[float]) -> str:
    beat_sample = beat_map[:20]
    beat_note = (
        f"Reference audio beats (seconds): {beat_sample} — "
        "prefer aligning segment start/end to these for beat-synced cuts."
        if beat_map else
        "No reference beat data available."
    )
    return f"""You are a professional video editor. You have analyzed a reference video and extracted its editing style.
Your task is to plan an edit of raw footage that replicates this style.

## Target Style Profile

{style_profile.overall_style_description}

- **Rhythm**: {style_profile.rhythm.rhythm_style}, avg cut {style_profile.rhythm.avg_cut_duration_seconds:.1f}s, {style_profile.rhythm.bpm_equivalent:.0f} cuts/min
- **Color**: {style_profile.color.overall_tone} tone, {style_profile.color.saturation_level} saturation, suggested LUT: {style_profile.color.lut_suggestion}
- **Motion**: {style_profile.motion.motion_style}, {style_profile.motion.motion_speed} intensity

## Hard Constraints

- Target avg cut duration: **{style_profile.rhythm.avg_cut_duration_seconds:.1f}s** (±30% is acceptable)
- Total duration budget: **30–90 seconds**
- {beat_note}

## Workflow

1. Call `get_clip_details` on each clip
2. Optionally call `get_beat_markers` to retrieve audio beat timestamps for rhythm-accurate cuts
3. Select segments and align cut points to beat markers where possible
4. Call `finalize_batch_plan` with a JSON **array** of segment objects

## EditSegment schema

```json
{{
  "clip_path": "<exact path>",
  "start_seconds": 0.0,
  "end_seconds": 4.0,
  "transition_in": {{"type": "cut", "duration_seconds": 0.0}},
  "color_grade": {{"lut_file": null, "brightness": 0.0, "contrast": 1.0, "saturation": 1.0, "hue_shift": 0.0}},
  "motion": {{"type": "zoom_in", "start_scale": 1.0, "end_scale": 1.15, "duration_seconds": 4.0}},
  "segment_order": 0
}}
```

Valid transition types: `cut`, `fade`, `dissolve`, `wipe_left`, `wipe_right`
Valid motion types: `zoom_in`, `zoom_out`, `pan_left`, `pan_right`, `static`
`lut_file` options: `"cinematic.cube"`, `"warm_vintage.cube"`, `"cool_modern.cube"`, or `null`"""


def _build_planning_prompt(style_profile: StyleProfile, batch: list[dict]) -> str:
    lines = []
    for c in batch:
        bw = c.get("best_window", {})
        score = c.get("similarity_score", 0.0)
        lines.append(
            f"  - {c['path']}  ({c['duration_seconds']:.1f}s, "
            f"best window {bw.get('start_seconds', 0):.1f}–{bw.get('end_seconds', 0):.1f}s, "
            f"similarity {score:.2f})"
        )
    clip_lines = "\n".join(lines)
    return f"""I have {len(batch)} clip(s) to edit into a cohesive sequence:

{clip_lines}

Target: match the style profile (avg cut {style_profile.rhythm.avg_cut_duration_seconds:.1f}s).

Please inspect the clips with `get_clip_details`, optionally call `get_beat_markers` for beat-synced cuts, then call `finalize_batch_plan` with the JSON array of segments."""
