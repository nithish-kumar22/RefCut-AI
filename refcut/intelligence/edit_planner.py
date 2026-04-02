"""Stage 4: Use Claude with tools to plan the edit sequence."""
import json
from rich.console import Console

import anthropic

from refcut.models.style_profile import StyleProfile
from refcut.models.edit_plan import EditPlan
from refcut.config import MODEL

console = Console()

# ── Tool schemas (plain dicts — fully JSON-serializable) ──────────────────

TOOLS = [
    {
        "name": "get_clip_details",
        "description": (
            "Get detailed analysis for a specific clip to evaluate for inclusion "
            "in the edit. Returns duration, color, motion, and scene metrics."
        ),
        "input_schema": {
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
    {
        "name": "finalize_edit_plan",
        "description": (
            "Submit the final edit plan when all segments have been decided. "
            "The plan_json must conform to the EditPlan schema."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "plan_json": {
                    "type": "string",
                    "description": "JSON string conforming to the EditPlan schema.",
                }
            },
            "required": ["plan_json"],
        },
    },
]


# ── Tool execution ────────────────────────────────────────────────────────

def _execute_tool(name: str, input_data: dict, clip_inventory: list[dict]) -> str:
    if name == "get_clip_details":
        clip_path = input_data.get("clip_path", "")
        for clip in clip_inventory:
            if clip["path"] == clip_path:
                # Return JSON-safe subset
                safe = {k: v for k, v in clip.items() if k not in ("color", "motion", "rhythm")}
                safe["color"]  = {k: v for k, v in clip.get("color", {}).items()
                                  if not isinstance(v, list)}
                safe["motion"] = clip.get("motion", {})
                safe["rhythm"] = {k: v for k, v in clip.get("rhythm", {}).items()
                                  if k != "cut_intervals"}
                return json.dumps(safe, indent=2)
        return json.dumps({"error": f"Clip not found: {clip_path}"})

    if name == "finalize_edit_plan":
        plan_json = input_data.get("plan_json", "")
        try:
            data = json.loads(plan_json)
            return json.dumps({"status": "accepted", "segment_count": len(data.get("segments", []))})
        except json.JSONDecodeError as e:
            return json.dumps({"status": "error", "message": f"Invalid JSON: {e}"})

    return json.dumps({"error": f"Unknown tool: {name}"})


# ── Content serialization ─────────────────────────────────────────────────

def _content_to_messages(content) -> list[dict]:
    """Convert a list of SDK content blocks to plain JSON-serializable dicts."""
    result = []
    for block in content:
        if hasattr(block, "type"):
            if block.type == "text":
                result.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                result.append({
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                })
            elif block.type == "thinking":
                result.append({"type": "thinking", "thinking": block.thinking,
                               "signature": getattr(block, "signature", "")})
        else:
            # already a dict
            result.append(block)
    return result


# ── Main planner ──────────────────────────────────────────────────────────

def plan_edit(style_profile: StyleProfile, clip_inventory: list[dict]) -> EditPlan:
    """Use Claude with tools to plan how to cut and arrange clips."""
    client = anthropic.Anthropic()
    console.print("[cyan]Planning edit with Claude...[/cyan]")

    messages = [{"role": "user", "content": _build_planning_prompt(style_profile, clip_inventory)}]
    finalized_plan: dict | None = None

    for iteration in range(12):
        response = client.messages.create(
            model=MODEL,
            max_tokens=8000,
            thinking={"type": "adaptive"},
            system=_build_system_prompt(style_profile),
            tools=TOOLS,
            messages=messages,
        )

        # Serialize response content to plain dicts before storing
        assistant_content = _content_to_messages(response.content)
        messages.append({"role": "assistant", "content": assistant_content})

        if response.stop_reason == "end_turn":
            break

        # Process tool calls
        tool_results = []
        for block in assistant_content:
            if block.get("type") == "tool_use":
                result = _execute_tool(block["name"], block["input"], clip_inventory)

                # Capture finalized plan
                if block["name"] == "finalize_edit_plan":
                    try:
                        r = json.loads(result)
                        if r.get("status") == "accepted":
                            raw = json.loads(block["input"]["plan_json"])
                            finalized_plan = raw
                    except Exception:
                        pass

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": result,
                })

        if tool_results:
            messages.append({"role": "user", "content": tool_results})

        if finalized_plan is not None:
            break

    if finalized_plan is None:
        raise RuntimeError("Claude did not finalize an edit plan")

    plan = EditPlan.model_validate(finalized_plan)
    console.print(f"[green]✓ Edit plan created:[/green] {len(plan.segments)} segments, "
                  f"~{plan.total_duration_estimate_seconds:.1f}s")
    return plan


# ── Prompt builders ───────────────────────────────────────────────────────

def _build_system_prompt(style_profile: StyleProfile) -> str:
    return f"""You are a professional video editor. You have analyzed a reference video and extracted its editing style.
Your task is to plan an edit of raw footage that replicates this style.

## Target Style Profile

{style_profile.overall_style_description}

- **Rhythm**: {style_profile.rhythm.rhythm_style}, avg cut {style_profile.rhythm.avg_cut_duration_seconds:.1f}s, {style_profile.rhythm.bpm_equivalent:.0f} cuts/min
- **Color**: {style_profile.color.overall_tone} tone, {style_profile.color.saturation_level} saturation, suggested LUT: {style_profile.color.lut_suggestion}
- **Motion**: {style_profile.motion.motion_style}, {style_profile.motion.motion_speed} intensity

## Workflow

1. Call `get_clip_details` to inspect each available clip
2. Select the best segments from each clip
3. Order and pace them to match the target rhythm ({style_profile.rhythm.avg_cut_duration_seconds:.1f}s avg cut)
4. Assign matching color grades and motion
5. Call `finalize_edit_plan` with the complete plan JSON

## EditPlan JSON schema

```json
{{
  "segments": [
    {{
      "clip_path": "<exact path from inventory>",
      "start_seconds": 0.0,
      "end_seconds": 4.0,
      "transition_in": {{"type": "cut", "duration_seconds": 0.0}},
      "color_grade": {{"lut_file": null, "brightness": 0.0, "contrast": 1.0, "saturation": 1.0, "hue_shift": 0.0}},
      "motion": {{"type": "zoom_in", "start_scale": 1.0, "end_scale": 1.15, "duration_seconds": 4.0}},
      "segment_order": 0
    }}
  ],
  "output_resolution": "1920x1080",
  "output_fps": 30,
  "total_duration_estimate_seconds": 30.0,
  "style_notes": "Brief description of edit choices"
}}
```

Valid transition types: `cut`, `fade`, `dissolve`, `wipe_left`, `wipe_right`
Valid motion types: `zoom_in`, `zoom_out`, `pan_left`, `pan_right`, `static`
`lut_file` options: `"cinematic.cube"`, `"warm_vintage.cube"`, `"cool_modern.cube"`, or `null`"""


def _build_planning_prompt(style_profile: StyleProfile, clip_inventory: list[dict]) -> str:
    clip_lines = "\n".join(
        f"  - {c['path']}  ({c['duration_seconds']:.1f}s)"
        for c in clip_inventory
    )
    return f"""I have {len(clip_inventory)} raw clip(s) to edit into a cohesive video:

{clip_lines}

Target: 30–60 second edit matching the style profile (avg cut {style_profile.rhythm.avg_cut_duration_seconds:.1f}s).

Please inspect the clips with `get_clip_details`, then call `finalize_edit_plan` with a complete JSON edit plan."""
