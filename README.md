```markdown
# RefCut Core (`refcut/`)

`refcut` is the core engine of RefCut AI: it analyzes a reference video, extracts style with Claude, scores input clips, builds an edit plan, and renders the final output with FFmpeg.

## What This Package Does

The pipeline runs in 5 stages:

1. **Analyze reference video** (scene rhythm, color tone, motion)
2. **Extract style profile** using Anthropic (`StyleProfile`)
3. **Analyze and score raw clips** against the style
4. **Generate edit plan** using Anthropic tools (`EditPlan`)
5. **Render output** with FFmpeg (motion + color + concatenation)

---

## Package Structure

```text
refcut/
├── __init__.py
├── config.py
├── pipeline.py
├── analyzer/
│   ├── __init__.py
│   ├── video_analyzer.py
│   ├── scene_detector.py
│   ├── color_analyzer.py
│   └── motion_analyzer.py
├── intelligence/
│   ├── __init__.py
│   ├── style_extractor.py
│   └── edit_planner.py
├── matcher/
│   ├── __init__.py
│   └── clip_matcher.py
├── editor/
│   ├── __init__.py
│   ├── ffmpeg_executor.py
│   ├── color_grader.py
│   ├── motion_applier.py
│   └── transition_builder.py
└── models/
    ├── __init__.py
    ├── style_profile.py
    └── edit_plan.py
```

---

## Module Breakdown

### `pipeline.py`
Top-level orchestrator (`RefCutPipeline`) that coordinates all five stages end-to-end.

### `config.py`
Runtime defaults and environment config:
- `ANTHROPIC_API_KEY` (from `.env`)
- model name (`MODEL`)
- analyzer sampling rates
- default output settings

### `analyzer/`
Low-level video signal extraction:
- **`scene_detector.py`**: scene/cut detection (PySceneDetect + fallback frame diff)
- **`color_analyzer.py`**: HSV metrics, warmth/coolness, dominant hue
- **`motion_analyzer.py`**: optical flow for zoom/pan/motion intensity
- **`video_analyzer.py`**: orchestrates all analyzer outputs into a raw analysis dict

### `models/`
Pydantic contracts used across pipeline:
- **`StyleProfile`** (`RhythmProfile`, `ColorProfile`, `MotionProfile`)
- **`EditPlan`** (`EditSegment`, `Transition`, `ColorGrade`, `MotionInstruction`)

### `intelligence/`
Anthropic-driven decision stages:
- **`style_extractor.py`**: converts raw analysis -> strict `StyleProfile`
- **`edit_planner.py`**: tool-using planner that inspects clip inventory and returns strict `EditPlan`

### `matcher/clip_matcher.py`
Analyzes each raw clip and builds an inventory used by the planner.

### `editor/`
Final render layer:
- **`ffmpeg_executor.py`**: renders segment files and concatenates final output
- **`color_grader.py`**: builds LUT/eq/hue FFmpeg filters
- **`motion_applier.py`**: builds zoom/pan FFmpeg filter
- **`transition_builder.py`**: transition filter helper (currently separate utility)

---

## Inputs and Outputs

### Inputs
- `reference_video`: video whose editing style should be learned
- `raw_clips[]`: clips to be transformed into final output

### Outputs
- Generated edited video (`.mp4`)
- Intermediate artifacts are handled in temp dirs during render

---

## Environment Variables

Create `.env`:

```env
ANTHROPIC_API_KEY=your_key_here
```

---

## Typical Usage

### CLI
```bash
python cli.py reference.mp4 clip1.mp4 clip2.mp4 -o output.mp4 -v
```

### Programmatic
```python
from refcut.pipeline import RefCutPipeline

pipeline = RefCutPipeline(luts_dir="luts")
result = pipeline.run(
    reference_video="reference.mp4",
    raw_clips=["clip1.mp4", "clip2.mp4"],
    output_path="output.mp4",
    verbose=True,
)
print(result)
```

---

## Dependencies (Core)

- `anthropic`
- `opencv-python`
- `scenedetect[opencv]`
- `numpy`
- `pydantic`
- `python-dotenv`
- `rich`
- FFmpeg installed on system (`brew install ffmpeg` on macOS)

---

## Tests

Current tests cover:
- model validation (`tests/test_models.py`)
- rhythm metrics (`tests/test_scene_detector.py`)

Run:
```bash
pytest -q
```

---

## Notes / Current Behavior

- Rendering currently applies **motion + color + scale/pad** per segment and then concatenates.
- `transition_builder.py` exists for transition filter construction, but transitions are not yet fully integrated into final render assembly.
- `output_resolution` from `EditPlan` is defined, while segment rendering currently scales to 1920x1080 in executor logic.
```

If you want, I can also generate a shorter “GitHub profile-style” README version (with badges and quickstart-first layout).
