"""Top-level orchestrator: runs all five pipeline stages."""
import math
from pathlib import Path
from typing import Callable
from rich.console import Console
from rich.panel import Panel

from .analyzer.video_analyzer import VideoAnalyzer
from .intelligence.style_extractor import extract_style
from .matcher.clip_matcher import ClipMatcher
from .intelligence.edit_planner import plan_edit
from .editor.ffmpeg_executor import FFmpegExecutor
from .editor.quality_checker import QualityChecker
from .models.edit_plan import ColorGrade
from .config import DEFAULT_OUTPUT_PATH

console = Console()

ProgressCallback = Callable[[str, int, int], None]  # (stage_name, current, total)


class RefCutPipeline:
    """End-to-end RefCut AI pipeline."""

    def __init__(self, luts_dir: str = "luts"):
        self.luts_dir = luts_dir

    def run(
        self,
        reference_video: str,
        raw_clips: list[str],
        output_path: str = DEFAULT_OUTPUT_PATH,
        verbose: bool = False,
        progress_callback: ProgressCallback | None = None,
        skip_quality_check: bool = False,
    ) -> str:
        """
        Run the full pipeline:
          1. Analyze reference video (adaptive sampling, cache, parallel)
          2. Extract style with GPT-4o mini (LAB + beat metrics)
          3. Score raw clips (chunk analysis, cosine similarity, beat align)
          4. Plan edit with GPT-4o mini (batched, no iteration ceiling)
          4.5 Inject LAB Reinhard color grades + shadow/highlight matching
          5. Render with FFmpeg (ProcessPool + chunked xfade)
          6. Quality check (frame count, black frames, AV sync, delta-E)

        Returns the output path on success.
        Raises on unrecoverable errors; structured error messages identify
        the failing stage so callers can checkpoint and resume.
        """
        _total_stages = 6
        console.print(Panel.fit(
            "[bold cyan]RefCut AI[/bold cyan] — Intelligent Video Editor",
            border_style="cyan",
        ))

        def _progress(stage: str, step: int) -> None:
            if progress_callback:
                progress_callback(stage, step, _total_stages)

        # Validate inputs
        if not Path(reference_video).exists():
            raise FileNotFoundError(f"Reference video not found: {reference_video}")
        for clip in raw_clips:
            if not Path(clip).exists():
                raise FileNotFoundError(f"Raw clip not found: {clip}")

        # ── Stage 1: Analyze reference video ─────────────────────────────────
        console.rule("[bold]Stage 1: Video Analysis[/bold]")
        _progress("analysis", 1)
        try:
            analyzer = VideoAnalyzer()
            raw_analysis = analyzer.analyze(reference_video)
        except Exception as exc:
            raise RuntimeError(f"[Stage 1] Video analysis failed: {exc}") from exc

        if verbose:
            r = raw_analysis["rhythm"]
            console.print(
                f"  Scenes: {r.get('scene_count', 0)} | "
                f"Avg cut: {r.get('avg_cut_duration', 0):.2f}s | "
                f"CPM: {r.get('bpm_equivalent', 0):.1f} | "
                f"Beats: {len(raw_analysis.get('beat_map', []))}"
            )

        # ── Stage 2: Extract style ────────────────────────────────────────────
        console.rule("[bold]Stage 2: Style Extraction (GPT-4o mini)[/bold]")
        _progress("style_extraction", 2)
        try:
            style_profile = extract_style(raw_analysis)
        except Exception as exc:
            raise RuntimeError(f"[Stage 2] Style extraction failed: {exc}") from exc

        # ── Stage 3: Score raw clips ──────────────────────────────────────────
        console.rule("[bold]Stage 3: Clip Analysis[/bold]")
        _progress("clip_analysis", 3)
        try:
            matcher = ClipMatcher(style_profile)
            clip_inventory = matcher.score_clips(raw_clips)
        except Exception as exc:
            raise RuntimeError(f"[Stage 3] Clip analysis failed: {exc}") from exc

        # ── Stage 4: Plan edit ────────────────────────────────────────────────
        console.rule("[bold]Stage 4: Edit Planning (GPT-4o mini)[/bold]")
        _progress("edit_planning", 4)
        try:
            beat_map = raw_analysis.get("beat_map", [])
            edit_plan = plan_edit(style_profile, clip_inventory, beat_map=beat_map)
        except Exception as exc:
            raise RuntimeError(f"[Stage 4] Edit planning failed: {exc}") from exc

        # ── Stage 4.5: LAB Reinhard color injection ───────────────────────────
        console.rule("[bold]Stage 4.5: Color Grade Injection[/bold]")
        _progress("color_injection", 4)
        ref_color = raw_analysis.get("color", {})
        clip_color_map = {c["path"]: c.get("color", {}) for c in clip_inventory}

        for seg in edit_plan.segments:
            clip_color = clip_color_map.get(seg.clip_path, {})
            grade = _compute_reinhard_grade(ref_color, clip_color)
            seg.color_grade.brightness       = grade["brightness"]
            seg.color_grade.contrast         = grade["contrast"]
            seg.color_grade.saturation       = grade["saturation"]
            seg.color_grade.r_gain           = grade["r_gain"]
            seg.color_grade.g_gain           = grade["g_gain"]
            seg.color_grade.b_gain           = grade["b_gain"]
            seg.color_grade.shadow_lift_r    = grade["shadow_lift_r"]
            seg.color_grade.shadow_lift_g    = grade["shadow_lift_g"]
            seg.color_grade.shadow_lift_b    = grade["shadow_lift_b"]
            seg.color_grade.highlight_gain_r = grade["highlight_gain_r"]
            seg.color_grade.highlight_gain_g = grade["highlight_gain_g"]
            seg.color_grade.highlight_gain_b = grade["highlight_gain_b"]

        if verbose:
            console.print(f"  Segments: {len(edit_plan.segments)}")
            console.print(f"  Notes: {edit_plan.style_notes}")

        # ── Stage 5: Render ───────────────────────────────────────────────────
        console.rule("[bold]Stage 5: Rendering[/bold]")
        _progress("rendering", 5)
        try:
            executor = FFmpegExecutor(luts_dir=self.luts_dir)
            result = executor.execute(edit_plan, output_path)
        except Exception as exc:
            raise RuntimeError(f"[Stage 5] Rendering failed: {exc}") from exc

        # ── Stage 6: Quality check ────────────────────────────────────────────
        if not skip_quality_check:
            console.rule("[bold]Stage 6: Quality Check[/bold]")
            _progress("quality_check", 6)
            checker = QualityChecker()
            qc = checker.check(result, edit_plan, reference_path=reference_video)

            if qc.get("needs_regrade"):
                console.print("[yellow]Re-grading output with boosted saturation...[/yellow]")
                result = _regrade_output(
                    result, output_path, executor, edit_plan, ref_color, clip_color_map
                )

        console.print(Panel.fit(
            f"[bold green]Done![/bold green] Output: [cyan]{result}[/cyan]",
            border_style="green",
        ))
        return result


# ── LAB Reinhard color grade computation ─────────────────────────────────────

def _compute_reinhard_grade(ref_color: dict, clip_color: dict) -> dict:
    """
    Compute ColorGrade parameters using LAB Reinhard color transfer.

    Maps LAB L* → brightness/contrast, LAB chroma → saturation,
    RGB means → per-channel gains, and tone-range stats → shadow lift
    / highlight gain to prevent blown whites and crushed blacks.
    """
    # ── Brightness/contrast from L* channel ───────────────────────────────
    ref_L  = ref_color.get("lab_L_mean",  50.0)
    clip_L = clip_color.get("lab_L_mean", 50.0)
    ref_L_std  = max(ref_color.get("lab_L_std",  10.0), 0.5)
    clip_L_std = max(clip_color.get("lab_L_std", 10.0), 0.5)

    # brightness: L* offset scaled to FFmpeg's -1…+1 range
    brightness = max(-0.4, min(0.4, (ref_L - clip_L) / 100.0))
    # contrast: std ratio, clamped to prevent extreme values
    contrast = max(0.6, min(1.8, ref_L_std / clip_L_std))

    # ── Saturation from LAB chroma ─────────────────────────────────────────
    ref_chroma  = max(ref_color.get("lab_chroma_mean",  20.0), 1.0)
    clip_chroma = max(clip_color.get("lab_chroma_mean", 20.0), 1.0)
    saturation = max(0.3, min(2.5, ref_chroma / clip_chroma))

    # ── Per-channel RGB gains (colour cast transfer) ───────────────────────
    def _safe_ratio(ref_val: float, clip_val: float) -> float:
        return max(0.5, min(2.0, max(ref_val, 0.01) / max(clip_val, 0.01)))

    r_gain = _safe_ratio(ref_color.get("avg_r", 0.5), clip_color.get("avg_r", 0.5))
    g_gain = _safe_ratio(ref_color.get("avg_g", 0.5), clip_color.get("avg_g", 0.5))
    b_gain = _safe_ratio(ref_color.get("avg_b", 0.5), clip_color.get("avg_b", 0.5))

    # ── Shadow lift / highlight gain (tone-range matching) ─────────────────
    # Estimate shadow (dark) level from (mean - std) in each channel.
    # A positive lift raises the black point to match the reference.
    def _lift(ref_mean: float, ref_std: float, clip_mean: float, clip_std: float) -> float:
        ref_shadow  = max(0.0, ref_mean  - ref_std)
        clip_shadow = max(0.0, clip_mean - clip_std)
        lift = (ref_shadow - clip_shadow) / 255.0  # normalised 0–1
        return max(0.0, min(0.15, lift))

    def _gain(ref_mean: float, ref_std: float, clip_mean: float, clip_std: float) -> float:
        ref_hi  = min(1.0, (ref_mean  + ref_std) / 255.0)
        clip_hi = min(1.0, (clip_mean + clip_std) / 255.0)
        if clip_hi < 0.01:
            return 1.0
        gain = ref_hi / clip_hi
        return max(0.7, min(1.3, gain))

    # Use RGB means as proxy for per-channel tone range
    ref_r_mean  = ref_color.get("avg_r",  0.5) * 255
    ref_g_mean  = ref_color.get("avg_g",  0.5) * 255
    ref_b_mean  = ref_color.get("avg_b",  0.5) * 255
    clip_r_mean = clip_color.get("avg_r", 0.5) * 255
    clip_g_mean = clip_color.get("avg_g", 0.5) * 255
    clip_b_mean = clip_color.get("avg_b", 0.5) * 255

    # Use per-channel std from LAB L_std as rough proxy (real per-channel std
    # is not stored separately, so use L* std as a uniform approximation)
    ref_std_proxy  = ref_color.get("lab_L_std",  20.0) / 100.0 * 255
    clip_std_proxy = clip_color.get("lab_L_std", 20.0) / 100.0 * 255

    shadow_lift_r = _lift(ref_r_mean, ref_std_proxy, clip_r_mean, clip_std_proxy)
    shadow_lift_g = _lift(ref_g_mean, ref_std_proxy, clip_g_mean, clip_std_proxy)
    shadow_lift_b = _lift(ref_b_mean, ref_std_proxy, clip_b_mean, clip_std_proxy)

    highlight_gain_r = _gain(ref_r_mean, ref_std_proxy, clip_r_mean, clip_std_proxy)
    highlight_gain_g = _gain(ref_g_mean, ref_std_proxy, clip_g_mean, clip_std_proxy)
    highlight_gain_b = _gain(ref_b_mean, ref_std_proxy, clip_b_mean, clip_std_proxy)

    return {
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "r_gain": r_gain,
        "g_gain": g_gain,
        "b_gain": b_gain,
        "shadow_lift_r": shadow_lift_r,
        "shadow_lift_g": shadow_lift_g,
        "shadow_lift_b": shadow_lift_b,
        "highlight_gain_r": highlight_gain_r,
        "highlight_gain_g": highlight_gain_g,
        "highlight_gain_b": highlight_gain_b,
    }


# ── Re-grade pass ─────────────────────────────────────────────────────────────

def _regrade_output(
    current_output: str,
    final_output: str,
    executor: FFmpegExecutor,
    edit_plan,
    ref_color: dict,
    clip_color_map: dict,
) -> str:
    """
    Boost saturation on each segment's color grade and re-render.
    Called only when quality check reports delta-E above threshold.
    """
    import tempfile, shutil
    from pathlib import Path as _Path

    for seg in edit_plan.segments:
        clip_color = clip_color_map.get(seg.clip_path, {})
        grade = _compute_reinhard_grade(ref_color, clip_color)
        # Boost saturation by 20% for re-grade pass
        grade["saturation"] = min(3.0, grade["saturation"] * 1.2)
        seg.color_grade.brightness       = grade["brightness"]
        seg.color_grade.contrast         = grade["contrast"]
        seg.color_grade.saturation       = grade["saturation"]
        seg.color_grade.r_gain           = grade["r_gain"]
        seg.color_grade.g_gain           = grade["g_gain"]
        seg.color_grade.b_gain           = grade["b_gain"]
        seg.color_grade.shadow_lift_r    = grade["shadow_lift_r"]
        seg.color_grade.shadow_lift_g    = grade["shadow_lift_g"]
        seg.color_grade.shadow_lift_b    = grade["shadow_lift_b"]
        seg.color_grade.highlight_gain_r = grade["highlight_gain_r"]
        seg.color_grade.highlight_gain_g = grade["highlight_gain_g"]
        seg.color_grade.highlight_gain_b = grade["highlight_gain_b"]

    # Write to a tmp path, then replace final output
    tmp_output = final_output + ".regrade.mp4"
    executor.execute(edit_plan, tmp_output)
    _Path(final_output).unlink(missing_ok=True)
    shutil.move(tmp_output, final_output)
    return final_output
