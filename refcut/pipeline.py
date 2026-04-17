"""Top-level orchestrator: runs all five pipeline stages."""
from pathlib import Path
from rich.console import Console
from rich.panel import Panel

from .analyzer.video_analyzer import VideoAnalyzer
from .intelligence.style_extractor import extract_style
from .matcher.clip_matcher import ClipMatcher
from .intelligence.edit_planner import plan_edit
from .editor.ffmpeg_executor import FFmpegExecutor
from .config import DEFAULT_OUTPUT_PATH

console = Console()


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
    ) -> str:
        """
        Run the full pipeline:
          1. Analyze reference video
          2. Extract style with Claude
          3. Score raw clips
          4. Plan edit with Claude
          5. Render with FFmpeg
        """
        console.print(Panel.fit(
            "[bold cyan]RefCut AI[/bold cyan] — Intelligent Video Editor",
            border_style="cyan",
        ))

        # Validate inputs
        if not Path(reference_video).exists():
            raise FileNotFoundError(f"Reference video not found: {reference_video}")
        for clip in raw_clips:
            if not Path(clip).exists():
                raise FileNotFoundError(f"Raw clip not found: {clip}")

        # Stage 1: Analyze reference video
        console.rule("[bold]Stage 1: Video Analysis[/bold]")
        analyzer = VideoAnalyzer()
        raw_analysis = analyzer.analyze(reference_video)

        if verbose:
            r = raw_analysis["rhythm"]
            console.print(
                f"  Scenes: {r.get('scene_count', 0)} | "
                f"Avg cut: {r.get('avg_cut_duration', 0):.2f}s | "
                f"CPM: {r.get('bpm_equivalent', 0):.1f}"
            )

        # Stage 2: Extract style with GPT-4o mini
        console.rule("[bold]Stage 2: Style Extraction (GPT-4o mini)[/bold]")
        style_profile = extract_style(raw_analysis)

        # Stage 3: Score raw clips
        console.rule("[bold]Stage 3: Clip Analysis[/bold]")
        matcher = ClipMatcher(style_profile)
        clip_inventory = matcher.score_clips(raw_clips)

        # Stage 4: Plan edit with GPT-4o mini
        console.rule("[bold]Stage 4: Edit Planning (GPT-4o mini)[/bold]")
        edit_plan = plan_edit(style_profile, clip_inventory)

        # Inject per-channel color correction gains computed from reference vs
        # clip channel averages. This is done mathematically here rather than
        # relying on the AI, because the AI cannot compute exact pixel ratios.
        ref_color = raw_analysis.get("color", {})
        ref_r = max(ref_color.get("avg_r", 0.5), 0.01)
        ref_g = max(ref_color.get("avg_g", 0.5), 0.01)
        ref_b = max(ref_color.get("avg_b", 0.5), 0.01)
        clip_color_map = {c["path"]: c.get("color", {}) for c in clip_inventory}
        for seg in edit_plan.segments:
            cc = clip_color_map.get(seg.clip_path, {})
            clip_r = max(cc.get("avg_r", ref_r), 0.01)
            clip_g = max(cc.get("avg_g", ref_g), 0.01)
            clip_b = max(cc.get("avg_b", ref_b), 0.01)
            seg.color_grade.r_gain = ref_r / clip_r
            seg.color_grade.g_gain = ref_g / clip_g
            seg.color_grade.b_gain = ref_b / clip_b

        if verbose:
            console.print(f"  Segments: {len(edit_plan.segments)}")
            console.print(f"  Notes: {edit_plan.style_notes}")

        # Stage 5: Render with FFmpeg
        console.rule("[bold]Stage 5: Rendering[/bold]")
        executor = FFmpegExecutor(luts_dir=self.luts_dir)
        result = executor.execute(edit_plan, output_path)

        console.print(Panel.fit(
            f"[bold green]Done![/bold green] Output: [cyan]{result}[/cyan]",
            border_style="green",
        ))

        return result
