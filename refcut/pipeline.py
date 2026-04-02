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

        # Stage 2: Extract style with Claude
        console.rule("[bold]Stage 2: Style Extraction (Claude)[/bold]")
        style_profile = extract_style(raw_analysis)

        # Stage 3: Score raw clips
        console.rule("[bold]Stage 3: Clip Analysis[/bold]")
        matcher = ClipMatcher(style_profile)
        clip_inventory = matcher.score_clips(raw_clips)

        # Stage 4: Plan edit with Claude
        console.rule("[bold]Stage 4: Edit Planning (Claude)[/bold]")
        edit_plan = plan_edit(style_profile, clip_inventory)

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
