"""Stage 5: Execute the EditPlan using FFmpeg."""
import subprocess
import shutil
import tempfile
from pathlib import Path
from rich.console import Console

from refcut.models.edit_plan import EditPlan, EditSegment
from .color_grader import build_color_filter
from .motion_applier import build_motion_filter

console = Console()


class FFmpegExecutor:
    """Translates an EditPlan into an FFmpeg command and renders the output."""

    def __init__(self, luts_dir: str = "luts"):
        self.luts_dir = luts_dir
        self._check_ffmpeg()

    def execute(self, plan: EditPlan, output_path: str) -> str:
        """Render the EditPlan to output_path. Returns the output path."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        segments = sorted(plan.segments, key=lambda s: s.segment_order)

        console.print(f"[cyan]Rendering {len(segments)} segments...[/cyan]")

        # Process each segment to an intermediate temp file
        with tempfile.TemporaryDirectory() as tmpdir:
            segment_files = []
            for i, seg in enumerate(segments):
                tmp_file = str(Path(tmpdir) / f"seg_{i:03d}.mp4")
                self._render_segment(seg, tmp_file, plan.output_fps)
                segment_files.append(tmp_file)

            # Concatenate all segments
            self._concatenate(segment_files, output_path, plan)

        console.print(f"[green]✓ Output saved:[/green] {output_path}")
        return output_path

    def _render_segment(self, seg: EditSegment, output: str, fps: int) -> None:
        """Render a single segment with color grade and motion applied."""
        duration = seg.end_seconds - seg.start_seconds
        if duration <= 0:
            raise ValueError(f"Invalid segment duration: {duration}")

        # Build filter chain
        filters = []

        motion_filter = build_motion_filter(seg.motion, fps)
        if motion_filter:
            filters.append(motion_filter)

        color_filter = build_color_filter(seg.color_grade, self.luts_dir)
        if color_filter:
            filters.append(color_filter)

        # Scale to output resolution
        filters.append("scale=1920:1080:force_original_aspect_ratio=decrease")
        filters.append("pad=1920:1080:(ow-iw)/2:(oh-ih)/2")

        vf = ",".join(filters) if filters else "scale=1920:1080"

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(seg.start_seconds),
            "-i", seg.clip_path,
            "-t", str(duration),
            "-vf", vf,
            "-r", str(fps),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            output,
        ]
        self._run(cmd)

    def _concatenate(self, segment_files: list[str], output: str, plan: EditPlan) -> None:
        """Concatenate segment files into the final output."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            for sf in segment_files:
                f.write(f"file '{sf}'\n")
            concat_list = f.name

        cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", concat_list,
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            output,
        ]
        self._run(cmd)
        Path(concat_list).unlink(missing_ok=True)

    def _run(self, cmd: list[str]) -> None:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg failed:\n{result.stderr.decode()[-2000:]}"
            )

    @staticmethod
    def _check_ffmpeg() -> None:
        if not shutil.which("ffmpeg"):
            raise RuntimeError(
                "FFmpeg not found. Install with: brew install ffmpeg"
            )
