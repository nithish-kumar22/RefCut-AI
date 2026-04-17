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

# Map EditPlan transition types to FFmpeg xfade transition names
_XFADE_MAP = {
    "fade":       "fade",
    "dissolve":   "fade",
    "wipe_left":  "slideleft",
    "wipe_right": "slideright",
}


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

        with tempfile.TemporaryDirectory() as tmpdir:
            segment_files = []
            for i, seg in enumerate(segments):
                tmp_file = str(Path(tmpdir) / f"seg_{i:03d}.mp4")
                self._render_segment(seg, tmp_file, plan.output_fps)
                segment_files.append(tmp_file)

            self._concatenate(segment_files, segments, output_path, plan)

        console.print(f"[green]✓ Output saved:[/green] {output_path}")
        return output_path

    # ── Segment rendering ─────────────────────────────────────────────────

    def _render_segment(self, seg: EditSegment, output: str, fps: int) -> None:
        """Render a single segment with color grade and motion applied."""
        duration = seg.end_seconds - seg.start_seconds
        if duration <= 0:
            raise ValueError(f"Invalid segment duration: {duration}")

        filters = []

        motion_filter = build_motion_filter(seg.motion, fps)
        if motion_filter:
            filters.append(motion_filter)

        color_filter = build_color_filter(seg.color_grade, self.luts_dir)
        if color_filter:
            filters.append(color_filter)

        # Always scale to output resolution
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

    # ── Concatenation ─────────────────────────────────────────────────────

    def _concatenate(
        self,
        segment_files: list[str],
        segments: list[EditSegment],
        output: str,
        plan: EditPlan,
    ) -> None:
        """Concatenate segments, applying xfade transitions where specified."""
        if len(segment_files) == 1:
            shutil.copy(segment_files[0], output)
            return

        durations = [seg.end_seconds - seg.start_seconds for seg in segments]
        transitions = [seg.transition_in for seg in segments]

        # Check whether any non-cut transition is requested (skip index 0 —
        # the first segment has no predecessor to transition from)
        has_xfade = any(
            t.type != "cut" and t.duration_seconds > 0
            for t in transitions[1:]
        )

        if has_xfade:
            self._xfade_concat(segment_files, segments, durations, output, plan)
        else:
            self._simple_concat(segment_files, output, plan)

    def _simple_concat(
        self, segment_files: list[str], output: str, plan: EditPlan
    ) -> None:
        """Fast concat with no transitions (all hard cuts)."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as f:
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

    def _xfade_concat(
        self,
        segment_files: list[str],
        segments: list[EditSegment],
        durations: list[float],
        output: str,
        plan: EditPlan,
    ) -> None:
        """Concat with FFmpeg xfade filter for dissolve/fade/wipe transitions."""
        n = len(segment_files)

        # Build -i arguments
        input_args: list[str] = []
        for sf in segment_files:
            input_args.extend(["-i", sf])

        # Chain xfade filters.
        # cumulative_offset tracks where the next xfade starts in the
        # timeline of the output stream (accounting for overlap).
        filter_parts: list[str] = []
        prev_label = "0:v"
        cumulative_offset = durations[0]

        for i in range(1, n):
            t = segments[i].transition_in
            out_label = f"xf{i}"

            if t.type != "cut" and t.duration_seconds > 0:
                xf_name = _XFADE_MAP.get(t.type, "fade")
                # offset = point in the output timeline where xfade begins
                offset = max(0.0, cumulative_offset - t.duration_seconds)
                filter_parts.append(
                    f"[{prev_label}][{i}:v]xfade=transition={xf_name}"
                    f":duration={t.duration_seconds:.3f}:offset={offset:.3f}"
                    f"[{out_label}]"
                )
                cumulative_offset += durations[i] - t.duration_seconds
            else:
                # Hard cut — use a near-instant fade (40 ms) to keep the
                # filter chain consistent when mixed with real xfades
                offset = max(0.0, cumulative_offset - 0.04)
                filter_parts.append(
                    f"[{prev_label}][{i}:v]xfade=transition=fade"
                    f":duration=0.04:offset={offset:.3f}[{out_label}]"
                )
                cumulative_offset += durations[i] - 0.04

            prev_label = out_label

        filter_complex = ";".join(filter_parts)

        cmd = [
            "ffmpeg", "-y",
            *input_args,
            "-filter_complex", filter_complex,
            "-map", f"[{prev_label}]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-movflags", "+faststart",
            output,
        ]
        self._run(cmd)

    # ── Helpers ───────────────────────────────────────────────────────────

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
