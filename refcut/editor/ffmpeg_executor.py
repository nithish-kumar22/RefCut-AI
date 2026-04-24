"""Stage 5: Execute the EditPlan using FFmpeg."""
import os
import subprocess
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from rich.console import Console

from refcut.models.edit_plan import EditPlan, EditSegment
from .color_grader import build_color_filter
from .motion_applier import build_motion_filter

console = Console()

_XFADE_MAP = {
    "fade":       "fade",
    "dissolve":   "fade",
    "wipe_left":  "slideleft",
    "wipe_right": "slideright",
}

_MAX_RENDER_WORKERS = max(1, (os.cpu_count() or 2) - 1)

# H.264 flags required for playback on all phones and browsers.
# yuv420p   — 8-bit 4:2:0; phones reject 10-bit or 4:4:4 sources.
# baseline  — widest device support (no B-frames, no CABAC).
# level 3.1 — covers 1280×720@30 and 1920×1080@30 on all modern phones.
# faststart — moov atom first so the file streams without buffering.
_MOBILE_FLAGS: list[str] = [
    "-pix_fmt", "yuv420p",
    "-profile:v", "baseline",
    "-level:v", "3.1",
    "-movflags", "+faststart",
]


class FFmpegExecutor:
    """Translates an EditPlan into an FFmpeg command and renders the output."""

    def __init__(self, luts_dir: str = "luts"):
        self.luts_dir = luts_dir
        self._check_ffmpeg()

    def execute(self, plan: EditPlan, output_path: str) -> str:
        """Render the EditPlan to output_path. Returns the output path."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        segments = sorted(plan.segments, key=lambda s: s.segment_order)

        console.print(
            f"[cyan]Rendering {len(segments)} segments "
            f"({_MAX_RENDER_WORKERS} parallel worker(s))...[/cyan]"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            segment_files = self._render_all_parallel(
                segments, tmpdir, plan.output_fps
            )
            self._concatenate(segment_files, segments, output_path, plan)

        console.print(f"[green]✓ Output saved:[/green] {output_path}")
        return output_path

    # ── Parallel segment rendering ────────────────────────────────────────────

    def _render_all_parallel(
        self,
        segments: list[EditSegment],
        tmpdir: str,
        fps: int,
    ) -> list[str]:
        """Render each segment in its own process, return ordered file list."""
        tasks = [
            (i, seg, str(Path(tmpdir) / f"seg_{i:03d}.mp4"), fps, self.luts_dir)
            for i, seg in enumerate(segments)
        ]
        results: dict[int, str] = {}

        with ProcessPoolExecutor(max_workers=_MAX_RENDER_WORKERS) as pool:
            futures = {
                pool.submit(_render_segment_worker, *t): t[0]
                for t in tasks
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                out_file = fut.result()  # raises on error
                results[idx] = out_file
                console.print(f"[dim]  Segment {idx + 1}/{len(tasks)} rendered[/dim]")

        return [results[i] for i in range(len(segments))]

    # ── Concatenation ─────────────────────────────────────────────────────────

    def _concatenate(
        self,
        segment_files: list[str],
        segments: list[EditSegment],
        output: str,
        plan: EditPlan,
    ) -> None:
        if len(segment_files) == 1:
            shutil.copy(segment_files[0], output)
            return

        durations = [seg.end_seconds - seg.start_seconds for seg in segments]
        transitions = [seg.transition_in for seg in segments]

        has_xfade = any(
            t.type != "cut" and t.duration_seconds > 0
            for t in transitions[1:]
        )

        if has_xfade:
            self._chunked_xfade_concat(segment_files, segments, durations, output)
        else:
            self._simple_concat(segment_files, output)

    def _simple_concat(self, segment_files: list[str], output: str) -> None:
        """Fast concat with no transitions (all hard cuts)."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as f:
            for sf in segment_files:
                f.write(f"file '{sf}'\n")
            concat_list = f.name

        try:
            self._run([
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0",
                "-i", concat_list,
                "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-c:a", "aac", "-b:a", "192k",
                *_MOBILE_FLAGS,
                output,
            ])
        finally:
            Path(concat_list).unlink(missing_ok=True)

    def _chunked_xfade_concat(
        self,
        segment_files: list[str],
        segments: list[EditSegment],
        durations: list[float],
        output: str,
    ) -> None:
        """
        Render dissolves pairwise into temp files, then join with the
        concat demuxer. The filter_complex string never grows beyond a
        fixed size regardless of how many transitions there are.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            chunk_files = self._render_pairwise_xfades(
                segment_files, segments, durations, tmpdir
            )
            self._merge_chunks(chunk_files, output)

    def _render_pairwise_xfades(
        self,
        segment_files: list[str],
        segments: list[EditSegment],
        durations: list[float],
        tmpdir: str,
    ) -> list[str]:
        """
        Reduce segment_files left-to-right: apply each transition
        between the accumulated result and the next segment.
        Returns a single-element list containing the final merged file.
        """
        current = segment_files[0]
        current_duration = durations[0]

        for i in range(1, len(segment_files)):
            t = segments[i].transition_in
            next_file = segment_files[i]
            next_duration = durations[i]
            merged = str(Path(tmpdir) / f"xf_{i:03d}.mp4")

            if t.type != "cut" and t.duration_seconds > 0:
                xf_name = _XFADE_MAP.get(t.type, "fade")
                offset = max(0.0, current_duration - t.duration_seconds)
                self._run([
                    "ffmpeg", "-y",
                    "-i", current,
                    "-i", next_file,
                    "-filter_complex",
                    f"[0:v][1:v]xfade=transition={xf_name}"
                    f":duration={t.duration_seconds:.3f}:offset={offset:.3f}[v];"
                    f"[0:a][1:a]acrossfade=d={t.duration_seconds:.3f}[a]",
                    "-map", "[v]", "-map", "[a]",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                    "-c:a", "aac", "-b:a", "192k",
                    *_MOBILE_FLAGS,
                    merged,
                ])
                current_duration = current_duration + next_duration - t.duration_seconds
            else:
                # Hard cut: simple concat of just these two
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".txt", delete=False, dir=tmpdir
                ) as f:
                    f.write(f"file '{current}'\n")
                    f.write(f"file '{next_file}'\n")
                    list_path = f.name
                self._run([
                    "ffmpeg", "-y",
                    "-f", "concat", "-safe", "0",
                    "-i", list_path,
                    "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                    "-c:a", "aac", "-b:a", "192k",
                    *_MOBILE_FLAGS,
                    merged,
                ])
                current_duration += next_duration

            current = merged

        return [current]

    def _merge_chunks(self, chunk_files: list[str], output: str) -> None:
        """Concat final chunks with the demuxer → final output."""
        if len(chunk_files) == 1:
            shutil.copy(chunk_files[0], output)
            return

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as f:
            for cf in chunk_files:
                f.write(f"file '{cf}'\n")
            list_path = f.name

        try:
            self._run([
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0",
                "-i", list_path,
                "-c", "copy",
                output,
            ])
        finally:
            Path(list_path).unlink(missing_ok=True)

    # ── Helpers ───────────────────────────────────────────────────────────────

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


# ── Process-pool worker (must be module-level for pickling) ──────────────────

def _render_segment_worker(
    idx: int,
    seg: EditSegment,
    output: str,
    fps: int,
    luts_dir: str,
) -> str:
    """Render a single segment. Runs in a child process."""
    duration = seg.end_seconds - seg.start_seconds
    if duration <= 0:
        raise ValueError(f"Segment {idx}: invalid duration {duration}")

    filters = []
    motion_filter = build_motion_filter(seg.motion, fps)
    if motion_filter:
        filters.append(motion_filter)
    color_filter = build_color_filter(seg.color_grade, luts_dir)
    if color_filter:
        filters.append(color_filter)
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
        *_MOBILE_FLAGS,
        output,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(
            f"Segment {idx} render failed:\n{result.stderr.decode()[-2000:]}"
        )
    return output
