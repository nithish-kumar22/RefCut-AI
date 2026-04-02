"""Orchestrate all video analysis into a RawAnalysis dict."""
import cv2
import numpy as np
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from .scene_detector import detect_scenes, compute_rhythm_metrics
from .color_analyzer import analyze_frame_colors, aggregate_color_metrics
from .motion_analyzer import analyze_motion_between_frames, aggregate_motion_metrics
from refcut.config import COLOR_SAMPLE_EVERY_N_FRAMES, MOTION_SAMPLE_EVERY_N_FRAMES

console = Console()


class VideoAnalyzer:
    """Analyzes a video file and returns a RawAnalysis dict."""

    def analyze(self, video_path: str) -> dict:
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        console.print(f"[cyan]Analyzing reference video:[/cyan] {path.name}")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
        ) as progress:
            # Scene detection
            task = progress.add_task("Detecting cuts...", total=None)
            scenes = detect_scenes(video_path)
            rhythm = compute_rhythm_metrics(scenes)
            progress.update(task, description=f"Found {len(scenes)} scenes")
            progress.stop_task(task)

            # Frame extraction for color and motion
            task2 = progress.add_task("Analyzing color & motion...", total=None)
            color_metrics, motion_metrics = self._analyze_frames(video_path, scenes)
            progress.stop_task(task2)

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_seconds = total_frames / fps
        cap.release()

        return {
            "video_path": str(path),
            "duration_seconds": duration_seconds,
            "fps": fps,
            "total_frames": total_frames,
            "rhythm": rhythm,
            "color": color_metrics,
            "motion": motion_metrics,
        }

    def _analyze_frames(self, video_path: str, scenes: list[dict]) -> tuple[dict, dict]:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        color_samples = []
        motion_samples = []

        prev_frame = None
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % COLOR_SAMPLE_EVERY_N_FRAMES == 0:
                color_samples.append(analyze_frame_colors(frame))

            if prev_frame is not None and frame_idx % MOTION_SAMPLE_EVERY_N_FRAMES == 0:
                m = analyze_motion_between_frames(prev_frame, frame)
                motion_samples.append(m)

            prev_frame = frame
            frame_idx += 1

        cap.release()

        color = aggregate_color_metrics(color_samples)
        motion = aggregate_motion_metrics(motion_samples)
        return color, motion
