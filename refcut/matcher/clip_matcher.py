"""Stage 3: Score and inventory raw clips against the StyleProfile."""
import cv2
import numpy as np
from pathlib import Path
from rich.console import Console

from refcut.models.style_profile import StyleProfile
from refcut.analyzer.scene_detector import detect_scenes, compute_rhythm_metrics
from refcut.analyzer.color_analyzer import analyze_frame_colors, aggregate_color_metrics
from refcut.analyzer.motion_analyzer import analyze_motion_between_frames, aggregate_motion_metrics
from refcut.config import COLOR_SAMPLE_EVERY_N_FRAMES, MOTION_SAMPLE_EVERY_N_FRAMES

console = Console()


class ClipMatcher:
    """Analyzes raw clips and scores them against a StyleProfile."""

    def __init__(self, style_profile: StyleProfile):
        self.style = style_profile

    def score_clips(self, clip_paths: list[str]) -> list[dict]:
        """Analyze each clip and return a scored inventory."""
        inventory = []
        for path in clip_paths:
            console.print(f"[dim]Analyzing clip:[/dim] {Path(path).name}")
            try:
                info = self._analyze_clip(path)
                inventory.append(info)
            except Exception as e:
                console.print(f"[yellow]Warning:[/yellow] Could not analyze {path}: {e}")
        return inventory

    def _analyze_clip(self, clip_path: str) -> dict:
        cap = cv2.VideoCapture(clip_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open clip: {clip_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_seconds = total_frames / fps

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
                motion_samples.append(analyze_motion_between_frames(prev_frame, frame))
            prev_frame = frame
            frame_idx += 1

        cap.release()

        color = aggregate_color_metrics(color_samples)
        motion = aggregate_motion_metrics(motion_samples)
        scenes = detect_scenes(clip_path)
        rhythm = compute_rhythm_metrics(scenes)

        return {
            "path": clip_path,
            "name": Path(clip_path).name,
            "duration_seconds": duration_seconds,
            "fps": fps,
            "total_frames": total_frames,
            "scene_count": len(scenes),
            "color": color,
            "motion": motion,
            "rhythm": rhythm,
        }
