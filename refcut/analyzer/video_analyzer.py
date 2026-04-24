"""Orchestrate all video analysis into a RawAnalysis dict."""
import cv2
import hashlib
import json
import os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from .scene_detector import detect_scenes, compute_rhythm_metrics, extract_beat_map
from .color_analyzer import analyze_frame_colors, aggregate_color_metrics
from .motion_analyzer import analyze_motion_between_frames, aggregate_motion_metrics
from refcut.config import (
    COLOR_SAMPLE_EVERY_N_FRAMES,
    MOTION_SAMPLE_EVERY_N_FRAMES,
    MAX_ANALYSIS_FRAMES,
    DENSE_WINDOW_SECONDS,
    SPARSE_SAMPLE_INTERVAL,
    ANALYSIS_CACHE_DIR,
)

console = Console()


class VideoAnalyzer:
    """Analyzes a video file and returns a RawAnalysis dict."""

    def analyze(self, video_path: str) -> dict:
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        # Return cached result if file unchanged
        cached = _load_cache(video_path)
        if cached is not None:
            console.print(f"[dim]Cache hit:[/dim] {path.name}")
            return cached

        console.print(f"[cyan]Analyzing reference video:[/cyan] {path.name}")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
        ) as progress:
            task = progress.add_task("Detecting cuts + beats...", total=None)
            scenes = detect_scenes(video_path)
            rhythm = compute_rhythm_metrics(scenes)
            progress.update(task, description=f"Found {len(scenes)} scenes")
            progress.stop_task(task)

            task2 = progress.add_task("Extracting beat map...", total=None)
            beat_map = extract_beat_map(video_path)
            progress.update(task2, description=f"Found {len(beat_map)} beats")
            progress.stop_task(task2)

            task3 = progress.add_task("Analyzing color & motion (parallel)...", total=None)
            color_metrics, motion_metrics = self._analyze_frames_parallel(
                video_path, scenes
            )
            progress.stop_task(task3)

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_seconds = total_frames / fps
        cap.release()

        result = {
            "video_path": str(path),
            "duration_seconds": duration_seconds,
            "fps": fps,
            "total_frames": total_frames,
            "rhythm": rhythm,
            "color": color_metrics,
            "motion": motion_metrics,
            "beat_map": beat_map,
        }
        _save_cache(video_path, result)
        return result

    def _analyze_frames_parallel(
        self, video_path: str, scenes: list[dict]
    ) -> tuple[dict, dict]:
        """Read adaptive-sampled frames, then analyze color + motion in parallel."""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        sample_indices = _adaptive_sample_indices(scenes, fps, total_frames)

        # Read only the sampled frames
        frames: dict[int, np.ndarray] = {}
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frames[idx] = frame
        cap.release()

        sorted_indices = sorted(frames.keys())

        # Color and motion analysis run in parallel threads
        def _run_color():
            return aggregate_color_metrics(
                [analyze_frame_colors(frames[i]) for i in sorted_indices]
            )

        def _run_motion():
            pairs = list(zip(sorted_indices[:-1], sorted_indices[1:]))
            samples = [
                analyze_motion_between_frames(frames[a], frames[b])
                for a, b in pairs
                if b - a <= MOTION_SAMPLE_EVERY_N_FRAMES * 4
            ]
            return aggregate_motion_metrics(samples)

        with ThreadPoolExecutor(max_workers=2) as pool:
            color_fut = pool.submit(_run_color)
            motion_fut = pool.submit(_run_motion)
            color_metrics = color_fut.result()
            motion_metrics = motion_fut.result()

        return color_metrics, motion_metrics


# ── Adaptive sampler ──────────────────────────────────────────────────────────

def _adaptive_sample_indices(
    scenes: list[dict], fps: float, total_frames: int
) -> list[int]:
    """
    Build a frame index set that samples densely near scene cuts and
    sparsely in stable sections, capped at MAX_ANALYSIS_FRAMES.
    """
    dense_window_frames = int(DENSE_WINDOW_SECONDS * fps)
    dense_set: set[int] = set()

    # Dense samples around each scene boundary
    for scene in scenes:
        boundary = int(scene["start_frame"])
        lo = max(0, boundary - dense_window_frames)
        hi = min(total_frames - 1, boundary + dense_window_frames)
        dense_set.update(range(lo, hi + 1, max(1, (hi - lo) // 20)))

    # Sparse samples across the whole video
    sparse_set: set[int] = set(
        range(0, total_frames, SPARSE_SAMPLE_INTERVAL)
    )

    combined = sorted(dense_set | sparse_set)

    # Enforce budget
    if len(combined) > MAX_ANALYSIS_FRAMES:
        step = len(combined) / MAX_ANALYSIS_FRAMES
        combined = [combined[int(i * step)] for i in range(MAX_ANALYSIS_FRAMES)]

    return combined


# ── Analysis cache ────────────────────────────────────────────────────────────

def _cache_key(video_path: str) -> str:
    stat = os.stat(video_path)
    raw = f"{os.path.abspath(video_path)}:{stat.st_mtime}:{stat.st_size}"
    return hashlib.md5(raw.encode()).hexdigest()


def _cache_path(key: str) -> Path:
    cache_dir = Path(ANALYSIS_CACHE_DIR)
    cache_dir.mkdir(exist_ok=True)
    return cache_dir / f"{key}.json"


def _load_cache(video_path: str) -> dict | None:
    try:
        p = _cache_path(_cache_key(video_path))
        if p.exists():
            return json.loads(p.read_text())
    except Exception:
        pass
    return None


def _save_cache(video_path: str, data: dict) -> None:
    try:
        p = _cache_path(_cache_key(video_path))
        p.write_text(json.dumps(data))
    except Exception:
        pass
