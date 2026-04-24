"""Stage 3: Score and inventory raw clips against the StyleProfile."""
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from rich.console import Console

from refcut.models.style_profile import StyleProfile
from refcut.analyzer.scene_detector import detect_scenes, compute_rhythm_metrics, extract_beat_map
from refcut.analyzer.color_analyzer import analyze_frame_colors, aggregate_color_metrics
from refcut.analyzer.motion_analyzer import analyze_motion_between_frames, aggregate_motion_metrics
from refcut.config import COLOR_SAMPLE_EVERY_N_FRAMES, MOTION_SAMPLE_EVERY_N_FRAMES

console = Console()

_CHUNK_WINDOW_SECONDS = 5.0   # analyse each clip in 5-second windows
_MAX_WORKERS = 4              # parallel clip analysis threads


class ClipMatcher:
    """Analyzes raw clips and scores them against a StyleProfile."""

    def __init__(self, style_profile: StyleProfile):
        self.style = style_profile

    def score_clips(self, clip_paths: list[str]) -> list[dict]:
        """Analyze each clip in parallel and return a scored inventory."""
        with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
            futures = {
                pool.submit(self._analyze_clip_safe, path): path
                for path in clip_paths
            }
            inventory: list[dict] = []
            for fut, path in futures.items():
                result = fut.result()
                if result is not None:
                    inventory.append(result)

        # Sort by similarity score descending so the planner sees best clips first
        inventory.sort(key=lambda c: c.get("similarity_score", 0.0), reverse=True)
        return inventory

    def _analyze_clip_safe(self, clip_path: str) -> dict | None:
        console.print(f"[dim]Analyzing clip:[/dim] {Path(clip_path).name}")
        try:
            return self._analyze_clip(clip_path)
        except Exception as e:
            console.print(f"[yellow]Warning:[/yellow] Could not analyze {clip_path}: {e}")
            return None

    def _analyze_clip(self, clip_path: str) -> dict:
        cap = cv2.VideoCapture(clip_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open clip: {clip_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_seconds = total_frames / fps
        cap.release()

        # Chunk-based analysis: split clip into N-second windows
        chunks = _build_chunks(duration_seconds, fps, total_frames)
        chunk_analyses = [self._analyze_chunk(clip_path, c, fps) for c in chunks]

        # Pick best sub-clip window by cosine similarity to style profile
        best_chunk, best_score = _select_best_chunk(chunk_analyses, self.style)

        # Full-clip aggregates (for planner context)
        color = aggregate_color_metrics(
            [ca["color_sample"] for ca in chunk_analyses if ca.get("color_sample")]
        )
        motion = aggregate_motion_metrics(
            [ms for ca in chunk_analyses for ms in ca.get("motion_samples", [])]
        )
        scenes = detect_scenes(clip_path)
        rhythm = compute_rhythm_metrics(scenes)
        beat_map = extract_beat_map(clip_path)

        # Beat-align the best chunk start/end to nearest beat boundaries
        aligned_start, aligned_end = _beat_align_window(
            best_chunk["start_seconds"],
            best_chunk["end_seconds"],
            beat_map,
        )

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
            "beat_map": beat_map,
            "similarity_score": best_score,
            "best_window": {
                "start_seconds": aligned_start,
                "end_seconds": aligned_end,
                "raw_score": best_score,
            },
        }

    def _analyze_chunk(self, clip_path: str, chunk: dict, fps: float) -> dict:
        """Analyze a single time window of a clip."""
        cap = cv2.VideoCapture(clip_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, chunk["start_frame"])

        color_samples: list[dict] = []
        motion_samples: list[dict] = []
        prev_frame = None
        frame_idx = 0
        end_frame = chunk["end_frame"]

        while cap.get(cv2.CAP_PROP_POS_FRAMES) <= end_frame:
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

        color_agg = aggregate_color_metrics(color_samples) if color_samples else {}
        return {
            "start_seconds": chunk["start_seconds"],
            "end_seconds": chunk["end_seconds"],
            "color_agg": color_agg,
            "color_sample": color_samples[len(color_samples) // 2] if color_samples else None,
            "motion_samples": motion_samples,
        }


# ── Chunk builder ─────────────────────────────────────────────────────────────

def _build_chunks(duration: float, fps: float, total_frames: int) -> list[dict]:
    """Divide a clip into fixed-size windows."""
    chunks = []
    t = 0.0
    while t < duration:
        t_end = min(t + _CHUNK_WINDOW_SECONDS, duration)
        chunks.append({
            "start_seconds": t,
            "end_seconds": t_end,
            "start_frame": int(t * fps),
            "end_frame": min(int(t_end * fps), total_frames - 1),
        })
        t = t_end
    return chunks if chunks else [{
        "start_seconds": 0.0,
        "end_seconds": duration,
        "start_frame": 0,
        "end_frame": total_frames - 1,
    }]


# ── Similarity scorer ─────────────────────────────────────────────────────────

def _chunk_feature_vector(chunk_analysis: dict) -> np.ndarray:
    """Build a feature vector for cosine similarity from a chunk's metrics."""
    ca = chunk_analysis.get("color_agg", {})
    ms = chunk_analysis.get("motion_samples", [])
    motion_agg = aggregate_motion_metrics(ms) if ms else {}

    return np.array([
        ca.get("lab_L_mean", 50.0) / 100.0,        # normalised lightness
        ca.get("lab_chroma_mean", 20.0) / 60.0,    # normalised chroma
        ca.get("lab_a_mean", 0.0) / 128.0,         # green-red axis
        ca.get("lab_b_mean", 0.0) / 128.0,         # blue-yellow axis
        ca.get("avg_saturation", 0.5),
        motion_agg.get("avg_radial_flow", 0.0) / 5.0,
        motion_agg.get("avg_magnitude", 0.0) / 5.0,
        float(motion_agg.get("has_zoom_in", False)),
        float(motion_agg.get("has_pan", False)),
    ], dtype=np.float32)


def _style_feature_vector(style: StyleProfile) -> np.ndarray:
    """Build a comparable feature vector from the StyleProfile."""
    sat_map = {"desaturated": 0.2, "natural": 0.5, "vibrant": 0.8}
    bright_map = {"dark": 20.0, "normal": 50.0, "bright": 70.0, "overexposed": 90.0}
    chroma_map = {"desaturated": 5.0, "natural": 20.0, "vibrant": 40.0}
    speed_map = {"subtle": 0.1, "moderate": 0.5, "aggressive": 1.0}

    sat = sat_map.get(style.color.saturation_level, 0.5)
    L = bright_map.get(style.color.brightness, 50.0) / 100.0
    chroma = chroma_map.get(style.color.saturation_level, 20.0) / 60.0
    radial = 0.5 if style.motion.has_zoom_in else (-0.5 if style.motion.has_zoom_out else 0.0)
    mag = speed_map.get(style.motion.motion_speed, 0.5)

    return np.array([
        L, chroma, 0.0, 0.0, sat,
        radial / 5.0, mag / 5.0,
        float(style.motion.has_zoom_in),
        float(style.motion.has_pan),
    ], dtype=np.float32)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def _select_best_chunk(
    chunk_analyses: list[dict], style: StyleProfile
) -> tuple[dict, float]:
    """Return the chunk dict and its similarity score closest to the style profile."""
    if not chunk_analyses:
        return {"start_seconds": 0.0, "end_seconds": _CHUNK_WINDOW_SECONDS}, 0.0

    style_vec = _style_feature_vector(style)
    best_chunk = chunk_analyses[0]
    best_score = -1.0

    for ca in chunk_analyses:
        vec = _chunk_feature_vector(ca)
        score = _cosine_similarity(vec, style_vec)
        if score > best_score:
            best_score = score
            best_chunk = ca

    return best_chunk, max(0.0, best_score)


# ── Beat aligner ──────────────────────────────────────────────────────────────

def _beat_align_window(
    start: float, end: float, beat_map: list[float]
) -> tuple[float, float]:
    """
    Snap start/end to the nearest beat marker within 0.3s, if one exists.
    If no beats are available, return the original window unchanged.
    """
    if not beat_map:
        return start, end

    beats = np.array(beat_map, dtype=np.float64)
    snap_radius = 0.3

    def _snap(t: float) -> float:
        dists = np.abs(beats - t)
        idx = int(np.argmin(dists))
        return float(beats[idx]) if dists[idx] <= snap_radius else t

    aligned_start = _snap(start)
    aligned_end = _snap(end)

    # Ensure window length doesn't collapse
    if aligned_end - aligned_start < 0.5:
        aligned_end = aligned_start + (end - start)

    return round(aligned_start, 3), round(aligned_end, 3)
