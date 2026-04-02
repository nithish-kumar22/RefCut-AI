"""Detect scene cuts in a video file."""
import cv2
import numpy as np
from pathlib import Path


def detect_scenes(video_path: str, threshold: float = 27.0) -> list[dict]:
    """
    Detect scene cuts in a video and return scene metadata.

    Falls back to frame-differencing if PySceneDetect is unavailable
    or finds zero cuts.

    Returns a list of dicts with keys: start_frame, end_frame,
    start_seconds, end_seconds, duration_seconds.
    """
    try:
        from scenedetect import open_video, SceneManager
        from scenedetect.detectors import ContentDetector

        video = open_video(video_path)
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=threshold))
        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()

        if scene_list:
            scenes = []
            for start_tc, end_tc in scene_list:
                scenes.append({
                    "start_frame": start_tc.get_frames(),
                    "end_frame": end_tc.get_frames(),
                    "start_seconds": start_tc.get_seconds(),
                    "end_seconds": end_tc.get_seconds(),
                    "duration_seconds": end_tc.get_seconds() - start_tc.get_seconds(),
                })
            return scenes
    except ImportError:
        pass
    except Exception:
        pass

    return _fallback_frame_diff(video_path, threshold)


def _fallback_frame_diff(video_path: str, threshold: float) -> list[dict]:
    """Manual frame-differencing cut detector."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cut_frames = [0]
    ret, prev = cap.read()
    if not ret:
        cap.release()
        return []

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY).astype(np.float32)
    frame_idx = 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = np.mean(np.abs(gray - prev_gray))
        if diff > threshold:
            cut_frames.append(frame_idx)
        prev_gray = gray
        frame_idx += 1

    cap.release()
    cut_frames.append(total_frames)

    scenes = []
    for i in range(len(cut_frames) - 1):
        start_f = cut_frames[i]
        end_f = cut_frames[i + 1]
        scenes.append({
            "start_frame": start_f,
            "end_frame": end_f,
            "start_seconds": start_f / fps,
            "end_seconds": end_f / fps,
            "duration_seconds": (end_f - start_f) / fps,
        })
    return scenes


def compute_rhythm_metrics(scenes: list[dict]) -> dict:
    """Compute cut rhythm statistics from scene list."""
    if not scenes:
        return {
            "avg_cut_duration": 0.0,
            "min_cut_duration": 0.0,
            "max_cut_duration": 0.0,
            "bpm_equivalent": 0.0,
            "cut_intervals": [],
        }

    durations = [s["duration_seconds"] for s in scenes]
    avg = float(np.mean(durations))
    bpm = 60.0 / avg if avg > 0 else 0.0

    return {
        "avg_cut_duration": avg,
        "min_cut_duration": float(np.min(durations)),
        "max_cut_duration": float(np.max(durations)),
        "bpm_equivalent": bpm,
        "cut_intervals": durations,
        "scene_count": len(scenes),
    }
