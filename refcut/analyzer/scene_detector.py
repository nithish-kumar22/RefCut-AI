"""Detect scene cuts and extract audio beat markers from a video file."""
import subprocess
import tempfile
import struct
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


def extract_beat_map(video_path: str, max_beats: int = 200) -> list[float]:
    """
    Extract audio onset (beat) timestamps from a video file.

    Uses ffmpeg to decode audio to raw mono PCM, then finds energy
    onset peaks. Falls back to an empty list if the video has no
    audio track or ffmpeg is not available.

    Returns a sorted list of timestamps in seconds.
    """
    try:
        return _audio_onset_beats(video_path, max_beats)
    except Exception:
        return []


def _audio_onset_beats(video_path: str, max_beats: int) -> list[float]:
    """Decode audio to raw PCM and detect energy onsets."""
    sample_rate = 22050
    hop_ms = 50          # RMS window size in milliseconds
    hop_samples = int(sample_rate * hop_ms / 1000)

    with tempfile.NamedTemporaryFile(suffix=".pcm", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        # Extract mono audio as raw 16-bit signed little-endian PCM
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-i", video_path,
                "-vn", "-ac", "1", "-ar", str(sample_rate),
                "-f", "s16le", tmp_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode != 0:
            return []

        raw = Path(tmp_path).read_bytes()
        if len(raw) < 2:
            return []

        n_samples = len(raw) // 2
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

        # Compute RMS energy per hop window
        n_hops = n_samples // hop_samples
        if n_hops < 2:
            return []

        rms = np.array([
            float(np.sqrt(np.mean(samples[i * hop_samples:(i + 1) * hop_samples] ** 2)))
            for i in range(n_hops)
        ])

        # Onset strength: forward difference of smoothed RMS (keep positive)
        smoothed = np.convolve(rms, np.ones(3) / 3, mode="same")
        onset = np.maximum(0, np.diff(smoothed))

        # Pick local maxima above 1.5× local median
        beats: list[float] = []
        window = max(1, int(200 / hop_ms))  # 200ms local window
        for i in range(1, len(onset) - 1):
            lo = max(0, i - window)
            hi = min(len(onset), i + window + 1)
            local_med = float(np.median(onset[lo:hi]))
            if onset[i] > onset[i - 1] and onset[i] >= onset[i + 1]:
                if onset[i] > max(1.5 * local_med, 0.005):
                    t = (i + 1) * hop_ms / 1000.0  # +1 because onset = diff
                    beats.append(round(t, 3))

        # Thin to max_beats by keeping highest-strength onsets
        if len(beats) > max_beats:
            strengths = [(onset[int(b * 1000 / hop_ms) - 1], b) for b in beats
                         if int(b * 1000 / hop_ms) - 1 < len(onset)]
            strengths.sort(reverse=True)
            beats = sorted(b for _, b in strengths[:max_beats])

        return beats

    finally:
        Path(tmp_path).unlink(missing_ok=True)
