"""Post-render quality verification pass."""
import subprocess
import json
import cv2
import numpy as np
from pathlib import Path
from rich.console import Console

from refcut.models.edit_plan import EditPlan
from refcut.config import COLOR_DELTA_E_THRESHOLD

console = Console()


class QualityChecker:
    """
    Verifies a rendered output file against the EditPlan and optionally
    a reference video. Returns a result dict with pass/fail status and
    a needs_regrade flag that the pipeline can act on.
    """

    def check(
        self,
        output_path: str,
        edit_plan: EditPlan,
        reference_path: str | None = None,
    ) -> dict:
        console.print("[cyan]Running quality check...[/cyan]")
        issues: list[str] = []

        output_p = Path(output_path)
        if not output_p.exists():
            return {"pass": False, "needs_regrade": False, "issues": ["Output file missing"]}

        # 1. Frame count vs plan estimate
        frame_issue = self._check_frame_count(output_path, edit_plan)
        if frame_issue:
            issues.append(frame_issue)

        # 2. Black frames detection
        black_issue = self._check_black_frames(output_path)
        if black_issue:
            issues.append(black_issue)

        # 3. Audio/video duration sync
        av_issue = self._check_av_sync(output_path)
        if av_issue:
            issues.append(av_issue)

        # 4. Color delta-E vs reference
        needs_regrade = False
        if reference_path and Path(reference_path).exists():
            delta_e, color_issue = self._check_color_delta_e(
                output_path, reference_path
            )
            if color_issue:
                issues.append(color_issue)
                needs_regrade = delta_e > COLOR_DELTA_E_THRESHOLD

        passed = len(issues) == 0
        if passed:
            console.print("[green]✓ Quality check passed[/green]")
        else:
            for issue in issues:
                console.print(f"[yellow]⚠ {issue}[/yellow]")
            if needs_regrade:
                console.print("[yellow]→ Color delta-E exceeds threshold — re-grade triggered[/yellow]")

        return {
            "pass": passed,
            "needs_regrade": needs_regrade,
            "issues": issues,
        }

    # ── Checks ────────────────────────────────────────────────────────────────

    def _check_frame_count(self, path: str, plan: EditPlan) -> str | None:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if total == 0:
            return "Frame count is 0 — render may have failed"
        actual_duration = total / fps
        expected = plan.total_duration_estimate_seconds
        if expected > 0 and abs(actual_duration - expected) / expected > 0.25:
            return (
                f"Duration mismatch: got {actual_duration:.1f}s, "
                f"expected ~{expected:.1f}s (>25% deviation)"
            )
        return None

    def _check_black_frames(self, path: str, sample_count: int = 30) -> str | None:
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total == 0:
            cap.release()
            return None

        step = max(1, total // sample_count)
        black_count = 0
        for i in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                continue
            mean_brightness = float(np.mean(frame))
            if mean_brightness < 5.0:
                black_count += 1
        cap.release()

        ratio = black_count / max(1, sample_count)
        if ratio > 0.15:
            return f"High black frame ratio: {ratio:.0%} of sampled frames are black"
        return None

    def _check_av_sync(self, path: str) -> str | None:
        """Compare video duration to audio duration via ffprobe."""
        try:
            result = subprocess.run(
                [
                    "ffprobe", "-v", "quiet",
                    "-print_format", "json",
                    "-show_streams",
                    path,
                ],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode != 0:
                return None

            data = json.loads(result.stdout)
            streams = data.get("streams", [])
            durations: dict[str, float] = {}
            for s in streams:
                codec_type = s.get("codec_type")
                dur = s.get("duration")
                if codec_type and dur:
                    durations[codec_type] = float(dur)

            v_dur = durations.get("video")
            a_dur = durations.get("audio")
            if v_dur and a_dur:
                drift = abs(v_dur - a_dur)
                if drift > 0.5:
                    return (
                        f"Audio/video sync drift: {drift:.2f}s "
                        f"(video={v_dur:.2f}s, audio={a_dur:.2f}s)"
                    )
        except Exception:
            pass
        return None

    def _check_color_delta_e(
        self, output_path: str, reference_path: str
    ) -> tuple[float, str | None]:
        """
        Compute mean CIE delta-E between the output and reference video
        by sampling a few frames from each and comparing mean LAB values.
        """
        try:
            out_lab = _sample_mean_lab(output_path, n_frames=10)
            ref_lab = _sample_mean_lab(reference_path, n_frames=10)

            if out_lab is None or ref_lab is None:
                return 0.0, None

            # CIE76 delta-E on mean LAB values
            delta_e = float(np.sqrt(
                (out_lab[0] - ref_lab[0]) ** 2 +
                (out_lab[1] - ref_lab[1]) ** 2 +
                (out_lab[2] - ref_lab[2]) ** 2
            ))

            if delta_e > COLOR_DELTA_E_THRESHOLD:
                return delta_e, (
                    f"Color delta-E {delta_e:.1f} exceeds threshold "
                    f"{COLOR_DELTA_E_THRESHOLD} vs reference"
                )
            return delta_e, None

        except Exception:
            return 0.0, None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sample_mean_lab(video_path: str, n_frames: int = 10) -> tuple | None:
    """Return mean (L*, a*, b*) across n evenly-spaced frames."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return None

    step = max(1, total // n_frames)
    labs: list[np.ndarray] = []

    for i in range(0, total, step):
        if len(labs) >= n_frames:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        # OpenCV: L in [0,255], a/b in [0,255] centred at 128
        mean_L = float(np.mean(lab[:, :, 0])) / 255.0 * 100.0
        mean_a = float(np.mean(lab[:, :, 1])) - 128.0
        mean_b = float(np.mean(lab[:, :, 2])) - 128.0
        labs.append(np.array([mean_L, mean_a, mean_b]))

    cap.release()
    if not labs:
        return None
    mean = np.mean(labs, axis=0)
    return (float(mean[0]), float(mean[1]), float(mean[2]))
