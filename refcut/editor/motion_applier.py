"""Build FFmpeg zoompan filter for camera motion effects."""
from refcut.models.edit_plan import MotionInstruction


def build_motion_filter(motion: MotionInstruction, fps: int = 30) -> str:
    """
    Build a zoompan filter string for the given MotionInstruction.
    Returns an empty string for static motion.
    """
    if motion.type == "static":
        return ""

    duration_frames = int(motion.duration_seconds * fps)
    if duration_frames <= 0:
        return ""

    start_z = max(1.0, motion.start_scale)
    end_z = max(1.0, motion.end_scale)

    if motion.type == "zoom_in":
        # Linearly interpolate scale from start to end
        zoom_expr = f"'if(between(on,0,{duration_frames}),zoom+{(end_z - start_z) / max(duration_frames, 1):.6f},{end_z})'"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
        return (
            f"zoompan=z={zoom_expr}:x={x_expr}:y={y_expr}"
            f":d={duration_frames}:s=1920x1080:fps={fps}"
        )

    if motion.type == "zoom_out":
        zoom_expr = f"'if(between(on,0,{duration_frames}),zoom-{(start_z - end_z) / max(duration_frames, 1):.6f},{end_z})'"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
        return (
            f"zoompan=z={zoom_expr}:x={x_expr}:y={y_expr}"
            f":d={duration_frames}:s=1920x1080:fps={fps}"
        )

    if motion.type == "pan_left":
        # Pan left: x decreases from 0 to iw-iw/zoom
        x_expr = f"'x+{1920 // duration_frames}'"
        return (
            f"zoompan=z='zoom':x={x_expr}:y='ih/2-(ih/zoom/2)'"
            f":d={duration_frames}:s=1920x1080:fps={fps}"
        )

    if motion.type == "pan_right":
        x_expr = f"'x-{1920 // duration_frames}'"
        return (
            f"zoompan=z='zoom':x={x_expr}:y='ih/2-(ih/zoom/2)'"
            f":d={duration_frames}:s=1920x1080:fps={fps}"
        )

    return ""
