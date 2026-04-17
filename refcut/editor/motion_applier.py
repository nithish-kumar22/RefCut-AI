"""Build FFmpeg zoompan filter for camera motion effects."""
from refcut.models.edit_plan import MotionInstruction


def build_motion_filter(motion: MotionInstruction, fps: int = 30) -> str:
    """
    Build a zoompan filter string for the given MotionInstruction.
    Returns an empty string for static motion.

    Uses absolute per-frame zoom expressions (start_z + delta * on/frames)
    instead of accumulated addition to avoid floating-point drift.
    """
    if motion.type == "static":
        return ""

    duration_frames = int(motion.duration_seconds * fps)
    if duration_frames <= 0:
        return ""

    start_z = max(1.0, motion.start_scale)
    end_z = max(1.0, motion.end_scale)

    # zoompan centers the crop on the frame midpoint
    x_center = "iw/2-(iw/zoom/2)"
    y_center = "ih/2-(ih/zoom/2)"

    if motion.type == "zoom_in":
        # Linearly interpolate from start_z to end_z using absolute formula
        # `on` is the output frame index (starts at 1)
        delta = end_z - start_z
        zoom_expr = (
            f"'{start_z}+{delta:.6f}*on/{duration_frames}'"
        )
        return (
            f"zoompan=z={zoom_expr}:x='{x_center}':y='{y_center}'"
            f":d={duration_frames}:s=1920x1080:fps={fps}"
        )

    if motion.type == "zoom_out":
        delta = start_z - end_z
        zoom_expr = (
            f"'{start_z}-{delta:.6f}*on/{duration_frames}'"
        )
        return (
            f"zoompan=z={zoom_expr}:x='{x_center}':y='{y_center}'"
            f":d={duration_frames}:s=1920x1080:fps={fps}"
        )

    if motion.type == "pan_left":
        # Pan left: crop window moves right (x increases from 0 to max)
        # Requires zoom > 1 so there is room to pan; use start_scale or 1.2
        zoom = max(start_z, 1.2)
        max_x = f"iw-iw/{zoom:.4f}"
        x_expr = f"'min({max_x},iw/2-(iw/{zoom:.4f}/2)+({max_x})*on/{duration_frames})'"
        return (
            f"zoompan=z='{zoom:.4f}':x={x_expr}:y='{y_center}'"
            f":d={duration_frames}:s=1920x1080:fps={fps}"
        )

    if motion.type == "pan_right":
        # Pan right: crop window moves left (x decreases from max to 0)
        zoom = max(start_z, 1.2)
        max_x = f"iw-iw/{zoom:.4f}"
        x_expr = f"'max(0,iw/2-(iw/{zoom:.4f}/2)+({max_x})*(1-on/{duration_frames}))'"
        return (
            f"zoompan=z='{zoom:.4f}':x={x_expr}:y='{y_center}'"
            f":d={duration_frames}:s=1920x1080:fps={fps}"
        )

    return ""
