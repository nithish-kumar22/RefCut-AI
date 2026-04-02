"""Build FFmpeg filter graph fragments for transitions."""
from refcut.models.edit_plan import Transition


def build_transition_filter(
    transition: Transition,
    input_a: str,
    input_b: str,
    offset_seconds: float,
    output_label: str,
) -> tuple[str, float]:
    """
    Build an FFmpeg filter fragment for the given transition.

    Returns (filter_string, consumed_seconds) where consumed_seconds is the
    overlap duration deducted from the timeline (non-zero for dissolves/fades).
    """
    t = transition.type
    dur = transition.duration_seconds

    if t == "cut" or dur <= 0.0:
        # Hard cut: just concatenate, no filter needed here
        return ("", 0.0)

    if t == "dissolve":
        filt = (
            f"[{input_a}][{input_b}]xfade=transition=fade:duration={dur:.3f}"
            f":offset={offset_seconds:.3f}[{output_label}]"
        )
        return (filt, dur)

    if t == "fade":
        filt = (
            f"[{input_a}]fade=t=out:st={offset_seconds:.3f}:d={dur:.3f}[fade_out_{output_label}];"
            f"[{input_b}]fade=t=in:st=0:d={dur:.3f}[fade_in_{output_label}];"
            f"[fade_out_{output_label}][fade_in_{output_label}]concat[{output_label}]"
        )
        return (filt, dur)

    if t == "wipe_left":
        filt = (
            f"[{input_a}][{input_b}]xfade=transition=slideleft:duration={dur:.3f}"
            f":offset={offset_seconds:.3f}[{output_label}]"
        )
        return (filt, dur)

    if t == "wipe_right":
        filt = (
            f"[{input_a}][{input_b}]xfade=transition=slideright:duration={dur:.3f}"
            f":offset={offset_seconds:.3f}[{output_label}]"
        )
        return (filt, dur)

    return ("", 0.0)
