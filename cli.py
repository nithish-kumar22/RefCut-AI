#!/usr/bin/env python3
"""RefCut AI — CLI entry point."""
import sys
import click
from refcut.pipeline import RefCutPipeline


@click.command()
@click.argument("reference_video", type=click.Path(exists=True))
@click.argument("raw_clips", nargs=-1, type=click.Path(exists=True), required=True)
@click.option("--output", "-o", default="output.mp4", help="Output file path", show_default=True)
@click.option("--verbose", "-v", is_flag=True, help="Show detailed analysis output")
@click.option("--luts-dir", default="luts", help="Directory containing LUT files", show_default=True)
def main(reference_video: str, raw_clips: tuple, output: str, verbose: bool, luts_dir: str) -> None:
    """RefCut AI — Apply the editing style of REFERENCE_VIDEO to your RAW_CLIPS.

    \b
    Example:
        python cli.py reference.mp4 clip1.mp4 clip2.mp4 clip3.mp4 -o final.mp4
    """
    try:
        pipeline = RefCutPipeline(luts_dir=luts_dir)
        pipeline.run(
            reference_video=reference_video,
            raw_clips=list(raw_clips),
            output_path=output,
            verbose=verbose,
        )
    except FileNotFoundError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except RuntimeError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo("\nCancelled.", err=True)
        sys.exit(130)


if __name__ == "__main__":
    main()
