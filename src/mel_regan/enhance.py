# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
#
# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the project root
# for the full license text.

"""CLI entry point for enhancing audio with a trained MelReGAN checkpoint.

Run as a module (``python -m src.mel_regan.enhance --help``) or via the
``scripts/enhance.py`` wrapper / ``scripts/enhance.sh`` shell script.

The same command handles a single file and a whole directory: pass a file
to enhance just that file, or a directory to walk it and mirror its layout
into the output directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import soundfile as sf

from src.configs import MelReGANInferenceConfig
from src.mel_regan.inference import (
    AUDIO_EXTENSIONS,
    EnhanceResult,
    MelReGANEnhancer,
    collect_audio_files,
    default_configs,
    load_audio,
    resolve_device,
)

DEFAULT_CHECKPOINT = "checkpoints/melregan/generator.pt"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    _, _, defaults = default_configs()

    parser = argparse.ArgumentParser(
        prog="enhance",
        description="Enhance noisy speech with a trained MelReGAN generator + HiFi-GAN vocoder.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m src.mel_regan.enhance noisy.wav\n"
            "  python -m src.mel_regan.enhance noisy.wav -o clean.wav --spectrograms\n"
            "  python -m src.mel_regan.enhance recordings/ -o enhanced/ --spectrograms\n"
        ),
    )
    parser.add_argument(
        "input",
        help="Path to an audio file or to a directory of audio files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help=(
            "Output file (single-file input) or output directory. "
            "Defaults to '<stem>_enhanced.wav' next to the input file, or "
            "'<input-dir>_enhanced/' for directory input."
        ),
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help="Path to the generator checkpoint.",
    )
    parser.add_argument(
        "-d",
        "--device",
        default="auto",
        help="Torch device: 'auto', 'cpu', 'cuda', 'cuda:0', or 'mps'.",
    )

    spectrogram_group = parser.add_argument_group("spectrograms")
    spectrogram_group.add_argument(
        "-s",
        "--spectrograms",
        action="store_true",
        help="Render a noisy / enhanced (/ clean) log-mel spectrogram PNG per file.",
    )
    spectrogram_group.add_argument(
        "--spectrogram-dir",
        default=None,
        help="Directory for the PNG figures. Defaults to '<output-dir>/spectrograms'.",
    )
    spectrogram_group.add_argument(
        "--clean",
        default=None,
        help=(
            "Clean reference for the spectrogram figure: a file when the input "
            "is a file, or a directory mirroring the input tree when it is a "
            "directory. Optional; without it only noisy and enhanced are plotted."
        ),
    )
    spectrogram_group.add_argument(
        "--spectrogram-dpi",
        type=int,
        default=200,
        help="Resolution of the rendered figures.",
    )

    directory_group = parser.add_argument_group("directory input")
    directory_group.add_argument(
        "--extensions",
        default=",".join(AUDIO_EXTENSIONS),
        help="Comma-separated list of audio extensions to pick up.",
    )
    directory_group.add_argument(
        "--no-recursive",
        action="store_true",
        help="Do not descend into sub-directories.",
    )
    directory_group.add_argument(
        "--skip-existing",
        action="store_true",
        help="Leave already-enhanced output files untouched instead of overwriting them.",
    )

    model_group = parser.add_argument_group("inference parameters")
    model_group.add_argument(
        "--segment-sec",
        type=float,
        default=defaults.segment_sec,
        help="Length of one processed segment, in seconds (must match training).",
    )
    model_group.add_argument(
        "--overlap-sec",
        type=float,
        default=defaults.overlap_sec,
        help="Overlap between consecutive segments, in seconds.",
    )
    model_group.add_argument(
        "--segment-batch-size",
        type=int,
        default=defaults.segment_batch_size,
        help="Number of segments pushed through the generator at once.",
    )
    model_group.add_argument(
        "--g-filters",
        type=int,
        default=defaults.g_filters,
        help="Generator base filter count (must match the checkpoint).",
    )
    model_group.add_argument(
        "--hifigan-source",
        default=defaults.hifigan_source,
        help="HuggingFace / SpeechBrain source of the HiFi-GAN vocoder.",
    )
    model_group.add_argument(
        "--hifigan-savedir",
        default=defaults.hifigan_savedir,
        help="Local cache directory for the downloaded vocoder.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Only report errors and the final summary.",
    )
    return parser.parse_args(argv)


def resolve_outputs(
    input_path: Path, output: str | None
) -> tuple[list[tuple[Path, Path]], Path]:
    """Return ``[(source, destination)]`` pairs plus the root output directory."""
    if input_path.is_file():
        if output is None:
            destination = input_path.with_name(f"{input_path.stem}_enhanced.wav")
        else:
            candidate = Path(output)
            is_dir = candidate.is_dir() or candidate.suffix == ""
            destination = (
                candidate / f"{input_path.stem}_enhanced.wav" if is_dir else candidate
            )
        return [(input_path, destination)], destination.parent
    raise ValueError("resolve_outputs expects a file; directories are handled separately.")


def find_clean_reference(
    source: Path, clean_root: Path | None, input_root: Path | None
) -> Path | None:
    """Locate the clean counterpart of ``source`` inside ``clean_root``.

    Matches on the path relative to the input root first, then falls back to
    the same stem with any supported extension.
    """
    if clean_root is None:
        return None
    if clean_root.is_file():
        return clean_root
    if not clean_root.is_dir():
        return None

    relative = source.relative_to(input_root) if input_root else Path(source.name)
    direct = clean_root / relative
    if direct.is_file():
        return direct

    for extension in AUDIO_EXTENSIONS:
        candidate = (clean_root / relative).with_suffix(extension)
        if candidate.is_file():
            return candidate

    matches = sorted(clean_root.rglob(f"{source.stem}.*"))
    for candidate in matches:
        if candidate.suffix.lower() in AUDIO_EXTENSIONS:
            return candidate
    return None


def figure_name(destination: Path, output_root: Path) -> Path:
    """Mirror the output layout for the spectrogram PNG of ``destination``."""
    try:
        return destination.relative_to(output_root).with_suffix(".png")
    except ValueError:
        return Path(f"{destination.stem}.png")


def report(result: EnhanceResult, source: Path, destination: Path) -> str:
    """Format a one-line progress message for a processed file."""
    return (
        f"{source.name} -> {destination} | "
        f"{result.duration_seconds:.2f}s audio, "
        f"{result.segment_count} segments, "
        f"{result.elapsed_seconds:.2f}s compute "
        f"(RTF {result.real_time_factor:.2f})"
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    input_path = Path(args.input).expanduser()
    if not input_path.exists():
        print(f"Input path does not exist: {input_path}", file=sys.stderr)
        return 1

    extensions = tuple(
        ext if ext.startswith(".") else f".{ext}"
        for ext in (e.strip().lower() for e in args.extensions.split(","))
        if ext
    )

    if input_path.is_dir():
        input_root: Path | None = input_path
        sources = collect_audio_files(
            input_path, extensions=extensions, recursive=not args.no_recursive
        )
        if not sources:
            print(f"No audio files found under: {input_path}", file=sys.stderr)
            return 1
        output_root = Path(args.output) if args.output else input_path.parent / f"{input_path.name}_enhanced"
        jobs = [
            (source, output_root / source.relative_to(input_path).with_suffix(".wav"))
            for source in sources
        ]
    else:
        input_root = None
        jobs, output_root = resolve_outputs(input_path, args.output)

    clean_root = Path(args.clean).expanduser() if args.clean else None
    if clean_root is not None and not clean_root.exists():
        print(f"Clean reference path does not exist: {clean_root}", file=sys.stderr)
        return 1

    spectrogram_dir = (
        Path(args.spectrogram_dir)
        if args.spectrogram_dir
        else output_root / "spectrograms"
    )

    infer_cfg = MelReGANInferenceConfig(
        segment_sec=args.segment_sec,
        overlap_sec=args.overlap_sec,
        g_filters=args.g_filters,
        segment_batch_size=args.segment_batch_size,
        hifigan_source=args.hifigan_source,
        hifigan_savedir=args.hifigan_savedir,
    )
    device = resolve_device(args.device)
    if not args.quiet:
        print(f"Device: {device}")
        print(f"Checkpoint: {args.checkpoint}")
        print(f"Files to process: {len(jobs)}")

    enhancer = MelReGANEnhancer.from_checkpoint(
        args.checkpoint, device=device, infer_cfg=infer_cfg
    )

    renderer = None
    if args.spectrograms:
        from src.mel_regan.visualize import MelSpectrogramRenderer

        renderer = MelSpectrogramRenderer(enhancer.audio_cfg, device=device)

    processed = 0
    skipped = 0
    failed: list[tuple[Path, str]] = []

    for index, (source, destination) in enumerate(jobs, start=1):
        if args.skip_existing and destination.exists():
            skipped += 1
            if not args.quiet:
                print(f"[{index}/{len(jobs)}] skipping existing {destination}")
            continue

        try:
            result = enhancer.enhance(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(destination), result.enhanced, result.sample_rate)

            if renderer is not None:
                noisy, _ = load_audio(source, enhancer.audio_cfg.sample_rate)
                panels = [("Noisy (input)", noisy), ("Enhanced (MelReGAN)", result.enhanced)]

                clean_path = find_clean_reference(source, clean_root, input_root)
                if clean_path is not None:
                    clean, _ = load_audio(clean_path, enhancer.audio_cfg.sample_rate)
                    panels.append(("Clean (reference)", clean))

                renderer.render(
                    panels,
                    spectrogram_dir / figure_name(destination, output_root),
                    title=source.name,
                    dpi=args.spectrogram_dpi,
                )

            processed += 1
            if not args.quiet:
                print(f"[{index}/{len(jobs)}] {report(result, source, destination)}")
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop a batch
            failed.append((source, str(exc)))
            print(f"[{index}/{len(jobs)}] FAILED {source}: {exc}", file=sys.stderr)

    print(
        f"\nDone. Enhanced {processed} file(s), skipped {skipped}, failed {len(failed)}."
    )
    if args.spectrograms and processed:
        print(f"Spectrograms written to: {spectrogram_dir}")
    if failed:
        for source, message in failed:
            print(f"  failed: {source}: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
