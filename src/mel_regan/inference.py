# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
#
# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the project root
# for the full license text.

"""Standalone inference for MelReGAN: enhance arbitrary-length audio files.

Training operates on fixed 2.096 s windows, so full-length recordings are
processed by splitting them into overlapping segments, enhancing each
segment independently, and recombining the predicted mel spectrograms with
an equal-power crossfade before a single HiFi-GAN pass. Overlap-add is done
in the *linear* mel domain (not dB and not log), because only there does a
weighted sum correspond to a physically meaningful blend.

The module reuses the training-time preprocessing blocks from
:mod:`src.datasets`, which guarantees that inference sees exactly the same
mel / dB / normalisation transform the generator was trained on.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from src.configs import (
    AudioPreprocessorConfig,
    MelReGANInferenceConfig,
    NormalizerConfig,
)
from src.datasets import (
    AudioToDBScaler,
    DataPipeline,
    DBToLogScaler,
    MelSpectrogramProcessor,
    MinMaxFixedNormalizer,
    TrimAdjuster,
)
from src.mel_regan.models import MelReGANGenerator
from src.mel_regan.utils import create_configs

AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif")


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------


def apply_torchaudio_shim() -> None:
    """Restore ``torchaudio.list_audio_backends`` for SpeechBrain.

    SpeechBrain's import chain calls ``torchaudio.list_audio_backends()``,
    which was removed in torchaudio >= 2.9. Re-expose the private helper so
    the HiFi-GAN vocoder can be imported on a current torchaudio.
    """
    try:
        import torchaudio
    except ImportError:
        return
    if hasattr(torchaudio, "list_audio_backends"):
        return
    try:
        from torchaudio._backend.utils import list_audio_backends as _lab

        torchaudio.list_audio_backends = _lab
    except Exception:
        torchaudio.list_audio_backends = lambda: ["soundfile"]


def apply_huggingface_shim() -> None:
    """Make SpeechBrain's downloader work with huggingface_hub >= 1.0.

    SpeechBrain 1.0.x still passes the long-deprecated ``use_auth_token``
    keyword (and a few other legacy kwargs) to ``hf_hub_download``, which
    raises ``TypeError`` on recent hub releases. It also probes for optional
    files (``custom.py``) and expects the old requests-based failure that it
    maps to ``ValueError``; hub >= 1.0 raises its own httpx-based error
    instead. Wrap the function to restore both behaviours.
    """
    try:
        import huggingface_hub
    except ImportError:
        return

    download = huggingface_hub.hf_hub_download
    if getattr(download, "_melregan_shim", False):
        return

    import inspect

    try:
        parameters = inspect.signature(download).parameters
    except (TypeError, ValueError):
        return
    if "use_auth_token" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return

    accepted = set(parameters)
    not_found_errors = tuple(
        error
        for error in (
            getattr(huggingface_hub.errors, name, None)
            for name in ("EntryNotFoundError", "RemoteEntryNotFoundError")
        )
        if isinstance(error, type) and issubclass(error, Exception)
    )

    def patched(*args, **kwargs):
        if "use_auth_token" in kwargs:
            kwargs.setdefault("token", kwargs.pop("use_auth_token"))
        cleaned = {key: value for key, value in kwargs.items() if key in accepted}
        try:
            return download(*args, **cleaned)
        except not_found_errors as exc:
            raise ValueError("File not found on HF hub") from exc

    patched._melregan_shim = True
    huggingface_hub.hf_hub_download = patched


def resolve_device(requested: str | None = None) -> torch.device:
    """Return a usable device, falling back to CPU when the request is not available."""
    if requested and requested != "auto":
        name = requested.split(":")[0]
        if name == "cuda" and not torch.cuda.is_available():
            print("CUDA is not available, falling back to CPU.")
            return torch.device("cpu")
        if name == "mps" and not torch.backends.mps.is_available():
            print("MPS is not available, falling back to CPU.")
            return torch.device("cpu")
        return torch.device(requested)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collect_audio_files(
    directory: str | Path,
    extensions: tuple[str, ...] = AUDIO_EXTENSIONS,
    recursive: bool = True,
) -> list[Path]:
    """Return every audio file under ``directory``, sorted for determinism."""
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")
    pattern = "**/*" if recursive else "*"
    files = [
        path
        for path in root.glob(pattern)
        if path.is_file() and path.suffix.lower() in extensions
    ]
    return sorted(files)


# ---------------------------------------------------------------------------
# Model / pipeline construction
# ---------------------------------------------------------------------------


def default_configs() -> tuple[AudioPreprocessorConfig, NormalizerConfig, MelReGANInferenceConfig]:
    """Return the audio, normaliser, and inference configs used by the released model.

    The audio and normaliser configs are taken verbatim from
    :func:`src.mel_regan.utils.create_configs` so that inference cannot drift
    away from the training-time preprocessing.
    """
    configs = create_configs()
    infer_cfg = MelReGANInferenceConfig(
        segment_sec=configs["mixing_audio_cfg"].segment_sec,
        g_filters=configs["train_cfg"].g_filters,
    )
    return configs["audio_preprocessor_cfg"], configs["normalizer_cfg"], infer_cfg


def extract_generator_state_dict(payload: dict) -> dict[str, torch.Tensor]:
    """Pull raw generator tensors out of any of the checkpoint layouts we produce."""
    if payload and all(isinstance(v, torch.Tensor) for v in payload.values()):
        return payload

    state_dict = payload.get("state_dict")
    if isinstance(state_dict, dict):
        generator_sd = {
            key[len("generator.") :]: value
            for key, value in state_dict.items()
            if key.startswith("generator.")
        }
        if generator_sd:
            return generator_sd

    generator = payload.get("generator")
    if isinstance(generator, dict):
        return generator

    prefixes = ("conv_in", "down", "bottleneck", "att", "dec", "final")
    direct = {
        key: value
        for key, value in payload.items()
        if isinstance(value, torch.Tensor) and key.startswith(prefixes)
    }
    if direct:
        return direct
    raise RuntimeError("Could not locate MelReGAN generator weights in the checkpoint.")


def load_generator(
    checkpoint_path: str | Path,
    g_filters: int,
    device: torch.device,
) -> MelReGANGenerator:
    """Instantiate the generator and load weights from ``checkpoint_path``."""
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        payload = torch.load(str(path), map_location=device, weights_only=True)
    except Exception:
        # Lightning checkpoints pickle dataclasses, which the safe loader
        # refuses; fall back to the unrestricted loader for those.
        payload = torch.load(str(path), map_location=device, weights_only=False)

    generator = MelReGANGenerator(start_filters=g_filters).to(device)
    state_dict = extract_generator_state_dict(payload)
    try:
        generator.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        missing, unexpected = generator.load_state_dict(state_dict, strict=False)
        print(
            f"Warning: non-strict checkpoint load "
            f"(missing={len(missing)}, unexpected={len(unexpected)})."
        )
    generator.eval()
    return generator


def load_hifigan(
    source: str,
    savedir: str,
    device: torch.device | str,
):
    """Load the pretrained SpeechBrain HiFi-GAN vocoder."""
    apply_torchaudio_shim()
    apply_huggingface_shim()
    try:
        from speechbrain.inference.vocoders import HIFIGAN
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "SpeechBrain is required for vocoding. Install it with `uv sync` "
            "or `pip install speechbrain`."
        ) from exc
    return HIFIGAN.from_hparams(
        source=source,
        savedir=savedir,
        run_opts={"device": str(device)},
    )


def build_inference_pipeline(
    audio_cfg: AudioPreprocessorConfig,
    normalizer_cfg: NormalizerConfig,
    device: torch.device,
) -> tuple[DataPipeline, DBToLogScaler]:
    """Build the deterministic (augmentation-free) preprocessing pipeline."""
    pipeline = DataPipeline(
        preprocessor=MelSpectrogramProcessor(config=audio_cfg),
        scale_converter=AudioToDBScaler(audio_cfg),
        scaler=MinMaxFixedNormalizer(normalizer_cfg),
        adjuster=TrimAdjuster(audio_cfg),
    ).to(device)
    db_to_log = DBToLogScaler(audio_cfg).to(device)
    return pipeline, db_to_log


@dataclass
class MelReGANEnhancer:
    """Bundle of everything needed to enhance audio, loaded once and reused."""

    generator: MelReGANGenerator
    pipeline: DataPipeline
    db_to_log: DBToLogScaler
    hifi_gan: object
    audio_cfg: AudioPreprocessorConfig
    infer_cfg: MelReGANInferenceConfig
    device: torch.device

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        infer_cfg: MelReGANInferenceConfig | None = None,
    ) -> "MelReGANEnhancer":
        """Load the generator and vocoder and return a ready-to-use enhancer."""
        audio_cfg, normalizer_cfg, default_infer_cfg = default_configs()
        infer_cfg = infer_cfg or default_infer_cfg
        resolved = (
            device if isinstance(device, torch.device) else resolve_device(device)
        )

        generator = load_generator(checkpoint_path, infer_cfg.g_filters, resolved)
        pipeline, db_to_log = build_inference_pipeline(audio_cfg, normalizer_cfg, resolved)
        hifi_gan = load_hifigan(
            source=infer_cfg.hifigan_source,
            savedir=infer_cfg.hifigan_savedir,
            device=resolved,
        )
        return cls(
            generator=generator,
            pipeline=pipeline,
            db_to_log=db_to_log,
            hifi_gan=hifi_gan,
            audio_cfg=audio_cfg,
            infer_cfg=infer_cfg,
            device=resolved,
        )

    def enhance(self, audio_path: str | Path) -> "EnhanceResult":
        """Enhance a single audio file."""
        return enhance_file(
            audio_path,
            generator=self.generator,
            pipeline=self.pipeline,
            db_to_log=self.db_to_log,
            hifi_gan=self.hifi_gan,
            audio_cfg=self.audio_cfg,
            infer_cfg=self.infer_cfg,
            device=self.device,
        )


# ---------------------------------------------------------------------------
# Segmentation helpers
# ---------------------------------------------------------------------------


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Downmix an interleaved multi-channel array to mono."""
    if audio.ndim == 1:
        return audio
    if audio.ndim == 2:
        return audio.mean(axis=1)
    raise ValueError(f"Unsupported audio shape: {audio.shape}")


def load_audio(path: str | Path, target_sample_rate: int) -> tuple[np.ndarray, int]:
    """Read an audio file as mono float32 and resample to ``target_sample_rate``."""
    audio, sample_rate = sf.read(str(path), dtype="float32")
    audio = to_mono(audio)
    if sample_rate != target_sample_rate:
        from librosa import resample

        audio = resample(audio, orig_sr=sample_rate, target_sr=target_sample_rate)
    return audio.astype(np.float32, copy=False), sample_rate


def segment_audio_with_overlap(
    audio: np.ndarray,
    segment_samples: int,
    overlap_samples: int,
) -> tuple[torch.Tensor, int, int, list[int], int]:
    """Split ``audio`` into overlapping fixed-size segments.

    Returns the stacked segments together with the original length, the
    amount of zero padding added, the start sample of every segment, and the
    hop size in samples.
    """
    original_length = int(audio.shape[0])
    if segment_samples <= 0:
        raise ValueError("segment_samples must be > 0")
    if overlap_samples < 0:
        raise ValueError("overlap_samples must be >= 0")
    if overlap_samples >= segment_samples:
        raise ValueError("overlap_samples must be < segment_samples")

    hop_samples = segment_samples - overlap_samples

    if original_length == 0:
        silence = torch.zeros(1, segment_samples, dtype=torch.float32)
        return silence, 0, segment_samples, [0], hop_samples

    if original_length <= segment_samples:
        pad_amount = segment_samples - original_length
        if pad_amount > 0:
            audio = np.pad(audio, (0, pad_amount), mode="constant")
        segments = torch.from_numpy(audio).view(1, segment_samples)
        return segments, original_length, pad_amount, [0], hop_samples

    num_segments = int(math.ceil((original_length - segment_samples) / hop_samples)) + 1
    padded_length = (num_segments - 1) * hop_samples + segment_samples
    pad_amount = padded_length - original_length
    if pad_amount > 0:
        audio = np.pad(audio, (0, pad_amount), mode="constant")

    starts = [i * hop_samples for i in range(num_segments)]
    stacked = np.stack([audio[s : s + segment_samples] for s in starts], axis=0)
    segments = torch.from_numpy(stacked.astype(np.float32, copy=False))
    return segments, original_length, pad_amount, starts, hop_samples


def build_crossfade_window(
    segment_frames: int, overlap_frames: int, device: torch.device
) -> torch.Tensor:
    """Return an equal-power (sin/cos) fade-in/fade-out window over spectrogram frames.

    A linear ramp would make the summed overlap dip in power at every segment
    boundary, which is clearly audible; the sine ramp keeps it flat.
    """
    if overlap_frames <= 0:
        return torch.ones(1, 1, segment_frames, device=device)
    overlap_frames = min(overlap_frames, max(0, segment_frames // 2))
    if overlap_frames <= 0:
        return torch.ones(1, 1, segment_frames, device=device)

    window = torch.ones(segment_frames, device=device)
    idx = torch.arange(1, overlap_frames + 1, device=device, dtype=torch.float32)
    ramp = torch.sin(0.5 * math.pi * idx / (overlap_frames + 1))
    window[:overlap_frames] = ramp
    window[-overlap_frames:] = torch.flip(ramp, dims=[0])
    return window.view(1, 1, segment_frames)


# ---------------------------------------------------------------------------
# Enhancement
# ---------------------------------------------------------------------------


@dataclass
class EnhanceResult:
    """Enhanced waveform plus the bookkeeping needed for logging and plots."""

    enhanced: np.ndarray
    sample_rate: int
    input_sample_rate: int
    input_num_samples: int
    output_num_samples: int
    segment_count: int
    pad_samples: int
    segment_samples: int
    overlap_samples: int
    hop_samples: int
    elapsed_seconds: float

    @property
    def duration_seconds(self) -> float:
        return self.output_num_samples / self.sample_rate

    @property
    def real_time_factor(self) -> float:
        duration = self.duration_seconds
        return self.elapsed_seconds / duration if duration > 0 else float("nan")


@torch.no_grad()
def enhance_file(
    audio_path: str | Path,
    generator: MelReGANGenerator,
    pipeline: DataPipeline,
    db_to_log: DBToLogScaler,
    hifi_gan,
    *,
    audio_cfg: AudioPreprocessorConfig,
    infer_cfg: MelReGANInferenceConfig,
    device: torch.device,
) -> EnhanceResult:
    """Enhance one audio file of arbitrary length.

    The file is resampled to the model rate, split into overlapping segments,
    enhanced segment-by-segment in the normalised dB domain, crossfaded back
    together in the linear mel domain, and vocoded with a single HiFi-GAN
    call over the reassembled spectrogram.
    """
    audio, input_sample_rate = load_audio(audio_path, audio_cfg.sample_rate)
    input_num_samples = int(audio.shape[0])

    segment_samples = int(infer_cfg.segment_sec * audio_cfg.sample_rate)
    if segment_samples <= 0:
        raise ValueError("infer_cfg.segment_sec must be > 0")

    overlap_samples = int(infer_cfg.overlap_sec * audio_cfg.sample_rate)
    overlap_samples = max(0, min(overlap_samples, segment_samples - audio_cfg.hop_length))
    # Snap the overlap to a whole number of STFT hops so the sample-domain
    # segment starts map exactly onto spectrogram frame indices.
    overlap_samples = (overlap_samples // audio_cfg.hop_length) * audio_cfg.hop_length

    segments, original_length, pad_samples, starts, hop_samples = segment_audio_with_overlap(
        audio, segment_samples, overlap_samples
    )

    started_at = time.perf_counter()

    segment_frames = int(audio_cfg.max_spec_shapes[1])
    total_frames = (starts[-1] // audio_cfg.hop_length) + segment_frames
    linear_accumulator = torch.zeros(1, audio_cfg.n_mels, total_frames, device=device)
    weight_accumulator = torch.zeros(1, 1, total_frames, device=device)

    # MelSpectrogram runs with center=False, so sample-domain overlap does not
    # translate linearly into frame overlap; derive it from the frame hop.
    hop_frames = hop_samples // audio_cfg.hop_length
    overlap_frames = max(0, segment_frames - hop_frames)
    window = build_crossfade_window(segment_frames, overlap_frames, device)

    batch_size = max(1, infer_cfg.segment_batch_size)
    for offset in range(0, segments.size(0), batch_size):
        batch = segments[offset : offset + batch_size].to(device)
        batch_starts = starts[offset : offset + batch_size]

        noisy_spec_norm = pipeline.forward_single(batch)
        enhanced_spec_norm = generator(noisy_spec_norm)
        enhanced_spec_db = pipeline.scaler.denormalize(enhanced_spec_norm)
        enhanced_linear = db_to_log.db_to_linear(enhanced_spec_db).squeeze(1)

        for local_idx, start_sample in enumerate(batch_starts):
            frame_start = start_sample // audio_cfg.hop_length
            frame_end = frame_start + enhanced_linear.shape[-1]
            segment_mel = enhanced_linear[local_idx : local_idx + 1]
            linear_accumulator[:, :, frame_start:frame_end] += segment_mel * window
            weight_accumulator[:, :, frame_start:frame_end] += window

    full_linear = linear_accumulator / torch.clamp(weight_accumulator, min=1e-8)
    enhanced_tensor = hifi_gan.decode_batch(db_to_log.linear_to_log(full_linear))
    elapsed_seconds = time.perf_counter() - started_at

    enhanced = enhanced_tensor.squeeze().detach().cpu().numpy()
    if enhanced.ndim > 1:
        enhanced = enhanced.reshape(-1)
    enhanced = np.clip(enhanced[:original_length], -1.0, 1.0)

    return EnhanceResult(
        enhanced=enhanced,
        sample_rate=audio_cfg.sample_rate,
        input_sample_rate=input_sample_rate,
        input_num_samples=input_num_samples,
        output_num_samples=int(enhanced.shape[0]),
        segment_count=int(segments.size(0)),
        pad_samples=pad_samples,
        segment_samples=segment_samples,
        overlap_samples=overlap_samples,
        hop_samples=hop_samples,
        elapsed_seconds=elapsed_seconds,
    )
