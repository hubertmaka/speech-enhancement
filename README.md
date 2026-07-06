# Speech Enhancement with Deep Generative Models

Reference implementation of the master's thesis

> **Application of deep generative models for clean speech reconstruction in
> communication applications**

by **Hubert Mąka**, AGH University of Krakow.

The repository contains the training and evaluation code for **MelReGAN**,
a conditional generative adversarial network that reconstructs clean
log-mel spectrograms from noisy speech and pairs them with the pretrained
HiFi-GAN vocoder to synthesise the final waveform.

## Overview

Modern telephony, VoIP, and conferencing pipelines routinely operate over
lossy codecs and additive-noise environments. Discriminative
denoisers can suppress noise but tend to leave spectral artefacts and
struggle in low-SNR regimes. This thesis studies **deep generative
models** as an alternative: instead of merely subtracting noise, the
model _hallucinates_ the plausible clean spectrogram, then hands it off
to a neural vocoder for waveform synthesis.

Three families of generative models are explored in the accompanying
report -- direct spectral regression (Pix2Pix / linear GAN baselines),
score-based diffusion models (SGMSE, CDiffuSE), and the proposed
**MelReGAN** two-stage system:

1. **MelReGAN generator** -- an attention-gated U-Net with BigGAN
   residual blocks, dilated bottleneck, and instance normalisation that
   maps a noisy log-mel spectrogram to a clean estimate at the same
   resolution.
2. **PatchGAN discriminator** -- spectrally-normalised residual PatchGAN
   used both for adversarial supervision and for feature-matching loss.
3. **HiFi-GAN vocoder** -- pretrained `speechbrain/tts-hifigan-libritts-16kHz`
   used to invert the enhanced mel-spectrogram back to the time domain.

Training is done on the **EARS-WHAM!** benchmark (clean EARS speech mixed
with WHAM! noise at SNRs sampled uniformly in [-2.5 dB, 17.5 dB]).
Evaluation combines reference metrics (PESQ, STOI, ESTOI) with the
reference-free SQUIM objective/subjective estimator.

## Repository layout

```
speech-enhancement-ml/
├── src/
│   ├── configs.py           # Dataclass configurations for every stage
│   ├── datasets.py          # AudioLoader + spectrogram/scaler/normaliser pipeline
│   ├── callbacks.py         # SpectrogramLogger Lightning callback
│   ├── metadata.py          # EARS / WHAM! metadata preprocessing
│   ├── utils.py             # Shared low-level helpers (init_weights)
│   ├── mel_regan/           # MelReGAN implementation (main contribution)
│   │   ├── layers.py        # Reusable conv/attention/residual blocks
│   │   ├── models.py        # Generator + Discriminator
│   │   ├── losses.py        # SpectrogramLoss + MaskedSpectralLoss
│   │   ├── strategies.py    # PyTorch Lightning training strategy
│   │   ├── files_utils.py   # EARS-WHAM filesystem helpers
│   │   ├── utils.py         # Factory helpers (configs, trainer, callbacks, ...)
│   │   ├── train.py         # CLI entry-point (python -m src.mel_regan.train)
│   │   └── evaluate.py      # PESQ/STOI/ESTOI/SQUIM evaluation utilities
│   ├── pix2pix/             # Pix2Pix baseline
│   └── linear_bin2bin/      # Linear STFT baseline
├── train/
│   ├── train_melregan.py    # Thin runnable wrapper around src.mel_regan.train
│   └── train-notebook-v1.ipynb  # Original Kaggle training notebook
├── notebooks/               # Exploratory / plotting notebooks used in the thesis
├── eval/                    # Aggregated evaluation artefacts (LaTeX tables, refs)
├── examples/                # Deterministic audio samples produced by MelReGAN
│   ├── test/                # Test-set samples (noisy / enhanced / clean triplets)
│   ├── blind/               # Blind-set samples (noisy / enhanced pairs)
│   └── README.md            # Table of every example with source metadata
├── pyproject.toml
└── uv.lock
```

## Requirements

- Python **3.13** (pinned via `.python-version`)
- CUDA-capable GPU strongly recommended for training (mixed precision is
  enabled by default via `precision="16-mixed"`)
- The evaluation stack (`speechbrain`, `torchmetrics[audio]`) additionally
  requires `pesq`, `pystoi`, and downloads the HiFi-GAN + SQUIM weights on
  first use

All Python dependencies are declared in `pyproject.toml` (and pinned in
`uv.lock`); the main ones are `torch`, `torchaudio`, `pytorch-lightning`,
`librosa`, `soundfile`, `speechbrain`, `torchmetrics`, `pesq`, `pystoi`,
`scikit-learn`, and the usual plotting stack.

## Installation

The project uses [uv](https://docs.astral.sh/uv/) for reproducible
environment management.

```bash
# 1. Install uv (skip if you already have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone and enter the repository
git clone https://github.com/<your-fork>/speech-enhancement-ml.git
cd speech-enhancement-ml

# 3. Create the virtual environment and install the locked dependencies
uv sync

# 4. (Optional) activate the virtual environment for interactive use
source .venv/bin/activate
```

Alternatively, with plain `pip`:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Datasets

Training and evaluation follow the **EARS-WHAM!** protocol. You need:

- **EARS** (Expressive Anechoic Recordings of Speech), Facebook AI Research,
  released under CC-BY-NC 4.0. Original site:
  <https://github.com/facebookresearch/ears_dataset>.
- **WHAM!** (WSJ0 Hipster Ambient Mixtures), released under CC-BY-NC 4.0.
  Original site: <http://wham.whisper.ai/>.

Once downloaded, arrange the training and validation subsets so that
each contains sibling `noisy/` and `clean/` directories, further split
per speaker:

```
<data-root>/
├── train/
│   ├── noisy/<speaker>/*.wav
│   └── clean/<speaker>/*.wav
└── valid/
    ├── noisy/<speaker>/*.wav
    └── clean/<speaker>/*.wav
```

Audio is expected at **16 kHz mono**. `AudioLoader` will raise a clear
error if the sample rate does not match `MixingAudioDatasetConfig.sample_rate`.

## Training

The recommended entry point is `train/train_melregan.py`, which is a
thin wrapper around `src.mel_regan.train.main`:

```bash
uv run python train/train_melregan.py \
    --train-root /path/to/ears-wham/train \
    --valid-root /path/to/ears-wham/valid \
    --resume-from checkpoints/last.ckpt
```

Or equivalently as a module:

```bash
uv run python -m src.mel_regan.train \
    --train-root /path/to/ears-wham/train \
    --valid-root /path/to/ears-wham/valid
```

Command-line options:

| Flag            | Description                                                               | Default                 |
| --------------- | ------------------------------------------------------------------------- | ----------------------- |
| `--train-root`  | Path to the training subset containing `noisy/` and `clean/`.             | (required)              |
| `--valid-root`  | Path to the validation subset.                                            | (required)              |
| `--resume-from` | Optional checkpoint to resume from. Ignored when the path does not exist. | `checkpoints/last.ckpt` |

The exact hyperparameters (batch size, learning rate, filter counts,
loss weights, etc.) live in `create_configs()` inside
`src/mel_regan/utils.py`. Modify them there to sweep over
configurations; the CLI intentionally exposes only the paths.

Artefacts produced during training:

- **Checkpoints** -- top-3 and last, written to `checkpoints/`.
- **TensorBoard logs** -- `tb_logs/mel_MelReGAN/`; launch with
  `tensorboard --logdir tb_logs/`.
- **CSV metrics** -- `csv_logs/mel_MelReGAN/metrics.csv`.
- **Spectrogram grids** -- `saved_spectrograms/version_N/epoch_XXX_grid.png`,
  one triple (noisy / generated / clean) per validation epoch.

## Evaluation

`src/mel_regan/evaluate.py` provides two entry points:

- `evaluate_from_checkpoint(...)` -- Jupyter-friendly qualitative viewer
  that displays three spectrograms and plays back the vocoded noisy /
  enhanced / clean waveforms.
- `evaluate_audio_enhancement(...)` -- runs the full evaluation grid
  used in the thesis (PESQ, STOI, ESTOI, SQUIM MOS + STOI + PESQ +
  SI-SDR across an SNR sweep from -2.5 dB to 17.5 dB in 2.5 dB steps)
  and returns a long-format `pandas.DataFrame`; combine it with
  `plot_and_save_results(...)` to render the summary figure.

## Example audio

The [`examples/`](examples/) directory bundles a deterministic set of
30 audio triplets produced with the final MelReGAN checkpoint. Each
sub-folder contains the noisy input, the MelReGAN-enhanced output, and
(for the test subset) the clean reference used during evaluation.

### Test subset (with clean reference)

| #   | Source                             | Noisy                                            | Enhanced                                               | Clean                                            |
| --- | ---------------------------------- | ------------------------------------------------ | ------------------------------------------------------ | ------------------------------------------------ |
| 0   | `test/noisy/p107/00412_-0.7dB.wav` | [noisy](examples/test/00_00412_-0.7dB/noisy.wav) | [enhanced](examples/test/00_00412_-0.7dB/enhanced.wav) | [clean](examples/test/00_00412_-0.7dB/clean.wav) |
| 1   | `test/noisy/p106/00313_12.2dB.wav` | [noisy](examples/test/01_00313_12.2dB/noisy.wav) | [enhanced](examples/test/01_00313_12.2dB/enhanced.wav) | [clean](examples/test/01_00313_12.2dB/clean.wav) |
| 2   | `test/noisy/p107/00551_14.4dB.wav` | [noisy](examples/test/02_00551_14.4dB/noisy.wav) | [enhanced](examples/test/02_00551_14.4dB/enhanced.wav) | [clean](examples/test/02_00551_14.4dB/clean.wav) |
| 3   | `test/noisy/p105/00071_14.3dB.wav` | [noisy](examples/test/03_00071_14.3dB/noisy.wav) | [enhanced](examples/test/03_00071_14.3dB/enhanced.wav) | [clean](examples/test/03_00071_14.3dB/clean.wav) |
| 4   | `test/noisy/p106/00212_14.3dB.wav` | [noisy](examples/test/04_00212_14.3dB/noisy.wav) | [enhanced](examples/test/04_00212_14.3dB/enhanced.wav) | [clean](examples/test/04_00212_14.3dB/clean.wav) |
| 5   | `test/noisy/p106/00370_10.9dB.wav` | [noisy](examples/test/05_00370_10.9dB/noisy.wav) | [enhanced](examples/test/05_00370_10.9dB/enhanced.wav) | [clean](examples/test/05_00370_10.9dB/clean.wav) |
| 6   | `test/noisy/p106/00294_12.2dB.wav` | [noisy](examples/test/06_00294_12.2dB/noisy.wav) | [enhanced](examples/test/06_00294_12.2dB/enhanced.wav) | [clean](examples/test/06_00294_12.2dB/clean.wav) |
| 7   | `test/noisy/p106/00109_13.7dB.wav` | [noisy](examples/test/07_00109_13.7dB/noisy.wav) | [enhanced](examples/test/07_00109_13.7dB/enhanced.wav) | [clean](examples/test/07_00109_13.7dB/clean.wav) |
| 8   | `test/noisy/p106/00395_6.9dB.wav`  | [noisy](examples/test/08_00395_6.9dB/noisy.wav)  | [enhanced](examples/test/08_00395_6.9dB/enhanced.wav)  | [clean](examples/test/08_00395_6.9dB/clean.wav)  |
| 9   | `test/noisy/p105/00220_6.0dB.wav`  | [noisy](examples/test/09_00220_6.0dB/noisy.wav)  | [enhanced](examples/test/09_00220_6.0dB/enhanced.wav)  | [clean](examples/test/09_00220_6.0dB/clean.wav)  |
| 10  | `test/noisy/p106/00311_6.5dB.wav`  | [noisy](examples/test/10_00311_6.5dB/noisy.wav)  | [enhanced](examples/test/10_00311_6.5dB/enhanced.wav)  | [clean](examples/test/10_00311_6.5dB/clean.wav)  |
| 11  | `test/noisy/p104/00440_8.1dB.wav`  | [noisy](examples/test/11_00440_8.1dB/noisy.wav)  | [enhanced](examples/test/11_00440_8.1dB/enhanced.wav)  | [clean](examples/test/11_00440_8.1dB/clean.wav)  |
| 12  | `test/noisy/p106/00548_5.9dB.wav`  | [noisy](examples/test/12_00548_5.9dB/noisy.wav)  | [enhanced](examples/test/12_00548_5.9dB/enhanced.wav)  | [clean](examples/test/12_00548_5.9dB/clean.wav)  |
| 13  | `test/noisy/p106/00418_-0.1dB.wav` | [noisy](examples/test/13_00418_-0.1dB/noisy.wav) | [enhanced](examples/test/13_00418_-0.1dB/enhanced.wav) | [clean](examples/test/13_00418_-0.1dB/clean.wav) |
| 14  | `test/noisy/p104/00240_5.7dB.wav`  | [noisy](examples/test/14_00240_5.7dB/noisy.wav)  | [enhanced](examples/test/14_00240_5.7dB/enhanced.wav)  | [clean](examples/test/14_00240_5.7dB/clean.wav)  |
| 15  | `test/noisy/p107/00300_-1.2dB.wav` | [noisy](examples/test/15_00300_-1.2dB/noisy.wav) | [enhanced](examples/test/15_00300_-1.2dB/enhanced.wav) | [clean](examples/test/15_00300_-1.2dB/clean.wav) |
| 16  | `test/noisy/p106/00255_3.0dB.wav`  | [noisy](examples/test/16_00255_3.0dB/noisy.wav)  | [enhanced](examples/test/16_00255_3.0dB/enhanced.wav)  | [clean](examples/test/16_00255_3.0dB/clean.wav)  |
| 17  | `test/noisy/p106/00452_8.8dB.wav`  | [noisy](examples/test/17_00452_8.8dB/noisy.wav)  | [enhanced](examples/test/17_00452_8.8dB/enhanced.wav)  | [clean](examples/test/17_00452_8.8dB/clean.wav)  |
| 18  | `test/noisy/p106/00122_2.4dB.wav`  | [noisy](examples/test/18_00122_2.4dB/noisy.wav)  | [enhanced](examples/test/18_00122_2.4dB/enhanced.wav)  | [clean](examples/test/18_00122_2.4dB/clean.wav)  |
| 19  | `test/noisy/p104/00080_-0.2dB.wav` | [noisy](examples/test/19_00080_-0.2dB/noisy.wav) | [enhanced](examples/test/19_00080_-0.2dB/enhanced.wav) | [clean](examples/test/19_00080_-0.2dB/clean.wav) |

### Blind test set (no reference)

| #   | Source                    | Noisy                                      | Enhanced                                         |
| --- | ------------------------- | ------------------------------------------ | ------------------------------------------------ |
| 0   | `blind_testset/00361.wav` | [noisy](examples/blind/00_00361/noisy.wav) | [enhanced](examples/blind/00_00361/enhanced.wav) |
| 1   | `blind_testset/00608.wav` | [noisy](examples/blind/01_00608/noisy.wav) | [enhanced](examples/blind/01_00608/enhanced.wav) |
| 2   | `blind_testset/00121.wav` | [noisy](examples/blind/02_00121/noisy.wav) | [enhanced](examples/blind/02_00121/enhanced.wav) |
| 3   | `blind_testset/00471.wav` | [noisy](examples/blind/03_00471/noisy.wav) | [enhanced](examples/blind/03_00471/enhanced.wav) |
| 4   | `blind_testset/00252.wav` | [noisy](examples/blind/04_00252/noisy.wav) | [enhanced](examples/blind/04_00252/enhanced.wav) |
| 5   | `blind_testset/00175.wav` | [noisy](examples/blind/05_00175/noisy.wav) | [enhanced](examples/blind/05_00175/enhanced.wav) |
| 6   | `blind_testset/00321.wav` | [noisy](examples/blind/06_00321/noisy.wav) | [enhanced](examples/blind/06_00321/enhanced.wav) |
| 7   | `blind_testset/00695.wav` | [noisy](examples/blind/07_00695/noisy.wav) | [enhanced](examples/blind/07_00695/enhanced.wav) |
| 8   | `blind_testset/00707.wav` | [noisy](examples/blind/08_00707/noisy.wav) | [enhanced](examples/blind/08_00707/enhanced.wav) |
| 9   | `blind_testset/00619.wav` | [noisy](examples/blind/09_00619/noisy.wav) | [enhanced](examples/blind/09_00619/enhanced.wav) |

## Acknowledgements

- **EARS** dataset -- Facebook AI Research.
- **WHAM!** dataset -- WSJ0 Hipster Ambient Mixtures.
- **HiFi-GAN** -- pretrained checkpoint `speechbrain/tts-hifigan-libritts-16kHz`.
- **SQUIM** -- reference-free objective/subjective evaluators from
  `torchaudio.pipelines`.
- PyTorch Lightning, Torchaudio, TorchMetrics, and the wider open-source
  scientific-Python stack.
