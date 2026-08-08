# Poprawa jakości mowy z wykorzystaniem głębokich modeli generatywnych

[English](README.md) | **Polski**

Referencyjna implementacja pracy magisterskiej

> **Zastosowanie głębokich modeli generatywnych do rekonstrukcji czystej mowy
> w zastosowaniach komunikacyjnych**

autorstwa **Huberta Mąki**, Akademia Górniczo-Hutnicza w Krakowie.

Repozytorium zawiera kod treningowy i ewaluacyjny modelu **MelReGAN** --
warunkowej generatywnej sieci z przeciwnikiem (cGAN), która rekonstruuje
czyste spektrogramy log-melowe z zaszumionej mowy i łączy je z wytrenowanym
wcześniej wokoderem HiFi-GAN w celu syntezy końcowego przebiegu czasowego.

## Powiązane repozytorium

Pełny zestaw ewaluacyjny użyty w pracy znajduje się w osobnym repozytorium:

**<https://github.com/hubertmaka/speech-enhancement-evaluations>**

Zawiera ono sterowniki inferencji siedmiu modeli odniesienia (CDiffuSE,
CleanUNet, Conv-TasNet, HiFi-GAN, MetricGAN+, RVAE, SGMSE+), skrypty metryk
(PESQ / STOI / ESTOI / SI-SDR / DNSMOS / SQUIM / WER), agregację wyników oraz
skrypty generujące wszystkie tabele i rysunki do pracy.

**To** repozytorium zawiera sam model: architekturę MelReGAN, kod treningowy
oraz samodzielne CLI do oczyszczania nagrań.

## Przegląd

Współczesne systemy telefonii, VoIP i telekonferencji rutynowo pracują z
kodekami stratnymi oraz w środowiskach z szumem addytywnym. Klasyczne
dyskryminacyjne metody odszumiania potrafią tłumić szum, ale zwykle
pozostawiają artefakty widmowe i słabo radzą sobie przy niskich wartościach
SNR. Niniejsza praca bada **głębokie modele generatywne** jako alternatywę:
zamiast jedynie odejmować szum, model _generuje_ prawdopodobny czysty
spektrogram, a następnie przekazuje go do neuronowego wokodera, który
syntezuje sygnał.

W towarzyszącym raporcie przeanalizowano trzy rodziny modeli generatywnych --
bezpośrednią regresję widmową (linie bazowe Pix2Pix / liniowy GAN), modele
dyfuzyjne oparte na funkcji score (SGMSE, CDiffuSE) oraz zaproponowany
dwuetapowy system **MelReGAN**:

1. **Generator MelReGAN** -- sieć U-Net z bramkami uwagi, blokami
   rezydualnymi typu BigGAN, dylatowanym wąskim gardłem i normalizacją
   instancyjną, odwzorowująca zaszumiony spektrogram log-melowy na
   estymatę czystego spektrogramu o tej samej rozdzielczości.
2. **Dyskryminator PatchGAN** -- rezydualny PatchGAN z normalizacją widmową,
   wykorzystywany zarówno do nadzoru adwersarialnego, jak i do straty
   dopasowania cech (feature matching).
3. **Wokoder HiFi-GAN** -- wytrenowany model `speechbrain/tts-hifigan-libritts-16kHz`,
   używany do odwrócenia poprawionego spektrogramu melowego z powrotem do
   dziedziny czasu.

Trening prowadzony jest na zbiorze **EARS-WHAM!** (czysta mowa EARS zmieszana
z szumem WHAM! przy SNR losowanym równomiernie z przedziału [-2,5 dB, 17,5 dB]).
Ewaluacja łączy metryki referencyjne (PESQ, STOI, ESTOI) z bezreferencyjnym
estymatorem obiektywnym/subiektywnym SQUIM.

## Struktura repozytorium

```
speech-enhancement-ml/
├── src/
│   ├── configs.py           # Konfiguracje (dataclass) dla wszystkich etapów
│   ├── datasets.py          # AudioLoader + potok spektrogram/skalery/normalizatory
│   ├── callbacks.py         # Callback SpectrogramLogger dla Lightning
│   ├── metadata.py          # Wstępne przetwarzanie metadanych EARS / WHAM!
│   ├── utils.py             # Współdzielone funkcje pomocnicze (init_weights)
│   ├── mel_regan/           # Implementacja MelReGAN (główny wkład pracy)
│   │   ├── layers.py        # Bloki konwolucyjne / uwagi / rezydualne
│   │   ├── models.py        # Generator + dyskryminator
│   │   ├── losses.py        # SpectrogramLoss + MaskedSpectralLoss
│   │   ├── strategies.py    # Strategia treningowa PyTorch Lightning
│   │   ├── files_utils.py   # Obsługa plików zbioru EARS-WHAM
│   │   ├── utils.py         # Fabryki (konfiguracje, trainer, callbacki, ...)
│   │   ├── train.py         # Wejście CLI (python -m src.mel_regan.train)
│   │   ├── inference.py     # Inferencja segmentowa + wczytywanie checkpointów
│   │   ├── enhance.py       # Wejście CLI (python -m src.mel_regan.enhance)
│   │   ├── visualize.py     # Rysunki spektrogramów: zaszumiony / oczyszczony / czysty
│   │   └── evaluate.py      # Narzędzia ewaluacji PESQ/STOI/ESTOI/SQUIM
│   ├── pix2pix/             # Linia bazowa Pix2Pix
│   └── linear_bin2bin/      # Linia bazowa na liniowym STFT
├── scripts/
│   ├── enhance.py           # Uruchamialny skrypt oczyszczania (python / uv run)
│   └── enhance.sh           # Nakładka bashowa na to samo CLI
├── checkpoints/
│   └── melregan/generator.pt  # Opublikowane wagi generatora MelReGAN
├── train/
│   ├── train_melregan.py    # Cienka nakładka na src.mel_regan.train
│   └── train-notebook-v1.ipynb  # Oryginalny notatnik treningowy z Kaggle
├── notebooks/               # Notatniki eksploracyjne / wykresy użyte w pracy
├── eval/                    # Zagregowane artefakty ewaluacji (tabele LaTeX, odn.)
├── examples/                # Deterministyczne próbki audio wygenerowane przez MelReGAN
│   ├── test/                # Próbki ze zbioru testowego (zaszumiony / oczyszczony / czysty)
│   ├── blind/               # Próbki ze zbioru ślepego (zaszumiony / oczyszczony)
│   └── README.md            # Tabela wszystkich przykładów z metadanymi źródeł
├── pyproject.toml
└── uv.lock
```

## Wymagania

- Python **3.13** (przypięty w `.python-version`)
- Do treningu zdecydowanie zalecana karta GPU z CUDA (mieszana precyzja jest
  domyślnie włączona przez `precision="16-mixed"`)
- Stos ewaluacyjny (`speechbrain`, `torchmetrics[audio]`) dodatkowo wymaga
  `pesq` i `pystoi` oraz pobiera wagi HiFi-GAN i SQUIM przy pierwszym użyciu

Wszystkie zależności Pythona są zadeklarowane w `pyproject.toml` (i przypięte
w `uv.lock`); najważniejsze z nich to `torch`, `torchaudio`,
`pytorch-lightning`, `librosa`, `soundfile`, `speechbrain`, `torchmetrics`,
`pesq`, `pystoi`, `scikit-learn` oraz standardowy zestaw bibliotek do
wykresów.

## Instalacja

Projekt korzysta z [uv](https://docs.astral.sh/uv/) w celu zapewnienia
odtwarzalnego środowiska.

```bash
# 1. Instalacja uv (pomiń, jeśli już je masz)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Sklonowanie repozytorium i wejście do katalogu
git clone https://github.com/hubertmaka/speech-enhancement.git
cd speech-enhancement

# 3. Utworzenie środowiska wirtualnego i instalacja zablokowanych zależności
uv sync

# 4. (Opcjonalnie) aktywacja środowiska do pracy interaktywnej
source .venv/bin/activate
```

Alternatywnie, przy użyciu samego `pip`:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Zbiory danych

Trening i ewaluacja są zgodne z protokołem **EARS-WHAM!**. Potrzebne są:

- **EARS** (Expressive Anechoic Recordings of Speech), Facebook AI Research,
  udostępniony na licencji CC-BY-NC 4.0. Strona źródłowa:
  <https://github.com/facebookresearch/ears_dataset>.
- **WHAM!** (WSJ0 Hipster Ambient Mixtures), udostępniony na licencji
  CC-BY-NC 4.0. Strona źródłowa: <http://wham.whisper.ai/>.

Po pobraniu należy ułożyć podzbiory treningowy i walidacyjny tak, aby każdy z
nich zawierał katalogi `noisy/` i `clean/`, podzielone dalej na mówców:

```
<data-root>/
├── train/
│   ├── noisy/<speaker>/*.wav
│   └── clean/<speaker>/*.wav
└── valid/
    ├── noisy/<speaker>/*.wav
    └── clean/<speaker>/*.wav
```

Oczekiwany format audio to **16 kHz mono**. `AudioLoader` zgłosi czytelny
błąd, jeżeli częstotliwość próbkowania nie zgadza się z
`MixingAudioDatasetConfig.sample_rate`.

## Trening

Zalecanym punktem wejścia jest `train/train_melregan.py`, będący cienką
nakładką na `src.mel_regan.train.main`:

```bash
uv run python train/train_melregan.py \
    --train-root /path/to/ears-wham/train \
    --valid-root /path/to/ears-wham/valid \
    --resume-from checkpoints/last.ckpt
```

Lub równoważnie jako moduł:

```bash
uv run python -m src.mel_regan.train \
    --train-root /path/to/ears-wham/train \
    --valid-root /path/to/ears-wham/valid
```

Opcje wiersza poleceń:

| Flaga           | Opis                                                                             | Domyślnie               |
| --------------- | -------------------------------------------------------------------------------- | ----------------------- |
| `--train-root`  | Ścieżka do podzbioru treningowego zawierającego `noisy/` i `clean/`.             | (wymagane)              |
| `--valid-root`  | Ścieżka do podzbioru walidacyjnego.                                              | (wymagane)              |
| `--resume-from` | Opcjonalny checkpoint do wznowienia treningu. Ignorowany, gdy plik nie istnieje. | `checkpoints/last.ckpt` |

Dokładne hiperparametry (rozmiar batcha, współczynnik uczenia, liczby filtrów,
wagi strat itd.) znajdują się w funkcji `create_configs()` w pliku
`src/mel_regan/utils.py`. To tam należy je zmieniać przy przeszukiwaniu
konfiguracji; CLI celowo udostępnia wyłącznie ścieżki.

Artefakty powstające podczas treningu:

- **Checkpointy** -- trzy najlepsze oraz ostatni, zapisywane w `checkpoints/`.
- **Logi TensorBoard** -- `tb_logs/mel_MelReGAN/`; uruchomienie:
  `tensorboard --logdir tb_logs/`.
- **Metryki CSV** -- `csv_logs/mel_MelReGAN/metrics.csv`.
- **Siatki spektrogramów** -- `saved_spectrograms/version_N/epoch_XXX_grid.png`,
  jedna trójka (zaszumiony / wygenerowany / czysty) na epokę walidacyjną.

## Oczyszczanie audio wytrenowanym modelem

Opublikowane wagi generatora są dołączone do repozytorium w pliku
`checkpoints/melregan/generator.pt`, więc odszumianie działa od razu po
instalacji. Ta sama komenda obsługuje **pojedynczy plik** i **cały katalog**:
podaj plik, aby oczyścić tylko jego, albo katalog, aby przejść go rekurencyjnie
i odwzorować jego strukturę w katalogu wyjściowym.

Wokoder HiFi-GAN (`speechbrain/tts-hifigan-libritts-16kHz`, ok. 55 MB) jest
pobierany z Hugging Face Hub przy pierwszym użyciu i buforowany w katalogu
`pretrained_models/speechbrain-hifigan-16k/`, więc pierwsze uruchomienie
wymaga połączenia z internetem.

### Bash

```bash
# Pojedynczy plik -> zapisuje noisy_enhanced.wav obok pliku wejściowego
bash scripts/enhance.sh recordings/noisy.wav

# Pojedynczy plik z jawną ścieżką wyjściową i rysunkami spektrogramów
OUTPUT=clean.wav SPECTROGRAMS=1 bash scripts/enhance.sh recordings/noisy.wav

# Cały katalog, spektrogramy wraz z referencją czystą
OUTPUT=enhanced/ SPECTROGRAMS=1 CLEAN=data/clean \
    bash scripts/enhance.sh data/noisy

# Wymuszenie CPU i przekazanie dodatkowych flag prosto do CLI
DEVICE=cpu bash scripts/enhance.sh data/noisy --skip-existing
```

Nakładka sama dobiera interpreter: `uv run python`, gdy `uv` jest dostępne w
`PATH`, w przeciwnym razie `.venv/bin/python`, a na końcu `python3`. Można to
nadpisać zmiennymi `RUNNER=uv|python` lub `PYTHON_BIN=/ścieżka/do/pythona`.

| Zmienna        | Opis                                                                | Domyślnie                                 |
| -------------- | ------------------------------------------------------------------- | ----------------------------------------- |
| `OUTPUT`       | Plik wyjściowy (dla pliku wejściowego) lub katalog wyjściowy.       | `<stem>_enhanced.wav` / `<dir>_enhanced/` |
| `CKPT`         | Checkpoint generatora.                                              | `checkpoints/melregan/generator.pt`       |
| `DEVICE`       | `auto`, `cpu`, `cuda`, `cuda:0`, `mps`.                             | `auto`                                    |
| `SPECTROGRAMS` | Ustaw `1`, aby wygenerować pliki PNG ze spektrogramami.             | `0`                                       |
| `SPEC_DIR`     | Katalog na rysunki PNG.                                             | `<katalog-wyjściowy>/spectrograms`        |
| `CLEAN`        | Plik lub katalog z referencją czystą (tylko dla spektrogramów).     | (brak)                                    |
| `SEG_BATCH`    | Liczba segmentów przetwarzanych jednocześnie przez generator.       | `8`                                       |
| `SEGMENT_SEC`  | Długość segmentu w sekundach.                                       | `2.096`                                   |
| `OVERLAP_SEC`  | Zakładka między kolejnymi segmentami, w sekundach.                  | `0.384`                                   |
| `G_FILTERS`    | Bazowa liczba filtrów generatora (musi zgadzać się z checkpointem). | `128`                                     |
| `RUNNER`       | `auto`, `uv` lub `python`.                                          | `auto`                                    |
| `PYTHON_BIN`   | Jawna ścieżka do interpretera (implikuje `RUNNER=python`).          | (brak)                                    |

### Czysty Python

```bash
source .venv/bin/activate

# Pojedynczy plik
python scripts/enhance.py recordings/noisy.wav -o clean.wav

# Pojedynczy plik + spektrogramy z referencją czystą
python scripts/enhance.py recordings/noisy.wav -o clean.wav \
    --spectrograms --clean references/clean.wav

# Cały katalog (rekurencyjnie), z odwzorowaniem struktury wejścia
python scripts/enhance.py data/noisy -o enhanced/ --spectrograms --clean data/clean
```

Równoważnie jako moduł, bez skryptu-nakładki:

```bash
python -m src.mel_regan.enhance data/noisy -o enhanced/ --spectrograms
```

### uv

```bash
uv run python scripts/enhance.py recordings/noisy.wav -o clean.wav --spectrograms

uv run python -m src.mel_regan.enhance data/noisy -o enhanced/ \
    --spectrograms --clean data/clean --device cuda
```

### Opcje wiersza poleceń

| Flaga                  | Opis                                                                                         | Domyślnie                                   |
| ---------------------- | -------------------------------------------------------------------------------------------- | ------------------------------------------- |
| `input` (pozycyjny)    | Plik audio lub katalog z plikami audio.                                                      | (wymagane)                                  |
| `-o`, `--output`       | Plik wyjściowy (dla pliku) lub katalog wyjściowy.                                            | `<stem>_enhanced.wav` / `<dir>_enhanced/`   |
| `-c`, `--checkpoint`   | Checkpoint generatora.                                                                       | `checkpoints/melregan/generator.pt`         |
| `-d`, `--device`       | `auto`, `cpu`, `cuda`, `cuda:0`, `mps`. Przy braku urządzenia następuje powrót do CPU.       | `auto`                                      |
| `-s`, `--spectrograms` | Rysuje jeden wykres log-mel (zaszumiony / oczyszczony / czysty) na plik.                     | wyłączone                                   |
| `--spectrogram-dir`    | Katalog, do którego trafiają rysunki PNG.                                                    | `<katalog-wyjściowy>/spectrograms`          |
| `--clean`              | Referencja czysta: plik dla wejścia plikowego, odwzorowany katalog dla wejścia katalogowego. | (brak)                                      |
| `--spectrogram-dpi`    | Rozdzielczość rysunków.                                                                      | `200`                                       |
| `--extensions`         | Lista rozszerzeń audio (po przecinku) uwzględnianych w trybie katalogowym.                   | `.wav,.flac,.ogg,.mp3,.aiff,.aif`           |
| `--no-recursive`       | Nie wchodzi do podkatalogów.                                                                 | wyłączone                                   |
| `--skip-existing`      | Pomija pliki, które już istnieją, zamiast je nadpisywać.                                     | wyłączone                                   |
| `--segment-sec`        | Długość segmentu w sekundach (musi odpowiadać oknu treningowemu).                            | `2.096`                                     |
| `--overlap-sec`        | Zakładka między kolejnymi segmentami.                                                        | `0.384`                                     |
| `--segment-batch-size` | Liczba segmentów przetwarzanych jednocześnie przez generator.                                | `8`                                         |
| `--g-filters`          | Bazowa liczba filtrów generatora (musi zgadzać się z checkpointem).                          | `128`                                       |
| `--hifigan-source`     | Źródło wokodera w SpeechBrain / Hugging Face.                                                | `speechbrain/tts-hifigan-libritts-16kHz`    |
| `--hifigan-savedir`    | Lokalny katalog bufora wokodera.                                                             | `pretrained_models/speechbrain-hifigan-16k` |
| `-q`, `--quiet`        | Wypisuje tylko błędy i końcowe podsumowanie.                                                 | wyłączone                                   |

### Spektrogramy

Przy `--spectrograms` (lub `SPECTROGRAMS=1`) dla każdego przetworzonego pliku
powstaje dodatkowo plik PNG z ułożonymi jeden pod drugim spektrogramami
log-melowymi: sygnał **zaszumiony** (wejście), sygnał **oczyszczony**
(wyjście) oraz -- jeżeli podano referencję przez `--clean` / `CLEAN` --
sygnał **czysty** (cel). Wszystkie panele mają wspólną skalę barw
`[-80 dB, 0 dB]`, więc jasność jest bezpośrednio porównywalna między
wierszami. Rysunki liczone są tym samym frontendem melowym, na którym
trenowany był model, więc pokazują dokładnie to, co widzi generator.

W trybie katalogowym odpowiednik czysty każdego pliku wyszukiwany jest po
ścieżce względnej wobec katalogu wejściowego (z awaryjnym dopasowaniem po
nazwie pliku), więc pliki bez referencji dostają po prostu rysunek
dwupanelowy.

### Jak działa inferencja

Generator trenowany jest na oknach o stałej długości 2,096 s, dlatego nagrania
o dowolnej długości przetwarzane są w zachodzących na siebie segmentach:

1. Wejście jest wczytywane jako mono `float32` i w razie potrzeby
   przepróbkowywane do 16 kHz.
2. Sygnał dzielony jest na segmenty 2,096 s z zakładką 0,384 s, z
   dopełnieniem zerami na końcu.
3. Każdy segment zamieniany jest na znormalizowany spektrogram melowy w skali
   dB i przepuszczany przez generator (wsadowo, po `--segment-batch-size`).
4. Przewidziane spektrogramy są łączone z powrotem przez przenikanie oknem o
   stałej mocy (sinusoidalnym) w **liniowej** dziedzinie melowej -- jedynej,
   w której suma ważona ma sens fizyczny -- co eliminuje słyszalny spadek
   poziomu, jaki na każdej granicy segmentu pozostawiłaby rampa liniowa.
5. Złożony spektrogram jest wokodowany w jednym przebiegu HiFi-GAN i
   przycinany do pierwotnej długości.

Dla każdego pliku raportowane są: czas trwania, liczba segmentów, czas
obliczeń i współczynnik czasu rzeczywistego (RTF); błąd pojedynczego pliku
jest logowany i pomijany, zamiast przerywać przetwarzanie całej paczki.

## Ewaluacja

`src/mel_regan/evaluate.py` udostępnia dwa punkty wejścia:

- `evaluate_from_checkpoint(...)` -- przyjazna dla Jupytera przeglądarka
  jakościowa, która wyświetla trzy spektrogramy i odtwarza zwokodowane
  sygnały: zaszumiony / oczyszczony / czysty.
- `evaluate_audio_enhancement(...)` -- uruchamia pełną siatkę ewaluacyjną
  użytą w pracy (PESQ, STOI, ESTOI, SQUIM MOS + STOI + PESQ + SI-SDR dla
  przeglądu SNR od -2,5 dB do 17,5 dB co 2,5 dB) i zwraca `pandas.DataFrame`
  w formacie długim; w połączeniu z `plot_and_save_results(...)` generuje
  zbiorczy rysunek.

## Przykładowe nagrania

Katalog [`examples/`](examples/) zawiera deterministyczny zestaw 30 trójek
nagrań wygenerowanych finalnym checkpointem MelReGAN. Każdy podkatalog
zawiera sygnał zaszumiony (wejście), sygnał oczyszczony przez MelReGAN oraz
-- dla podzbioru testowego -- czystą referencję użytą podczas ewaluacji.

### Podzbiór testowy (z referencją czystą)

| #   | Źródło                             | Zaszumiony                                            | Oczyszczony                                               | Czysty                                            |
| --- | ---------------------------------- | ----------------------------------------------------- | --------------------------------------------------------- | ------------------------------------------------- |
| 0   | `test/noisy/p107/00412_-0.7dB.wav` | [zaszumiony](examples/test/00_00412_-0.7dB/noisy.wav) | [oczyszczony](examples/test/00_00412_-0.7dB/enhanced.wav) | [czysty](examples/test/00_00412_-0.7dB/clean.wav) |
| 1   | `test/noisy/p106/00313_12.2dB.wav` | [zaszumiony](examples/test/01_00313_12.2dB/noisy.wav) | [oczyszczony](examples/test/01_00313_12.2dB/enhanced.wav) | [czysty](examples/test/01_00313_12.2dB/clean.wav) |
| 2   | `test/noisy/p107/00551_14.4dB.wav` | [zaszumiony](examples/test/02_00551_14.4dB/noisy.wav) | [oczyszczony](examples/test/02_00551_14.4dB/enhanced.wav) | [czysty](examples/test/02_00551_14.4dB/clean.wav) |
| 3   | `test/noisy/p105/00071_14.3dB.wav` | [zaszumiony](examples/test/03_00071_14.3dB/noisy.wav) | [oczyszczony](examples/test/03_00071_14.3dB/enhanced.wav) | [czysty](examples/test/03_00071_14.3dB/clean.wav) |
| 4   | `test/noisy/p106/00212_14.3dB.wav` | [zaszumiony](examples/test/04_00212_14.3dB/noisy.wav) | [oczyszczony](examples/test/04_00212_14.3dB/enhanced.wav) | [czysty](examples/test/04_00212_14.3dB/clean.wav) |
| 5   | `test/noisy/p106/00370_10.9dB.wav` | [zaszumiony](examples/test/05_00370_10.9dB/noisy.wav) | [oczyszczony](examples/test/05_00370_10.9dB/enhanced.wav) | [czysty](examples/test/05_00370_10.9dB/clean.wav) |
| 6   | `test/noisy/p106/00294_12.2dB.wav` | [zaszumiony](examples/test/06_00294_12.2dB/noisy.wav) | [oczyszczony](examples/test/06_00294_12.2dB/enhanced.wav) | [czysty](examples/test/06_00294_12.2dB/clean.wav) |
| 7   | `test/noisy/p106/00109_13.7dB.wav` | [zaszumiony](examples/test/07_00109_13.7dB/noisy.wav) | [oczyszczony](examples/test/07_00109_13.7dB/enhanced.wav) | [czysty](examples/test/07_00109_13.7dB/clean.wav) |
| 8   | `test/noisy/p106/00395_6.9dB.wav`  | [zaszumiony](examples/test/08_00395_6.9dB/noisy.wav)  | [oczyszczony](examples/test/08_00395_6.9dB/enhanced.wav)  | [czysty](examples/test/08_00395_6.9dB/clean.wav)  |
| 9   | `test/noisy/p105/00220_6.0dB.wav`  | [zaszumiony](examples/test/09_00220_6.0dB/noisy.wav)  | [oczyszczony](examples/test/09_00220_6.0dB/enhanced.wav)  | [czysty](examples/test/09_00220_6.0dB/clean.wav)  |
| 10  | `test/noisy/p106/00311_6.5dB.wav`  | [zaszumiony](examples/test/10_00311_6.5dB/noisy.wav)  | [oczyszczony](examples/test/10_00311_6.5dB/enhanced.wav)  | [czysty](examples/test/10_00311_6.5dB/clean.wav)  |
| 11  | `test/noisy/p104/00440_8.1dB.wav`  | [zaszumiony](examples/test/11_00440_8.1dB/noisy.wav)  | [oczyszczony](examples/test/11_00440_8.1dB/enhanced.wav)  | [czysty](examples/test/11_00440_8.1dB/clean.wav)  |
| 12  | `test/noisy/p106/00548_5.9dB.wav`  | [zaszumiony](examples/test/12_00548_5.9dB/noisy.wav)  | [oczyszczony](examples/test/12_00548_5.9dB/enhanced.wav)  | [czysty](examples/test/12_00548_5.9dB/clean.wav)  |
| 13  | `test/noisy/p106/00418_-0.1dB.wav` | [zaszumiony](examples/test/13_00418_-0.1dB/noisy.wav) | [oczyszczony](examples/test/13_00418_-0.1dB/enhanced.wav) | [czysty](examples/test/13_00418_-0.1dB/clean.wav) |
| 14  | `test/noisy/p104/00240_5.7dB.wav`  | [zaszumiony](examples/test/14_00240_5.7dB/noisy.wav)  | [oczyszczony](examples/test/14_00240_5.7dB/enhanced.wav)  | [czysty](examples/test/14_00240_5.7dB/clean.wav)  |
| 15  | `test/noisy/p107/00300_-1.2dB.wav` | [zaszumiony](examples/test/15_00300_-1.2dB/noisy.wav) | [oczyszczony](examples/test/15_00300_-1.2dB/enhanced.wav) | [czysty](examples/test/15_00300_-1.2dB/clean.wav) |
| 16  | `test/noisy/p106/00255_3.0dB.wav`  | [zaszumiony](examples/test/16_00255_3.0dB/noisy.wav)  | [oczyszczony](examples/test/16_00255_3.0dB/enhanced.wav)  | [czysty](examples/test/16_00255_3.0dB/clean.wav)  |
| 17  | `test/noisy/p106/00452_8.8dB.wav`  | [zaszumiony](examples/test/17_00452_8.8dB/noisy.wav)  | [oczyszczony](examples/test/17_00452_8.8dB/enhanced.wav)  | [czysty](examples/test/17_00452_8.8dB/clean.wav)  |
| 18  | `test/noisy/p106/00122_2.4dB.wav`  | [zaszumiony](examples/test/18_00122_2.4dB/noisy.wav)  | [oczyszczony](examples/test/18_00122_2.4dB/enhanced.wav)  | [czysty](examples/test/18_00122_2.4dB/clean.wav)  |
| 19  | `test/noisy/p104/00080_-0.2dB.wav` | [zaszumiony](examples/test/19_00080_-0.2dB/noisy.wav) | [oczyszczony](examples/test/19_00080_-0.2dB/enhanced.wav) | [czysty](examples/test/19_00080_-0.2dB/clean.wav) |

### Ślepy zbiór testowy (bez referencji)

| #   | Źródło                    | Zaszumiony                                      | Oczyszczony                                         |
| --- | ------------------------- | ----------------------------------------------- | --------------------------------------------------- |
| 0   | `blind_testset/00361.wav` | [zaszumiony](examples/blind/00_00361/noisy.wav) | [oczyszczony](examples/blind/00_00361/enhanced.wav) |
| 1   | `blind_testset/00608.wav` | [zaszumiony](examples/blind/01_00608/noisy.wav) | [oczyszczony](examples/blind/01_00608/enhanced.wav) |
| 2   | `blind_testset/00121.wav` | [zaszumiony](examples/blind/02_00121/noisy.wav) | [oczyszczony](examples/blind/02_00121/enhanced.wav) |
| 3   | `blind_testset/00471.wav` | [zaszumiony](examples/blind/03_00471/noisy.wav) | [oczyszczony](examples/blind/03_00471/enhanced.wav) |
| 4   | `blind_testset/00252.wav` | [zaszumiony](examples/blind/04_00252/noisy.wav) | [oczyszczony](examples/blind/04_00252/enhanced.wav) |
| 5   | `blind_testset/00175.wav` | [zaszumiony](examples/blind/05_00175/noisy.wav) | [oczyszczony](examples/blind/05_00175/enhanced.wav) |
| 6   | `blind_testset/00321.wav` | [zaszumiony](examples/blind/06_00321/noisy.wav) | [oczyszczony](examples/blind/06_00321/enhanced.wav) |
| 7   | `blind_testset/00695.wav` | [zaszumiony](examples/blind/07_00695/noisy.wav) | [oczyszczony](examples/blind/07_00695/enhanced.wav) |
| 8   | `blind_testset/00707.wav` | [zaszumiony](examples/blind/08_00707/noisy.wav) | [oczyszczony](examples/blind/08_00707/enhanced.wav) |
| 9   | `blind_testset/00619.wav` | [zaszumiony](examples/blind/09_00619/noisy.wav) | [oczyszczony](examples/blind/09_00619/enhanced.wav) |

## Podziękowania

- Zbiór **EARS** -- Facebook AI Research.
- Zbiór **WHAM!** -- WSJ0 Hipster Ambient Mixtures.
- **HiFi-GAN** -- wytrenowany checkpoint `speechbrain/tts-hifigan-libritts-16kHz`.
- **SQUIM** -- bezreferencyjne estymatory obiektywne/subiektywne z
  `torchaudio.pipelines`.
- PyTorch Lightning, Torchaudio, TorchMetrics oraz szersze środowisko
  open-source naukowego Pythona.
