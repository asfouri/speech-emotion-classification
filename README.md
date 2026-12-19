# Speech emotion classification

Classify the emotion in CREMA-D speech recordings with classical machine
learning, and study how each stage before the model (preprocessing, features,
feature selection) affects performance.

## Quick start for team members

1. Set up Python 3.11 and the packages (see [Setup](#setup)), and copy the
   CREMA-D WAV files into `data/audio/`.
2. From the project folder, with the virtual environment active, run:

   ```powershell
   python run.py
   ```

`run.py` checks your setup (Python version, package versions, recordings),
validates the shared speaker split, cleans every recording, and extracts the
features. The first run takes about 10 minutes on 8 cores. Later runs skip
steps whose output is already up to date, and redo them on their own after a
`git pull` changes the preprocessing or feature code.

| Option | Effect |
|---|---|
| `--test` | Also run the unit tests |
| `--force` | Redo preprocessing and feature extraction |
| `--steps check` | Run only some steps: `check`, `split`, `preprocess`, `features`, `test` |
| `--workers 4` | Use fewer processor cores |

When it finishes, load the results in Python:

```python
from src.features import load_features
table = load_features()  # features + actor, emotion, split, fold
```

Run it on your computer, not in Docker: the container mounts `data/`
read-only.

## Setup

Use Python 3.11 with the pinned dependencies.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For the container environment, see [Docker setup](README-Docker.md).

## Data

The supplied `data/labels.csv` maps 7,442 CREMA-D filenames to six emotion
labels. Keep the matching WAV recordings in `data/audio/`. Filenames in the
manifest are relative to that directory.

Use actual WAV recordings. A small text file beginning with
`version https://git-lfs.github.com/spec/v1` is a Git LFS pointer and must be
replaced with its audio content before decoding.

## Train/test split

`data/splits.csv` fixes which recordings are used for training and testing, so
every team member works with the same split. It is split by actor: all
recordings of an actor are in one place, so the model is always evaluated on
voices it has never heard.

- `split`: `test` for 19 held-out actors (1,552 recordings), used once at the
  end; `train` for the other 72 actors.
- `fold`: cross-validation fold 0 to 4 for training rows, `-1` for test rows.

Load it with `src.splits.load_splits()`, which also checks that no actor is in
two places. The silent recording `1076_MTI_SAD_XX.wav` is left out.

The file is committed; do not regenerate it during the project, or earlier
results stop being comparable. To recreate it (on the host, since Docker
mounts `data/` read-only):

```powershell
python make_splits.py
```

The same seed (42) always gives the same split.

## Inspect a waveform

From the project directory, run the inspection script to print sample metadata
and plot the local sample recording `1001_DFA_ANG_XX.wav`.

```powershell
python inspect_waveform.py
```

## Remove low-frequency noise

`highpass_filter()` in `src/preprocessing.py` removes rumble below 80 Hz,
under the voice's fundamental frequency, and leaves speech unchanged. Test it
on one recording:

```powershell
python apply_highpass.py data/audio/1087_IWW_FEA_XX.wav
```

The script prints the share of energy below the cutoff before and after
filtering, and saves the filtered WAV and a waveform/spectrum comparison plot
in `results/highpass/`. Use `--cutoff 60` to try another cutoff.

## Compare noise reduction methods

`wiener_filter()` in `src/preprocessing.py` reduces the steady background
noise that remains in the voice range after the high-pass filter. Compare the
original, high-pass, and high-pass + Wiener versions of one recording:

```powershell
python compare_denoising.py data/audio/1006_IEO_SAD_HI.wav
```

The script prints the noise level, speech level, and SNR of each version, and
saves the three WAVs and a spectrogram comparison in
`results/denoising/<recording>/`. Use `--min-gain -30` to allow stronger
attenuation; the setting is part of the output file names.

## Trim silence

`trim_silence()` in `src/preprocessing.py` removes silence at the start and
end of a recording and keeps the pauses between words. Run it after
`reduce_noise()`; `preprocess_audio()` runs both in that order. Preview it on
one recording:

```powershell
python apply_trimming.py data/audio/1057_IEO_FEA_HI.wav
```

The script prints how much was removed at each end and saves the trimmed WAV
and a plot, with the removed parts in grey, in `results/trimming/`. Options:
`--top-db` (threshold below the peak, default 30), `--padding` (ms kept around
speech, default 50), and `--no-denoise` (trim the original audio).

## Preprocess the whole dataset

`preprocess_dataset.py` runs `preprocess_audio()` (high-pass, Wiener filter,
silence trimming, with the default settings) on every recording listed in
`data/splits.csv`:

```powershell
python preprocess_dataset.py
```

It takes about a minute on 8 cores and writes:

- `data/processed/audio/`: the cleaned recordings, same filenames, 16 kHz
  16-bit WAV (about 460 MB).
- `data/processed/preprocessing.csv`: per recording, the original length,
  the seconds removed at the start and end, and the final length.

The originals in `data/audio/` are not changed. `data/processed/` is not
committed; each team member recreates it with the command above. Run it on
the host, since Docker mounts `data/` read-only. Rerun it whenever a
preprocessing setting changes.

## Extract features

`src/features.py` turns each preprocessed recording into 121 numbers. Each
feature is measured on 25 ms frames (10 ms hop) and summarised over the clip,
so recordings of any length give the same columns. [FEATURES.md](FEATURES.md)
explains every feature, with typical values per emotion. Names start with
their group:

| Group | Count | Features |
|---|---|---|
| `mfcc_` | 78 | 13 MFCCs, deltas, delta-deltas: mean and std |
| `spec_` | 26 | centroid, bandwidth, rolloff, flatness, contrast (7 bands), zero-crossing rate, flux: mean and std |
| `energy_` | 5 | loudness in dB: mean, std, max, range, share of high-energy frames |
| `pitch_` | 7 | F0 (pyin, 80–600 Hz): mean, 5th and 95th percentiles, range and std in semitones, slope, voiced ratio |
| `timing_` | 5 | duration, pause ratio, pause count, voiced stretches per second, mean voiced stretch length |

Run it after `preprocess_dataset.py` (about 8 minutes on 8 cores):

```powershell
python extract_features.py
```

It writes `data/processed/features.csv` (one row per recording, not
committed). Load it joined with the speaker split, and pick feature groups:

```python
from src.features import feature_columns, load_features

table = load_features()                              # adds actor, emotion, split, fold
columns = feature_columns(table, ["mfcc", "pitch"])  # or all groups by default
```

Notes:

- 116 recordings (1.6%) have no reliable pitch, so their `pitch_` statistics
  other than `pitch_voiced_ratio` are empty (NaN). 19 of them are actor 1001,
  whose voice pyin never rates as confidently voiced. Fill them inside the
  model pipeline (for example `SimpleImputer`), fitted on training folds only.
- There is no speaking-rate feature: counting syllables from energy peaks
  matched the sentences' real syllable counts poorly (correlation about 0.3),
  so the timing group uses voiced stretches instead.

Run the unit tests with:

```powershell
python -m unittest discover -s tests -t .
```
