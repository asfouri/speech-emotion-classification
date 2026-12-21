# Speech emotion classification

Classify the emotion in CREMA-D speech recordings with classical machine
learning, and study how each stage before the model (preprocessing, features,
feature selection) affects performance.

## Run Ridge with 320 features

The [Ridge classifier](ridge_320.py) reached **59.70% mean accuracy** across
five speaker folds and **58.89% accuracy** on 19 held-out actors. The existing
[566-feature SVM](#run-the-selected-566-feature-model) remains available separately.

From the repository root in PowerShell, use Python 3.11. For a new environment,
install the final model dependencies once.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-566.txt
```

For training and evaluation, place the original CREMA-D WAV files in
`data/audio/` and keep [the fixed speaker split](data/splits.csv). The split
excludes the silent recording. No benchmark run, processed audio, feature CSV
or augmentation is required. Use one of these commands.

```powershell
.\ridge_320.ps1                          # Train, save and evaluate
.\ridge_320.ps1 --cv                     # Also reproduce the five speaker folds
.\ridge_320.ps1 --train-only             # Fit using only the 72 development actors
.\ridge_320.ps1 --evaluate-only          # Evaluate without fitting
.\ridge_320.ps1 --predict "voice.wav"    # Predict on one or more new WAVs
```

With the environment activated, `python ridge_320.py` accepts the same arguments.
Training and evaluation reuse the shared feature cache. Use `--force` to
rebuild the requested partitions from raw audio, or `--workers 2` to limit
parallel extraction. Prediction uses the [saved bundle](models/emotion_ridge_320.joblib)
and your new audio without loading any CREMA-D recordings.

### Feature selection and training

[Audio extraction](src/audio_566.py) converts input to 16 kHz mono, applies an
80 Hz high-pass filter and trims the two branches independently. The Wiener
branch passes through 16-bit PCM to match the original experiment.

| Input | Features |
|---|---:|
| High-pass audio, whole clip | 121 |
| High-pass plus Wiener, whole clip | 121 |
| Wiener audio split into thirds, 18 means and 18 standard deviations per third | 108 |
| openSMILE eGeMAPSv02 functionals | 88 |
| openSMILE ComParE 2016 functionals selected by training-only ANOVA F scores | 128 of 6,373 |
| **Total before Ridge selection** | **566** |

For each training split, [training_frame](model_common.py) selects 128 ComParE
functionals using the training labels. The [Ridge pipeline](ridge_320.py)
then fits median imputation and standardization, weights the 34 original
energy, pitch and timing features by 1.5, and ranks the remaining nonconstant
columns using [ANOVA F scores](src/ridge_selection.py). RidgeClassifier uses the
top 320 columns in descending score order, alpha 100 and the Cholesky solver.

For a new split, use `fit_model(rows, base, extra)` so both selections learn
from the new training speakers. Evaluation and prediction use the saved
ComParE names, fitted transformations and Ridge coefficients. No data
augmentation is used.

[Metrics](results/ridge_320/metrics.json) · [Selected features](results/ridge_320/feature_order.txt) · [Confusion matrix](results/ridge_320/confusion_matrix.png) · [Per-actor scores](results/ridge_320/actor_scores.csv)

| Model | Five-fold accuracy | Test accuracy | Test balanced accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| Original SVM | 60.85% | 58.70% | 58.79% | 58.71% |
| Ridge | 59.70% | 58.89% | 58.94% | 58.71% |

On the same 19 held-out actors, Ridge classified 914 of 1,552 clips correctly
and the SVM classified 911. Each model was ahead on nine actors and one tied.
The small difference gives little evidence of a consistent accuracy advantage.
See the [generalization study](GENERALIZATION.md), [Ridge fold scores](results/ridge_320/validation_folds.csv)
and [held-out predictions](results/ridge_320/predictions.csv).

## Run the selected 566-feature model

The best of the 95 fully evaluated candidates reached **60.85% mean accuracy**
across five speaker folds and **58.70% accuracy** on the 19 held-out actors
(911 correct out of 1,552). See [the experiment report](PIPELINE_SELECTION.md)
for comparisons and the selection rationale.

| Command | Purpose |
|---|---|
| `.\train_566.ps1` | Prepare features, fit on 72 actors, save the model, then evaluate on 19 other actors |
| `.\train_566.ps1 --cv` | Also reproduce the five training folds before the final fit |
| `.\train_566.ps1 --train-only` | Train without processing any test audio |
| `.\test_566.ps1` | Evaluate the saved model without refitting |
| `.\predict_new.ps1 "C:\Recordings\voice.wav"` | Predict one or more new recordings using the saved model |

The Python equivalents are `python final_model_566.py`,
`python final_model_566.py --evaluate-only` and `python predict_566.py voice.wav`
in the activated environment. Add `--workers 2` to limit extraction processes
(default 4) or `--force` to rebuild features from WAVs. The first extraction is
the slowest. Later runs reuse per-recording descriptors in batches under
`data/processed/final_566/`. Changes to audio content, feature code or descriptor
order invalidate affected batches. Use `--force` after changing library versions.

[Training](final_model_566.py) fits median imputation and standardization, then
multiplies the 34 original energy, pitch and timing columns by 1.5 before
fitting an RBF SVM with `C=2` and `gamma="scale"`. Each validation fold fits
its own feature selection and transformations. Actor IDs, filenames and labels
stay outside the input matrix. The target is one of angry, disgust, fear,
happy, neutral and sad.

The [model bundle](models/emotion_svc_566.joblib) stores the selected columns,
their order and the fitted pipeline. Prediction on new audio uses that bundle
and the same extractor, without the CREMA-D dataset. The [reports](results/final_566/)
include [metrics](results/final_566/metrics.json), [predictions and true labels](results/final_566/predictions.csv),
[feature order](results/final_566/feature_order.txt), per-actor and per-class
scores and a confusion matrix. The optional `--cv` run also writes
`validation_folds.csv`. Model files, reports and caches are local outputs.

## Original preprocessing and 121-feature baseline

The original `run.py` workflow below remains available for reproducing the
baseline feature table. For the selected model, use the commands above.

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

For the original 121-feature experiments, use Python 3.11 with the base dependencies.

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
