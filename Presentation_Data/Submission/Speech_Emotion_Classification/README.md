# Speech emotion classification

**Project I · 2026/2027**  
Jikkou Imane, Oulhani Rayane, Andaloussi Sabri Hanae and Asfouri Ahmad  
Supervised by Prof. Alaa Zniber

The model classifies a speech recording as angry, disgust, fear, happy, neutral or sad. On 1,552 recordings from 19 speakers excluded from training, it classified **914 correctly (58.89%)**. See the [project report](REPORT.md) for the feature experiments, model comparison and limitations.

## Reproduce the saved model's score

Extract the ZIP and open a terminal in the folder containing this README. Use 64-bit Python 3.11. In Windows PowerShell, run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe ridge_320.py --evaluate-only
```

On macOS or Linux, use `python3.11 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. The optional Windows shortcut after installation is `.\ridge_320.ps1 --evaluate-only`.

Evaluation uses the [saved classifier](models/emotion_ridge_320.joblib), [speaker split](data/splits.csv) and the included matrix of 1,552 held-out inputs. It recomputes predictions and refreshes [the test reports](results/ridge_320/). The matrix contains the 566 features before imputation, standardization, weighting and the final ANOVA selection. It contains no predictions or labels. Test labels come from the split file.

## Predict from raw audio

```powershell
.\.venv\Scripts\python.exe ridge_320.py --predict examples/1001_DFA_ANG_XX.wav
```

Replace the path with one or more WAV files, quoting paths containing spaces. The example above should return `angry`. Six CREMA-D examples are included with [true labels and expected predictions](examples/expected.csv), including mistakes. This command runs the audio extractor directly.

## Retrain or reproduce five-fold validation

The complete CREMA-D waveform collection is separate from this compact submission. Obtain the original [CREMA-D AudioWAV recordings](https://github.com/CheyneyComputerScience/CREMA-D/tree/master/AudioWAV) using Git LFS. Copy the WAV files directly into `data/audio/`, keeping the original filenames. Check that they are playable recordings. The project uses the supplied split to omit one silent recording.

```powershell
.\.venv\Scripts\python.exe ridge_320.py --cv
```

This rebuilds missing audio features, performs five-fold speaker validation, fits the final model and evaluates it. With the full dataset present, evaluation uses features computed from those WAVs. The first extraction can take considerable time. Use `--workers 2` to reduce parallelism, `--force` to refresh the cache, or `--train-only` to skip evaluation. Training replaces the saved model in this copy.

## Inspect the implementation

| File | Role |
|---|---|
| [ridge_320.py](ridge_320.py) | Training, evaluation, reporting and prediction |
| [src/audio_566.py](src/audio_566.py) | Two preprocessing branches for a raw recording |
| [src/features.py](src/features.py) and [src/speech_descriptors.py](src/speech_descriptors.py) | Acoustic features, temporal statistics and openSMILE |
| [pipeline_566.py](pipeline_566.py) and [model_common.py](model_common.py) | Speaker checks, feature assembly and fitted preprocessing |
| [src/compare_selection.py](src/compare_selection.py) and [src/ridge_selection.py](src/ridge_selection.py) | Two training-only feature selection steps |
| [results/comparison](results/comparison/) | Experimental rankings and comparison data |

Run the included tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests -t .`. The [CREMA-D license notice](data/CREMA-D-LICENSE.txt) accompanies the included data and example audio.
