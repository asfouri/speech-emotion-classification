# Speech Emotion Classification

This academic project aims to classify speech clips into one of several emotion classes. SER-1 establishes the Python package, validated configuration, command-line entry points, and smoke tests. Training, model loading, and inference are planned for later milestones.

## Project structure

```text
.
├── configs/config.yaml      # Experiment settings and project paths
├── src/
│   ├── __init__.py         # Package entry
│   ├── config.py           # YAML loading and validation
│   ├── data.py             # Dataset interfaces and path checks
│   ├── preprocessing.py    # Waveform processing and MFCC interfaces
│   ├── model.py            # Unfitted classifier construction
│   ├── train.py            # Training pipeline interface
│   ├── evaluate.py         # Evaluation and metrics interfaces
│   └── utils.py            # Paths, directories, logging, and seeds
├── data/
│   ├── raw/                # Local source audio
│   └── processed/          # Generated features and metadata
├── models/                 # Generated model artifacts
├── tests/                  # Configuration, import, and CLI smoke tests
├── .github/workflows/ci.yml
├── main.py                 # Training setup check
├── test.py                 # Inference setup check
├── requirements.txt
└── .gitignore
```

## Installation

Use Python 3.14 with pip. Run the commands from the repository root.

### Windows (PowerShell)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If the Python launcher is unavailable, use `python -m venv .venv` with Python 3.14 on your PATH. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and use that interpreter for the remaining commands.

### Linux and macOS

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Configuration

Edit `configs/config.yaml` or pass `--config` with the path to a complete YAML file. Relative paths in the YAML and in `--config` resolve from the repository root. Absolute paths are accepted for local overrides.

| Section | Settings |
| --- | --- |
| `paths` | Raw audio, processed data, and model directories |
| `audio` | Sample rate in Hz, clip duration in seconds, mono conversion, normalization, and silence trimming |
| `features.mfcc` | Number of MFCCs, FFT window size, and hop length in samples |
| `training` | Held-out test fraction, random seed, and cross-validation toggle and fold count |
| `model` | SVM type, `C`, kernel, `gamma`, and output filename |
| `logging` | Python logging level |

The defaults are starting points for future experiments. The configuration can be validated without any audio files or model artifacts.

## Training

```bash
python main.py
```

The command validates the settings, configures logging, and reports the raw data, processed data, and model paths. Model training is planned for a later ticket.

## Inference

```bash
python test.py
```

The command validates the settings and reports the configured model path. Model loading and prediction are planned for a later ticket.

## Testing

```bash
python -m pytest -q
```

The suite needs neither an audio dataset nor a trained model. GitHub Actions runs the same command on Ubuntu with Python 3.14 for pushes and pull requests to `main`.

## Reproducibility

Use the documented Python version and the exact direct dependency versions in `requirements.txt`. Keep a copy of the YAML and record the dataset version and split alongside each future experiment. The configured seed is available to splitting and cross-validation code, and `src.utils.set_random_seed` can seed Python and NumPy. Keep raw audio, generated data, and model artifacts outside Git history.

## Future milestones

1. Discover and validate audio files and their emotion labels.
2. Preprocess waveforms and extract MFCCs.
3. Fit and cross-validate an SVM baseline and persist the model.
4. Report held-out multiclass metrics and implement standalone inference.
