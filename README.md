# Speech emotion classification

The final model predicts one of six emotions from a speech recording. It uses
320 ANOVA-selected features and a RidgeClassifier with alpha 100. Five-fold
speaker validation averaged **59.70%**. The saved model correctly classified
**914 of 1,552 recordings (58.89%)** from 19 held-out actors.

## Run the model

Use PowerShell in this folder. See [Installation](#installation) for the first run.

```powershell
.\.venv\Scripts\python.exe test.py
.\.venv\Scripts\python.exe test.py "C:\Recordings\voice.wav"
.\.venv\Scripts\python.exe test.py --evaluate
```

The first command classifies three clips from held-out actors and should print
`happy`, `angry` and `sad`. The second classifies your own recordings; you can
pass several. The third scores all 1,552 held-out clips and rewrites the reports.
Prediction requires the [trained model](models/emotion_ridge_320.joblib) and its
dependencies. It does not read the dataset or retrain the model.

## Training and verification

| Command | Purpose |
|---|---|
| `.\.venv\Scripts\python.exe main.py` | Fit the model on 72 actors, save it and evaluate on 19 other actors |
| `.\.venv\Scripts\python.exe main.py --cv` | Also run the five fixed speaker folds before the final fit |
| `.\.venv\Scripts\python.exe main.py --train-only` | Train without evaluating the test partition |
| `.\.venv\Scripts\python.exe -m unittest discover -s tests -t .` | Run the unit tests |

Training replaces the saved model and its reports. The input recordings are in `data/audio/`. [Labels](data/labels.csv) cover 7,442 CREMA-D recordings.
The [fixed split](data/splits.csv) excludes the single silent clip. See the
[CREMA-D license](data/CREMA-D-LICENSE.txt).

The [feature cache](src/feature_cache.py) reuses per-recording features in
`data/processed/final_566/`. Add `--force` to recompute features from WAVs
or `--workers 2` to limit extraction processes. Training and evaluation use
original recordings without data augmentation. Editing an extraction module
(`extraction`, `speech_descriptors`, `features`, `preprocessing` or `data`)
invalidates this cache, so the next run extracts every recording again.

## Installation

For a fresh installation, use Python 3.11 and run these commands once.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Code structure

| File | Responsibility |
|---|---|
| [main.py](main.py) | Training entry point: features, fit, save and evaluate |
| [test.py](test.py) | Prediction and evaluation with the saved model, without training |
| [configs/config.yaml](configs/config.yaml) | Paths, model hyperparameters and split sizes |
| [src/config.py](src/config.py) | Loads the settings |
| [src/splits.py](src/splits.py) | Speaker-independent split and folds |
| [src/data.py](src/data.py) | Decodes audio files |
| [src/preprocessing.py](src/preprocessing.py) | High-pass filter, Wiener filter and silence trimming |
| [src/features.py](src/features.py), [src/speech_descriptors.py](src/speech_descriptors.py) | Acoustic, temporal and openSMILE features |
| [src/extraction.py](src/extraction.py) | Cleans one recording and extracts all its features |
| [src/feature_cache.py](src/feature_cache.py) | Parallel extraction and the feature cache |
| [src/model_inputs.py](src/model_inputs.py) | Joins the feature groups into the model input |
| [src/compare_selection.py](src/compare_selection.py), [src/ridge_selection.py](src/ridge_selection.py) | The two ANOVA selection steps |
| [src/model.py](src/model.py) | Model definition |
| [src/train.py](src/train.py) | Fitting, cross-validation and saving |
| [src/evaluate.py](src/evaluate.py) | Metrics, reports and the confusion matrix |
| [src/predict.py](src/predict.py) | Predicts one recording; used by `test.py` and the [web interface](ui/README.md) |

## Model inputs

[Audio extraction](src/extraction.py) produces two 121-feature acoustic branches,
108 temporal features and 88 openSMILE eGeMAPS functionals. Each training split
selects 128 of the 6,373 ComParE descriptors by ANOVA. That makes 566 inputs.

[The model pipeline](src/model.py) imputes missing values with training medians,
standardizes each column and weights the 34 original energy, pitch and timing
features by 1.5. [ANOVA selection](src/ridge_selection.py) retains the top 320
columns. [Training](src/train.py) and [prediction](src/predict.py) use the same fitted
transformations. All selections and transformations are refitted within each
training fold.

## Results and experiments

- [Final results](results/ridge_320/): [metrics](results/ridge_320/metrics.json), [predictions](results/ridge_320/predictions.csv), [selected features](results/ridge_320/feature_order.txt) and [confusion matrix](results/ridge_320/confusion_matrix.png)
- [Record of the experiments](experiments/README.md): every test of preprocessing, features, augmentation, feature selection and models, with its scores
- [Report](report/REPORT.md)
