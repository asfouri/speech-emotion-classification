# Speech emotion classification

The final model predicts one of six emotions from a speech recording. It uses
320 ANOVA-selected features and a RidgeClassifier with alpha 100. Five-fold
speaker validation averaged **59.70%**. The saved model correctly classified
**914 of 1,552 recordings (58.89%)** from 19 held-out actors.

## Run the model

Use PowerShell in this folder. The launcher uses the project's Python environment.

```powershell
.\ridge_320.ps1 --predict "data\audio\1001_DFA_ANG_XX.wav"
.\ridge_320.ps1 --predict "C:\Recordings\voice.wav"
.\ridge_320.ps1 --evaluate-only
```

The first example should print `angry`. Replace the second example path with
your own WAV file. You can pass multiple recordings to one prediction command.
Prediction requires the [trained model](models/emotion_ridge_320.joblib) and its
dependencies. It does not read the dataset or retrain the model.

## Training and verification

| Command | Purpose |
|---|---|
| `.\ridge_320.ps1` | Fit the model on 72 actors, save it and evaluate on 19 other actors |
| `.\ridge_320.ps1 --cv` | Also run the five fixed speaker folds before the final fit |
| `.\ridge_320.ps1 --train-only` | Train without evaluating the test partition |
| `.\.venv\Scripts\python.exe -m unittest discover -s tests -t .` | Run the active pipeline tests |

Training replaces the local Ridge model. The historical snapshot stays in the
[presentation archive](Presentation_Data/archive/models/). The input recordings
are in `data/audio/`. [Labels](data/labels.csv) cover 7,442 CREMA-D recordings.
The [fixed split](data/splits.csv) excludes the single silent clip. See the
[CREMA-D license](data/CREMA-D-LICENSE.txt).

The [audio pipeline](pipeline_566.py) reuses per-recording features in
`data/processed/final_566/`. Add `--force` to recompute features from WAVs
or `--workers 2` to limit extraction processes. Training and evaluation use
original recordings without data augmentation.

For a fresh installation, use Python 3.11 and run these commands once.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

With an activated environment, `python ridge_320.py` accepts the same options.
The current local installation also uses Python and openSMILE dependencies in
`.validation/`. Keep that directory with this installation.

## Model inputs

[Audio extraction](src/audio_566.py) produces two 121-feature acoustic branches,
108 temporal features and 88 openSMILE eGeMAPS functionals. Each training split
selects 128 of the 6,373 ComParE descriptors by ANOVA. That makes 566 inputs.

[Preprocessing](model_common.py) imputes missing values with training medians,
standardizes each column and weights the 34 original energy, pitch and timing
features by 1.5. [ANOVA selection](src/ridge_selection.py) retains the top 320
columns. [Ridge training and prediction](ridge_320.py) use the same fitted
transformations. All selections and transformations are refitted within each
training fold.

## Reports and presentation

- [Current Ridge results](Presentation_Data/results/ridge_320/) contain [metrics](Presentation_Data/results/ridge_320/metrics.json), [predictions](Presentation_Data/results/ridge_320/predictions.csv), [feature order](Presentation_Data/results/ridge_320/feature_order.txt) and the [confusion matrix](Presentation_Data/results/ridge_320/confusion_matrix.png).
- [Presentation guide](Presentation_Data/README.md) indexes the preserved experiments, comparison tables, charts and original reports.
- [Teacher ZIP](Presentation_Data/Submission/Speech_Emotion_Classification.zip) is the verified standalone hand-in. It includes test features and six WAV examples. The [report](Presentation_Data/Submission/Speech_Emotion_Classification/REPORT.md) explains the methodology and limitations. The ZIP is a snapshot and is not rebuilt by training.
