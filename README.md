# Speech Emotion Classification

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn 1.5](https://img.shields.io/badge/scikit--learn-1.5-F7931E?logo=scikitlearn&logoColor=white)
![Test accuracy 58.9%](https://img.shields.io/badge/test%20accuracy-58.9%25-007560)

This project predicts the emotion in a voice recording: **angry, disgust, fear,
happy, neutral or sad**. It uses classical machine learning, and studies how
each step before the model (cleaning, features, selection) changes the result.

The final model recognizes **914 of 1,552 recordings (58.9%)** from 19 actors it
has never heard. Always guessing one emotion would give about 17%.

[Results](#results) · [How it works](#how-it-works) · [Quick start](#quick-start) · [What we tested](#what-we-tested) · [Project structure](#project-structure) · [Report](report/REPORT.md)

<p align="center">
  <img src="ui/screenshot.png" width="720" alt="The web page showing a clip classified as happy, with a score for each emotion">
</p>

## Results

| | Recordings | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Validation (five folds, 72 actors) | 5,889 | 59.70% | 59.57% |
| **Test (19 other actors)** | **1,552** | **58.89%** | **58.71%** |

No actor is ever in both the training and the evaluation data, so the scores
show how the model handles **new voices**.

<p align="center">
  <img src="results/ridge_320/confusion_matrix.png" width="620" alt="Confusion matrix on the test actors">
</p>

Anger is the easiest emotion to recognize (75.8% found). Disgust, happiness and
fear are the hardest (about 51% each), and fear is often mistaken for sadness.
See the [score of each emotion](results/ridge_320/classification_report.csv) and
of [each actor](results/ridge_320/actor_scores.csv).

## How it works

```mermaid
flowchart TD
    A["Voice recording<br/>16 kHz mono"] --> B["80 Hz high-pass filter"]
    B --> C["Trim silence"]
    B --> D["Wiener noise reduction"] --> E["Trim silence"]
    C --> F["566 features"]
    E --> F
    F --> G["Fill missing values, standardize,<br/>weight pitch, energy and timing by 1.5"]
    G --> H["ANOVA keeps the best 320"]
    H --> I["Ridge classifier<br/>alpha = 100"]
    I --> J["One of 6 emotions"]
```

**Features.** Each recording is described by 566 numbers:

| Group | Count | What it captures |
|---|---:|---|
| Acoustic | 242 | MFCC, spectrum, energy, pitch and timing: 121 from each cleaned version |
| Temporal | 108 | How the voice changes between the start, middle and end |
| openSMILE eGeMAPS | 88 | A standard set of voice descriptors |
| openSMILE ComParE | 128 | The best of 6,373 descriptors, chosen by ANOVA |

**No data leakage.** Every step that learns from data (missing values, scaling,
feature selection, model) is fitted on the training actors only, and fitted
again inside each fold.

## Quick start

You need [Python 3.11](https://www.python.org/downloads/) and Git. The commands
are for Windows PowerShell. The download includes the audio dataset, so it takes
about 830 MB on disk, plus Git's own copy.

**1. Install**

```powershell
git clone --depth 1 https://github.com/asfouri/speech-emotion-classification.git
cd speech-emotion-classification
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Try the trained model**

```powershell
.\.venv\Scripts\python.exe test.py
```

This classifies three clips from test actors and should print:

```text
1013_IEO_HAP_MD.wav: happy
1001_DFA_ANG_XX.wav: angry
1040_IEO_SAD_HI.wav: sad
```

**3. Open the web page**

```powershell
.\.venv\Scripts\python.exe ui\app.py --open
```

Drop in a recording or pick a sample. Everything runs on your computer. See the
[web page guide](ui/README.md).

### All commands

Run each one with `.\.venv\Scripts\python.exe` in front.

| Command | What it does |
|---|---|
| `test.py "C:\path\voice.wav"` | Classify your own recordings (one or more) |
| `test.py --evaluate` | Score the saved model on all 1,552 test recordings |
| `main.py` | Train the model, save it and evaluate it |
| `main.py --cv` | The same, with the five validation folds first |
| `main.py --train-only` | Train without evaluating |
| `-m unittest discover -s tests -t .` | Run the unit tests |

All settings are in [configs/config.yaml](configs/config.yaml). Training uses the
features saved in `data/processed/`. Add `--force` to compute them again from the
audio, which takes roughly half an hour.

## What we tested

We compared more than 300 setups using the training actors only. The full
record, with every score, is in [experiments/](experiments/README.md).

| Question | Answer |
|---|---|
| Which noise reduction is best? | The high-pass filter alone gave 56.90%, and adding the Wiener filter 56.03%. Using features from both versions gave 57.99% |
| Does following the voice over time help? | Yes, the largest gain: 57.99% → 60.56% |
| Do openSMILE features help? | A little: 60.56% → 60.85% |
| Does weighting the classes help? | No: 56.90% → 56.44% |
| Does data augmentation help? | Not on normal recordings. On noisy ones, training with added noise raised accuracy from 55.54% to 58.92% |
| Which model is the best balance? | Ridge with 320 features: close to the best accuracy, with far less overfitting |

**Why Ridge and not the SVM?** The SVM scored 1.15 points higher in validation,
but it largely memorized its training data: 90.7% in training against 60.8% in
validation. Ridge closes most of that gap. On the test actors the two are
practically equal, with 914 correct for Ridge and 911 for the SVM.

<p align="center">
  <img src="experiments/figures/02_generalization.png" width="720" alt="Training and validation accuracy of the SVM and the Ridge models">
</p>

## Limitations

- The emotions are **acted**, in English, with a fixed set of sentences. Expect
  lower accuracy on natural speech.
- Four recordings in ten are still misclassified, so the model should not be used
  to make decisions about people.
- The scores shown on the web page rank the emotions. They are not probabilities.

## Project structure

```text
├── main.py             Train and evaluate the model
├── test.py             Use or score the saved model
├── configs/            Settings: paths, split sizes, hyperparameters
├── src/                Source code
├── data/               Audio, labels, speaker split and saved features
├── models/             Trained model
├── results/            Scores of the final model
├── experiments/        Record of every test
├── report/             Project report
├── tests/              Unit tests
└── ui/                 Web page
```

<details>
<summary>Source files in <code>src/</code></summary>

| File | Role |
|---|---|
| [config.py](src/config.py) | Loads the settings |
| [splits.py](src/splits.py) | Speaker-independent split and folds |
| [data.py](src/data.py) | Reads audio files |
| [preprocessing.py](src/preprocessing.py) | High-pass filter, Wiener filter and silence trimming |
| [features.py](src/features.py) | The 121 acoustic features |
| [speech_descriptors.py](src/speech_descriptors.py) | Temporal and openSMILE features |
| [extraction.py](src/extraction.py) | Cleans one recording and extracts all its features |
| [feature_cache.py](src/feature_cache.py) | Extracts in parallel and saves the features |
| [compare_selection.py](src/compare_selection.py) | Chooses the 128 ComParE descriptors |
| [model_inputs.py](src/model_inputs.py) | Joins the groups into 566 features |
| [ridge_selection.py](src/ridge_selection.py) | Chooses the final 320 features |
| [model.py](src/model.py) | Defines the model |
| [train.py](src/train.py) | Trains, cross-validates and saves |
| [evaluate.py](src/evaluate.py) | Scores and confusion matrix |
| [predict.py](src/predict.py) | Classifies one recording |

</details>

If you edit `extraction`, `speech_descriptors`, `features`, `preprocessing` or
`data`, the saved features are computed again on the next run.

## Data

[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) contains 7,442
recordings of 91 actors. We left out one silent file, `1076_MTI_SAD_XX.wav`. The
[labels](data/labels.csv) and the [fixed split](data/splits.csv) are included.

> H. Cao, D. G. Cooper, M. K. Keutmann, R. C. Gur, A. Nenkova and R. Verma,
> "CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset," *IEEE Transactions
> on Affective Computing*, 2014. [doi:10.1109/TAFFC.2014.2336244](https://doi.org/10.1109/TAFFC.2014.2336244)

The dataset is under the [Open Database License](data/CREMA-D-LICENSE.txt).
openSMILE has its [own license](https://github.com/audeering/opensmile-python/blob/main/LICENSE).

## Team

Jikkou Imane · Oulhani Rayane · Andaloussi Sabri Hanae · Asfouri Ahmad

Course project supervised by Prof. Alaa Zniber, 2026/2027.
