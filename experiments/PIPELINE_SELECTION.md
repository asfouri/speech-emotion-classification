# Choosing a speech emotion classifier for CREMA-D

> Record of a past experiment. The scripts it names are no longer in the project, see the [index](README.md).

**Decision.** We selected a support vector machine (SVM) with a radial basis function (RBF) kernel with **566 features**, **C = 2** and **gamma = scale** for implementation. It averaged **60.85% accuracy**, **60.93% balanced accuracy** and **60.72% macro F1** across five speaker-independent folds. It ranked first on all three metrics among the 95 finalists.

**What made the difference?** Keeping the classifier fixed, splitting each recording into thirds raised accuracy from 57.99% to 60.56%. Adding both OpenSMILE sets raised it to 60.85%. The full pipeline beat the 242-feature reference on every fold. Its lead over the next candidate was only 0.03 percentage points, so we treat the two as close alternatives.

> **How to explain the choice in a presentation**
>
> We wanted to recognize emotion in voices the classifier had never heard. We kept each speaker in one fold and compared the same recordings under different feature and model choices. Whole-recording averages can hide whether the voice rises or falls. Summarizing the beginning, middle and end gave us most of the improvement. OpenSMILE added a smaller gain. We chose the configuration with the best mean accuracy because it also led on balanced accuracy and macro F1. The 60.85% figure is cross-validation performance. We then froze the pipeline and achieved 58.70% accuracy on the 19 held-out speakers.

[Evaluation](#evaluation) · [First benchmark](#first-benchmark) · [Temporal and OpenSMILE experiments](#temporal-and-opensmile-experiments) · [Decision checks](#decision-checks) · [Implementation specification](#implementation-specification) · [Complete results](#complete-results)

## Evaluation

The task is to predict one of six expressed emotions from a recording. We used [the CREMA-D labels](../data/labels.csv) and [the fixed speaker split](../data/splits.csv). We excluded the silent file `1076_MTI_SAD_XX.wav`, leaving **7,441 recordings from 91 actors** out of 7,442 files.

| Emotion | Development | Test | Total |
| --- | ---: | ---: | ---: |
| Angry | 1,006 | 265 | 1,271 |
| Disgust | 1,006 | 265 | 1,271 |
| Fear | 1,006 | 265 | 1,271 |
| Happy | 1,006 | 265 | 1,271 |
| Neutral | 860 | 227 | 1,087 |
| Sad | 1,005 | 265 | 1,270 |
| **Total** | **5,889** | **1,552** | **7,441** |

1. **Separate speakers.** The split uses seed 42. GroupShuffleSplit reserves 19 actors. StratifiedGroupKFold assigns the other 72 to five folds. Each run fits on four folds and validates on the fifth. No actor crosses partitions. Filenames, actor IDs, fold numbers and labels never enter the feature matrix.
2. **Learn transformations on training rows.** We fit missing-value replacement, scaling, feature selection and dimensionality reduction inside the training partition. The fixed audio filters and per-recording descriptors do not use labels from other recordings.
3. **Compare matched scores.** We rank by the arithmetic mean of the five accuracies, breaking ties by balanced accuracy and then macro F1. Each fold carries equal weight. Accuracy is the proportion of correct predictions. Balanced accuracy averages the six class recalls. Macro F1 averages the six class F1 scores, giving each emotion equal weight. We computed it from predictions because LazyPredict displays weighted F1 by default.
4. **Report uncertainty.** We show the population standard deviation across folds and paired differences in percentage points (pp). We compute differences before rounding. The same folds informed tuning and selection, so small differences can reflect the choice of speakers. This search did not estimate performance with nested cross-validation.

**Separate historical test result.** The [saved test report](results/baseline_svm_121/final_test_report.csv) belongs to the original 121-feature SVM (`final_model.py`). It scored **55.4% accuracy, 55.5% balanced accuracy and 55.0% macro F1** on 1,552 recordings. The new searches excluded those speakers. The original model's comparable five-fold accuracy is **56.90%**, so the observed change to 60.85% is **+3.95 pp** on validation. The final test comparison appears below.

## Final test on 19 speakers

We fit the chosen configuration on all 5,889 original recordings from the 72 development actors, without data augmentation. We selected 128 ComParE descriptors on these training data and fit the imputer, scaler and SVM before scoring the test set. The same 19 actors had been used to evaluate the original baseline. No recordings from those actors were used for this model's fitting or feature selection.

| Model | Correct / 1,552 | Test accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| Original 121-feature SVM | 860 | 55.41% | 55.5% | 55.0% |
| Selected 566-feature SVM | 911 | **58.70%** | **58.79%** | **58.71%** |

The selected model classified 51 more clips correctly, an absolute gain of **3.29 percentage points**. The baseline count follows from the saved per-class recalls and support. The new test accuracy was 2.15 percentage points below the five-fold mean. Fear misclassified as sadness was the most frequent error, with 49 cases among 265 fear clips.

[Metrics](results/final_566/metrics.json) · [Per-class results](results/final_566/classification_report.csv) · [Confusion matrix](results/final_566/confusion_matrix.png) · [All predictions](results/final_566/predictions.csv) · [Per-actor scores](results/final_566/actor_scores.csv)

Use the saved model from the project root with the same Python 3.11 environment and OpenSMILE dependencies (`requirements-smile.txt`).

```powershell
.\.venv\Scripts\python.exe predict_566.py my_voice.wav
```

From raw WAVs and the fixed speaker split, run `python final_model_566.py --cv` in the [project environment](../README.md#installation). This reproduces all five validation folds, refits the selected model and evaluates it. Omit `--cv` to skip validation, use `--train-only` to skip test audio or `--evaluate-only` to score the saved model. The final pipeline maintains its own feature cache. Use `--force` for a fresh extraction.

## First benchmark

### How preprocessing changed the result

We applied an 80 Hz high-pass filter to reduce low-frequency rumble. One branch then used a Wiener filter to reduce steady background noise. Both branches trimmed the start and end of the recording while keeping pauses within the utterance. Each branch produced 121 clip-level features from [the acoustic extractor](../src/features.py). They comprise 78 MFCC statistics including derivatives, 26 spectral descriptors, five energy statistics, seven pitch features and five timing features. [Feature definitions](FEATURES.md) describe the measurements.

We joined both representations by filename. This doubled the number of columns while keeping one row per recording. The first three rows below use the same median imputation, standardization, RBF SVM, C = 1 and gamma = scale. The final two rows isolate feature weighting and then C.

| Comparison | Features | Accuracy % | Balanced accuracy % | Macro F1 % |
| --- | ---: | ---: | ---: | ---: |
| High-pass and trim | 121 | 56.90 | 57.02 | 56.44 |
| High-pass, Wiener and trim | 121 | 56.03 | 56.14 | 55.64 |
| Concatenate both branches | 242 | 57.67 | 57.79 | 57.32 |
| Both branches, original prosody ×1.5 | 242 | 57.89 | 58.00 | 57.56 |
| Both branches, original prosody ×1.5, C = 2 | 242 | 57.99 | 58.03 | 57.77 |

The Wiener branch alone scored 0.87 pp below high-pass alone. Combining the branches scored 0.78 pp above high-pass alone. This suggests the two representations preserve some different information. Multiplying standardized energy, pitch and timing features by 1.5 added 0.22 pp at C = 1. Increasing C to 2 added another 0.10 pp. The resulting **242-feature SVM** became the reference for the next benchmark.

### Which alternatives did we test?

We attempted **211 configurations** across five folds. Of those, **209 completed** and 68 exceeded the original 121-feature baseline. The two failures were the default categorical naive Bayes (CategoricalNB) runs, one per audio branch. Standardization produced negative values, which that classifier rejects. We evaluated a compatible version with training-fitted quantile bins separately.

The following comparisons explain the main choices. The complete tables below include every successful run. Each figure is the best observed accuracy in the stated comparison unless the row identifies a specific setting.

| Method | Settings and observations | Accuracy % |
| --- | --- | ---: |
| LazyPredict | 28 classifiers on each single branch. Mean imputation and standardization. CalibratedClassifierCV led on high-pass audio. | 57.37 |
| Individual feature families | High-pass SVM with MFCCs alone, spectral features alone, or energy, pitch and timing together. | 51.51 / 46.05 / 47.22 |
| Remove groups | Dropping MFCC derivatives left 69 features. Removing all MFCCs left 43. | 57.39 / 52.89 |
| ANOVA SelectKBest | Retain 20, 40, 60, 80 or 100 of 121 high-pass features. The best retained 100. | 57.29 |
| PCA | Retain 90%, 95% or 99% of training variance. The best retained 99%, averaging 89.6 components. | 56.53 |
| Alternative scaling | Yeo–Johnson, normal quantiles, unit-length normalization and robust scaling. Yeo–Johnson on both branches led this group. | 57.59 |
| Class weighting | On both branches with C = 1, balanced class weights versus uniform weights. | 57.51 / 57.67 |
| Regularization | Logistic regression with five C values and two class weights, plus three shrinkage settings for linear discriminant analysis. Balanced logistic regression with C = 0.03 led this group using the joined features. | 57.09 |
| Soft voting | 26 combinations with equal model weights. The best combined logistic regression, discriminant analysis, Extra Trees and a calibrated RBF SVM on high-pass features. | 57.76 |
| SVM tuning | Sweep C and gamma, then vary weights on static MFCCs or prosody. The 242-feature weighted SVM with C = 2 led the search. | 57.99 |

The class-weight experiment addressed the smaller neutral class. We retained uniform weights because they performed better on the joined 242 features. The later 566-feature comparison kept that choice fixed. The feature-selection experiments above used the high-pass table. They do not establish how PCA or dropping derivatives would affect the later 566-feature pipeline.

Two earlier checks used only the Wiener branch with the C = 1 reference SVM. Removing the five explicit energy columns gave 55.65% balanced accuracy and 55.12% macro F1. Using those five alone gave 40.12% and 35.21%, respectively. These exploratory checks were reported separately and are outside the 209-row ranking.

**Scope.** We did not use data augmentation in these benchmarks. We have no measured augmentation gain or loss. The repository also contains code for no denoising, loudness normalization and disabling trimming. The saved comparison tables do not establish classification scores for those alternatives.

## Temporal and OpenSMILE experiments

### What information did we add?

We kept both 121-feature branches. We computed all new features from the trimmed, high-pass and Wiener-filtered 16 kHz audio.

- **Temporal features.** A whole-clip mean can give the same value for a rising and falling pitch contour. We divided the sequence of frames into two, three or five consecutive sections of nearly equal length. For each section, we computed a mean and standard deviation for 13 mel-frequency cepstral coefficients (MFCCs), log energy, spectral centroid, zero-crossing rate, periodicity and an autocorrelation pitch estimate. With 18 measurements and two statistics, each section adds 36 columns. The sections roughly represent relative time, independent of recording length.
- **OpenSMILE eGeMAPSv02.** We kept all 88 whole-recording functionals, which summarize aspects of voice quality and prosody.
- **OpenSMILE ComParE 2016.** We extracted 6,373 functionals. Within each training fold we imputed missing values, excluded constant descriptors from consideration and ranked the rest by the ANOVA F statistic. We retained the top 128. Across the five selections, 117 descriptors appeared every time. The 128-column limit was a design choice and was not tuned in this search.

### How the screening worked

We crossed four timing options with four OpenSMILE options. Each of these 16 combinations retained the original 242 columns. We screened 28 classifiers through LazyPredict for **448 runs**, each fitting 4,747 recordings and scoring 1,142 on fold 0. We kept the top two classifiers per combination. We then added weighted RBF SVMs with C = 1, 2 and 3 for every combination, plus a C = 2 variant that halves the weight of all new columns for the 15 combinations that have additions.

This produced **32 screened candidates + 48 weighted SVMs + 15 half-weight SVMs = 95 finalists**. Each received five validation scores. The 32 screened candidates reused their fold 0 scores. The screening leader was RidgeClassifierCV with five sections and ComParE. Its 60.51% on fold 0 became 59.71% across five folds, placing it 50th. This is why we used the full validation ranking for selection.

### What changed when we held the classifier fixed?

The table shows five-fold **accuracy percentages** with the same RBF SVM, C = 2, gamma = scale and original prosody multiplier of 1.5. The timing rows add 0, 72, 108 or 180 columns, respectively. OpenSMILE adds 0, 88, 128 or 216.

| Segments | No OpenSMILE | eGeMAPS | ComParE | Both sets |
| --- | ---: | ---: | ---: | ---: |
| Whole clip only | 57.99 | 58.63 | 58.77 | 58.98 |
| 2 | 60.29 | 59.74 | 60.41 | 60.56 |
| 3 | 60.56 | 60.53 | 60.69 | **60.85** |
| 5 | 60.52 | 60.57 | 60.82 | 60.69 |

Three segments alone improved the reference by **2.58 pp**. Adding both OpenSMILE sets to those three segments contributed another **0.29 pp**. In the reverse order, adding OpenSMILE first gave 1.00 pp and then adding three segments gave 1.86 pp. The measured contribution of each group depends on which features the model already has. The total gain is **2.86 pp** using unrounded results.

## Decision checks

### Why use C = 2 and full weight for new columns?

The RBF kernel compares recordings by their distance in the standardized feature space. It can learn curved decision boundaries. We checked whether that flexibility helped by comparing six classifiers and settings on the same 566 columns within each fold. In this table, “weighted” means that only the 34 original energy, pitch and timing columns receive a 1.5 multiplier after standardization. It does not refer to weighting emotion classes.

| Classifier and weighting | Accuracy % | Balanced accuracy % | Macro F1 % |
| --- | ---: | ---: | ---: |
| Weighted RBF, C = 2 | 60.85 | 60.93 | 60.72 |
| Weighted RBF, C = 3 | 60.49 | 60.51 | 60.40 |
| Weighted RBF, C = 1 | 59.95 | 60.07 | 59.68 |
| Linear SVM, C = 0.01 | 59.88 | 60.01 | 59.81 |
| Unweighted RBF, C = 1 | 59.86 | 59.98 | 59.61 |
| Weighted RBF, C = 2, new columns ×0.5 | 59.74 | 59.78 | 59.59 |

C controls how strongly the SVM penalizes training errors. With these features, C = 2 gave the best validation accuracy of the three values tried. Halving the new columns cost 1.11 pp at C = 2. The unweighted RBF comparison uses C = 1, so comparing it directly with the winner changes two settings.

### Did the improvement hold across speakers?

Each row uses exactly the same validation actors for all three pipelines. The gain compares the selected 566-feature pipeline with the 242-feature reference.

| Fold | Actors | Clips | 242 features % | 550 features % | 566 features % | Gain (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 14 | 1,142 | 58.67 | 61.38 | 60.42 | +1.75 |
| 1 | 15 | 1,230 | 59.67 | 61.95 | 62.20 | +2.52 |
| 2 | 15 | 1,223 | 57.73 | 61.57 | 61.49 | +3.76 |
| 3 | 14 | 1,146 | 57.16 | 60.03 | 59.77 | +2.62 |
| 4 | 14 | 1,148 | 56.71 | 59.15 | 60.37 | +3.66 |
| **Mean** | — | — | **57.99** | **60.82** | **60.85** | **+2.86** |

The selected pipeline beat the reference in **five of five folds**, with a gain between 1.75 and 3.76 pp. It led the runner-up in only **two of five folds**. The runner-up used five sections and ComParE without eGeMAPS, for 550 columns. Its mean accuracy was 60.82% with a fold standard deviation of 1.06 pp. The winner averaged 60.85% with a standard deviation of 0.87 pp. We chose the higher-ranked configuration under our accuracy rule. A margin of 0.03 pp is too small to claim reliable superiority over the runner-up.

The **350-feature** alternative uses three segments without OpenSMILE and scores 60.56%. It would avoid computing 6,373 ComParE functionals. If inference time becomes important, this is the alternative to benchmark. We have not measured deployment latency.

### Which emotions benefited?

Recall is the fraction of actual examples of an emotion that the model classified correctly. Each entry averages five fold recalls.

| Emotion | 242 features % | 566 features % | Change (pp) |
| --- | ---: | ---: | ---: |
| Angry | 75.05 | 75.13 | +0.07 |
| Disgust | 47.94 | 51.04 | +3.11 |
| Fear | 49.14 | 51.99 | +2.86 |
| Happy | 52.91 | 58.12 | +5.21 |
| Neutral | 59.77 | 64.09 | +4.33 |
| Sad | 63.38 | 65.19 | +1.81 |

All six recalls improved. Happy showed the largest gain at 5.21 pp. Disgust and fear still had the lowest recall. These scores do not tell us which labels the classifier predicted instead. That requires a confusion matrix for the new pipeline.

## Implementation specification

The selected pipeline is implemented in final_model_566.py, pipeline_566.py and predict_566.py. The original training script (`final_model.py`) and prediction script (`predict.py`) still use the 121-feature pipeline.

| Input block, in order | Exact source and operation | Columns |
|---|---|---:|
| A | 80 Hz high-pass, trim, then extract the original acoustic features | 121 |
| B | 80 Hz high-pass, Wiener filtering, trim, then extract the original acoustic features | 121 |
| C | From branch B, take three ordered sections × 18 frame measurements × two statistics | 108 |
| D | From branch B, compute OpenSMILE eGeMAPSv02 functionals | 88 |
| E | From branch B, compute ComParE 2016 functionals and retain the training-selected columns | 128 |
| **Total** | **One feature vector per recording** | **566** |

1. **Match the audio paths.** Use 16 kHz mono audio. Apply the fourth-order high-pass filter before branch-specific trimming. The trimming threshold is 30 dB below the clip peak with 50 ms of padding per side. Preserve interior pauses. Match the clipping and WAV handling in the preprocessing comparison (`compare_preprocessing.py`) and batch preprocessing (`preprocess_dataset.py`).
2. **Keep the feature order.** Join the branches by filename. Use the temporal extractor (`extract_temporal_smile.py`) with 25 ms frames, a 10 ms hop and three consecutive frame groups. It excludes unreliable pitch estimates. The temporal pitch calculation uses autocorrelation, while the original pitch descriptors use pYIN. Keep the same calculations at inference.
3. **Fit once on development data.** When training the selected pipeline, repeat the ComParE selection procedure (`prepare_temporal_smile.py`) on all 5,889 development clips. Use training medians for missing values and standardize each column using training statistics. Keep the selected names and their order. The lists from individual validation folds describe those folds only.
4. **Apply weights after scaling.** Multiply the original 10 energy, 14 pitch and 10 timing columns in A and B by 1.5. Give all remaining columns weight 1, including temporal pitch and energy. Scaling again after weighting would undo this step.
5. **Fit the classifier.** Use an RBF SVM with `C=2`, `gamma="scale"` and uniform class weights. The benchmark computed the RBF kernel explicitly with gamma equal to one divided by the product of 566 and the variance of the weighted training matrix. The benchmark class order is angry, disgust, fear, happy, neutral, sad.
6. **Preserve the fitted pipeline.** Save the feature schema, selected ComParE names, imputer, scaler, weight vector, classifier and label mapping together. Apply those fitted transformations unchanged to incoming audio. Freeze the configuration before evaluating the 19 held-out actors. Report that result separately and disclose that this test set was previously used for the earlier baseline.

## Complete results

The tables below preserve the experiment results in this document. The linked CSVs contain additional fields and higher precision. The repository ignores the local results folder by default. The [first benchmark guide](BENCHMARK.md) and [temporal and OpenSMILE guide](TEMPORAL_SMILE.md) contain the reproduction commands.

| Stage | Method | Evidence |
|---|---|---|
| First benchmark | 211 configurations attempted, 209 ranked | [Ranking](results/benchmark/ranked_setups.csv), [1,055 fold records](results/benchmark/all_folds.csv), [two exclusions](results/benchmark/excluded.csv) |
| Feature screening | 448 combinations on fold 0 | [Screen ranking](results/temporal_smile/screen_ranked.csv), [raw scores](results/temporal_smile/screen_folds.csv) |
| Final comparison | 95 candidates evaluated on all five folds | [Ranking](results/temporal_smile/ranked_setups.csv), [475 fold scores](results/temporal_smile/all_folds.csv) |

The stages overlap. Counts across stages do not represent unique pipelines. All appendix metrics are percentages. SD is the standard deviation of fold accuracy in percentage points. Rankings use the unrounded values.

### A. Finalists

The model labels below match the temporal benchmark (`benchmark_temporal_smile.py`). In `SVC_242_weights_C2`, **242** identifies the block receiving the original weights. The **Features** column gives the actual model width. The suffix `half_new` indicates a multiplier of 0.5 for new columns. “Both” means eGeMAPS and selected ComParE descriptors. Zero segments means the model uses no additional temporal sections.

<details>
<summary>Five-fold ranks 1–25</summary>

| Rank | Segments | OpenSMILE | Model | Features | Accuracy | Balanced | Macro F1 | SD | Wins / 5 |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | both | SVC_242_weights_C2 | 566 | 60.85 | 60.93 | 60.72 | 0.87 | 5 |
| 2 | 5 | ComParE | SVC_242_weights_C2 | 550 | 60.82 | 60.91 | 60.66 | 1.06 | 5 |
| 3 | 5 | both | SVC_242_weights_C3 | 638 | 60.75 | 60.84 | 60.70 | 0.85 | 5 |
| 4 | 5 | ComParE | SVC_242_weights_C3 | 550 | 60.75 | 60.82 | 60.64 | 1.10 | 5 |
| 5 | 3 | ComParE | SVC_242_weights_C3 | 478 | 60.74 | 60.77 | 60.60 | 1.03 | 5 |
| 6 | 3 | ComParE | SVC_242_weights_C2 | 478 | 60.69 | 60.76 | 60.54 | 0.90 | 5 |
| 7 | 5 | both | SVC_242_weights_C2 | 638 | 60.69 | 60.77 | 60.54 | 0.90 | 5 |
| 8 | 5 | eGeMAPS | SVC_242_weights_C2 | 510 | 60.57 | 60.67 | 60.50 | 1.05 | 5 |
| 9 | 3 | none | SVC_242_weights_C2 | 350 | 60.56 | 60.60 | 60.42 | 1.40 | 5 |
| 10 | 2 | both | SVC_242_weights_C2 | 530 | 60.56 | 60.66 | 60.38 | 1.36 | 5 |
| 11 | 3 | eGeMAPS | SVC_242_weights_C2 | 438 | 60.53 | 60.59 | 60.42 | 1.00 | 5 |
| 12 | 5 | none | SVC_242_weights_C2 | 422 | 60.52 | 60.60 | 60.37 | 1.33 | 5 |
| 13 | 3 | both | SVC_242_weights_C3 | 566 | 60.49 | 60.51 | 60.40 | 1.06 | 5 |
| 14 | 5 | eGeMAPS | SVC_242_weights_C3 | 510 | 60.47 | 60.54 | 60.43 | 1.31 | 5 |
| 15 | 2 | ComParE | SVC_242_weights_C3 | 442 | 60.45 | 60.50 | 60.32 | 1.17 | 5 |
| 16 | 2 | ComParE | SVC_242_weights_C2 | 442 | 60.41 | 60.47 | 60.19 | 1.32 | 5 |
| 17 | 3 | ComParE | SVC_242_weights_C1 | 478 | 60.35 | 60.47 | 60.05 | 0.75 | 5 |
| 18 | 5 | both | SVC_242_weights_C1 | 638 | 60.29 | 60.44 | 60.04 | 1.19 | 5 |
| 19 | 2 | none | SVC_242_weights_C2 | 314 | 60.29 | 60.35 | 60.10 | 0.90 | 5 |
| 20 | 3 | none | SVC_242_weights_C3 | 350 | 60.27 | 60.26 | 60.17 | 1.32 | 5 |
| 21 | 5 | none | SVC_242_weights_C3 | 422 | 60.27 | 60.33 | 60.20 | 1.46 | 5 |
| 22 | 5 | both | SVC_242_weights_C2_half_new | 638 | 60.22 | 60.26 | 60.04 | 0.93 | 5 |
| 23 | 3 | eGeMAPS | SVC_242_weights_C3 | 438 | 60.18 | 60.21 | 60.12 | 1.28 | 5 |
| 24 | 3 | ComParE | LinearSVC | 478 | 60.14 | 60.24 | 60.06 | 1.00 | 5 |
| 25 | 5 | eGeMAPS | SVC_242_weights_C2_half_new | 510 | 60.13 | 60.18 | 59.97 | 1.00 | 5 |

</details>

<details>
<summary>Five-fold ranks 26–50</summary>

| Rank | Segments | OpenSMILE | Model | Features | Accuracy | Balanced | Macro F1 | SD | Wins / 5 |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 5 | ComParE | SVC_242_weights_C1 | 550 | 60.12 | 60.25 | 59.83 | 1.22 | 5 |
| 27 | 5 | none | SVC_242_weights_C1 | 422 | 60.11 | 60.25 | 59.82 | 1.17 | 5 |
| 28 | 3 | none | SVC_242_weights_C1 | 350 | 60.10 | 60.22 | 59.83 | 0.98 | 5 |
| 29 | 5 | eGeMAPS | SVC_242_weights_C1 | 510 | 60.04 | 60.19 | 59.85 | 1.16 | 5 |
| 30 | 3 | ComParE | SVC | 478 | 60.04 | 60.16 | 59.71 | 0.82 | 5 |
| 31 | 2 | both | LinearSVC | 530 | 59.97 | 60.08 | 59.92 | 0.89 | 5 |
| 32 | 2 | ComParE | SVC_242_weights_C1 | 442 | 59.97 | 60.09 | 59.66 | 1.02 | 5 |
| 33 | 2 | both | LogisticRegression | 530 | 59.96 | 60.03 | 59.96 | 0.50 | 5 |
| 34 | 5 | none | SVC | 422 | 59.96 | 60.10 | 59.69 | 1.12 | 5 |
| 35 | 5 | ComParE | SVC_242_weights_C2_half_new | 550 | 59.95 | 60.01 | 59.74 | 1.19 | 5 |
| 36 | 3 | both | SVC_242_weights_C1 | 566 | 59.95 | 60.07 | 59.68 | 1.35 | 5 |
| 37 | 3 | none | SVC | 350 | 59.94 | 60.04 | 59.61 | 1.40 | 5 |
| 38 | 3 | eGeMAPS | SVC_242_weights_C1 | 438 | 59.89 | 60.02 | 59.69 | 1.02 | 5 |
| 39 | 3 | both | LinearSVC | 566 | 59.88 | 60.01 | 59.81 | 0.38 | 5 |
| 40 | 3 | both | SVC | 566 | 59.86 | 59.98 | 59.61 | 1.18 | 5 |
| 41 | 2 | both | SVC_242_weights_C2_half_new | 530 | 59.85 | 59.89 | 59.69 | 0.83 | 5 |
| 42 | 3 | eGeMAPS | SVC_242_weights_C2_half_new | 438 | 59.85 | 59.88 | 59.70 | 1.20 | 5 |
| 43 | 2 | ComParE | LinearSVC | 442 | 59.83 | 59.91 | 59.74 | 1.16 | 4 |
| 44 | 2 | none | SVC_242_weights_C3 | 314 | 59.77 | 59.79 | 59.60 | 1.20 | 5 |
| 45 | 2 | eGeMAPS | SVC_242_weights_C2 | 402 | 59.74 | 59.83 | 59.63 | 1.02 | 5 |
| 46 | 3 | both | SVC_242_weights_C2_half_new | 566 | 59.74 | 59.78 | 59.59 | 1.09 | 5 |
| 47 | 3 | ComParE | SVC_242_weights_C2_half_new | 478 | 59.73 | 59.78 | 59.53 | 0.99 | 5 |
| 48 | 5 | both | LinearSVC | 638 | 59.72 | 59.80 | 59.61 | 0.82 | 5 |
| 49 | 2 | both | SVC_242_weights_C3 | 530 | 59.71 | 59.75 | 59.57 | 0.98 | 5 |
| 50 | 5 | ComParE | RidgeClassifierCV | 550 | 59.71 | 59.78 | 59.55 | 1.33 | 4 |

</details>

<details>
<summary>Five-fold ranks 51–75</summary>

| Rank | Segments | OpenSMILE | Model | Features | Accuracy | Balanced | Macro F1 | SD | Wins / 5 |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 51 | 5 | none | SVC_242_weights_C2_half_new | 422 | 59.70 | 59.76 | 59.50 | 1.02 | 5 |
| 52 | 2 | both | SVC_242_weights_C1 | 530 | 59.69 | 59.84 | 59.38 | 0.98 | 5 |
| 53 | 2 | eGeMAPS | SVC_242_weights_C3 | 402 | 59.66 | 59.70 | 59.56 | 0.88 | 5 |
| 54 | 2 | eGeMAPS | SVC_242_weights_C1 | 402 | 59.60 | 59.75 | 59.37 | 1.04 | 5 |
| 55 | 2 | eGeMAPS | SVC_242_weights_C2_half_new | 402 | 59.59 | 59.62 | 59.42 | 0.78 | 5 |
| 56 | 2 | ComParE | LogisticRegression | 442 | 59.53 | 59.59 | 59.53 | 0.98 | 5 |
| 57 | 3 | eGeMAPS | LinearDiscriminantAnalysis | 438 | 59.50 | 59.60 | 59.47 | 0.49 | 3 |
| 58 | 2 | ComParE | SVC_242_weights_C2_half_new | 442 | 59.44 | 59.50 | 59.24 | 0.92 | 5 |
| 59 | 5 | ComParE | LinearSVC | 550 | 59.44 | 59.52 | 59.30 | 0.83 | 4 |
| 60 | 3 | eGeMAPS | LinearSVC | 438 | 59.43 | 59.53 | 59.32 | 0.52 | 5 |
| 61 | 2 | none | SVC | 314 | 59.43 | 59.56 | 59.11 | 1.29 | 5 |
| 62 | 3 | none | SVC_242_weights_C2_half_new | 350 | 59.42 | 59.45 | 59.22 | 1.13 | 5 |
| 63 | 2 | none | SVC_242_weights_C1 | 314 | 59.37 | 59.49 | 59.08 | 0.97 | 5 |
| 64 | 2 | eGeMAPS | SVC | 402 | 59.22 | 59.39 | 59.01 | 1.19 | 4 |
| 65 | 2 | eGeMAPS | LinearSVC | 402 | 59.20 | 59.29 | 59.08 | 0.52 | 4 |
| 66 | 5 | both | LogisticRegression | 638 | 59.18 | 59.23 | 59.12 | 0.89 | 4 |
| 67 | 0 | both | LinearSVC | 458 | 59.12 | 59.20 | 59.01 | 1.35 | 4 |
| 68 | 0 | both | CalibratedClassifierCV | 458 | 59.12 | 59.19 | 59.12 | 1.10 | 4 |
| 69 | 2 | none | SVC_242_weights_C2_half_new | 314 | 59.07 | 59.12 | 58.88 | 0.85 | 5 |
| 70 | 0 | ComParE | LinearSVC | 370 | 59.05 | 59.12 | 58.87 | 0.93 | 4 |
| 71 | 0 | both | SVC_242_weights_C3 | 458 | 59.02 | 59.06 | 58.88 | 0.54 | 4 |
| 72 | 0 | both | SVC_242_weights_C2 | 458 | 58.98 | 59.06 | 58.79 | 0.72 | 4 |
| 73 | 2 | none | CalibratedClassifierCV | 314 | 58.94 | 59.01 | 58.88 | 1.55 | 4 |
| 74 | 5 | eGeMAPS | RidgeClassifierCV | 510 | 58.90 | 58.97 | 58.69 | 0.72 | 4 |
| 75 | 3 | none | LinearSVC | 350 | 58.78 | 58.87 | 58.59 | 1.21 | 4 |

</details>

<details>
<summary>Five-fold ranks 76–95</summary>

| Rank | Segments | OpenSMILE | Model | Features | Accuracy | Balanced | Macro F1 | SD | Wins / 5 |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 76 | 0 | ComParE | SVC_242_weights_C2 | 370 | 58.77 | 58.82 | 58.56 | 1.01 | 4 |
| 77 | 0 | both | SVC_242_weights_C2_half_new | 458 | 58.68 | 58.73 | 58.49 | 0.79 | 4 |
| 78 | 0 | eGeMAPS | SVC_242_weights_C2 | 330 | 58.63 | 58.69 | 58.48 | 0.84 | 4 |
| 79 | 5 | eGeMAPS | RidgeClassifier | 510 | 58.58 | 58.67 | 58.39 | 0.61 | 4 |
| 80 | 0 | eGeMAPS | SVC_242_weights_C2_half_new | 330 | 58.50 | 58.55 | 58.35 | 0.88 | 5 |
| 81 | 0 | ComParE | SVC_242_weights_C3 | 370 | 58.48 | 58.50 | 58.31 | 0.59 | 4 |
| 82 | 5 | none | RidgeClassifierCV | 422 | 58.44 | 58.49 | 58.19 | 1.56 | 3 |
| 83 | 0 | eGeMAPS | LinearSVC | 330 | 58.41 | 58.47 | 58.23 | 0.78 | 3 |
| 84 | 0 | ComParE | SVC_242_weights_C2_half_new | 370 | 58.40 | 58.47 | 58.20 | 0.62 | 3 |
| 85 | 0 | eGeMAPS | SVC_242_weights_C3 | 330 | 58.33 | 58.36 | 58.22 | 0.62 | 3 |
| 86 | 0 | ComParE | SVC_242_weights_C1 | 370 | 58.31 | 58.43 | 57.95 | 0.82 | 3 |
| 87 | 0 | ComParE | LogisticRegression | 370 | 58.27 | 58.33 | 58.20 | 0.89 | 3 |
| 88 | 0 | eGeMAPS | SVC_242_weights_C1 | 330 | 58.23 | 58.34 | 57.96 | 1.05 | 3 |
| 89 | 0 | both | SVC_242_weights_C1 | 458 | 58.10 | 58.21 | 57.78 | 0.97 | 2 |
| 90 | 0 | eGeMAPS | RidgeClassifierCV | 330 | 58.08 | 58.11 | 57.84 | 0.78 | 3 |
| 91 | 0 | none | SVC_242_weights_C2 | 242 | 57.99 | 58.03 | 57.77 | 1.07 | 0 |
| 92 | 0 | none | SVC_242_weights_C3 | 242 | 57.94 | 57.96 | 57.78 | 1.09 | 3 |
| 93 | 0 | none | SVC_242_weights_C1 | 242 | 57.89 | 58.00 | 57.56 | 0.75 | 2 |
| 94 | 0 | none | SVC | 242 | 57.67 | 57.79 | 57.32 | 0.92 | 1 |
| 95 | 0 | none | LinearDiscriminantAnalysis | 242 | 57.33 | 57.40 | 57.15 | 1.50 | 1 |

</details>

### B. Initial feature and classifier comparisons

**HP** is the high-pass and trimmed branch. **HP+W** adds Wiener filtering before trimming. **Joined** concatenates the two. Each row identifies an actual run from the first benchmark (`benchmark_setups.py`), its variants (`benchmark_variants.py`), the combined grid (`benchmark_combined.py`) or the ensemble comparison (`benchmark_ensembles.py`).

- The original SVM settings are C = 1 and gamma = scale unless specified. In the combined grid, gamma multipliers act on the scale rule. The `static` multiplier applies to static MFCCs. The `prosody` multiplier applies to energy, pitch and timing. `balanced` means inverse-frequency class weights. The logistic regression suffix 1 enables them and 0 disables them.
- `no_` removes a group. `no_deltas` excludes both orders of MFCC derivatives. `kbest` uses ANOVA. The PCA suffix denotes the retained variance. Its feature count averages across folds. `power` denotes Yeo–Johnson, `quantile` maps to a normal distribution, and `unit_norm` uses L2 normalization after standardization.
- For voting, LR is balanced logistic regression with C = 0.03. LDA uses least-squares shrinkage of 0.01. Trees uses 200 extremely randomized trees. LinearSVM and RBF use C = 0.01 and 1 respectively with sigmoid calibration on four inner speaker folds. The ensemble averages probabilities with equal weights. LazyPredict's standalone calibrated classifier uses its own inner splits.
- The LazyPredict rows use mean imputation. The reference and other comparisons use median imputation. The two failed default CategoricalNB attempts have no accuracy and are excluded below. The binned versions have their own rows.

<details>
<summary>Five-fold ranks 1–35</summary>

| Rank | Input | Model | Setup | Features | Accuracy | Balanced | Macro F1 | SD |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Joined | SVC | prosody_x1.5 C=2 gamma=1*scale | 242 | 57.99 | 58.03 | 57.77 | 1.07 |
| 2 | Joined | SVC | prosody_x1.5 C=1.5 gamma=1*scale | 242 | 57.99 | 58.07 | 57.74 | 0.84 |
| 3 | Joined | SVC | prosody_x1.5 C=3 gamma=1*scale | 242 | 57.94 | 57.96 | 57.78 | 1.09 |
| 4 | Joined | SVC | static_x1.5 C=2 gamma=1*scale | 242 | 57.92 | 58.00 | 57.73 | 0.77 |
| 5 | Joined | SVC | static_x1.5 C=1.5 gamma=1*scale | 242 | 57.89 | 57.97 | 57.64 | 1.05 |
| 6 | Joined | SVC | prosody_x1.5 | 242 | 57.89 | 58.00 | 57.56 | 0.75 |
| 7 | Joined | SVC | static_x1.5 C=3 gamma=1*scale | 242 | 57.87 | 57.92 | 57.74 | 0.88 |
| 8 | Joined | SVC | power C=2 gamma=1*scale | 242 | 57.84 | 57.88 | 57.58 | 0.86 |
| 9 | Joined | SVC | standard C=1.5 gamma=1*scale | 242 | 57.78 | 57.85 | 57.52 | 0.88 |
| 10 | HP | Ensemble | LR + LDA + Trees + RBF | 121 | 57.76 | 57.88 | 57.33 | 1.13 |
| 11 | Joined | SVC | power C=1.5 gamma=1*scale | 242 | 57.75 | 57.83 | 57.45 | 0.84 |
| 12 | Joined | SVC | rbf_c=2_gamma=scale | 242 | 57.73 | 57.78 | 57.50 | 1.11 |
| 13 | Joined | SVC | static_x1.5 | 242 | 57.70 | 57.80 | 57.36 | 1.09 |
| 14 | Joined | SVC | standard | 242 | 57.67 | 57.79 | 57.32 | 0.92 |
| 15 | HP | Ensemble | LR + LDA + Trees + LinearSVM + RBF | 121 | 57.67 | 57.79 | 57.25 | 1.26 |
| 16 | Joined | SVC | power | 242 | 57.59 | 57.68 | 57.25 | 0.90 |
| 17 | HP | Ensemble | LR + Trees + LinearSVM + RBF | 121 | 57.59 | 57.71 | 57.06 | 1.29 |
| 18 | HP | Ensemble | LinearSVM + RBF | 121 | 57.58 | 57.68 | 57.07 | 0.89 |
| 19 | HP | Ensemble | LDA + Trees + LinearSVM + RBF | 121 | 57.58 | 57.70 | 57.12 | 1.19 |
| 20 | HP | Ensemble | LR + Trees + LinearSVM | 121 | 57.54 | 57.62 | 57.19 | 1.16 |
| 21 | Joined | SVC | balanced | 242 | 57.51 | 57.70 | 57.14 | 0.75 |
| 22 | Joined | SVC | unit_norm | 242 | 57.49 | 57.58 | 57.08 | 0.43 |
| 23 | HP | SVC | static_x1.5 | 121 | 57.48 | 57.61 | 57.01 | 0.69 |
| 24 | Joined | SVC | standard C=2 gamma=0.5*scale | 242 | 57.45 | 57.52 | 57.18 | 0.93 |
| 25 | HP | Ensemble | LDA + RBF | 121 | 57.44 | 57.54 | 57.01 | 1.10 |
| 26 | Joined | SVC | standard C=2 gamma=1.5*scale | 242 | 57.39 | 57.45 | 57.15 | 0.91 |
| 27 | HP | Ensemble | LDA + LinearSVM + RBF | 121 | 57.39 | 57.47 | 57.00 | 0.97 |
| 28 | HP | SVC | no_deltas | 69 | 57.39 | 57.50 | 56.98 | 0.94 |
| 29 | HP | Ensemble | LR + LinearSVM + RBF | 121 | 57.37 | 57.46 | 56.99 | 0.96 |
| 30 | HP | CalibratedClassifierCV | LazyPredict | 121 | 57.37 | 57.36 | 57.19 | 0.58 |
| 31 | Joined | SVC | standard C=3 gamma=1.5*scale | 242 | 57.34 | 57.39 | 57.13 | 0.87 |
| 32 | Joined | SVC | quantile | 242 | 57.34 | 57.45 | 56.92 | 0.89 |
| 33 | Joined | SVC | standard C=1 gamma=0.5*scale | 242 | 57.34 | 57.47 | 56.92 | 1.06 |
| 34 | HP | Ensemble | LR + LDA + Trees | 121 | 57.31 | 57.39 | 56.96 | 1.61 |
| 35 | HP | Ensemble | LDA + Trees + RBF | 121 | 57.30 | 57.43 | 56.78 | 1.20 |

</details>

<details>
<summary>Five-fold ranks 36–70</summary>

| Rank | Input | Model | Setup | Features | Accuracy | Balanced | Macro F1 | SD |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 36 | HP | SVC | kbest_100 | 100 | 57.29 | 57.40 | 56.90 | 0.83 |
| 37 | HP | Ensemble | LR + RBF | 121 | 57.26 | 57.39 | 56.79 | 0.98 |
| 38 | HP | Ensemble | LR + LDA + LinearSVM + RBF | 121 | 57.26 | 57.33 | 56.91 | 1.12 |
| 39 | HP | Ensemble | LR + Trees | 121 | 57.25 | 57.40 | 56.78 | 1.07 |
| 40 | HP | SVC | rbf_c=2_gamma=scale | 121 | 57.23 | 57.32 | 56.95 | 1.07 |
| 41 | Joined | SVC | standard C=1 gamma=1.5*scale | 242 | 57.22 | 57.32 | 56.82 | 0.86 |
| 42 | HP | Ensemble | LR + LDA + RBF | 121 | 57.22 | 57.31 | 56.82 | 1.01 |
| 43 | HP | Ensemble | Trees + LinearSVM | 121 | 57.20 | 57.33 | 56.66 | 1.05 |
| 44 | HP | Ensemble | LR + LDA + Trees + LinearSVM | 121 | 57.19 | 57.25 | 56.87 | 1.44 |
| 45 | HP | Ensemble | Trees + LinearSVM + RBF | 121 | 57.17 | 57.31 | 56.48 | 1.08 |
| 46 | HP | SVC | rbf_c=5_gamma=0.003 | 121 | 57.17 | 57.26 | 56.97 | 1.09 |
| 47 | HP | LinearSVC | LazyPredict | 121 | 57.13 | 57.13 | 56.85 | 0.54 |
| 48 | Joined | SVC | power C=3 gamma=1*scale | 242 | 57.12 | 57.13 | 56.90 | 0.99 |
| 49 | HP | SVC | unit_norm | 121 | 57.12 | 57.21 | 56.58 | 0.50 |
| 50 | Joined | LogisticRegression | lr_c=0.03_balanced=1 | 242 | 57.09 | 57.19 | 56.90 | 0.76 |
| 51 | HP | Ensemble | LR + Trees + RBF | 121 | 57.07 | 57.22 | 56.44 | 1.18 |
| 52 | Joined | LinearDiscriminantAnalysis | shrinkage=auto | 242 | 57.07 | 57.16 | 56.92 | 1.10 |
| 53 | HP | SVC | prosody_x2 | 121 | 57.05 | 57.17 | 56.60 | 0.34 |
| 54 | Joined | LinearDiscriminantAnalysis | shrinkage=0.01 | 242 | 57.04 | 57.13 | 56.90 | 1.05 |
| 55 | Joined | LogisticRegression | lr_c=0.01_balanced=0 | 242 | 57.04 | 57.06 | 56.78 | 1.14 |
| 56 | HP | Ensemble | LDA + Trees + LinearSVM | 121 | 57.04 | 57.12 | 56.71 | 1.45 |
| 57 | Joined | LogisticRegression | lr_c=0.1_balanced=0 | 242 | 57.03 | 57.01 | 56.90 | 1.01 |
| 58 | HP | SVC | prosody_x1.5 | 121 | 57.03 | 57.16 | 56.62 | 0.79 |
| 59 | Joined | SVC | standard C=10 gamma=1*scale | 242 | 57.01 | 56.99 | 56.90 | 0.79 |
| 60 | Joined | LogisticRegression | lr_c=0.1_balanced=1 | 242 | 56.99 | 57.05 | 56.85 | 1.02 |
| 61 | Joined | SVC | standard C=3 gamma=0.5*scale | 242 | 56.99 | 57.02 | 56.81 | 0.62 |
| 62 | Joined | SVC | standard C=3 gamma=1*scale | 242 | 56.97 | 56.98 | 56.76 | 0.93 |
| 63 | HP | Ensemble | LR + LDA + LinearSVM | 121 | 56.96 | 56.99 | 56.75 | 1.08 |
| 64 | Joined | LogisticRegression | lr_c=0.01_balanced=1 | 242 | 56.96 | 57.07 | 56.68 | 1.03 |
| 65 | HP | LogisticRegression | lr_c=0.3_balanced=1 | 121 | 56.96 | 57.04 | 56.80 | 1.22 |
| 66 | HP | Ensemble | LDA + Trees | 121 | 56.96 | 57.08 | 56.52 | 1.45 |
| 67 | HP | SVC | rbf_c=1_gamma=0.005 | 121 | 56.92 | 57.05 | 56.42 | 0.80 |
| 68 | HP | SVC | rbf_c=2_gamma=0.003 | 121 | 56.92 | 57.01 | 56.54 | 0.99 |
| 69 | HP | SVC | reference | 121 | 56.90 | 57.02 | 56.44 | 0.83 |
| 70 | HP | SVC | kbest_80 | 80 | 56.89 | 56.99 | 56.46 | 0.93 |

</details>

<details>
<summary>Five-fold ranks 71–105</summary>

| Rank | Input | Model | Setup | Features | Accuracy | Balanced | Macro F1 | SD |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 71 | Joined | SVC | prosody_x1.5 C=0.5 gamma=1*scale | 242 | 56.88 | 57.06 | 56.29 | 0.85 |
| 72 | HP | Ensemble | LR + LDA | 121 | 56.84 | 56.89 | 56.63 | 1.34 |
| 73 | HP | Ensemble | LR + LinearSVM | 121 | 56.78 | 56.82 | 56.57 | 0.83 |
| 74 | HP | SVC | LazyPredict | 121 | 56.78 | 56.89 | 56.31 | 0.92 |
| 75 | Joined | LinearDiscriminantAnalysis | shrinkage=0.1 | 242 | 56.78 | 56.89 | 56.54 | 1.18 |
| 76 | Joined | SVC | standard C=5 gamma=0.5*scale | 242 | 56.77 | 56.75 | 56.60 | 0.48 |
| 77 | HP | LinearSVM | LinearSVM | 121 | 56.75 | 56.74 | 56.57 | 0.88 |
| 78 | Joined | LogisticRegression | lr_c=0.03_balanced=0 | 242 | 56.74 | 56.74 | 56.55 | 0.93 |
| 79 | Joined | SVC | static_x1.5 C=0.5 gamma=1*scale | 242 | 56.69 | 56.86 | 56.11 | 0.98 |
| 80 | HP | SVC | no_timing | 116 | 56.69 | 56.81 | 56.17 | 0.45 |
| 81 | HP | LogisticRegression | lr_c=0.3_balanced=0 | 121 | 56.67 | 56.66 | 56.50 | 1.20 |
| 82 | HP | LogisticRegression | lr_c=0.1_balanced=1 | 121 | 56.66 | 56.75 | 56.50 | 1.11 |
| 83 | Joined | LogisticRegression | lr_c=0.3_balanced=0 | 242 | 56.66 | 56.62 | 56.54 | 0.98 |
| 84 | Joined | LogisticRegression | lr_c=0.003_balanced=0 | 242 | 56.63 | 56.65 | 56.23 | 1.08 |
| 85 | HP | LogisticRegression | LazyPredict | 121 | 56.60 | 56.58 | 56.41 | 0.90 |
| 86 | Joined | SVC | standard C=5 gamma=1*scale | 242 | 56.60 | 56.61 | 56.46 | 0.99 |
| 87 | Joined | LogisticRegression | lr_c=0.003_balanced=1 | 242 | 56.59 | 56.75 | 56.18 | 0.93 |
| 88 | HP | Ensemble | LDA + LinearSVM | 121 | 56.57 | 56.61 | 56.37 | 0.89 |
| 89 | HP | LGBMClassifier | LazyPredict | 121 | 56.56 | 56.58 | 56.17 | 1.35 |
| 90 | HP | LogisticRegression | lr_c=0.1_balanced=0 | 121 | 56.54 | 56.52 | 56.36 | 1.18 |
| 91 | HP | SVC | pca_0.99 | 89.6 | 56.53 | 56.64 | 56.06 | 0.68 |
| 92 | Joined | LogisticRegression | lr_c=0.3_balanced=1 | 242 | 56.46 | 56.49 | 56.35 | 0.81 |
| 93 | HP+W | SVC | unit_norm | 121 | 56.45 | 56.59 | 56.09 | 0.49 |
| 94 | HP | SVC | balanced | 121 | 56.44 | 56.63 | 55.93 | 0.90 |
| 95 | HP | SVC | power | 121 | 56.42 | 56.50 | 55.98 | 1.01 |
| 96 | HP | LogisticRegression | lr_c=0.03_balanced=1 | 121 | 56.41 | 56.48 | 56.21 | 1.06 |
| 97 | HP+W | SVC | static_x1.5 | 121 | 56.41 | 56.51 | 56.07 | 1.20 |
| 98 | Joined | SVC | rbf_c=0.5_gamma=scale | 242 | 56.40 | 56.58 | 55.78 | 0.97 |
| 99 | HP | SVC | rbf_c=1_gamma=0.003 | 121 | 56.39 | 56.54 | 55.81 | 0.77 |
| 100 | HP | LogisticRegression | lr_c=0.01_balanced=0 | 121 | 56.39 | 56.35 | 56.08 | 0.58 |
| 101 | HP | SVC | no_energy | 116 | 56.37 | 56.50 | 55.83 | 0.85 |
| 102 | HP | SVC | quantile | 121 | 56.36 | 56.45 | 55.87 | 1.14 |
| 103 | HP | LogisticRegression | lr_c=0.03_balanced=0 | 121 | 56.32 | 56.27 | 56.08 | 0.87 |
| 104 | HP+W | SVC | quantile | 121 | 56.30 | 56.38 | 55.95 | 0.61 |
| 105 | HP | LogisticRegression | lr_c=0.01_balanced=1 | 121 | 56.29 | 56.38 | 56.00 | 0.68 |

</details>

<details>
<summary>Five-fold ranks 106–140</summary>

| Rank | Input | Model | Setup | Features | Accuracy | Balanced | Macro F1 | SD |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 106 | Joined | SVC | power C=0.5 gamma=1*scale | 242 | 56.27 | 56.44 | 55.70 | 1.17 |
| 107 | HP+W | SVC | power | 121 | 56.25 | 56.35 | 55.88 | 0.62 |
| 108 | HP | SVC | rbf_c=1_gamma=0.012 | 121 | 56.21 | 56.34 | 55.54 | 0.60 |
| 109 | HP | SVC | rbf_c=3_gamma=0.001 | 121 | 56.11 | 56.21 | 55.60 | 0.77 |
| 110 | HP | RBF | RBF | 121 | 56.06 | 56.20 | 55.33 | 0.74 |
| 111 | HP+W | SVC | LazyPredict | 121 | 56.04 | 56.16 | 55.66 | 0.84 |
| 112 | HP+W | SVC | reference | 121 | 56.03 | 56.14 | 55.64 | 0.84 |
| 113 | HP+W | SVC | rbf_c=5_gamma=0.003 | 121 | 55.99 | 55.99 | 55.69 | 0.87 |
| 114 | HP | LinearDiscriminantAnalysis | shrinkage=0.01 | 121 | 55.96 | 55.99 | 55.72 | 1.07 |
| 115 | HP | SVC | robust | 121 | 55.96 | 56.08 | 55.38 | 0.87 |
| 116 | HP | LinearDiscriminantAnalysis | LazyPredict | 121 | 55.94 | 55.98 | 55.71 | 1.35 |
| 117 | HP+W | SVC | prosody_x1.5 | 121 | 55.92 | 56.03 | 55.60 | 1.00 |
| 118 | HP | RidgeClassifierCV | LazyPredict | 121 | 55.89 | 55.76 | 55.47 | 1.14 |
| 119 | HP+W | SVC | rbf_c=2_gamma=scale | 121 | 55.85 | 55.88 | 55.57 | 0.90 |
| 120 | HP+W | SVC | rbf_c=1_gamma=0.012 | 121 | 55.82 | 55.91 | 55.49 | 0.78 |
| 121 | HP+W | SVC | balanced | 121 | 55.80 | 56.01 | 55.42 | 0.74 |
| 122 | HP | LinearDiscriminantAnalysis | shrinkage=auto | 121 | 55.79 | 55.81 | 55.53 | 1.18 |
| 123 | HP | XGBClassifier | LazyPredict | 121 | 55.65 | 55.69 | 55.18 | 0.89 |
| 124 | HP+W | NuSVC | LazyPredict | 121 | 55.64 | 55.72 | 55.19 | 0.71 |
| 125 | HP | RidgeClassifier | LazyPredict | 121 | 55.64 | 55.51 | 55.22 | 0.99 |
| 126 | HP | Ensemble | Trees + RBF | 121 | 55.64 | 55.82 | 54.71 | 0.98 |
| 127 | HP+W | SVC | rbf_c=2_gamma=0.003 | 121 | 55.64 | 55.70 | 55.22 | 1.07 |
| 128 | HP+W | SVC | rbf_c=1_gamma=0.005 | 121 | 55.57 | 55.68 | 55.14 | 0.93 |
| 129 | HP+W | SVC | rbf_c=1_gamma=0.003 | 121 | 55.55 | 55.70 | 55.07 | 1.08 |
| 130 | HP | LinearDiscriminantAnalysis | shrinkage=0.1 | 121 | 55.43 | 55.47 | 55.10 | 1.26 |
| 131 | HP+W | LogisticRegression | lr_c=0.03_balanced=1 | 121 | 55.38 | 55.49 | 55.08 | 0.44 |
| 132 | Joined | SVC | standard C=0.5 gamma=1.5*scale | 242 | 55.34 | 55.52 | 54.45 | 1.65 |
| 133 | HP+W | LogisticRegression | lr_c=0.1_balanced=1 | 121 | 55.33 | 55.44 | 55.05 | 0.60 |
| 134 | HP | SVC | kbest_60 | 60 | 55.31 | 55.42 | 54.85 | 1.39 |
| 135 | HP+W | LogisticRegression | lr_c=0.3_balanced=1 | 121 | 55.28 | 55.38 | 55.02 | 0.69 |
| 136 | HP | SVC | no_spec | 95 | 55.27 | 55.41 | 54.73 | 0.95 |
| 137 | HP+W | LinearSVC | LazyPredict | 121 | 55.23 | 55.28 | 54.74 | 1.28 |
| 138 | HP+W | CalibratedClassifierCV | LazyPredict | 121 | 55.22 | 55.28 | 54.80 | 1.32 |
| 139 | HP | SVC | pca_0.95 | 64 | 55.16 | 55.28 | 54.62 | 0.73 |
| 140 | HP+W | LogisticRegression | lr_c=0.3_balanced=0 | 121 | 55.12 | 55.10 | 54.85 | 0.70 |

</details>

<details>
<summary>Five-fold ranks 141–175</summary>

| Rank | Input | Model | Setup | Features | Accuracy | Balanced | Macro F1 | SD |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 141 | HP+W | LogisticRegression | LazyPredict | 121 | 55.11 | 55.10 | 54.83 | 0.73 |
| 142 | HP | SVC | no_pitch | 114 | 55.10 | 55.20 | 54.54 | 0.44 |
| 143 | HP+W | LogisticRegression | lr_c=0.03_balanced=0 | 121 | 55.06 | 55.07 | 54.75 | 0.43 |
| 144 | HP+W | LogisticRegression | lr_c=0.1_balanced=0 | 121 | 55.02 | 55.00 | 54.69 | 0.45 |
| 145 | HP | LogisticRegression | lr_c=0.003_balanced=1 | 121 | 54.99 | 55.12 | 54.37 | 1.26 |
| 146 | HP | SVC | rbf_c=0.5_gamma=scale | 121 | 54.96 | 55.16 | 54.00 | 1.12 |
| 147 | HP+W | LGBMClassifier | LazyPredict | 121 | 54.95 | 54.98 | 54.63 | 1.02 |
| 148 | HP+W | LogisticRegression | lr_c=0.01_balanced=0 | 121 | 54.88 | 54.90 | 54.52 | 0.43 |
| 149 | HP | LogisticRegression | lr_c=0.003_balanced=0 | 121 | 54.74 | 54.68 | 54.14 | 1.06 |
| 150 | HP+W | LogisticRegression | lr_c=0.01_balanced=1 | 121 | 54.72 | 54.86 | 54.36 | 0.26 |
| 151 | HP+W | SVC | rbf_c=3_gamma=0.001 | 121 | 54.71 | 54.81 | 54.21 | 0.89 |
| 152 | HP+W | XGBClassifier | LazyPredict | 121 | 54.67 | 54.79 | 54.32 | 0.91 |
| 153 | HP+W | LinearDiscriminantAnalysis | shrinkage=0.01 | 121 | 54.65 | 54.76 | 54.33 | 1.34 |
| 154 | HP+W | SVC | rbf_c=0.5_gamma=scale | 121 | 54.51 | 54.66 | 53.92 | 1.05 |
| 155 | HP+W | LinearDiscriminantAnalysis | LazyPredict | 121 | 54.46 | 54.55 | 54.16 | 1.58 |
| 156 | HP | NuSVC | LazyPredict | 121 | 54.19 | 54.35 | 53.34 | 1.34 |
| 157 | HP+W | LogisticRegression | lr_c=0.003_balanced=1 | 121 | 54.17 | 54.34 | 53.59 | 0.51 |
| 158 | HP+W | LinearDiscriminantAnalysis | shrinkage=auto | 121 | 54.10 | 54.18 | 53.74 | 1.39 |
| 159 | HP+W | LogisticRegression | lr_c=0.003_balanced=0 | 121 | 54.09 | 54.10 | 53.50 | 0.18 |
| 160 | HP+W | RidgeClassifier | LazyPredict | 121 | 54.01 | 53.98 | 53.35 | 0.96 |
| 161 | HP+W | RidgeClassifierCV | LazyPredict | 121 | 54.01 | 53.98 | 53.32 | 0.70 |
| 162 | HP | SVC | pca_0.9 | 49.6 | 53.84 | 53.95 | 53.22 | 0.62 |
| 163 | HP+W | LinearDiscriminantAnalysis | shrinkage=0.1 | 121 | 53.80 | 53.89 | 53.32 | 1.15 |
| 164 | HP | SVC | no_mfcc | 43 | 52.89 | 53.06 | 52.19 | 1.15 |
| 165 | HP | RandomForestClassifier | LazyPredict | 121 | 52.82 | 52.99 | 51.64 | 1.08 |
| 166 | HP | Trees | Trees | 121 | 52.58 | 52.80 | 51.14 | 1.02 |
| 167 | HP | SVC | kbest_40 | 40 | 52.22 | 52.32 | 51.54 | 1.01 |
| 168 | HP | SVC | mfcc | 78 | 51.51 | 51.58 | 50.63 | 1.28 |
| 169 | HP+W | RandomForestClassifier | LazyPredict | 121 | 51.41 | 51.59 | 50.17 | 0.91 |
| 170 | HP | ExtraTreesClassifier | LazyPredict | 121 | 50.92 | 51.13 | 49.34 | 1.47 |
| 171 | HP+W | ExtraTreesClassifier | LazyPredict | 121 | 50.17 | 50.31 | 48.58 | 0.91 |
| 172 | HP | SGDClassifier | LazyPredict | 121 | 50.03 | 49.96 | 49.33 | 1.88 |
| 173 | HP | SVC | kbest_20 | 20 | 49.32 | 49.41 | 48.01 | 1.11 |
| 174 | HP+W | SGDClassifier | LazyPredict | 121 | 47.66 | 47.52 | 47.35 | 1.39 |
| 175 | HP | SVC | prosody | 17 | 47.22 | 47.45 | 45.76 | 1.41 |

</details>

<details>
<summary>Five-fold ranks 176–209</summary>

| Rank | Input | Model | Setup | Features | Accuracy | Balanced | Macro F1 | SD |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 176 | HP | Perceptron | LazyPredict | 121 | 46.98 | 46.85 | 46.26 | 1.81 |
| 177 | HP | PassiveAggressiveClassifier | LazyPredict | 121 | 46.45 | 46.42 | 45.80 | 2.22 |
| 178 | HP | BaggingClassifier | LazyPredict | 121 | 46.18 | 46.10 | 45.60 | 0.37 |
| 179 | HP | SVC | spec | 26 | 46.05 | 46.10 | 44.94 | 0.73 |
| 180 | HP | QuadraticDiscriminantAnalysis | LazyPredict | 121 | 45.81 | 45.97 | 43.72 | 1.55 |
| 181 | HP+W | QuadraticDiscriminantAnalysis | LazyPredict | 121 | 45.63 | 45.40 | 43.53 | 1.18 |
| 182 | HP | AdaBoostClassifier | LazyPredict | 121 | 45.22 | 45.20 | 43.80 | 2.22 |
| 183 | HP+W | BaggingClassifier | LazyPredict | 121 | 44.98 | 44.90 | 44.46 | 1.13 |
| 184 | HP+W | Perceptron | LazyPredict | 121 | 44.94 | 44.62 | 44.04 | 1.84 |
| 185 | HP+W | AdaBoostClassifier | LazyPredict | 121 | 44.75 | 44.87 | 43.73 | 1.05 |
| 186 | HP | KNeighborsClassifier | LazyPredict | 121 | 44.40 | 44.50 | 42.96 | 1.72 |
| 187 | HP | CategoricalNB | 10_quantile_bins | 121 | 43.80 | 44.24 | 38.82 | 1.43 |
| 188 | HP+W | CategoricalNB | 10_quantile_bins | 121 | 43.44 | 43.66 | 39.57 | 1.53 |
| 189 | HP+W | PassiveAggressiveClassifier | LazyPredict | 121 | 43.12 | 43.12 | 42.38 | 1.42 |
| 190 | HP+W | NearestCentroid | LazyPredict | 121 | 43.07 | 43.41 | 39.97 | 1.35 |
| 191 | HP | NearestCentroid | LazyPredict | 121 | 42.71 | 42.76 | 39.61 | 1.17 |
| 192 | HP+W | GaussianNB | LazyPredict | 121 | 42.22 | 42.34 | 37.61 | 1.79 |
| 193 | HP | BernoulliNB | LazyPredict | 121 | 41.51 | 41.36 | 37.30 | 1.46 |
| 194 | HP+W | KNeighborsClassifier | LazyPredict | 121 | 41.32 | 41.32 | 39.25 | 0.16 |
| 195 | HP+W | BernoulliNB | LazyPredict | 121 | 40.84 | 40.93 | 37.07 | 1.74 |
| 196 | HP | GaussianNB | LazyPredict | 121 | 40.69 | 41.09 | 35.38 | 2.11 |
| 197 | HP | SVC | energy | 5 | 39.35 | 39.74 | 33.73 | 1.50 |
| 198 | HP | DecisionTreeClassifier | LazyPredict | 121 | 37.64 | 37.53 | 37.39 | 1.88 |
| 199 | HP | SVC | pitch | 7 | 35.94 | 36.03 | 34.67 | 0.87 |
| 200 | HP+W | DecisionTreeClassifier | LazyPredict | 121 | 35.63 | 35.50 | 35.47 | 1.59 |
| 201 | HP | SVC | timing | 5 | 34.92 | 35.22 | 31.25 | 2.33 |
| 202 | HP | ExtraTreeClassifier | LazyPredict | 121 | 33.13 | 33.06 | 33.06 | 0.97 |
| 203 | HP+W | ExtraTreeClassifier | LazyPredict | 121 | 31.24 | 31.17 | 31.14 | 1.21 |
| 204 | HP | LabelPropagation | LazyPredict | 121 | 25.33 | 25.00 | 18.55 | 1.03 |
| 205 | HP | LabelSpreading | LazyPredict | 121 | 25.33 | 25.00 | 18.55 | 1.03 |
| 206 | HP+W | LabelPropagation | LazyPredict | 121 | 18.45 | 18.03 | 7.58 | 0.37 |
| 207 | HP+W | LabelSpreading | LazyPredict | 121 | 18.45 | 18.03 | 7.58 | 0.37 |
| 208 | HP | DummyClassifier | LazyPredict | 121 | 17.08 | 16.67 | 4.86 | 0.01 |
| 209 | HP+W | DummyClassifier | LazyPredict | 121 | 17.08 | 16.67 | 4.86 | 0.01 |

</details>

### C. All 448 single-fold screening runs

These tables use validation fold 0 only. Each block contains 28 classifiers for one of the 16 inputs. The first two in each block advanced to five-fold testing. The separate weighted SVM grid entered directly. The following settings were constant across the 16 inputs. Unlisted parameters used library defaults with seed 42 where supported.

<details>
<summary>Configured estimators and settings</summary>

| Classifier | Screening parameters |
| --- | --- |
| AdaBoostClassifier | {'n_estimators': 12} |
| BaggingClassifier | {'n_estimators': 6, 'max_features': 0.3} |
| BernoulliNB | default |
| CalibratedClassifierCV | {'estimator': LinearSVC(C=0.01, dual=False, random_state=42), 'cv': 3, 'n_jobs': 1} |
| CategoricalNB | 10 quantile bins fitted to training data |
| DecisionTreeClassifier | default |
| DummyClassifier | default |
| ExtraTreeClassifier | default |
| ExtraTreesClassifier | {'n_estimators': 50, 'n_jobs': 1} |
| GaussianNB | default |
| KNeighborsClassifier | default |
| LGBMClassifier | {'n_estimators': 35, 'num_leaves': 12, 'colsample_bytree': 0.35, 'n_jobs': 1, 'verbosity': -1} |
| LabelPropagation | default |
| LabelSpreading | default |
| LinearDiscriminantAnalysis | default |
| LinearSVC | {'C': 0.01, 'dual': False, 'max_iter': 3000} |
| LogisticRegression | {'C': 0.03, 'max_iter': 1000} |
| NearestCentroid | default |
| NuSVC | default |
| PassiveAggressiveClassifier | default |
| Perceptron | default |
| QuadraticDiscriminantAnalysis | default |
| RandomForestClassifier | {'n_estimators': 40, 'n_jobs': 1} |
| RidgeClassifier | default |
| RidgeClassifierCV | default |
| SGDClassifier | {'max_iter': 300, 'tol': 0.001} |
| SVC | default |
| XGBClassifier | {'n_estimators': 35, 'max_depth': 3, 'colsample_bytree': 0.35, 'n_jobs': 1, 'tree_method': 'hist'} |

</details>

<details>
<summary>No segments · no OpenSMILE · 242 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 100 | SVC | 57.79 | 58.03 | 57.61 |
| 2 | 111 | LinearDiscriminantAnalysis | 57.44 | 57.82 | 57.68 |
| 3 | 123 | RidgeClassifier | 57.36 | 57.54 | 57.50 |
| 4 | 133 | RidgeClassifierCV | 57.18 | 57.36 | 57.26 |
| 5 | 145 | LinearSVC | 56.39 | 56.59 | 56.50 |
| 6 | 148 | CalibratedClassifierCV | 56.30 | 56.53 | 56.54 |
| 7 | 149 | LGBMClassifier | 56.22 | 56.48 | 55.66 |
| 8 | 156 | XGBClassifier | 55.95 | 56.11 | 55.54 |
| 9 | 159 | LogisticRegression | 55.78 | 55.98 | 55.98 |
| 10 | 160 | NuSVC | 55.60 | 55.86 | 55.23 |
| 11 | 197 | Perceptron | 52.10 | 52.53 | 51.53 |
| 12 | 211 | ExtraTreesClassifier | 51.49 | 51.60 | 50.53 |
| 13 | 223 | PassiveAggressiveClassifier | 50.79 | 51.18 | 51.06 |
| 14 | 228 | RandomForestClassifier | 50.44 | 50.72 | 49.49 |
| 15 | 230 | SGDClassifier | 50.35 | 50.36 | 50.18 |
| 16 | 256 | KNeighborsClassifier | 44.66 | 44.69 | 43.52 |
| 17 | 260 | QuadraticDiscriminantAnalysis | 44.22 | 44.12 | 42.70 |
| 18 | 261 | CategoricalNB | 44.05 | 44.45 | 40.38 |
| 19 | 270 | NearestCentroid | 43.70 | 44.00 | 41.30 |
| 20 | 300 | GaussianNB | 42.47 | 42.80 | 38.63 |
| 21 | 321 | BaggingClassifier | 41.33 | 41.14 | 41.13 |
| 22 | 352 | BernoulliNB | 39.23 | 39.29 | 35.82 |
| 23 | 364 | DecisionTreeClassifier | 38.62 | 38.58 | 38.77 |
| 24 | 380 | AdaBoostClassifier | 37.30 | 37.07 | 35.62 |
| 25 | 393 | ExtraTreeClassifier | 33.27 | 33.20 | 33.13 |
| 26 | 401 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 402 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 403 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>No segments · eGeMAPS · 330 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 55 | LinearSVC | 58.67 | 58.93 | 58.77 |
| 2 | 70 | RidgeClassifierCV | 58.41 | 58.67 | 58.60 |
| 3 | 90 | SVC | 58.06 | 58.31 | 58.12 |
| 4 | 94 | RidgeClassifier | 57.97 | 58.19 | 58.19 |
| 5 | 96 | LinearDiscriminantAnalysis | 57.79 | 58.13 | 58.07 |
| 6 | 127 | CalibratedClassifierCV | 57.27 | 57.52 | 57.49 |
| 7 | 136 | LogisticRegression | 57.09 | 57.27 | 57.36 |
| 8 | 141 | LGBMClassifier | 56.57 | 56.85 | 56.21 |
| 9 | 146 | NuSVC | 56.30 | 56.59 | 56.16 |
| 10 | 155 | XGBClassifier | 56.04 | 56.28 | 55.80 |
| 11 | 165 | SGDClassifier | 54.55 | 54.72 | 54.70 |
| 12 | 195 | Perceptron | 52.19 | 52.30 | 52.20 |
| 13 | 205 | RandomForestClassifier | 51.58 | 51.79 | 50.73 |
| 14 | 220 | ExtraTreesClassifier | 51.14 | 51.35 | 50.11 |
| 15 | 239 | PassiveAggressiveClassifier | 48.86 | 49.13 | 48.97 |
| 16 | 253 | KNeighborsClassifier | 45.53 | 45.65 | 44.74 |
| 17 | 276 | CategoricalNB | 43.35 | 43.73 | 39.57 |
| 18 | 277 | NearestCentroid | 43.35 | 43.60 | 41.21 |
| 19 | 289 | BaggingClassifier | 42.82 | 42.68 | 42.64 |
| 20 | 316 | GaussianNB | 41.59 | 42.03 | 37.38 |
| 21 | 320 | QuadraticDiscriminantAnalysis | 41.51 | 41.30 | 39.57 |
| 22 | 341 | BernoulliNB | 40.63 | 40.78 | 36.94 |
| 23 | 342 | AdaBoostClassifier | 40.28 | 39.99 | 38.14 |
| 24 | 376 | DecisionTreeClassifier | 37.65 | 37.70 | 37.90 |
| 25 | 385 | ExtraTreeClassifier | 34.94 | 34.83 | 34.97 |
| 26 | 404 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 405 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 406 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>No segments · ComParE · 370 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 32 | LinearSVC | 59.11 | 59.37 | 59.27 |
| 2 | 57 | LogisticRegression | 58.67 | 58.87 | 58.90 |
| 3 | 71 | SVC | 58.41 | 58.67 | 58.18 |
| 4 | 74 | CalibratedClassifierCV | 58.32 | 58.60 | 58.59 |
| 5 | 77 | RidgeClassifierCV | 58.23 | 58.51 | 58.42 |
| 6 | 87 | XGBClassifier | 58.06 | 58.36 | 57.72 |
| 7 | 93 | RidgeClassifier | 57.97 | 58.27 | 58.22 |
| 8 | 119 | LinearDiscriminantAnalysis | 57.36 | 57.80 | 57.59 |
| 9 | 126 | LGBMClassifier | 57.27 | 57.53 | 56.68 |
| 10 | 151 | NuSVC | 56.13 | 56.45 | 55.59 |
| 11 | 196 | SGDClassifier | 52.19 | 52.19 | 52.44 |
| 12 | 214 | PassiveAggressiveClassifier | 51.31 | 51.70 | 51.42 |
| 13 | 227 | RandomForestClassifier | 50.53 | 50.71 | 49.59 |
| 14 | 232 | ExtraTreesClassifier | 50.09 | 50.29 | 48.66 |
| 15 | 237 | Perceptron | 49.12 | 48.94 | 48.44 |
| 16 | 255 | KNeighborsClassifier | 44.66 | 44.75 | 43.59 |
| 17 | 268 | AdaBoostClassifier | 43.78 | 44.33 | 39.92 |
| 18 | 290 | QuadraticDiscriminantAnalysis | 42.82 | 42.48 | 39.99 |
| 19 | 303 | NearestCentroid | 42.38 | 42.83 | 39.90 |
| 20 | 328 | BaggingClassifier | 40.98 | 40.96 | 41.00 |
| 21 | 339 | CategoricalNB | 40.63 | 41.28 | 33.49 |
| 22 | 351 | DecisionTreeClassifier | 39.32 | 39.28 | 39.53 |
| 23 | 356 | BernoulliNB | 39.05 | 39.32 | 32.92 |
| 24 | 375 | GaussianNB | 37.92 | 38.31 | 33.33 |
| 25 | 386 | ExtraTreeClassifier | 34.94 | 34.82 | 34.97 |
| 26 | 407 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 408 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 409 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>No segments · both OpenSMILE sets · 458 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 4 | LinearSVC | 60.33 | 60.61 | 60.60 |
| 2 | 28 | CalibratedClassifierCV | 59.19 | 59.43 | 59.41 |
| 3 | 51 | SVC | 58.76 | 59.03 | 58.70 |
| 4 | 66 | LogisticRegression | 58.49 | 58.66 | 58.82 |
| 5 | 80 | XGBClassifier | 58.14 | 58.44 | 57.68 |
| 6 | 84 | LinearDiscriminantAnalysis | 58.06 | 58.44 | 58.27 |
| 7 | 86 | RidgeClassifierCV | 58.06 | 58.37 | 58.26 |
| 8 | 92 | RidgeClassifier | 57.97 | 58.30 | 58.19 |
| 9 | 152 | LGBMClassifier | 56.13 | 56.42 | 55.65 |
| 10 | 157 | NuSVC | 55.78 | 56.09 | 55.27 |
| 11 | 161 | Perceptron | 55.60 | 55.42 | 55.29 |
| 12 | 183 | SGDClassifier | 53.24 | 53.36 | 53.69 |
| 13 | 208 | ExtraTreesClassifier | 51.49 | 51.80 | 50.27 |
| 14 | 215 | RandomForestClassifier | 51.31 | 51.53 | 50.60 |
| 15 | 222 | PassiveAggressiveClassifier | 51.05 | 51.19 | 51.56 |
| 16 | 252 | KNeighborsClassifier | 45.53 | 45.73 | 44.46 |
| 17 | 263 | BaggingClassifier | 44.05 | 43.91 | 43.89 |
| 18 | 283 | AdaBoostClassifier | 43.08 | 43.33 | 40.85 |
| 19 | 304 | NearestCentroid | 42.29 | 42.70 | 39.99 |
| 20 | 327 | QuadraticDiscriminantAnalysis | 41.07 | 40.42 | 37.58 |
| 21 | 334 | CategoricalNB | 40.81 | 41.42 | 33.83 |
| 22 | 350 | BernoulliNB | 39.40 | 39.69 | 33.74 |
| 23 | 367 | DecisionTreeClassifier | 38.53 | 38.42 | 38.62 |
| 24 | 369 | GaussianNB | 38.44 | 38.84 | 33.94 |
| 25 | 390 | ExtraTreeClassifier | 34.06 | 33.89 | 33.83 |
| 26 | 410 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 411 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 412 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>Two segments · no OpenSMILE · 314 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 44 | CalibratedClassifierCV | 58.84 | 59.16 | 59.09 |
| 2 | 46 | SVC | 58.84 | 59.11 | 58.71 |
| 3 | 78 | LinearSVC | 58.23 | 58.51 | 58.32 |
| 4 | 81 | LogisticRegression | 58.14 | 58.31 | 58.44 |
| 5 | 101 | LinearDiscriminantAnalysis | 57.71 | 58.10 | 57.89 |
| 6 | 103 | RidgeClassifierCV | 57.71 | 57.97 | 57.87 |
| 7 | 117 | RidgeClassifier | 57.44 | 57.69 | 57.58 |
| 8 | 135 | NuSVC | 57.09 | 57.39 | 56.85 |
| 9 | 137 | LGBMClassifier | 57.09 | 57.22 | 56.93 |
| 10 | 142 | XGBClassifier | 56.57 | 56.76 | 56.36 |
| 11 | 182 | PassiveAggressiveClassifier | 53.24 | 53.60 | 53.66 |
| 12 | 186 | SGDClassifier | 52.71 | 52.91 | 53.10 |
| 13 | 200 | RandomForestClassifier | 51.84 | 52.06 | 51.33 |
| 14 | 229 | ExtraTreesClassifier | 50.44 | 50.61 | 49.25 |
| 15 | 231 | Perceptron | 50.18 | 50.36 | 50.55 |
| 16 | 247 | KNeighborsClassifier | 46.41 | 46.56 | 45.24 |
| 17 | 257 | QuadraticDiscriminantAnalysis | 44.31 | 43.91 | 42.96 |
| 18 | 259 | CategoricalNB | 44.22 | 44.58 | 40.85 |
| 19 | 273 | NearestCentroid | 43.61 | 43.87 | 41.59 |
| 20 | 298 | GaussianNB | 42.56 | 42.86 | 38.63 |
| 21 | 308 | AdaBoostClassifier | 42.03 | 42.30 | 39.55 |
| 22 | 333 | BaggingClassifier | 40.89 | 40.76 | 40.67 |
| 23 | 336 | BernoulliNB | 40.81 | 40.96 | 37.76 |
| 24 | 378 | DecisionTreeClassifier | 37.30 | 37.21 | 37.42 |
| 25 | 400 | ExtraTreeClassifier | 30.82 | 30.77 | 30.88 |
| 26 | 413 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 414 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 415 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>Two segments · eGeMAPS · 402 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 50 | LinearSVC | 58.76 | 59.04 | 59.01 |
| 2 | 79 | SVC | 58.23 | 58.51 | 58.32 |
| 3 | 85 | LGBMClassifier | 58.06 | 58.39 | 57.74 |
| 4 | 98 | CalibratedClassifierCV | 57.79 | 58.07 | 58.09 |
| 5 | 110 | LogisticRegression | 57.53 | 57.70 | 57.83 |
| 6 | 118 | RidgeClassifierCV | 57.44 | 57.67 | 57.76 |
| 7 | 128 | RidgeClassifier | 57.27 | 57.50 | 57.50 |
| 8 | 131 | LinearDiscriminantAnalysis | 57.18 | 57.47 | 57.47 |
| 9 | 153 | NuSVC | 56.13 | 56.41 | 55.96 |
| 10 | 154 | XGBClassifier | 56.04 | 56.31 | 55.87 |
| 11 | 172 | PassiveAggressiveClassifier | 53.85 | 54.03 | 54.15 |
| 12 | 178 | Perceptron | 53.42 | 53.74 | 53.53 |
| 13 | 179 | RandomForestClassifier | 53.42 | 53.74 | 52.91 |
| 14 | 180 | SGDClassifier | 53.42 | 53.56 | 53.57 |
| 15 | 188 | ExtraTreesClassifier | 52.54 | 52.90 | 51.81 |
| 16 | 244 | KNeighborsClassifier | 46.94 | 47.17 | 46.15 |
| 17 | 266 | NearestCentroid | 43.87 | 44.14 | 41.87 |
| 18 | 286 | CategoricalNB | 42.82 | 43.17 | 39.05 |
| 19 | 294 | BaggingClassifier | 42.73 | 42.60 | 42.59 |
| 20 | 309 | QuadraticDiscriminantAnalysis | 42.03 | 41.50 | 40.37 |
| 21 | 312 | AdaBoostClassifier | 41.77 | 42.07 | 40.44 |
| 22 | 317 | GaussianNB | 41.59 | 42.00 | 37.58 |
| 23 | 319 | BernoulliNB | 41.51 | 41.67 | 38.18 |
| 24 | 377 | DecisionTreeClassifier | 37.48 | 37.73 | 37.52 |
| 25 | 391 | ExtraTreeClassifier | 33.71 | 33.59 | 33.52 |
| 26 | 416 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 417 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 418 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>Two segments · ComParE · 442 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 6 | LogisticRegression | 60.16 | 60.37 | 60.50 |
| 2 | 14 | LinearSVC | 59.63 | 59.91 | 60.01 |
| 3 | 17 | SVC | 59.54 | 59.85 | 59.43 |
| 4 | 21 | CalibratedClassifierCV | 59.46 | 59.81 | 59.86 |
| 5 | 34 | RidgeClassifierCV | 59.11 | 59.35 | 59.36 |
| 6 | 56 | LGBMClassifier | 58.67 | 58.93 | 58.16 |
| 7 | 68 | LinearDiscriminantAnalysis | 58.41 | 58.79 | 58.57 |
| 8 | 91 | RidgeClassifier | 58.06 | 58.30 | 58.24 |
| 9 | 114 | XGBClassifier | 57.44 | 57.76 | 57.18 |
| 10 | 134 | NuSVC | 57.09 | 57.45 | 56.65 |
| 11 | 166 | Perceptron | 54.38 | 54.58 | 54.78 |
| 12 | 167 | SGDClassifier | 54.38 | 54.38 | 54.98 |
| 13 | 198 | PassiveAggressiveClassifier | 51.93 | 52.05 | 52.55 |
| 14 | 206 | RandomForestClassifier | 51.58 | 51.73 | 50.93 |
| 15 | 226 | ExtraTreesClassifier | 50.53 | 50.81 | 49.41 |
| 16 | 251 | KNeighborsClassifier | 45.80 | 45.93 | 44.49 |
| 17 | 281 | AdaBoostClassifier | 43.17 | 43.30 | 40.67 |
| 18 | 295 | BaggingClassifier | 42.64 | 42.63 | 42.51 |
| 19 | 296 | NearestCentroid | 42.56 | 42.96 | 40.33 |
| 20 | 322 | QuadraticDiscriminantAnalysis | 41.33 | 40.64 | 37.92 |
| 21 | 329 | CategoricalNB | 40.89 | 41.55 | 33.93 |
| 22 | 337 | DecisionTreeClassifier | 40.81 | 40.85 | 40.84 |
| 23 | 349 | BernoulliNB | 39.49 | 39.77 | 33.79 |
| 24 | 371 | GaussianNB | 38.27 | 38.68 | 33.54 |
| 25 | 392 | ExtraTreeClassifier | 33.63 | 33.58 | 33.85 |
| 26 | 419 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 420 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 421 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>Two segments · both OpenSMILE sets · 530 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 9 | LogisticRegression | 59.89 | 60.17 | 60.28 |
| 2 | 12 | LinearSVC | 59.63 | 59.95 | 59.98 |
| 3 | 18 | CalibratedClassifierCV | 59.54 | 59.84 | 59.94 |
| 4 | 30 | SVC | 59.11 | 59.40 | 59.03 |
| 5 | 89 | LGBMClassifier | 58.06 | 58.33 | 57.66 |
| 6 | 95 | RidgeClassifier | 57.88 | 58.20 | 58.17 |
| 7 | 102 | RidgeClassifierCV | 57.71 | 58.03 | 58.02 |
| 8 | 108 | XGBClassifier | 57.53 | 57.89 | 57.32 |
| 9 | 125 | LinearDiscriminantAnalysis | 57.27 | 57.59 | 57.56 |
| 10 | 150 | NuSVC | 56.13 | 56.46 | 55.73 |
| 11 | 169 | Perceptron | 54.20 | 54.64 | 54.37 |
| 12 | 189 | SGDClassifier | 52.54 | 52.61 | 53.18 |
| 13 | 212 | RandomForestClassifier | 51.40 | 51.66 | 50.59 |
| 14 | 217 | PassiveAggressiveClassifier | 51.31 | 51.13 | 51.05 |
| 15 | 218 | ExtraTreesClassifier | 51.23 | 51.66 | 49.90 |
| 16 | 249 | KNeighborsClassifier | 46.15 | 46.33 | 44.99 |
| 17 | 267 | BaggingClassifier | 43.87 | 43.77 | 43.69 |
| 18 | 279 | AdaBoostClassifier | 43.17 | 43.51 | 40.95 |
| 19 | 291 | NearestCentroid | 42.73 | 43.11 | 40.74 |
| 20 | 331 | CategoricalNB | 40.89 | 41.49 | 34.04 |
| 21 | 338 | DecisionTreeClassifier | 40.72 | 40.68 | 40.89 |
| 22 | 348 | BernoulliNB | 39.58 | 39.86 | 34.08 |
| 23 | 360 | QuadraticDiscriminantAnalysis | 38.88 | 38.01 | 34.50 |
| 24 | 368 | GaussianNB | 38.44 | 38.85 | 33.88 |
| 25 | 396 | ExtraTreeClassifier | 32.14 | 32.14 | 32.09 |
| 26 | 422 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 423 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 424 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>Three segments · no OpenSMILE · 350 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 26 | LinearSVC | 59.19 | 59.54 | 59.29 |
| 2 | 45 | SVC | 58.84 | 59.14 | 58.73 |
| 3 | 54 | LogisticRegression | 58.67 | 58.94 | 58.92 |
| 4 | 76 | CalibratedClassifierCV | 58.23 | 58.53 | 58.39 |
| 5 | 82 | XGBClassifier | 58.14 | 58.31 | 57.82 |
| 6 | 113 | LinearDiscriminantAnalysis | 57.44 | 57.79 | 57.75 |
| 7 | 120 | NuSVC | 57.36 | 57.69 | 57.08 |
| 8 | 121 | RidgeClassifierCV | 57.36 | 57.67 | 57.50 |
| 9 | 129 | LGBMClassifier | 57.27 | 57.45 | 56.86 |
| 10 | 144 | RidgeClassifier | 56.39 | 56.71 | 56.56 |
| 11 | 164 | SGDClassifier | 54.55 | 54.85 | 54.83 |
| 12 | 207 | ExtraTreesClassifier | 51.58 | 51.73 | 50.63 |
| 13 | 216 | RandomForestClassifier | 51.31 | 51.46 | 50.45 |
| 14 | 224 | PassiveAggressiveClassifier | 50.70 | 51.15 | 51.16 |
| 15 | 238 | Perceptron | 49.04 | 49.44 | 48.75 |
| 16 | 254 | KNeighborsClassifier | 45.10 | 45.36 | 43.75 |
| 17 | 262 | CategoricalNB | 44.05 | 44.35 | 40.75 |
| 18 | 278 | NearestCentroid | 43.26 | 43.53 | 41.06 |
| 19 | 287 | GaussianNB | 42.82 | 43.08 | 39.01 |
| 20 | 302 | BaggingClassifier | 42.47 | 42.38 | 42.22 |
| 21 | 313 | BernoulliNB | 41.77 | 41.93 | 38.73 |
| 22 | 315 | QuadraticDiscriminantAnalysis | 41.68 | 41.11 | 39.64 |
| 23 | 357 | AdaBoostClassifier | 39.05 | 39.25 | 35.73 |
| 24 | 384 | DecisionTreeClassifier | 35.90 | 35.86 | 35.95 |
| 25 | 394 | ExtraTreeClassifier | 32.84 | 32.68 | 32.61 |
| 26 | 425 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 426 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 427 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>Three segments · eGeMAPS · 438 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 36 | LinearSVC | 59.02 | 59.37 | 59.12 |
| 2 | 58 | LinearDiscriminantAnalysis | 58.58 | 58.90 | 58.80 |
| 3 | 62 | LogisticRegression | 58.49 | 58.80 | 58.78 |
| 4 | 64 | SVC | 58.49 | 58.80 | 58.59 |
| 5 | 97 | RidgeClassifierCV | 57.79 | 58.12 | 57.96 |
| 6 | 99 | RidgeClassifier | 57.79 | 58.06 | 57.98 |
| 7 | 112 | CalibratedClassifierCV | 57.44 | 57.80 | 57.66 |
| 8 | 115 | XGBClassifier | 57.44 | 57.72 | 57.15 |
| 9 | 132 | NuSVC | 57.18 | 57.47 | 57.08 |
| 10 | 138 | LGBMClassifier | 57.01 | 57.23 | 56.64 |
| 11 | 158 | SGDClassifier | 55.78 | 56.02 | 56.24 |
| 12 | 174 | PassiveAggressiveClassifier | 53.59 | 53.94 | 53.72 |
| 13 | 190 | RandomForestClassifier | 52.45 | 52.77 | 51.82 |
| 14 | 209 | ExtraTreesClassifier | 51.49 | 51.78 | 50.22 |
| 15 | 233 | Perceptron | 49.91 | 49.75 | 50.01 |
| 16 | 248 | KNeighborsClassifier | 46.15 | 46.49 | 45.10 |
| 17 | 272 | NearestCentroid | 43.61 | 43.93 | 41.53 |
| 18 | 293 | CategoricalNB | 42.73 | 43.03 | 38.96 |
| 19 | 307 | BernoulliNB | 42.12 | 42.27 | 38.71 |
| 20 | 310 | BaggingClassifier | 41.86 | 41.81 | 41.89 |
| 21 | 311 | GaussianNB | 41.77 | 42.19 | 37.74 |
| 22 | 361 | AdaBoostClassifier | 38.79 | 39.05 | 36.74 |
| 23 | 366 | QuadraticDiscriminantAnalysis | 38.62 | 37.96 | 35.77 |
| 24 | 370 | DecisionTreeClassifier | 38.35 | 38.32 | 38.36 |
| 25 | 395 | ExtraTreeClassifier | 32.66 | 32.64 | 32.73 |
| 26 | 428 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 429 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 430 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>Three segments · ComParE · 478 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 2 | LinearSVC | 60.33 | 60.67 | 60.58 |
| 2 | 23 | SVC | 59.37 | 59.68 | 59.16 |
| 3 | 25 | LogisticRegression | 59.37 | 59.64 | 59.72 |
| 4 | 38 | LGBMClassifier | 59.02 | 59.33 | 58.58 |
| 5 | 41 | RidgeClassifierCV | 58.84 | 59.21 | 59.12 |
| 6 | 42 | CalibratedClassifierCV | 58.84 | 59.20 | 59.20 |
| 7 | 59 | XGBClassifier | 58.58 | 58.76 | 58.25 |
| 8 | 83 | RidgeClassifier | 58.06 | 58.44 | 58.27 |
| 9 | 139 | LinearDiscriminantAnalysis | 56.83 | 57.29 | 57.07 |
| 10 | 140 | NuSVC | 56.83 | 57.25 | 56.22 |
| 11 | 168 | PassiveAggressiveClassifier | 54.29 | 54.34 | 54.29 |
| 12 | 181 | Perceptron | 53.42 | 53.28 | 53.26 |
| 13 | 187 | SGDClassifier | 52.71 | 52.91 | 53.25 |
| 14 | 193 | RandomForestClassifier | 52.28 | 52.60 | 51.23 |
| 15 | 202 | ExtraTreesClassifier | 51.66 | 52.03 | 50.27 |
| 16 | 250 | KNeighborsClassifier | 45.97 | 46.20 | 44.71 |
| 17 | 269 | AdaBoostClassifier | 43.78 | 44.18 | 40.64 |
| 18 | 274 | BaggingClassifier | 43.61 | 43.52 | 43.53 |
| 19 | 292 | NearestCentroid | 42.73 | 43.07 | 40.48 |
| 20 | 330 | CategoricalNB | 40.89 | 41.51 | 34.08 |
| 21 | 346 | BernoulliNB | 39.93 | 40.22 | 34.38 |
| 22 | 354 | GaussianNB | 39.14 | 39.55 | 34.42 |
| 23 | 359 | QuadraticDiscriminantAnalysis | 38.97 | 38.13 | 34.14 |
| 24 | 365 | DecisionTreeClassifier | 38.62 | 38.48 | 38.53 |
| 25 | 398 | ExtraTreeClassifier | 31.26 | 31.17 | 31.36 |
| 26 | 431 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 432 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 433 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>Three segments · both OpenSMILE sets · 566 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 10 | LinearSVC | 59.81 | 60.15 | 60.04 |
| 2 | 29 | SVC | 59.11 | 59.43 | 59.17 |
| 3 | 31 | XGBClassifier | 59.11 | 59.38 | 58.85 |
| 4 | 43 | CalibratedClassifierCV | 58.84 | 59.18 | 59.15 |
| 5 | 53 | RidgeClassifierCV | 58.67 | 59.04 | 58.87 |
| 6 | 67 | RidgeClassifier | 58.41 | 58.80 | 58.60 |
| 7 | 73 | LogisticRegression | 58.32 | 58.61 | 58.62 |
| 8 | 104 | LinearDiscriminantAnalysis | 57.62 | 58.06 | 57.76 |
| 9 | 107 | LGBMClassifier | 57.62 | 57.93 | 57.17 |
| 10 | 143 | NuSVC | 56.48 | 56.85 | 56.11 |
| 11 | 163 | Perceptron | 54.90 | 55.24 | 54.92 |
| 12 | 184 | SGDClassifier | 53.24 | 53.30 | 53.75 |
| 13 | 199 | PassiveAggressiveClassifier | 51.93 | 51.90 | 51.88 |
| 14 | 210 | RandomForestClassifier | 51.49 | 51.70 | 50.81 |
| 15 | 235 | ExtraTreesClassifier | 49.56 | 49.87 | 48.51 |
| 16 | 245 | KNeighborsClassifier | 46.67 | 46.86 | 45.63 |
| 17 | 258 | AdaBoostClassifier | 44.22 | 44.80 | 40.96 |
| 18 | 280 | NearestCentroid | 43.17 | 43.50 | 41.00 |
| 19 | 301 | BaggingClassifier | 42.47 | 42.50 | 42.42 |
| 20 | 325 | CategoricalNB | 41.16 | 41.73 | 34.48 |
| 21 | 344 | BernoulliNB | 40.02 | 40.34 | 34.72 |
| 22 | 358 | DecisionTreeClassifier | 39.05 | 39.08 | 39.39 |
| 23 | 372 | GaussianNB | 38.09 | 38.50 | 33.43 |
| 24 | 374 | QuadraticDiscriminantAnalysis | 38.00 | 37.09 | 33.03 |
| 25 | 389 | ExtraTreeClassifier | 34.24 | 34.12 | 34.21 |
| 26 | 434 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 435 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 436 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>Five segments · no OpenSMILE · 422 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 24 | SVC | 59.37 | 59.65 | 59.41 |
| 2 | 27 | RidgeClassifierCV | 59.19 | 59.50 | 59.30 |
| 3 | 33 | LinearSVC | 59.11 | 59.37 | 59.09 |
| 4 | 47 | LogisticRegression | 58.84 | 59.07 | 59.13 |
| 5 | 63 | RidgeClassifier | 58.49 | 58.80 | 58.62 |
| 6 | 69 | NuSVC | 58.41 | 58.69 | 58.37 |
| 7 | 75 | LinearDiscriminantAnalysis | 58.23 | 58.61 | 58.40 |
| 8 | 88 | CalibratedClassifierCV | 58.06 | 58.33 | 58.26 |
| 9 | 116 | LGBMClassifier | 57.44 | 57.72 | 57.14 |
| 10 | 147 | XGBClassifier | 56.30 | 56.58 | 56.04 |
| 11 | 170 | SGDClassifier | 54.03 | 54.20 | 54.12 |
| 12 | 177 | Perceptron | 53.42 | 53.78 | 53.16 |
| 13 | 203 | RandomForestClassifier | 51.66 | 51.76 | 50.97 |
| 14 | 236 | ExtraTreesClassifier | 49.30 | 49.55 | 48.13 |
| 15 | 241 | PassiveAggressiveClassifier | 47.99 | 48.14 | 47.97 |
| 16 | 246 | KNeighborsClassifier | 46.58 | 46.80 | 45.36 |
| 17 | 265 | CategoricalNB | 43.87 | 44.20 | 40.33 |
| 18 | 282 | GaussianNB | 43.08 | 43.37 | 39.36 |
| 19 | 288 | NearestCentroid | 42.82 | 43.07 | 40.44 |
| 20 | 305 | BaggingClassifier | 42.21 | 42.31 | 41.93 |
| 21 | 324 | BernoulliNB | 41.24 | 41.39 | 38.17 |
| 22 | 326 | QuadraticDiscriminantAnalysis | 41.16 | 40.41 | 38.51 |
| 23 | 343 | AdaBoostClassifier | 40.11 | 40.19 | 37.29 |
| 24 | 381 | DecisionTreeClassifier | 36.87 | 36.90 | 36.72 |
| 25 | 399 | ExtraTreeClassifier | 31.17 | 31.10 | 31.06 |
| 26 | 437 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 438 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 439 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>Five segments · eGeMAPS · 510 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 15 | RidgeClassifierCV | 59.54 | 59.94 | 59.72 |
| 2 | 35 | RidgeClassifier | 59.02 | 59.37 | 59.21 |
| 3 | 37 | SVC | 59.02 | 59.33 | 59.10 |
| 4 | 39 | LinearSVC | 58.93 | 59.26 | 59.06 |
| 5 | 49 | LinearDiscriminantAnalysis | 58.76 | 59.13 | 58.98 |
| 6 | 52 | LogisticRegression | 58.76 | 59.01 | 59.02 |
| 7 | 72 | CalibratedClassifierCV | 58.32 | 58.63 | 58.50 |
| 8 | 106 | LGBMClassifier | 57.62 | 57.93 | 57.20 |
| 9 | 109 | NuSVC | 57.53 | 57.84 | 57.45 |
| 10 | 162 | XGBClassifier | 55.34 | 55.55 | 55.04 |
| 11 | 175 | SGDClassifier | 53.59 | 53.78 | 54.20 |
| 12 | 191 | RandomForestClassifier | 52.36 | 52.70 | 51.76 |
| 13 | 192 | PassiveAggressiveClassifier | 52.36 | 52.63 | 52.60 |
| 14 | 201 | Perceptron | 51.84 | 52.00 | 52.07 |
| 15 | 221 | ExtraTreesClassifier | 51.05 | 51.42 | 49.95 |
| 16 | 243 | KNeighborsClassifier | 47.55 | 47.86 | 46.47 |
| 17 | 275 | NearestCentroid | 43.52 | 43.77 | 41.40 |
| 18 | 285 | BaggingClassifier | 42.91 | 42.91 | 42.89 |
| 19 | 299 | CategoricalNB | 42.56 | 42.86 | 38.62 |
| 20 | 306 | BernoulliNB | 42.12 | 42.30 | 38.76 |
| 21 | 314 | GaussianNB | 41.68 | 42.06 | 37.83 |
| 22 | 340 | AdaBoostClassifier | 40.63 | 40.86 | 37.90 |
| 23 | 353 | QuadraticDiscriminantAnalysis | 39.23 | 38.30 | 35.12 |
| 24 | 379 | DecisionTreeClassifier | 37.30 | 37.20 | 37.25 |
| 25 | 397 | ExtraTreeClassifier | 32.14 | 32.10 | 32.19 |
| 26 | 440 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 441 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 442 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>Five segments · ComParE · 550 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 1 | RidgeClassifierCV | 60.51 | 60.91 | 60.78 |
| 2 | 5 | LinearSVC | 60.33 | 60.61 | 60.52 |
| 3 | 7 | CalibratedClassifierCV | 59.98 | 60.34 | 60.25 |
| 4 | 11 | RidgeClassifier | 59.72 | 60.10 | 59.88 |
| 5 | 16 | SVC | 59.54 | 59.90 | 59.46 |
| 6 | 19 | LogisticRegression | 59.54 | 59.74 | 59.83 |
| 7 | 40 | XGBClassifier | 58.93 | 59.21 | 58.59 |
| 8 | 60 | LinearDiscriminantAnalysis | 58.49 | 58.90 | 58.66 |
| 9 | 122 | LGBMClassifier | 57.36 | 57.63 | 56.99 |
| 10 | 130 | NuSVC | 57.18 | 57.56 | 56.85 |
| 11 | 171 | SGDClassifier | 54.03 | 54.01 | 54.29 |
| 12 | 176 | Perceptron | 53.50 | 53.54 | 53.75 |
| 13 | 213 | PassiveAggressiveClassifier | 51.40 | 51.60 | 51.65 |
| 14 | 219 | RandomForestClassifier | 51.23 | 51.48 | 50.33 |
| 15 | 234 | ExtraTreesClassifier | 49.82 | 50.17 | 48.46 |
| 16 | 242 | KNeighborsClassifier | 47.64 | 47.90 | 46.53 |
| 17 | 264 | BaggingClassifier | 43.96 | 43.98 | 43.80 |
| 18 | 284 | NearestCentroid | 42.99 | 43.37 | 40.65 |
| 19 | 323 | AdaBoostClassifier | 41.24 | 41.68 | 38.76 |
| 20 | 332 | CategoricalNB | 40.89 | 41.48 | 34.40 |
| 21 | 347 | BernoulliNB | 39.67 | 39.98 | 34.26 |
| 22 | 355 | GaussianNB | 39.14 | 39.54 | 34.29 |
| 23 | 373 | QuadraticDiscriminantAnalysis | 38.00 | 37.11 | 32.66 |
| 24 | 382 | DecisionTreeClassifier | 36.87 | 36.80 | 36.75 |
| 25 | 387 | ExtraTreeClassifier | 34.68 | 34.62 | 34.73 |
| 26 | 443 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 444 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 445 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>

<details>
<summary>Five segments · both OpenSMILE sets · 638 features</summary>

| Group rank | Screen rank | Classifier | Accuracy | Balanced | Macro F1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 3 | LinearSVC | 60.33 | 60.62 | 60.49 |
| 2 | 8 | LogisticRegression | 59.98 | 60.27 | 60.26 |
| 3 | 13 | SVC | 59.63 | 59.95 | 59.65 |
| 4 | 20 | RidgeClassifierCV | 59.46 | 59.88 | 59.62 |
| 5 | 22 | CalibratedClassifierCV | 59.46 | 59.78 | 59.77 |
| 6 | 48 | LinearDiscriminantAnalysis | 58.76 | 59.17 | 58.88 |
| 7 | 61 | RidgeClassifier | 58.49 | 58.90 | 58.60 |
| 8 | 65 | LGBMClassifier | 58.49 | 58.76 | 58.08 |
| 9 | 105 | XGBClassifier | 57.62 | 57.96 | 57.24 |
| 10 | 124 | NuSVC | 57.27 | 57.60 | 56.91 |
| 11 | 173 | Perceptron | 53.85 | 53.97 | 53.90 |
| 12 | 185 | PassiveAggressiveClassifier | 52.89 | 52.99 | 53.26 |
| 13 | 194 | SGDClassifier | 52.28 | 52.30 | 52.58 |
| 14 | 204 | RandomForestClassifier | 51.58 | 51.82 | 50.66 |
| 15 | 225 | ExtraTreesClassifier | 50.70 | 50.92 | 49.64 |
| 16 | 240 | KNeighborsClassifier | 48.34 | 48.63 | 47.17 |
| 17 | 271 | BaggingClassifier | 43.70 | 43.58 | 43.41 |
| 18 | 297 | NearestCentroid | 42.56 | 42.89 | 40.20 |
| 19 | 318 | AdaBoostClassifier | 41.51 | 41.90 | 38.07 |
| 20 | 335 | CategoricalNB | 40.81 | 41.39 | 34.20 |
| 21 | 345 | BernoulliNB | 39.93 | 40.24 | 34.67 |
| 22 | 362 | GaussianNB | 38.70 | 39.12 | 33.97 |
| 23 | 363 | DecisionTreeClassifier | 38.70 | 38.59 | 38.79 |
| 24 | 383 | QuadraticDiscriminantAnalysis | 36.78 | 35.90 | 32.15 |
| 25 | 388 | ExtraTreeClassifier | 34.33 | 34.29 | 34.50 |
| 26 | 446 | DummyClassifier | 17.08 | 16.67 | 4.86 |
| 27 | 447 | LabelPropagation | 17.08 | 16.67 | 4.86 |
| 28 | 448 | LabelSpreading | 17.08 | 16.67 | 4.86 |

</details>
