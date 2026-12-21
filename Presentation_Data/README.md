# Presentation data • Speech emotion classification

Use [model_comparison.csv](model_comparison.csv) for headline values, [class_counts.csv](class_counts.csv) for the class distribution and [figures](figures/) for the slide graphics. The teacher ZIP is separate. This folder preserves historical experiments, including models that were superseded.

## Current project

- [Current Ridge reports](results/ridge_320/) are updated by the active project commands. [Original Ridge reports](archive/results/ridge_320/) preserve the results obtained before cleanup.
- [Teacher ZIP](Submission/Speech_Emotion_Classification.zip) and [extracted teacher copy](Submission/Speech_Emotion_Classification/) are separate from the experiments. The ZIP includes the full evaluation matrix and six sample WAVs.
- [Project report](Submission/Speech_Emotion_Classification/REPORT.md) explains the final model and the speaker-held-out results.

## Suggested slide sequence

| Slide | Main point | Evidence |
|---|---|---|
| 1. Dataset | 7,442 recordings, one silent clip removed, 91 actors and six emotions | [Counts](class_counts.csv) and [fixed split](archive/data/splits.csv) |
| 2. Evaluation | Reserve 19 actors for testing. Use five speaker folds on the other 72. | [Speaker assignments](archive/data/splits.csv) |
| 3. Signal preparation | Compare high-pass filtering, Wiener filtering and edge trimming. The 40 Hz pilot was an early trial. We used 80 Hz in the final pipeline. | [Before and after](archive/results/denoising/1001_DFA_ANG_XX/comparison_wiener-20dB.png) and [trim example](archive/results/trimming/1006_IEO_SAD_HI_trimmed.png) |
| 4. Class imbalance | Neutral had 860 training clips. Balanced class weights on the high-pass SVM changed accuracy from 56.90% to 56.44%. Audio augmentation was left out. | [Acoustic ranking](archive/results/benchmark/ranked_setups.csv) |
| 5. Representation | With the same weighted SVM, 242 features scored 57.99%. Three time sections raised this to 60.56%. Adding openSMILE reached 60.85%. | [Chart](figures/01_features.png) and [95 finalists](archive/results/temporal_smile/ranked_setups.csv) |
| 6. Feature selection and regularization | Training-only ANOVA retained 320 of 566 columns. Ridge alpha 100 scored 59.70% validation with a 7.22-point mean gap. | [Gap chart](figures/02_generalization.png), [selected columns](archive/results/ridge_320/feature_order.txt) and [68 setups](archive/results/generalization/all_ranked.csv) |
| 7. Test results | Ridge scored 914/1,552 (58.89%). SVM scored 911/1,552 (58.70%). Nine actors favored each model and one tied. | [Actor comparison](paired_actors.csv), [clip comparison](paired_predictions.csv) and [Ridge metrics](archive/results/ridge_320/metrics.json) |
| 8. Errors and limitations | Fear was classified as sad 49 times. Further testing would be needed on spontaneous speech. | [Class recall](figures/03_recall.png), [confusion matrix](figures/04_confusion.png) and [learning curves](figures/05_learning_curves.png) |

## Locate the experiments

- [Acoustic benchmark](archive/BENCHMARK.md) and [original results](archive/results/benchmark/) include 209 completed configurations and [two exclusions](archive/results/benchmark/excluded.csv).
- [Temporal and openSMILE study](archive/TEMPORAL_SMILE.md) includes the [448 single-fold screens](archive/results/temporal_smile/screen_ranked.csv) and the [five-fold ranking](archive/results/temporal_smile/ranked_setups.csv). Screening scores use one validation fold.
- [SVM selection report](archive/PIPELINE_SELECTION.md) covers the early experiments. Compare [the original 121-feature test report](archive/results/final_test_report.csv) with [566-feature SVM results](archive/results/final_566/).
- [Generalization study](archive/GENERALIZATION.md) covers 52 primary and 16 exploratory setups. [Nested results](archive/results/generalization/nested_summary.csv) score selection rules that may choose different models in different folds. The 320-feature Ridge with alpha 100 was evaluated on the five fixed folds. Its final metrics are in [ridge_320](archive/results/ridge_320/). The 320-feature alpha 1000 alternative answered a different question about a five-point gap limit.
- [Feature explanation](archive/FEATURES.md), [per-clip acoustic tables](archive/data/processed/), [test code](archive/tests/) and [trained models](archive/models/) are preserved. The [inventory](inventory.csv) records the original relative locations, sizes and SHA-256 hashes of the archived files.

## Reporting conventions

Summary CSV columns ending in `_pct` are percentages. Raw Ridge metrics and report CSVs use fractions. Blank cells in the model comparison mean a score was unavailable or the setup was not tested on the 19 actors. The original 121-feature count is reconstructed from the rounded class recalls and supports. Never combine the screen, finalist and generalization counts as independent models because the studies overlap.

The learning-curve figure shows the 320-feature **alpha 1000** candidate and the 566-feature alpha 100 candidate alongside the SVM. The [final Ridge chart](figures/02_generalization.png) uses alpha 100 for both Ridge models. Mean training accuracy for Ridge across five folds was 66.92%. The single model refitted on all 72 training actors scored 66.24% on those recordings.

The archive is a snapshot. The active project retains the raw CREMA-D WAVs and the Ridge feature cache. Historical [processed WAVs](archive/data/processed/audio/), [temporal matrices](archive/data/processed/temporal_smile/) and [generalization matrices](archive/.validation/generalization/) are stored with the experiments. The archived scripts and guides refer to the project layout at the time of each experiment. Use the [current README](../README.md) for normal training and prediction. The compact teacher submission includes a separate reproducible test matrix and six demonstration WAVs.
