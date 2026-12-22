# Record of the experiments

Every test behind the final model, with its scores. Unless stated otherwise,
scores are averages over five folds of the 72 training actors, and no actor is
in both the training and the validation part of a fold.

| Test | Main finding | Records |
|---|---|---|
| Noise reduction and trimming (signals) | Before and after plots of the 80 Hz high-pass filter, the Wiener filter and silence trimming | [high-pass](results/highpass/), [Wiener](results/denoising/), [pilot](results/denoising-pilot/), [trimming](results/trimming/), [noisiest clip](results/noise-check/) |
| Features and models | 209 setups. High-pass scored 56.90%, high-pass with Wiener 56.03%, both branches 57.99% | [write-up](BENCHMARK.md), [ranking](results/benchmark/ranked_setups.csv), [folds](results/benchmark/all_folds.csv) |
| Class weights | Accuracy went from 56.90% to 56.44%, so the classes are not reweighted | [ranking](results/benchmark/ranked_setups.csv) |
| Time sections and openSMILE | Three time sections raised accuracy to 60.56%, openSMILE to 60.85% | [write-up](TEMPORAL_SMILE.md), [ranking](results/temporal_smile/ranked_setups.csv), [folds](results/temporal_smile/all_folds.csv) |
| Feature selection, PCA and regularization | 68 setups. Ridge with 320 features scored 59.70% with a 7.2-point training gap, against 29.8 for the SVM | [write-up](GENERALIZATION.md), [ranking](results/generalization/all_ranked.csv), [folds](results/generalization/all_folds.csv) |
| Data augmentation | No clear gain on normal clips. Noisy copies raised Ridge from 55.54% to 58.92% on noisy clips | [averages](results/augmentation/augmentation_results.csv), [folds](results/augmentation/augmentation_folds.csv) |
| Choice of the SVM candidate | How the 566-feature SVM was selected | [write-up](PIPELINE_SELECTION.md) |

## Scores on the 19 held-out actors

| Model | Correct of 1,552 | Accuracy | Records |
|---|---:|---:|---|
| First SVM, 121 features | 860 | 55.41% | [report](results/baseline_svm_121/final_test_report.csv) |
| SVM, 566 features | 911 | 58.70% | [reports](results/final_566/) |
| **Ridge, 320 features (final)** | **914** | **58.89%** | [reports](../results/ridge_320/) |

[Per-actor](results/paired_actors.csv) and [per-clip](results/paired_predictions.csv)
tables compare the last two models.

## Other files

- [Summary of the main setups](results/model_comparison.csv), [class counts](results/class_counts.csv) and [figures](figures/)
- [Explanation of the 121 acoustic features](FEATURES.md)

The write-ups describe the project as it was at the time of each test. The
scripts they name were removed from the final code. Except for the augmentation
script, they are in the Git history, in `Presentation_Data/archive/` at commit
`8d6def9`.
