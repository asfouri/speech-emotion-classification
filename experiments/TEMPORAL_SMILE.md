# Temporal features and OpenSMILE for CREMA-D

> Record of a past experiment. The scripts it names are no longer in the project, see the [index](README.md).

This experiment keeps the previous model, extracted features, training split and leaderboard intact. All new results are local under `results/temporal_smile`.

## Read the results

- [Five-fold leaderboard](results/temporal_smile/ranked_setups.csv) ranks the fully evaluated configurations by mean accuracy, breaking ties with balanced accuracy and macro F1. Every validation speaker appears in one fold. The prior 242-feature SVM is the row with zero segments, no OpenSMILE features and model `SVC_242_weights_C2`.
- [Screening leaderboard](results/temporal_smile/screen_ranked.csv) shows each of 28 LazyPredict classifiers on each of 16 feature combinations. Models train on 4,747 recordings from folds 1–4 and validate on 1,142 recordings in fold 0. Compare the screening rows to each other only. The metrics in the five-fold leaderboard are more reliable.
- [Individual fold scores](results/temporal_smile/all_folds.csv) include unrounded accuracy, balanced accuracy, macro F1 and six recalls as fractions. Each leaderboard displays percentages. `gain_pp` measures the difference in percentage points from the previous winner on the same folds. `accuracy_sd_pp` is population standard deviation across folds. `folds_won` counts strict improvements against the previous winner.
- Five-fold evaluation includes the two leading screened classifiers for each feature combination plus the weighted RBF SVM at C = 1, 2 and 3. A further C = 2 variant halves the contribution of new columns after standardization. This variant is skipped when there are no new columns. Screening fold 0 is reused for the selected classifiers.

A large validation search can exaggerate small gains. The 19 final test actors have no role in either feature selection or scoring here. The benchmark does not retrain or overwrite the deployed model.

## Feature grid

All combinations start with 242 acoustic columns from the high-pass and high-pass plus Wiener tables, joined by filename. New features use the existing trimmed, high-pass and Wiener-filtered 16 kHz WAV files. The 5,889 rows are exactly the original training recordings from 72 actors.

| Block | Options | Added columns |
|---|---|---:|
| Time segments | Off, 2, 3 or 5 | 0, 72, 108 or 180 |
| OpenSMILE | Off, eGeMAPSv02, ComParE 2016 or both | 0, 88, 128 or 216 |

For the temporal representation, the extractor uses 25 ms frames every 10 ms. It measures 13 mel-frequency cepstral coefficients, log energy, spectral centroid, zero-crossing rate, periodicity and an autocorrelation pitch estimate. Time-ordered sections each contribute 18 means and 18 standard deviations. The pitch measurement excludes quiet or weakly periodic frames. A section with no usable pitch is missing until fold-specific imputation.

The eGeMAPSv02 and ComParE 2016 blocks use OpenSMILE functionals over the complete clip. All 6,373 ComParE functionals are extracted. For each fold, the top 128 by training-only ANOVA F statistics are used, with the selected names saved in `selected_compare_0.txt` through `selected_compare_4.txt`. No labels or actor IDs enter the input matrix.

## Model settings and reproducibility

All matrices use training-only median imputation and standardization. LazyPredict applies its numeric preprocessing to the prepared matrices before the estimator. The weighted SVM multiplies the 34 existing energy, pitch and timing columns by 1.5 after scaling. Additional standardized features have weight 1, except in the half-weight comparison. Gamma follows the scale rule after weighting. The code computes the same RBF kernel in matrix form for faster SVM training.

Classifier settings are listed in the CSV. Several tree and linear models use bounded training budgets. This is a configured LazyPredict screen. CategoricalNB receives nonnegative quantile bins inside the classifier pipeline. The benchmark computes macro F1 from the predictions directly. The screening classifiers have the same settings across all 16 input combinations.

From the project root with the existing Python 3.11 environment and the previous [benchmark dependencies](BENCHMARK.md), run the following in PowerShell. OpenSMILE's dependencies are installed separately to preserve the project's NumPy version.

```powershell
python -m pip --python .venv install --prefix "$PWD/.validation/smile" -c requirements.txt -r requirements-smile.txt
.\.venv\Scripts\python.exe -B extract_temporal_smile.py --workers 5
.\.venv\Scripts\python.exe -B prepare_temporal_smile.py
.\.venv\Scripts\python.exe -B benchmark_temporal_smile.py --workers 4
.\.venv\Scripts\python.exe -B -m unittest tests.test_temporal_smile
```

The extraction and fitting commands reuse completed batches and successful fold records. Only reuse the caches with unchanged inputs and code. For a clean repeat, archive `data/processed/temporal_smile` and `results/temporal_smile` first. The optional `--top` parameter increases the number of screened models sent to full cross-validation per feature combination, up to 28.

