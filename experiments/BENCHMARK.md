# Speech emotion benchmark

> Record of a past experiment. The scripts it names are no longer in the project, see the [index](README.md).

Open [the ranking](results/benchmark/ranked_setups.csv) to compare accuracy, or filter its category column to LazyPredict for the library-only results. The original scripts, splits and saved model remain separate.

## How to read the CSV files

- Each row of the ranking represents a model, setup and audio source. The **current baseline** row is the SVM from `final_model.py` evaluated on the same five folds as every candidate.
- Scores ending in `_pct` are percentages. `gain_pp` is the difference in mean validation accuracy from the current baseline, in percentage points. `folds_won` counts strict improvements over it on matched folds. `_sd_pp` is the population standard deviation across the five scores, in percentage points.
- Rows are ordered by mean accuracy, then balanced accuracy and macro F1. Fold scores have equal weight. Balanced accuracy is the mean of the six recalls. Macro F1 is computed from each fold's predictions, independently of the weighted F1 that LazyPredict displays.
- [Individual folds](results/benchmark/all_folds.csv) use fractions from zero to one. Runtimes include different degrees of parallelism and kernel reuse. They are diagnostic only. [Exclusions](results/benchmark/excluded.csv) identify configurations without five successful folds.
- `highpass` uses 80 Hz high-pass filtering and trimming. `highpass_wiener` adds Wiener denoising before trimming. `both` concatenates the two sets of 121 features by filename, giving 242 features per recording. It does not double the number of examples.
- All scores are for 5,889 recordings from 72 training actors. The 19 test actors were excluded from this search. Transformations such as imputation, feature selection, power transforms and scaling are fitted within each training fold. Each outer validation fold contains speakers absent from that fold's training set.
- The follow-up grid was chosen using the same validation data. The highest ranking score can be optimistic after trying many configurations. It is not an independent test result. The prior 55.4% test accuracy is not the reference used for `gain_pp`.

## Configurations

The LazyPredict comparison uses one estimator per call so a failed fit cannot silently disappear. Numerical features are mean-imputed and standardized in that library. Additional comparisons use scikit-learn with median imputation. For CategoricalNB, the default preprocessing produced invalid negative inputs. The compatible setup fits up to ten quantile bins per column.

For RBF SVMs, `scale` means 1 / (number of columns times training variance) after transformations. A factor such as `0.5*scale` multiplies that value. Unless indicated, C is 1 and class weights are uniform. `static_x1.5` multiplies the standardized static MFCC columns by 1.5. `prosody_x1.5` and `prosody_x2` multiply energy, pitch and timing columns by the indicated factor. `no_deltas` drops first and second MFCC derivatives. KBest uses ANOVA F statistics. PCA retains the requested variance and the CSV gives the mean number of components over folds.

The ensemble rows average class probabilities with equal weights on the high-pass features. LR is balanced logistic regression with C=0.03. LDA uses the least-squares solver with 0.01 shrinkage. Trees uses 200 extremely randomized trees. LinearSVM and RBF use C=0.01 and C=1 respectively. The two SVMs use sigmoid calibration with four inner speaker folds from the outer training partition. The default LazyPredict CalibratedClassifierCV uses the library's own inner splits. All candidates use the same outer speaker folds.

## Reproduction

Use the original Python 3.11 project environment with its pinned dependencies. The benchmark expects `data/splits.csv`, `data/processed/features.csv` and `data/processed/features_highpass_only.csv`. The existing `run.py` and `compare_preprocessing.py` produce those feature tables when needed.

Run these PowerShell commands from the project root. The first command uses a pip installation supporting `--python` and keeps optional benchmark packages separate from the project's environment. Only LazyPredict's local supervised classification path is used. The original project supplies the scientific Python packages. The optional CLI and MLflow tracking stack are not used.

```powershell
python -m pip --python .venv install --target .validation/benchmark_deps --no-deps -r requirements-benchmark.txt
.\.venv\Scripts\python.exe -B benchmark_setups.py --workers 4 --resume
.\.venv\Scripts\python.exe -B benchmark_setups.py --tune --workers 3 --resume
.\.venv\Scripts\python.exe -B benchmark_ensembles.py --workers 2 --resume
.\.venv\Scripts\python.exe -B benchmark_combined.py
.\.venv\Scripts\python.exe -B rank_setups.py
.\.venv\Scripts\python.exe -B -m unittest tests.test_benchmark
```

Resume only with unchanged inputs and code. The combined grid resumes automatically. For a clean repeat, archive the existing results/benchmark directory first. The benchmark writes locally under results/benchmark, which the repository ignores by default.

