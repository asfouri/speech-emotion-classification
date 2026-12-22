# Reducing the speech emotion classifier’s training–validation gap

> Record of a past experiment. The scripts it names are no longer in the project, see the [index](README.md).

## Decision

The highest mean validation accuracy among 68 configurations was **60.85%**, from the existing 566-feature RBF SVM. We kept the saved model unchanged. If reducing the training–validation gap is the main objective, **RidgeClassifier with alpha 1000 and 320 ANOVA-selected features** achieved the highest accuracy under the chosen five-point mean absolute gap target. It gave up **2.37 percentage points** of validation accuracy relative to the SVM. This threshold is a practical diagnostic chosen for this comparison. It cannot establish that a model is free from overfitting.

| Fixed configuration | Training | Validation | Mean absolute gap (points) | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|---:|---:|
| 566 features, original RBF SVM | 90.68% | 60.85% | 29.83 | 60.93% | 60.72% |
| 566 features, Ridge alpha 100 | 72.06% | 60.12% | 11.94 | 60.24% | 59.99% |
| 320 ANOVA features, Ridge alpha 100 | 66.92% | 59.70% | 7.22 | 59.81% | 59.57% |
| **320 ANOVA features, Ridge alpha 1000** | **62.88%** | **58.47%** | **4.41** | **58.52%** | **58.18%** |
| 220 PCA components, Ridge alpha 10000 | 60.22% | 56.94% | 3.28 | 56.91% | 56.23% |

The 320-feature model with alpha 1000 had a worst fold gap of 5.40 points. If the gap must stay below five in **every** fold, the 220-component PCA model above performed best (largest gap 4.61 points). Very strong regularization can lower training accuracy without improving predictions on new speakers. For example, with only 160 ANOVA features and Ridge alpha 10000, the mean absolute gap was 1.49 points while validation accuracy fell to 42.68%.

![Validation accuracy and learning curves](results/generalization/generalization.png)

## How we tested

We used the original 5,889 CREMA-D development recordings from 72 actors. All recordings from a speaker stayed together. We used no augmentation, no evaluation recordings from the 19 test speakers, and no test scores for tuning. The original feature cache was reused. Only per-clip descriptors were shared across folds.

1. Each fit selected 128 of 6,373 ComParE functionals by ANOVA on its own training rows, then combined them with 242 acoustic, 108 temporal and 88 eGeMAPS features. Each training split determined the medians and scaling. The 34 original prosodic columns received a weight of 1.5.
2. The main grid included all 566 columns, the first 350 acoustic and temporal columns, the top 160 or 320 columns by a second training-only ANOVA, and PCA with 100 or 220 components fitted on the weighted inputs. Each model used its own training rows for all transformations. No labels or identifiers entered the feature matrix.
3. We tested 34 RBF SVM settings across those representations and 18 Ridge settings. Gamma multipliers in the CSV multiply the value given by the SVM scale rule, computed after dimensionality reduction. Ridge uses the Cholesky solver with alpha 100, 1000 or 10000. We tested 16 extra combinations of ANOVA selection, C and gamma after viewing early fold results. These exploratory runs are flagged separately and excluded from the nested search.
4. Each fold contributed equally. For a given fold the signed gap equals training accuracy minus validation accuracy. We averaged the absolute gap across folds to prevent positive and negative gaps from cancelling. We ranked by mean accuracy, then balanced accuracy and macro F1. The earlier 89.98% training score was measured on a single model fitted to all 72 development actors. This study uses training and validation predictions from the same fitted model in each fold.
5. The learning curves use reproducible, nested subsets of whole training actors (seed 42 plus the fold number). Each validation cohort stays fixed. From 25% to 100% of available training actors the original SVM rose from 53.44% to 60.85% validation accuracy and its gap narrowed from 41.29 to 29.83 points. Ridge on 320 features rose from 53.89% to 58.47%. These curves use one speaker ordering per fold.

## Nested speaker validation

To assess model selection, each of the five outer folds was reserved in turn. Within the remaining four folds we fit on three and validated on the fourth, rotating through all four, then selected a configuration, refit on all four folds and evaluated the reserved speakers. This produced 1,040 inner validation scores. When two folds were excluded, the same fit could score each held-out group independently. The 52 candidates and feature families were informed by earlier work on the same development data. The nested estimates assess the current selection procedure, subject to that history.

| Selection procedure | Outer accuracy | Outer mean absolute gap (points) |
|---|---:|---:|
| Highest inner accuracy | 59.28% | 20.26 |
| Highest inner accuracy with mean absolute gap at most 5 | 56.79% | 4.22 |
| Smallest mean absolute gap within 1 point of highest inner accuracy | 59.40% | 9.96 |

The gap-constrained procedure picked four different configurations across five outer folds. The 56.79% measures that procedure. The 58.47% above describes one fixed Ridge configuration ranked on the development folds. Neither is a new test result. Small differences between selection procedures should be interpreted cautiously with only five folds.

## Data and reproduction

- [68 ranked configurations](results/generalization/all_ranked.csv) and [all 340 fold scores](results/generalization/all_folds.csv). The frontier flag identifies configurations with a smaller gap than all higher-ranked rows.
- [Nested summary](results/generalization/nested_summary.csv), [outer selections](results/generalization/nested_folds.csv) and [inner scores](results/generalization/inner_scores.csv). The baseline row is the earlier fixed SVM, with no inner search.
- [Learning curves](results/generalization/all_learning_curves.csv) and [individual curve folds](results/generalization/all_curve_folds.csv).
- [Ridge predictions](results/generalization/ridge_oof_predictions.csv) and [speaker-level accuracy](results/generalization/ridge_actor_scores.csv). Each clip was predicted by a model trained on other speakers. The speaker CSV reports accuracy as a fraction. Fold tables report percentages.

Run from the project root using the [configured Python 3.11 environment](../README.md#installation). The matrix cache lives in `.validation/generalization/`. Rebuild it after changes to the inputs or feature extraction.

```powershell
python prepare_generalization.py
python benchmark_generalization.py --workers 2
python report_generalization.py --overview
python benchmark_generalization.py --workers 2 --curves all_rbf_C2_g1 anova320_ridge_a1000 all_ridge_a100
python report_generalization.py
python refine_generalization.py
python compare_generalization.py
python verify_generalization.py
python -m unittest discover -s tests -t .
```

The curve command uses the configuration IDs printed by the overview for this dataset. The verification step recomputes both Ridge candidates using scikit-learn’s SelectKBest for the 320-feature variant and checks each training and validation accuracy against the saved ranking.
