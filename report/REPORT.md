# How audio representation affected emotion classification

**Question.** Which choices before the classifier help it recognize the expressed emotion of a speaker it has never heard?

**Finding.** The largest improvement in the matched feature comparison came from preserving how a voice changes over time. Summarizing three consecutive sections of each recording raised the weighted SVM's mean validation accuracy from 57.99% to 60.56%. Adding openSMILE descriptors raised it to 60.85%.

## Data and evaluation

CREMA-D contains 7,442 acted recordings from 91 speakers. We excluded one silent recording, `1076_MTI_SAD_XX.wav`. We reserved 19 actors for the final comparison and divided the other 72 actors into five validation folds. No speaker crossed a partition. File names, actor IDs, labels and fold numbers were excluded from the model inputs.

| Emotion | Training and validation | Held-out test |
|---|---:|---:|
| Angry | 1,006 | 265 |
| Disgust | 1,006 | 265 |
| Fear | 1,006 | 265 |
| Happy | 1,006 | 265 |
| Neutral | 860 | 227 |
| Sad | 1,005 | 265 |
| **Total** | **5,889** | **1,552** |

Neutral speech was slightly underrepresented. In the 121-feature high-pass SVM, balanced class weights changed validation accuracy from 56.90% to 56.44% and balanced accuracy from 57.02% to 56.63%. We kept the original class distribution. Augmenting the training clips with noise, pitch, speed or volume changes gave no clear gain on normal recordings: Ridge scored 59.70% without augmentation and at most 60.09% with it. Noisy training copies raised accuracy on noisy recordings from 55.54% to 58.92%, with a gain in all five folds. See the [augmentation results](../experiments/results/augmentation/augmentation_results.csv).

## From WAV to 320 features

1. Convert audio to 16 kHz mono. Apply a fourth-order 80 Hz high-pass filter. Process one branch directly and apply Wiener noise reduction to the second branch. Trim quiet edges in each branch, preserving internal pauses.
2. Compute 121 whole-clip features per branch from MFCCs and their derivatives, spectral shape, energy, pitch and timing. Together these give 242 features. The 121-feature high-pass model scored 56.90% and the corresponding Wiener model scored 56.03%. Combining branches and tuning the SVM raised accuracy to 57.99%. Both the inputs and the classifier settings changed in that comparison.
3. Split the Wiener branch into thirds. Compute the mean and standard deviation of 18 frame-level descriptors per third, adding 108 features. Add 88 eGeMAPSv02 functionals and the 128 highest-ranked of 6,373 ComParE 2016 functionals using training-only ANOVA F scores. This produces 566 inputs.
4. Fit median imputation and standardization. Multiply the 34 original energy, pitch and timing columns by 1.5. Rank nonconstant columns by ANOVA F score and keep [320 features](../results/ridge_320/feature_order.txt). Relearn all data-dependent steps on the training speakers of each fold.
5. Fit a six-class RidgeClassifier with alpha 100 and the Cholesky solver. For the final test, refit the entire pipeline on all 5,889 development clips.

![Feature comparison](../experiments/figures/01_features.png)

## Choosing the model

We compared [acoustic setups](../experiments/results/benchmark/ranked_setups.csv), [temporal and openSMILE features](../experiments/results/temporal_smile/ranked_setups.csv) and [regularization and feature reduction](../experiments/results/generalization/all_ranked.csv). LazyPredict helped screen classical classifiers. The comparison below reports arithmetic means of five speaker folds. The gap is the mean difference between the training and validation scores from the same fits.

| Configuration | Mean training | Mean validation | Gap in points |
|---|---:|---:|---:|
| RBF SVM, 566 inputs | 90.68% | 60.85% | 29.83 |
| RBF SVM, 220 PCA components | 89.04% | 60.43% | 28.60 |
| Ridge, 566 inputs, alpha 100 | 72.06% | 60.12% | 11.94 |
| **Ridge, 320 inputs, alpha 100** | **66.92%** | **59.70%** | **7.22** |
| Ridge, 320 inputs, alpha 1000 | 62.88% | 58.47% | 4.41 |

The SVM led on validation accuracy. We selected Ridge with 320 features because reducing the gap to 7.22 points cost only 1.15 validation points. Increasing regularization further reduced accuracy. A smaller gap by itself does not establish better generalization.

## Results on the 19 held-out actors

| Classifier | Correct | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| 566-feature SVM | 911 | 58.70% | 58.79% | 58.71% |
| 320-feature Ridge | 914 | 58.89% | 58.94% | 58.71% |

Ridge achieved 66.24% training accuracy on the full development set. Its [five-fold accuracy](../results/ridge_320/validation_folds.csv) was 59.70%. Balanced accuracy averages recall across emotions. Macro F1 averages the six class F1 scores. Ridge was ahead on nine actors, the SVM on nine, and one tied. The three-clip advantage is too small to claim a consistent improvement across speakers.

![Ridge confusion matrix](../results/ridge_320/confusion_matrix.png)

Anger had the highest recall (201 of 265, 75.85%). The most common error was predicting sadness for fear (49 of 265 fear recordings). See the [per-class scores](../results/ridge_320/classification_report.csv), [per-actor scores](../results/ridge_320/actor_scores.csv) and [individual predictions](../results/ridge_320/predictions.csv).

**Limits.** The same 19 actors were used to compare multiple models. These results describe acted CREMA-D speech. Performance on spontaneous speech, different recording conditions and other populations requires separate evaluation.

## Sources

- Cao et al. (2014). [CREMA-D, Crowd-sourced Emotional Multimodal Actors Dataset](https://doi.org/10.1109/TAFFC.2014.2336244). IEEE Transactions on Affective Computing, 5(4), 377–390. [Dataset license](../data/CREMA-D-LICENSE.txt).
- Eyben, Wöllmer and Schuller (2010). [openSMILE – The Munich Versatile and Fast Open-Source Audio Feature Extractor](https://github.com/audeering/opensmile-python#citing). ACM Multimedia, 1459–1462. The package is installed as a dependency for academic research. See the [openSMILE license](https://github.com/audeering/opensmile-python/blob/main/LICENSE).
