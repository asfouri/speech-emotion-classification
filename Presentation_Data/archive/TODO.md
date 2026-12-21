# Before finishing the project

## Compare noise reduction methods on accuracy

**Current choice:** high-pass (80 Hz) + Wiener filter, via `reduce_noise()` in
`src/preprocessing.py`. It was chosen on audio quality (December 2026), not on
classification accuracy yet.

Once the training pipeline works, train and evaluate the classifier three
times, changing only the noise reduction step:

| Version | Code |
|---|---|
| Original (baseline) | no noise reduction |
| High-pass only | `highpass_filter(waveform, sample_rate)` |
| High-pass + Wiener (current) | `reduce_noise(waveform, sample_rate)` |

How to compare them fairly:

- Use the speaker-independent split in `data/splits.csv` (load it with
  `src.splits.load_splits()`): tune with the 5 training folds, and use the
  test actors only for the final numbers.
- Keep everything else identical: features, model, hyperparameter grid, folds
  and random seed.
- Report macro F1 and balanced accuracy as mean ± std over the folds, plus a
  confusion matrix for each version.
- Also evaluate each version on a test set with added noise, to show
  robustness.

What to check in the results:

- **Sad recall.** On very quiet sad speech the Wiener filter also removes
  about 1.7 dB of voice (measured on `1006_IEO_SAD_HI.wav`). If sad gets
  worse with the Wiener filter, try a gentler setting (`min_gain_db=-12`).
- If high-pass only scores the same as high-pass + Wiener, prefer the simpler
  one.
- Whichever wins, this comparison goes in the report's preprocessing section.

Background measurements on the four test recordings are in
`results/denoising/` (local only, not committed). Recreate them with
`python compare_denoising.py data/audio/<file>.wav`.

## Compare silence trimming on accuracy

**Current choice:** trim silence at both ends after noise reduction
(`preprocess_audio()` in `src/preprocessing.py`). With the cross-validation
setup above, compare "with trimming" against "without trimming".

Check for an emotion bias: the threshold is relative to each clip's loudest
part, so on all 7,441 recordings it removed on average 0.83 s from angry clips
but only 0.31 s from sad ones (December 2026 measurement). Quiet sad clips keep
more of their edges, so duration features may partly measure loudness rather
than speaking time. If duration-based features look suspiciously strong for
sad, compare them with and without trimming.

## Data fixes

- `1076_MTI_SAD_XX.wav` is completely silent (all zeros). It is still listed
  in `data/labels.csv` but left out of `data/splits.csv`; train from
  `splits.csv` so it is never used.
