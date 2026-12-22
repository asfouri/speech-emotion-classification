# Extracted features

> Record of a past experiment. The scripts it names are no longer in the project, see the [index](README.md).

This document explains the 121 features in `data/processed/features.csv`,
produced by `src/features.py` from the preprocessed recordings (noise
reduction and silence trimming). Each row is one recording; the first column
is `filename`, and the other 121 columns are described below.

## How the features are computed

1. **Framing.** Each recording is cut into short overlapping frames: 25 ms
   long, starting every 10 ms. Speech is roughly stable over 25 ms, so each
   frame can be measured on its own.
2. **Frame-level measurement.** Every descriptor (an MFCC, the loudness, the
   pitch, …) is computed for every frame. A 2 s recording gives about 200
   values per descriptor.
3. **Summary over the clip.** Those values are summarised with statistics,
   mostly the **mean** (the typical value) and the **standard deviation**
   (how much it varies). This gives the same number of features for every
   recording, whatever its length.

**Column names** start with the feature group, then the descriptor, then the
statistic: `spec_centroid_mean` is the mean of the spectral centroid.

| Group | Columns | Describes |
|---|---|---|
| [`mfcc_`](#1-mfcc-voice-timbre-78-features) | 78 | The shape of the spectrum (timbre) and how fast it changes |
| [`spec_`](#2-spectral-shape-26-features) | 26 | Brightness, noisiness and clarity of the sound |
| [`energy_`](#3-energy-loudness-5-features) | 5 | Loudness |
| [`pitch_`](#4-pitch-voice-melody-7-features) | 7 | Voice pitch, its range and its movement |
| [`timing_`](#5-timing-and-rhythm-5-features) | 5 | Duration, pauses and rhythm |

### Reading the tables

For each feature, the tables give:

- **Median per emotion:** the typical value for angry (ANG), disgust (DIS),
  fear (FEA), happy (HAP), neutral (NEU) and sad (SAD) recordings.
- **Rank:** how well the feature separates the six emotions *on its own*,
  from 1 (best) to 121 (weakest), using an ANOVA F-test.

Both were computed on the training actors only (5,889 recordings); the test
actors were not looked at. A low rank does not make a feature useless: it may
still help in combination with others. Testing that is the job of the feature
selection step.

---

## 1. MFCC: voice timbre (78 features)

**Mel-frequency cepstral coefficients** describe the overall shape of the
spectrum, the "colour" of the sound, in a compact form modelled on human
hearing. They are the most widely used features in speech processing.

**How they are computed:** for each frame, the spectrum (512-point FFT) is
passed through 40 filters spaced like human pitch perception (the mel scale),
converted to decibels, and compressed with a discrete cosine transform into 13
coefficients.

**What each coefficient means:**

| Coefficient | Captures |
|---|---|
| `mfcc_1` | Overall energy of the frame: loud vs quiet |
| `mfcc_2` | Spectral tilt: balance between low and high frequencies (dark vs bright voice) |
| `mfcc_3` to `mfcc_5` | Broad spectral shape: vowel colour, vocal tension |
| `mfcc_6` to `mfcc_13` | Finer spectral detail: articulation, voice quality |

**Three versions of each coefficient:**

| Columns | Version | Meaning |
|---|---|---|
| `mfcc_1_mean` … `mfcc_13_std` (26) | The coefficients | The spectral shape itself |
| `mfcc_d1_mean` … `mfcc_d13_std` (26) | Deltas | How fast the shape changes from frame to frame (velocity), over a ±40 ms window |
| `mfcc_dd1_mean` … `mfcc_dd13_std` (26) | Delta-deltas | How fast that change itself changes (acceleration) |

Each has a `_mean` and a `_std` column: 13 coefficients × 3 versions × 2
statistics = 78 features.

**Emotion link:** emotions change the voice's timbre (a tense, angry voice
has more high-frequency energy; a sad voice is softer and darker) and its
dynamics (angry and happy speech moves fast, sad speech slowly).

**In our data:**

| Feature | ANG | DIS | FEA | HAP | NEU | SAD | Rank |
|---|---|---|---|---|---|---|---|
| `mfcc_1_mean` (overall energy) | −210 | −332 | −322 | −263 | −333 | −382 | **1** |
| `mfcc_2_mean` (spectral tilt) | 55.3 | 65.8 | 63.3 | 64.9 | 71.9 | 70.0 | 26 |
| `mfcc_d1_std` (energy change speed) | 12.0 | 9.1 | 8.9 | 10.5 | 9.6 | 7.2 | 4 |

- `mfcc_1_mean` is the single strongest feature: it tracks loudness, which
  is the clearest emotion cue in CREMA-D.
- The plain coefficients are the strongest version (median rank 46), then the
  deltas (69), then the delta-deltas (82).
- Other top MFCC features: `mfcc_3_mean` (rank 5), `mfcc_dd1_std` (7),
  `mfcc_5_mean` (8), `mfcc_d1_mean` (9), `mfcc_6_mean` (10), `mfcc_8_mean` (11).

---

## 2. Spectral shape (26 features)

These describe the frequency content of each frame with simple, interpretable
numbers. Each has a `_mean` and a `_std` column.

| Feature | What it measures | Unit |
|---|---|---|
| `spec_centroid` | Centre of gravity of the spectrum: where the energy is on average. High = bright, sharp sound | Hz |
| `spec_bandwidth` | How widely the energy spreads around the centroid | Hz |
| `spec_rolloff` | Frequency below which 85% of the energy lies | Hz |
| `spec_flatness` | How noise-like the sound is: 0 = pure tone, 1 = white noise. Breathy voices are flatter | 0–1 |
| `spec_contrast1` … `spec_contrast7` | Difference between spectral peaks and valleys in 7 frequency bands: 0–100, 100–200, 200–400, 400–800, 800–1600, 1600–3200 and 3200–8000 Hz. High = clear harmonics, low = noisy or breathy | dB |
| `spec_zcr` | Zero-crossing rate: share of samples where the waveform changes sign. High for noisy sounds ("s", "f", breath) | 0–1 |
| `spec_flux` | How much the spectrum changes from one frame to the next (positive changes of the mel spectrum). High = lively, energetic speech | — |

**In our data:**

| Feature | ANG | DIS | FEA | HAP | NEU | SAD | Rank |
|---|---|---|---|---|---|---|---|
| `spec_centroid_mean` | 1655 | 1385 | 1342 | 1379 | 1204 | 1159 | 21 |
| `spec_centroid_std` | 857 | 902 | 830 | 773 | 811 | 792 | 105 |
| `spec_bandwidth_mean` | 1537 | 1479 | 1525 | 1455 | 1396 | 1480 | 50 |
| `spec_bandwidth_std` | 441 | 498 | 474 | 477 | 514 | 518 | 39 |
| `spec_rolloff_mean` | 3017 | 2499 | 2481 | 2546 | 2247 | 2181 | 18 |
| `spec_rolloff_std` | 1638 | 1770 | 1700 | 1622 | 1720 | 1711 | 90 |
| `spec_flatness_mean` | 0.024 | 0.015 | 0.015 | 0.014 | 0.010 | 0.009 | 27 |
| `spec_flatness_std` | 0.048 | 0.035 | 0.034 | 0.030 | 0.025 | 0.022 | 25 |
| `spec_contrast1_mean` | 8.01 | 8.55 | 8.12 | 8.37 | 8.88 | 8.53 | 64 |
| `spec_contrast1_std` | 4.86 | 4.76 | 4.72 | 4.86 | 4.81 | 4.67 | 104 |
| `spec_contrast2_mean` | 7.34 | 6.02 | 6.13 | 6.55 | 6.18 | 5.66 | 34 |
| `spec_contrast2_std` | 4.26 | 3.89 | 3.83 | 4.08 | 3.97 | 3.73 | 51 |
| `spec_contrast3_mean` | 11.1 | 10.3 | 11.4 | 10.8 | 10.3 | 10.7 | 42 |
| `spec_contrast3_std` | 4.45 | 4.30 | 4.52 | 4.41 | 4.27 | 4.44 | 67 |
| `spec_contrast4_mean` | 15.3 | 14.0 | 14.5 | 15.1 | 14.5 | 13.7 | 31 |
| `spec_contrast4_std` | 5.05 | 4.79 | 4.99 | 5.03 | 5.04 | 4.89 | 100 |
| `spec_contrast5_mean` | 16.9 | 16.3 | 16.3 | 16.8 | 16.5 | 15.8 | 69 |
| `spec_contrast5_std` | 5.24 | 5.18 | 5.21 | 5.10 | 5.16 | 5.21 | 121 |
| `spec_contrast6_mean` | 19.3 | 19.1 | 18.8 | 19.6 | 19.4 | 18.5 | 47 |
| `spec_contrast6_std` | 4.94 | 5.38 | 5.22 | 5.16 | 5.37 | 5.50 | 38 |
| `spec_contrast7_mean` | 21.9 | 20.8 | 20.4 | 22.0 | 21.2 | 19.4 | 13 |
| `spec_contrast7_std` | 4.18 | 4.83 | 4.63 | 4.66 | 5.03 | 4.81 | 109 |
| `spec_zcr_mean` | 0.126 | 0.104 | 0.093 | 0.100 | 0.084 | 0.074 | 23 |
| `spec_zcr_std` | 0.098 | 0.105 | 0.091 | 0.079 | 0.083 | 0.083 | 97 |
| `spec_flux_mean` | 1.77 | 1.64 | 1.65 | 1.73 | 1.65 | 1.59 | 15 |
| `spec_flux_std` | 2.15 | 1.68 | 1.64 | 1.93 | 1.76 | 1.37 | 6 |

- **Angry is the brightest emotion** (highest centroid, rolloff, zero-crossing
  rate and flatness) and **sad the darkest**. That matches the tense, effortful
  voice of anger and the soft voice of sadness.
- `spec_flux_std` (rank 6) separates energetic emotions (angry, happy) from
  calm ones (sad).
- `spec_contrast5_std` is the weakest feature in the whole set (rank 121).

---

## 3. Energy: loudness (5 features)

Loudness is measured per frame as the RMS (root mean square) of the samples,
in dBFS: 0 dB is the loudest level a recording can hold, and quieter sounds
are negative. **The level is absolute**: recordings were deliberately not
volume-normalised, because loudness is one of the strongest emotion cues.

| Feature | What it measures | ANG | DIS | FEA | HAP | NEU | SAD | Rank |
|---|---|---|---|---|---|---|---|---|
| `energy_mean_db` | Average loudness | −28.3 | −43.3 | −41.0 | −34.2 | −42.9 | −49.5 | **3** |
| `energy_std_db` | How much loudness varies | 11.1 | 10.9 | 11.0 | 10.9 | 11.3 | 10.8 | 89 |
| `energy_max_db` | Loudest frame | −11.9 | −24.1 | −22.9 | −18.6 | −24.6 | −29.4 | **2** |
| `energy_range_db` | Dynamic range: 95th minus 5th percentile | 34.4 | 34.4 | 35.0 | 35.0 | 36.1 | 33.9 | 85 |
| `energy_high_ratio` | Share of frames within 10 dB of the loudest | 0.33 | 0.27 | 0.30 | 0.34 | 0.29 | 0.25 | 41 |

- **Angry recordings are about 21 dB louder than sad ones** on average. Peak
  and average loudness are the 2nd and 3rd strongest features.
- Loudness *variation* and *range* are similar for all emotions, so they are
  weak on their own.

---

## 4. Pitch: voice melody (7 features)

**Pitch** (the fundamental frequency, F0) is how high or low the voice
sounds: the rate at which the vocal folds vibrate. It is measured with the
**pYIN** algorithm (`librosa.pyin`) between 80 and 600 Hz, on 64 ms windows
every 10 ms.

- Only **voiced** frames count (vowels and voiced consonants such as "m",
  "v"); silent and noisy frames ("s", "f", pauses) have no pitch.
- The 80 Hz minimum prevents the tracker from mistaking low rumble for a
  voice, which happened on `1087_IWW_FEA_XX.wav` with a lower minimum.
- Values in **semitones** (st) are relative to the speaker's own median
  pitch, so they describe pitch *movement* comparably for low and high voices.
  12 semitones = one octave (a doubling of frequency).

| Feature | What it measures | Unit |
|---|---|---|
| `pitch_mean_hz` | Average pitch | Hz |
| `pitch_p5_hz` | Low end of the pitch: 5th percentile | Hz |
| `pitch_p95_hz` | High end of the pitch: 95th percentile | Hz |
| `pitch_range_st` | Pitch range between the low and high ends | semitones |
| `pitch_std_st` | Pitch variation: monotone (low) vs lively (high) | semitones |
| `pitch_slope_st_per_s` | Overall pitch trend: rising (positive) or falling (negative) over the sentence | semitones per second |
| `pitch_voiced_ratio` | Share of frames with a detectable pitch | 0–1 |

**In our data:**

| Feature | ANG | DIS | FEA | HAP | NEU | SAD | Rank |
|---|---|---|---|---|---|---|---|
| `pitch_mean_hz` | 229 | 187 | 208 | 220 | 180 | 189 | 16 |
| `pitch_p5_hz` | 180 | 138 | 168 | 165 | 131 | 131 | 22 |
| `pitch_p95_hz` | 285 | 230 | 240 | 281 | 230 | 230 | 17 |
| `pitch_range_st` | 7.47 | 8.00 | 7.04 | 9.23 | 7.50 | 7.85 | 94 |
| `pitch_std_st` | 2.37 | 2.60 | 2.27 | 2.93 | 2.45 | 2.59 | 88 |
| `pitch_slope_st_per_s` | −0.77 | −0.85 | −0.55 | +0.31 | −1.91 | −0.60 | 98 |
| `pitch_voiced_ratio` | 0.61 | 0.47 | 0.63 | 0.60 | 0.57 | 0.53 | 44 |

- **Angry, happy and fear are spoken higher;** neutral and disgust lowest.
- **Happy has the widest, liveliest pitch** and is the only emotion whose
  pitch tends to rise across the sentence; neutral falls the most.
- Absolute pitch also depends strongly on the speaker (low voices around
  100–160 Hz, high voices around 160–240 Hz in neutral speech), which limits
  how well it separates emotions across speakers.

**Missing values:** 116 recordings (1.6%) have fewer than 3 voiced frames,
so all pitch features except `pitch_voiced_ratio` are empty (NaN). 19 of
them belong to actor 1001, whose voice pYIN never rates as confidently voiced.
Fill them inside the model pipeline (for example with `SimpleImputer`),
fitted on the training folds only.

---

## 5. Timing and rhythm (5 features)

These describe how the sentence unfolds in time. All recordings in CREMA-D
use the same 12 sentences, so differences in timing come from how the
sentence is spoken.

| Feature | What it measures | Unit |
|---|---|---|
| `timing_duration_s` | Length of the recording after silence trimming: how long the sentence took | seconds |
| `timing_pause_ratio` | Share of frames that are pauses (more than 30 dB below the loudest frame, the same rule as silence trimming) | 0–1 |
| `timing_pause_count` | Number of pauses of at least 100 ms | count |
| `timing_voiced_rate` | Number of voiced stretches (at least 30 ms) per second: a rough rhythm measure | per second |
| `timing_voiced_mean_s` | Average length of a voiced stretch: drawn-out vs clipped sounds | seconds |

**In our data:**

| Feature | ANG | DIS | FEA | HAP | NEU | SAD | Rank |
|---|---|---|---|---|---|---|---|
| `timing_duration_s` | 1.70 | 2.13 | 1.79 | 1.55 | 1.90 | 2.25 | 12 |
| `timing_pause_ratio` | 0.11 | 0.17 | 0.15 | 0.12 | 0.18 | 0.20 | 33 |
| `timing_pause_count` | 0 | 1 | 0 | 0 | 1 | 1 | 30 |
| `timing_voiced_rate` | 2.04 | 2.01 | 2.31 | 2.17 | 2.28 | 2.50 | 77 |
| `timing_voiced_mean_s` | 0.27 | 0.20 | 0.24 | 0.24 | 0.22 | 0.20 | 55 |

- **Happy is spoken fastest, sad and disgust slowest,** and sad has the most
  pauses.
- **Caution:** silence trimming removes less from quiet recordings (0.31 s on
  average for sad against 0.83 s for angry), so part of sad's longer duration
  and higher pause ratio may come from loudness rather than speaking time.
  See `TODO.md`.
- **There is no speaking-rate (syllables per second) feature.** Counting
  syllables from energy peaks matched the real syllable counts of the 12
  sentences poorly (correlation about 0.3), so the voiced-stretch measures are
  used instead.

---

## Summary: which features separate emotions best on their own

| Rank | Feature | Group |
|---|---|---|
| 1 | `mfcc_1_mean` | MFCC (overall energy) |
| 2 | `energy_max_db` | Energy |
| 3 | `energy_mean_db` | Energy |
| 4 | `mfcc_d1_std` | MFCC delta |
| 5 | `mfcc_3_mean` | MFCC |
| 6 | `spec_flux_std` | Spectral |
| 7 | `mfcc_dd1_std` | MFCC delta-delta |
| 12 | `timing_duration_s` | Timing (best of its group) |
| 16 | `pitch_mean_hz` | Pitch (best of its group) |

**Loudness dominates:** the three strongest features all measure it. Every
group contributes at least one feature in the top 20, and only 5 of the 121
features are weak on their own (p > 0.01).

## Using the features

```python
from src.features import feature_columns, load_features

table = load_features()                       # features + actor, emotion, split, fold
X = table[feature_columns(table)]             # all 121 features
X_prosody = table[feature_columns(table, ["pitch", "timing", "energy"])]
y = table["emotion"]
```

Scale the features (for example `StandardScaler`) and fill missing pitch
values inside a scikit-learn `Pipeline`, so both are fitted on the training
folds only.
