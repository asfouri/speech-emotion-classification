"""Audio preprocessing steps applied before feature extraction."""

import librosa
import numpy as np
from scipy.signal import butter, istft, sosfiltfilt, stft


def _as_audio(waveform):
    """Return the waveform as a float array, rejecting empty or invalid audio."""
    waveform = np.asarray(waveform)
    if not np.issubdtype(waveform.dtype, np.floating):
        waveform = waveform.astype(np.float64)
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError("Audio must contain finite samples.")
    return waveform


def highpass_filter(waveform, sample_rate, cutoff_hz=80, order=4):
    """
    Remove low-frequency rumble below cutoff_hz.

    CREMA-D's background noise is mostly below 300 Hz, and part of it lies
    below 80 Hz, under the voice's fundamental frequency. A Butterworth
    high-pass filter removes that part without touching speech. It runs
    forwards and backwards (zero phase), so the waveform is not shifted in time.

    Parameters:
        waveform: NumPy array of samples, shape (samples,) or (channels, samples).
        sample_rate: Sampling rate in Hz.
        cutoff_hz: Frequency below which sound is attenuated.
        order: Filter steepness; 4 attenuates 24 dB per octave below the cutoff.

    Returns:
        Filtered waveform with the same shape and dtype as the input.
    """

    waveform = _as_audio(waveform)
    if not 0 < cutoff_hz < sample_rate / 2:
        raise ValueError(f"cutoff_hz must be between 0 and {sample_rate / 2} Hz.")

    sections = butter(order, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    filtered = sosfiltfilt(sections, waveform, axis=-1)
    return filtered.astype(waveform.dtype, copy=False)


def wiener_filter(waveform, sample_rate, noise_percentile=10, min_gain_db=-20, smoothing=0.98):
    """
    Reduce steady background noise with a Wiener filter.

    The noise spectrum is estimated from the quietest frames of the recording,
    so it suits CREMA-D's stationary background noise. Each time-frequency
    point is then scaled by how much louder it is than that noise: speech is
    kept, noise-only regions are turned down. The a priori SNR is estimated
    with the decision-directed method (Ephraim and Malah, 1984), which avoids
    the "musical noise" of plain spectral subtraction.

    Parameters:
        waveform: NumPy array of samples, shape (samples,) or (channels, samples).
        sample_rate: Sampling rate in Hz.
        noise_percentile: Frames at or below this energy percentile form the
            noise estimate.
        min_gain_db: Strongest attenuation allowed. It limits damage to quiet
            speech when a clip has no pauses and the noise is overestimated.
        smoothing: Decision-directed weight between 0 and 1; higher values give
            smoother results with fewer artefacts.

    Returns:
        Filtered waveform with the same shape and dtype as the input.
    """

    waveform = _as_audio(waveform)
    if not 0 < noise_percentile < 100:
        raise ValueError("noise_percentile must be between 0 and 100.")
    if min_gain_db > 0:
        raise ValueError("min_gain_db must be 0 or negative.")
    if not 0 <= smoothing < 1:
        raise ValueError("smoothing must be between 0 and 1.")

    # 32 ms frames with 75% overlap: 512 samples at 16 kHz.
    n_fft = 1 << int(np.ceil(np.log2(0.032 * sample_rate)))
    overlap = 3 * n_fft // 4
    min_gain = 10 ** (min_gain_db / 20)

    channels = np.atleast_2d(waveform)
    filtered = np.empty(channels.shape, dtype=np.float64)
    for index, channel in enumerate(channels):
        _, _, spectrum = stft(channel, sample_rate, nperseg=n_fft, noverlap=overlap)
        power = np.abs(spectrum) ** 2

        # Leave out digital silence (exact zeros), which would understate the noise.
        energy = power.sum(axis=0)
        candidates = energy > 1e-12 * max(energy.max(), 1e-30)
        if not candidates.any():
            filtered[index] = channel
            continue
        quiet = candidates & (energy <= np.percentile(energy[candidates], noise_percentile))
        noise = power[:, quiet].mean(axis=1) + 1e-20

        gain = np.empty_like(power)
        previous_clean = np.zeros(power.shape[0])
        for frame in range(power.shape[1]):
            posterior_snr = power[:, frame] / noise
            prior_snr = smoothing * previous_clean / noise + (1 - smoothing) * np.maximum(posterior_snr - 1, 0)
            gain[:, frame] = np.maximum(prior_snr / (1 + prior_snr), min_gain)
            previous_clean = gain[:, frame] ** 2 * power[:, frame]

        _, restored = istft(spectrum * gain, sample_rate, nperseg=n_fft, noverlap=overlap)
        length = channel.shape[-1]
        filtered[index] = np.pad(restored[:length], (0, max(0, length - restored.shape[-1])))

    return filtered.reshape(waveform.shape).astype(waveform.dtype, copy=False)


def reduce_noise(waveform, sample_rate, cutoff_hz=80, min_gain_db=-20):
    """
    Default noise reduction: high-pass filter, then Wiener filter.

    The high-pass removes rumble under the voice; the Wiener filter then
    reduces the steady background noise left in the voice range.
    """

    filtered = highpass_filter(waveform, sample_rate, cutoff_hz=cutoff_hz)
    return wiener_filter(filtered, sample_rate, min_gain_db=min_gain_db)


def silence_bounds(waveform, sample_rate, top_db=30, padding_ms=50, merge_gap_ms=150, min_sound_ms=100):
    """
    Find where speech starts and ends, as sample indices (start, end).

    1. The recording is cut into 25 ms frames (10 ms hop). Frames more than
       top_db below the loudest frame count as silence.
    2. Loud stretches closer together than merge_gap_ms are joined, so the
       short closures inside and between words do not break speech apart.
    3. Joined stretches shorter than min_sound_ms are ignored. These are
       isolated clicks or breaths at the edges; without this step one click
       before the speech would stop the silence before it from being trimmed.
    4. Speech runs from the first to the last remaining stretch; pauses
       between words are kept. padding_ms of extra audio is kept on each side
       so soft word onsets and endings (an "s", a breath) are not cut off.

    Returns (0, length) when no frame stands out, for example in pure silence.
    """

    waveform = _as_audio(waveform)
    if top_db <= 0:
        raise ValueError("top_db must be positive.")
    if min(padding_ms, merge_gap_ms, min_sound_ms) < 0:
        raise ValueError("padding_ms, merge_gap_ms and min_sound_ms must be 0 or positive.")

    length = waveform.shape[-1]
    frame_length = max(1, round(0.025 * sample_rate))
    hop_length = max(1, round(0.010 * sample_rate))
    loud = librosa.effects.split(waveform, top_db=top_db, frame_length=frame_length, hop_length=hop_length)
    if len(loud) == 0 or (len(loud) == 1 and loud[0][0] == 0 and loud[0][1] >= length):
        return 0, length

    merge_gap = merge_gap_ms / 1000 * sample_rate
    stretches = [[int(loud[0][0]), int(loud[0][1])]]
    for start, end in loud[1:]:
        if start - stretches[-1][1] < merge_gap:
            stretches[-1][1] = int(end)
        else:
            stretches.append([int(start), int(end)])

    min_sound = min_sound_ms / 1000 * sample_rate
    speech = [stretch for stretch in stretches if stretch[1] - stretch[0] >= min_sound] or stretches

    padding = round(padding_ms / 1000 * sample_rate)
    return max(0, speech[0][0] - padding), min(length, speech[-1][1] + padding)


def trim_silence(waveform, sample_rate, top_db=30, padding_ms=50, merge_gap_ms=150, min_sound_ms=100):
    """
    Remove silence at the start and end of a recording.

    Run it after reduce_noise(): with the background noise lowered, the silent
    edges stand out from the speech and are detected reliably. See
    silence_bounds() for the parameters.
    """

    start, end = silence_bounds(
        waveform, sample_rate, top_db=top_db, padding_ms=padding_ms,
        merge_gap_ms=merge_gap_ms, min_sound_ms=min_sound_ms,
    )
    return np.asarray(waveform)[..., start:end]


def preprocess_audio(waveform, sample_rate):
    """Default preprocessing chain: reduce_noise(), then trim_silence()."""

    return trim_silence(reduce_noise(waveform, sample_rate), sample_rate)
