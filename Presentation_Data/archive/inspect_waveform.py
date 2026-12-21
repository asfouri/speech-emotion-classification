from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.data import decode_audio


# 1. Locate the audio file
PROJECT_DIR = Path(__file__).resolve().parent

audio_path = (
    PROJECT_DIR / "data" / "audio" / "1001_DFA_ANG_XX.wav"
)

waveform, sample_rate = decode_audio(audio_path)


# 3. Inspect the audio
duration = waveform.shape[-1] / sample_rate

channels = 1 if waveform.ndim == 1 else waveform.shape[0]

print("Waveform shape:", waveform.shape)
print("Sample rate:", sample_rate, "Hz")
print("Duration:", duration, "seconds")
print("Channels:", channels)
print("First 10 samples:", waveform[..., :10])


# 4. Create the time axis
time = np.arange(waveform.shape[-1]) / sample_rate


# 5. Plot the waveform
plt.figure(figsize=(12, 4))

if waveform.ndim == 1:
    plt.plot(time, waveform)
else:
    for i, channel in enumerate(waveform):
        plt.plot(time, channel, label=f"Channel {i + 1}")

    plt.legend()

plt.title("Decoded Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.show()