# CREMA-D Docker setup

Use Docker Desktop with Linux containers. Run the commands below from the
speech-emotion-classification directory.

## Start the development container

```powershell
docker compose up -d --build
```

## Check Python and the data mount

```powershell
docker compose exec ml python -c "import librosa, sklearn; print('Librosa:', librosa.__version__, 'Scikit-learn:', sklearn.__version__)"
docker compose exec ml ls /app/data
```

The container sees local `data/` at `/app/data/` with read-only access. Use the
host to prepare the recordings and label manifest. The `models/` and `results/`
directories are writable mounts for future runs.

## Decode a sample

With the CREMA-D WAVs in `data/audio/`, decode a sample and print its shape
and original sample rate.

```powershell
docker compose exec ml python -c "from src.data import decode_audio; waveform, rate = decode_audio('data/audio/1001_DFA_ANG_XX.wav'); print(waveform.shape, rate)"
```

## Apply the high-pass filter

The filtered WAV and comparison plot are written to `results/highpass/`, which
is mounted back to the host.

```powershell
docker compose exec ml python apply_highpass.py data/audio/1087_IWW_FEA_XX.wav
```

## Compare noise reduction methods

The three versions and a spectrogram comparison are written to
`results/denoising/<recording>/`.

```powershell
docker compose exec ml python compare_denoising.py data/audio/1006_IEO_SAD_HI.wav
```

## Trim silence

The trimmed WAV and a plot are written to `results/trimming/`.

```powershell
docker compose exec ml python apply_trimming.py data/audio/1057_IEO_FEA_HI.wav
```

## Stop

```powershell
docker compose down
```
