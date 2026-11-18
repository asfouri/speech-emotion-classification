# CREMA-D Docker setup

The repository includes the Docker configuration, source code, entry points, and `configs/config.yaml`. See `README.md` for label preparation and pipeline settings.

## 1. Start

Make sure Docker Desktop is running, then open PowerShell:

```powershell
cd D:\Projects\Integrated_Project\speech-emotion-classification
docker compose up -d --build
```

## 2. Check that Python + ML libraries work

```powershell
docker compose exec ml python -c "import librosa, sklearn; print('Librosa:', librosa.__version__, 'Sklearn:', sklearn.__version__)"
```

## 3. Check access to your data

```powershell
docker compose exec ml ls /app/data
```

Anything inside your local `data/` appears at `/app/data/` in the container. If your actual WAV files are in `data/CREMA-D/AudioWAV/`, the container sees them at `/app/data/CREMA-D/AudioWAV/`. The container can read but not modify `data/`.

## 4. Run training and prediction

Prepare `data/audio/` and `data/labels.csv` as described in `README.md`, then run:

```powershell
docker compose exec ml python main.py
docker compose exec ml python test.py data/audio/example.wav
```

Saved models and evaluation results appear in your local `models/` and `results/` folders. Edits to `src/`, `configs/`, `main.py`, and `test.py` appear in the running container immediately.

## 5. Stop

```powershell
docker compose down
```

## Team sharing

Commit the project configuration, code, and labels manifest to GitHub. Do **not** commit the recordings, generated models, or evaluation outputs. Each teammate clones the repo, obtains matching recordings separately, and runs `docker compose up -d --build`. For more reproducibility, a team can share a built image tagged with a digest, too.
