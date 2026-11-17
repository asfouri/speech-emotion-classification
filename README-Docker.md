# CREMA-D Docker setup

Put `Dockerfile`, `compose.yaml`, `requirements.txt`, and `.dockerignore` in the root of your **existing** `speech-emotion-classification/` project, next to the `data/`, `models/`, and `src/` folders. Do not replace these folders.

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

## 4. Run your project scripts later

Once you create, for example, `src/train.py`, run:

```powershell
docker compose exec ml python src/train.py
```

Anything saved to `/app/models/` appears in your local `models/` folder. Edits to your local `src/` folder appear in the running container immediately.

## 5. Stop

```powershell
docker compose down
```

## Team sharing

Commit the four config files and the code to GitHub. Do **not** commit the dataset or generated models. Each teammate clones the repo, obtains CREMA-D into `data/` separately, and runs `docker compose up -d --build`. For more reproducibility, a team can share a built image tagged with a digest, too.
