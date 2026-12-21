# Consistent Python environment for our CREMA-D speech emotion ML project
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System dependency for reading WAV files through SoundFile
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Install packages before copying code so Docker can cache this layer.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Keep app code in the image; Compose also bind-mounts src/ for live edits.
COPY src/ ./src/
COPY inspect_waveform.py apply_highpass.py compare_denoising.py apply_trimming.py ./

# Compose overrides this with a long-running command for development.
CMD ["python", "-c", "print('CREMA-D environment ready')"]
