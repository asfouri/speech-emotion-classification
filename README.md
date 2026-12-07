# Speech emotion classification

This workspace contains the CREMA-D input manifest and a waveform inspection
tool for the speech emotion classification project.

## Setup

Use Python 3.11 with the pinned dependencies.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For the container environment, see [Docker setup](README-Docker.md).

## Data

The supplied `data/labels.csv` maps 7,442 CREMA-D filenames to six emotion
labels. Keep the matching WAV recordings in `data/audio/`. Filenames in the
manifest are relative to that directory.

Use actual WAV recordings. A small text file beginning with
`version https://git-lfs.github.com/spec/v1` is a Git LFS pointer and must be
replaced with its audio content before decoding.

## Inspect a waveform

From the project directory, run the inspection script to print sample metadata
and plot the local sample recording `1001_DFA_ANG_XX.wav`.

```powershell
python inspect_waveform.py
```
