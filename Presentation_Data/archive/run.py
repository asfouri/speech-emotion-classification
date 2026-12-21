"""Run the project pipeline: check the setup, then build every derived file.

Steps, in order:
  check       Python version, pinned packages, and the CREMA-D recordings
  split       validate data/splits.csv (create it only if it is missing)
  preprocess  noise reduction + silence trimming -> data/processed/audio/
  features    121 acoustic features            -> data/processed/features.csv
  test        unit tests (only with --test)

A step is skipped when its output is newer than the code that produces it, so
rerunning is quick. After a git pull that changes src/preprocessing.py or
src/features.py, the affected steps run again on their own.

Examples:
  python run.py                    run everything that is out of date
  python run.py --test             also run the unit tests
  python run.py --force            redo preprocessing and features
  python run.py --steps check      only check the setup
"""

import argparse
import os
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
STEPS = ("check", "split", "preprocess", "features", "test")
LFS_POINTER = b"version https://git-lfs.github.com/spec/"


class SetupError(Exception):
    """A problem the user must fix before the pipeline can run."""


def header(number, total, title):
    print(f"\n[{number}/{total}] {title}", flush=True)


def newest(*paths):
    return max(path.stat().st_mtime for path in paths)


def is_fresh(output, *sources):
    """True if output exists and is newer than every source file."""
    return output.is_file() and output.stat().st_mtime >= newest(*sources)


def run_script(script, *arguments):
    """Run one of the project scripts with this Python, streaming its output."""
    command = [sys.executable, "-W", "ignore", str(PROJECT_DIR / script), *arguments]
    if subprocess.run(command, cwd=PROJECT_DIR).returncode != 0:
        raise SetupError(f"{script} failed; see the messages above.")


def check_environment():
    if sys.version_info[:2] != (3, 11):
        print(f"  Warning: Python {sys.version.split()[0]}; the project is pinned to Python 3.11.")
    else:
        print(f"  Python {sys.version.split()[0]}")
    if sys.prefix == sys.base_prefix:
        print("  Warning: no virtual environment is active. Run .venv\\Scripts\\Activate.ps1 first.")

    missing, different = [], []
    for line in (PROJECT_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" not in line:
            continue
        name, wanted = line.split("==")
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
            continue
        if installed != wanted:
            different.append(f"{name} {installed} (pinned {wanted})")
    if missing:
        raise SetupError(f"Missing packages: {', '.join(missing)}. Run: python -m pip install -r requirements.txt")
    if different:
        print(f"  Warning: versions differ from requirements.txt: {'; '.join(different)}")
    else:
        print("  All pinned packages installed")


def check_data():
    labels = DATA_DIR / "labels.csv"
    if not labels.is_file():
        raise SetupError(f"{labels} is missing.")
    names = [line.split(",")[0] for line in labels.read_text(encoding="utf-8").splitlines()[1:] if line]

    audio = DATA_DIR / "audio"
    missing = [name for name in names if not (audio / name).is_file()]
    if missing:
        raise SetupError(f"{len(missing)} of {len(names)} recordings are missing from {audio} "
                         f"(first: {missing[0]}). Copy the CREMA-D WAV files there.")
    pointers = 0
    for name in names:
        with open(audio / name, "rb") as stream:
            pointers += stream.read(len(LFS_POINTER)) == LFS_POINTER
    if pointers:
        raise SetupError(f"{pointers} files in {audio} are Git LFS pointers, not audio. "
                         "Download the real WAV files.")
    print(f"  {len(names)} recordings found in data/audio/")


def step_split():
    splits = DATA_DIR / "splits.csv"
    if not splits.is_file():
        print("  data/splits.csv is missing; creating it (seed 42).")
        run_script("make_splits.py")
    sys.path.insert(0, str(PROJECT_DIR))
    from src.splits import load_splits

    table = load_splits(splits)
    test_actors = table.loc[table["split"] == "test", "actor"].nunique()
    print(f"  data/splits.csv is valid: {len(table)} recordings, {table['actor'].nunique()} actors, "
          f"{test_actors} in the test set, {table['fold'].max() + 1} folds")


def step_preprocess(force, workers):
    report = PROCESSED_DIR / "preprocessing.csv"
    sources = [PROJECT_DIR / "src" / "preprocessing.py", PROJECT_DIR / "src" / "data.py",
               PROJECT_DIR / "preprocess_dataset.py", DATA_DIR / "splits.csv"]
    expected = sum(1 for _ in open(DATA_DIR / "splits.csv", encoding="utf-8")) - 1
    present = len(list((PROCESSED_DIR / "audio").glob("*.wav"))) if (PROCESSED_DIR / "audio").is_dir() else 0
    if not force and present == expected and is_fresh(report, *sources):
        print(f"  Up to date ({present} recordings in data/processed/audio/); skipped. Use --force to redo.")
        return
    print("  Running preprocess_dataset.py (about 1 minute on 8 cores)...")
    run_script("preprocess_dataset.py", "--workers", str(workers))


def step_features(force, workers):
    output = PROCESSED_DIR / "features.csv"
    sources = [PROJECT_DIR / "src" / "features.py", PROJECT_DIR / "extract_features.py",
               PROCESSED_DIR / "preprocessing.csv"]
    if not force and is_fresh(output, *sources):
        print("  Up to date (data/processed/features.csv); skipped. Use --force to redo.")
        return
    print("  Running extract_features.py (about 8 minutes on 8 cores)...")
    run_script("extract_features.py", "--workers", str(workers))


def step_test():
    command = [sys.executable, "-W", "ignore", "-m", "unittest", "discover", "-s", "tests", "-t", "."]
    if subprocess.run(command, cwd=PROJECT_DIR).returncode != 0:
        raise SetupError("Some unit tests failed; see the messages above.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", nargs="+", choices=STEPS, help="Run only these steps")
    parser.add_argument("--test", action="store_true", help="Also run the unit tests")
    parser.add_argument("--force", action="store_true", help="Redo preprocessing and features even if up to date")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="Parallel processes (default: all cores)")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # keep messages in order when output is piped

    selected = args.steps or [step for step in STEPS if step != "test" or args.test]
    titles = {"check": "Checking the setup", "split": "Checking the speaker split",
              "preprocess": "Preprocessing the recordings", "features": "Extracting features",
              "test": "Running the unit tests"}
    actions = {"check": lambda: (check_environment(), check_data()), "split": step_split,
               "preprocess": lambda: step_preprocess(args.force, args.workers),
               "features": lambda: step_features(args.force, args.workers), "test": step_test}

    started = time.perf_counter()
    try:
        for number, step in enumerate(selected, start=1):
            header(number, len(selected), titles[step])
            actions[step]()
    except SetupError as error:
        parser.exit(1, f"\nStopped: {error}\n")

    print(f"\nDone in {time.perf_counter() - started:.0f} s.")
    if "features" in selected:
        print("Load the results with: from src.features import load_features; table = load_features()")


if __name__ == "__main__":
    main()
