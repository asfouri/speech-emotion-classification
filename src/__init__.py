"""Speech emotion classification with classical machine learning."""
import os

# One thread per process, set before NumPy loads: extraction already runs in parallel processes.
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
