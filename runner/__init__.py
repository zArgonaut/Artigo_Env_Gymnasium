"""Training runners (SDD 13, AMD-006); never imported by the ``artigo_env`` package.

Importing this package caps the BLAS/OpenMP thread pools at one thread per process before NumPy
loads. Several trainings and vectorized environments run in parallel; with the default pools
each process reserves about 480 MB and oversubscribes the CPU. Set the variables explicitly
to override.
"""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
