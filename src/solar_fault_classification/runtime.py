"""Reproducibility and environment defaults shared by every command.

CPU is the default device so results reproduce; the thread count is fixed because float
reductions can differ with the number of threads.
"""

from __future__ import annotations

import os
import random

from .paths import CACHE

MAIN_SEED = 20261215  # the project's main seed
DEFAULT_THREADS = 4  # the M5's performance cores; measured against 10 in the setup check

# Thread-pool variables of the math libraries. numpy, scipy and torch on macOS use Apple
# Accelerate, which threadpoolctl cannot see or limit, and its results (e.g. PCA) change with
# its thread count; so the pools are pinned through the environment before numpy is imported.
# S2's check: torch speed and features are unchanged by these settings (torch keeps its own
# DEFAULT_THREADS intra-op pool), so one pinned environment serves every command.
MATH_THREAD_VARS = (
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def pin_math_threads() -> dict[str, str]:
    """Pin BLAS/OpenMP pools to one thread. Call before numpy is imported (cli.main does)."""
    for var in MATH_THREAD_VARS:
        os.environ[var] = "1"
    return math_thread_env()


def math_thread_env() -> dict[str, str]:
    """The thread settings in force, recorded next to models and feature caches."""
    return {var: os.environ.get(var, "") for var in MATH_THREAD_VARS}


def set_offline() -> None:
    """Load every pretrained model from local files only."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def set_cache_dirs() -> None:
    """Point caches the session hook does not cover into ./.cache (setdefault keeps overrides)."""
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(CACHE / "torchinductor"))
    os.environ.setdefault("TYPST_PACKAGE_CACHE_PATH", str(CACHE / "typst" / "packages"))
    os.environ.setdefault("TYPST_PACKAGE_PATH", str(CACHE / "typst" / "local-packages"))
    os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))
    os.environ.setdefault("HF_HOME", str(CACHE / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(CACHE / "torch"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(CACHE / "numba"))
    os.environ.setdefault("PYTHAINLP_DATA", str(CACHE / "pythainlp-data"))


def seed_everything(seed: int = MAIN_SEED, threads: int = DEFAULT_THREADS) -> None:
    """Seed Python, NumPy and PyTorch, fix the thread count and enable deterministic kernels."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def device() -> str:
    """The project trains on CPU by default."""
    return "cpu"
