"""Native C99 execution engine with automatic compilation and NumPy/BLAS fallback."""

from __future__ import annotations

import ctypes
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

_C_SOURCE = Path(__file__).parent / "_native.c"
_LIB: ctypes.CDLL | None = None
_BACKEND_NAME: str = "uninitialized"
_ACT_CODE = {"linear": 0, "sigmoid": 1, "tanh": 2, "relu": 3}


def _load_native_lib() -> ctypes.CDLL | None:
    """Compile (if needed) and load the C99 native kernel shared library."""
    global _LIB, _BACKEND_NAME
    if _BACKEND_NAME != "uninitialized":
        return _LIB

    cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc or not _C_SOURCE.exists():
        _BACKEND_NAME = "numpy-blas"
        _LIB = None
        return None

    src_hash = hashlib.sha256(_C_SOURCE.read_bytes()).hexdigest()[:12]
    cache_dir = Path(tempfile.gettempdir()) / "neuraula_native_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libneuraula_{src_hash}.so"

    if not so_path.exists():
        tmp_so = cache_dir / f"libneuraula_{src_hash}.tmp.so"
        cmd = [cc, "-O3", "-shared", "-fPIC", str(_C_SOURCE), "-o", str(tmp_so), "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            _BACKEND_NAME = "numpy-blas"
            _LIB = None
            return None
        tmp_so.replace(so_path)

    try:
        lib = ctypes.CDLL(str(so_path))
        _configure_signatures(lib)
        _LIB = lib
        _BACKEND_NAME = "c99-native"
        return lib
    except OSError:
        _BACKEND_NAME = "numpy-blas"
        _LIB = None
        return None


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_double_p = ctypes.POINTER(ctypes.c_double)
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_int8_p = ctypes.POINTER(ctypes.c_int8)

    lib.mlp_train_epochs.argtypes = [
        ctypes.c_int,  # n_samples
        ctypes.c_int,  # n_layers
        c_int_p,       # layer_sizes
        c_int_p,       # act_codes
        c_double_p,    # X
        c_double_p,    # y
        c_double_p,    # weights
        c_double_p,    # biases
        c_double_p,    # vel_w
        c_double_p,    # vel_b
        ctypes.c_double,  # lr
        ctypes.c_double,  # momentum
        ctypes.c_int,  # epochs
        c_double_p,    # loss_out
        c_double_p,    # acc_out
    ]
    lib.mlp_train_epochs.restype = None

    lib.som_train_epochs.argtypes = [
        ctypes.c_int,  # rows
        ctypes.c_int,  # cols
        ctypes.c_int,  # input_dim
        ctypes.c_int,  # n_samples
        c_double_p,    # X
        c_int_p,       # perm_orders
        c_double_p,    # weights
        ctypes.c_double,  # initial_lr
        ctypes.c_double,  # initial_sigma
        ctypes.c_int,  # neighborhood
        ctypes.c_int,  # start_epoch
        ctypes.c_int,  # total_epochs
        ctypes.c_int,  # epochs
        c_double_p,    # qe_out
        c_int_p,       # last_bmu_out
        c_double_p,    # final_lr_out
        c_double_p,    # final_sigma_out
    ]
    lib.som_train_epochs.restype = None

    lib.hopfield_recall_async.argtypes = [
        ctypes.c_int,  # n_neurons
        c_double_p,    # weights
        c_int8_p,      # state
        c_int_p,       # update_order
        ctypes.c_int,  # max_steps
        c_double_p,    # energy_out
        c_int_p,       # last_idx_out
        c_int_p,       # converged_out
    ]
    lib.hopfield_recall_async.restype = ctypes.c_int


def backend_info() -> dict[str, Any]:
    """Return active execution backend metadata."""
    _load_native_lib()
    return {"backend": _BACKEND_NAME, "native_c99": _BACKEND_NAME == "c99-native"}


def mlp_train_epochs_fast(
    layer_sizes: list[int],
    activations: list[str],
    X: np.ndarray,
    y: np.ndarray,
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    vel_w: list[np.ndarray],
    vel_b: list[np.ndarray],
    learning_rate: float,
    momentum: float,
    epochs: int,
) -> tuple[list[float], float] | None:
    """Execute multi-epoch MLP backpropagation in native C99 (returns None if unavailable)."""
    lib = _load_native_lib()
    if lib is None:
        return None

    X_c = np.ascontiguousarray(X, dtype=np.float64)
    y_c = np.ascontiguousarray(y, dtype=np.float64)
    ls_c = np.ascontiguousarray(layer_sizes, dtype=np.int32)
    act_c = np.ascontiguousarray([_ACT_CODE[a] for a in activations], dtype=np.int32)

    w_flat = np.ascontiguousarray(np.concatenate([w.ravel() for w in weights]), dtype=np.float64)
    b_flat = np.ascontiguousarray(np.concatenate([b.ravel() for b in biases]), dtype=np.float64)
    vw_flat = np.ascontiguousarray(np.concatenate([v.ravel() for v in vel_w]), dtype=np.float64)
    vb_flat = np.ascontiguousarray(np.concatenate([v.ravel() for v in vel_b]), dtype=np.float64)

    loss_out = np.zeros(epochs, dtype=np.float64)
    acc_out = ctypes.c_double(0.0)

    lib.mlp_train_epochs(
        int(X_c.shape[0]),
        int(len(layer_sizes)),
        ls_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        act_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        w_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vw_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vb_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(learning_rate),
        float(momentum),
        int(epochs),
        loss_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(acc_out),
    )

    # Unpack updated contiguous buffers back into layer arrays
    wo, bo = 0, 0
    for idx in range(len(weights)):
        ws = weights[idx].size
        bs = biases[idx].size
        weights[idx][...] = w_flat[wo : wo + ws].reshape(weights[idx].shape)
        vel_w[idx][...] = vw_flat[wo : wo + ws].reshape(vel_w[idx].shape)
        biases[idx][...] = b_flat[bo : bo + bs].reshape(biases[idx].shape)
        vel_b[idx][...] = vb_flat[bo : bo + bs].reshape(vel_b[idx].shape)
        wo += ws
        bo += bs

    return loss_out.tolist(), float(acc_out.value)


def som_train_epochs_fast(
    rows: int,
    cols: int,
    X: np.ndarray,
    perm_orders: np.ndarray,
    weights: np.ndarray,
    initial_lr: float,
    initial_sigma: float,
    neighborhood: str,
    start_epoch: int,
    total_epochs: int,
    epochs: int,
) -> tuple[list[float], tuple[int, int], float, float] | None:
    """Execute multi-epoch Kohonen SOM training in native C99 (returns None if unavailable)."""
    lib = _load_native_lib()
    if lib is None:
        return None

    X_c = np.ascontiguousarray(X, dtype=np.float64)
    perm_c = np.ascontiguousarray(perm_orders, dtype=np.int32)
    w_c = np.ascontiguousarray(weights, dtype=np.float64)
    qe_out = np.zeros(epochs, dtype=np.float64)
    bmu_out = np.zeros(2, dtype=np.int32)
    final_lr = ctypes.c_double(initial_lr)
    final_sigma = ctypes.c_double(initial_sigma)

    lib.som_train_epochs(
        int(rows),
        int(cols),
        int(X_c.shape[1]),
        int(X_c.shape[0]),
        X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        perm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(initial_lr),
        float(initial_sigma),
        0 if neighborhood == "gaussian" else 1,
        int(start_epoch),
        int(total_epochs),
        int(epochs),
        qe_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bmu_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.byref(final_lr),
        ctypes.byref(final_sigma),
    )

    weights[...] = w_c
    return (
        qe_out.tolist(),
        (int(bmu_out[0]), int(bmu_out[1])),
        float(final_lr.value),
        float(final_sigma.value),
    )


def hopfield_recall_async_fast(
    weights: np.ndarray,
    state: np.ndarray,
    update_order: np.ndarray,
    max_steps: int,
) -> tuple[list[float], int | None, bool] | None:
    """Execute asynchronous Hopfield recall in native C99 (returns None if unavailable)."""
    lib = _load_native_lib()
    if lib is None:
        return None

    w_c = np.ascontiguousarray(weights, dtype=np.float64)
    s_c = np.ascontiguousarray(state, dtype=np.int8)
    ord_c = np.ascontiguousarray(update_order, dtype=np.int32)
    energy_out = np.zeros(max_steps, dtype=np.float64)
    last_idx = ctypes.c_int(-1)
    converged = ctypes.c_int(0)

    steps_done = lib.hopfield_recall_async(
        int(s_c.size),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ord_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(max_steps),
        energy_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(last_idx),
        ctypes.byref(converged),
    )

    state[...] = s_c
    idx_val = None if last_idx.value < 0 else int(last_idx.value)
    return energy_out[:steps_done].tolist(), idx_val, bool(converged.value)
