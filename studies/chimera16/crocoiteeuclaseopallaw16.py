"""Integrate every feasible death order until the learned stop event."""

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from crocoiteeuclasemicanet16 import BITS, GROUP, SIDE
from crocoiteeuclaseopalall16 import FILE as ALL
from crocoiteeuclaseopalall16 import MODES, OUT, SPLITS, data

FILE = OUT / "crocoiteeuclaseopallaw-local.npz"


def compile_process():
    with tempfile.TemporaryDirectory(dir=Path.home()) as temp:
        lib = Path(temp) / "opal.so"
        source = Path(__file__).with_name("crocoiteeuclaseopalprocess16.cpp")
        subprocess.run(
            ["g++", "-std=c++17", "-Wall", "-Wextra", "-fPIC", "-shared", "-O3", source, "-o", lib],
            check=True,
            timeout=15,
        )
        call = ctypes.CDLL(str(lib)).unfold
        real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        call.argtypes = [ctypes.c_int, integer, real, real]
        call.restype = ctypes.c_int
        return call


def solve(call, alive, x):
    assert x.shape == (len(alive), 51) and alive.shape == (len(x), 10)
    roster = np.ascontiguousarray(alive @ (1 << np.arange(10)), dtype=np.int32)
    out = np.zeros((len(x), 1026))
    result = call(len(x), roster, np.ascontiguousarray(x, dtype=float), out)
    if result:
        raise ValueError(result)
    p = out[:, :1024]
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-10)
    assert np.isfinite(out).all() and out.min() >= 0
    assert not (p @ BITS)[~alive].any()
    multi = p[:, BITS.sum(1) >= 2].sum(1)
    assert (out[:, 1024:].sum(1) <= multi + 1e-10).all()
    return out


def main():
    b = data()
    call = compile_process()
    out = {}
    with np.load(ALL) as a:
        for split in SPLITS:
            for mode in MODES:
                k = split + "_" + mode
                dist = solve(call, b["alive"], a[k])
                p = dist[:, :1024]
                out[k] = np.c_[
                    p @ BITS, p @ np.eye(11)[(BITS @ SIDE).astype(int) + 5], p @ np.eye(36)[GROUP], dist[:, 1024:]
                ]
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
