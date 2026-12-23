"""Integrate transitions over live rosters and the latest shooter."""

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from crocoiteeuclasehelixlaw16 import SIDE
from crocoiteeuclaseindigomark16 import DATA, MODES, OUT, SPLITS
from crocoiteeuclaseindigomark16 import FILE as MARK

FILE = OUT / "crocoiteeuclaseindigopath-local.npz"


def compile_process():
    with tempfile.TemporaryDirectory(dir=Path.home()) as temp:
        lib = Path(temp) / "indigo.so"
        source = Path(__file__).with_name("crocoiteeuclaseindigoprocess16.cpp")
        subprocess.run(
            ["g++", "-std=c++17", "-Wall", "-Wextra", "-fPIC", "-shared", "-O3", source, "-o", lib],
            check=True,
            timeout=15,
        )
        call = ctypes.CDLL(str(lib)).resolve
        real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        call.argtypes = [ctypes.c_int, ctypes.c_int, real, integer, integer, real]
        call.restype = ctypes.c_int
        return call


def predict(call, rate, live, killer, sham=False):
    n = len(rate)
    assert rate.shape == (n, 10, 5, 4, 4) and live.shape == (n, 10) and killer.shape == (n,)
    assert np.isfinite(rate).all() and rate.min() >= 0
    x = np.ascontiguousarray(rate.transpose(0, 3, 1, 2, 4), dtype=np.float64)
    roster = np.ascontiguousarray(live @ (1 << np.arange(10)), dtype=np.int32)
    out = np.zeros((n, 38))
    result = call(n, int(sham), x, roster, np.ascontiguousarray(killer, dtype=np.int32), out)
    if result:
        raise ValueError(result)
    assert out.min() >= -1e-10 and out.max() <= 1 + 1e-9
    assert not out[:, :10][~live].any()
    np.testing.assert_allclose(out[:, 21], np.exp(-x[:, :, :, :, 0].sum((1, 2, 3))), atol=1e-9)
    for lo, hi in ((10, 21), (21, 24), (25, 31)):
        np.testing.assert_allclose(out[:, lo:hi].sum(1), 1, atol=1e-9)
    np.testing.assert_allclose(out[:, 10:21] @ np.arange(-5, 6), out[:, :10] @ SIDE, atol=1e-9)
    np.testing.assert_allclose(out[:, 33], out[:, 23], atol=1e-9)
    np.testing.assert_allclose(out[:, -1], out[np.arange(n), killer], atol=1e-9)
    assert np.all(out[:, 31:33].sum(1) <= out[:, 33] + 1e-9) and np.diff(out[:, 34:], axis=1).min() > -1e-9
    return out


def main():
    call = compile_process()
    out = {}
    with np.load(DATA) as a, np.load(MARK) as f:
        live, k = a["alive"], a["killer"]
        for split in SPLITS:
            for mode in MODES:
                key = split + "_" + mode
                rate = f[key]
                out[key] = predict(call, rate, live, k, mode == "sham")
                if mode == "role":
                    out[key + "_wrong"] = predict(call, rate, live, k, True)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
