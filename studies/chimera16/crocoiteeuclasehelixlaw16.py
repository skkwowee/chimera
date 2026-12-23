"""Marginalize competing deaths by uniformization over all live rosters."""

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from crocoiteeuclasegarnetdata16 import SIDE
from crocoiteeuclasehelixnet16 import DATA, MODES, ROOT, SPLITS
from crocoiteeuclasehelixnet16 import FILE as NET

FILE = ROOT / "crocoiteeuclasehelixlaw-local.npz"


def compile_process(*, rosters=False):
    with tempfile.TemporaryDirectory(dir=Path.home()) as temp:
        lib = Path(temp) / "helix.so"
        source = Path(__file__).with_name("crocoiteeuclasehelixprocess16.cpp")
        subprocess.run(
            ["g++", "-std=c++17", "-Wall", "-Wextra", "-fPIC", "-shared", "-O3", source, "-o", lib],
            check=True,
            timeout=15,
        )
        library = ctypes.CDLL(str(lib))
        call = library.propagate_rosters if rosters else library.propagate
        real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        call.argtypes = [ctypes.c_int, ctypes.c_int, real, real, integer, integer, real] + ([real] if rosters else [])
        call.restype = ctypes.c_int
        return call


def predict(call, rate, live, killer, later=None):
    n, players, opponents, h = rate.shape
    assert players == 10 and opponents == 5 and h >= 1
    assert live.shape == (n, 10) and killer.shape == (n,)
    assert np.isfinite(rate).all() and rate.min() >= 0
    x = np.ascontiguousarray(rate.transpose(0, 3, 1, 2), dtype=np.float64)
    roster = np.ascontiguousarray(live @ (1 << np.arange(10)), dtype=np.int32)
    out = np.zeros((n, 35 + h))
    y = x if later is None else np.ascontiguousarray(later.transpose(0, 3, 1, 2), dtype=np.float64)
    assert y.shape == x.shape and np.isfinite(y).all() and y.min() >= 0
    assert not rate[~live].any() and not y.transpose(0, 2, 3, 1)[~live].any()
    result = call(n, h, x, y, roster, np.ascontiguousarray(killer, dtype=np.int32), out)
    if result:
        raise ValueError(result)
    assert out.min() >= 0 and out.max() <= 1 + 1e-9
    assert not out[:, :10][~live].any()
    np.testing.assert_allclose(out[:, 31], np.exp(-x.sum((1, 2, 3))), atol=1e-9)
    for lo, hi in ((10, 21), (31, 34)):
        np.testing.assert_allclose(out[:, lo:hi].sum(1), 1, atol=1e-9)
    np.testing.assert_allclose(out[:, 10:21] @ np.arange(-5, 6), out[:, :10] @ SIDE, atol=1e-9)
    np.testing.assert_allclose(out[:, 21:26].sum(1), out[np.arange(n), killer], atol=1e-9)
    np.testing.assert_allclose(out[:, -1], out[np.arange(n), killer], atol=1e-9)
    assert np.all(out[:, 26:31] <= out[:, 21:26] + 1e-9) and np.diff(out[:, 35:], axis=1).min(initial=0) > -1e-9
    return out


def main():
    call = compile_process()
    out = {}
    with np.load(DATA) as a, np.load(NET) as f:
        live, k = a["alive"], a["killer"]
        for split in SPLITS:
            for mode in MODES:
                key = split + "_"
                rate = f[key + "clock"][:, :, :, ::-1] if mode == "reverse" else f[key + mode]
                out[key + mode] = predict(call, rate, live, k)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
