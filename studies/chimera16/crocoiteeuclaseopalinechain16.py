"""Integrate all later deaths after a distinct, shooter-aware second transition."""

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from crocoiteeuclasenovadata16 import FILE as DATA
from crocoiteeuclasenovalaw16 import BITS, GROUP
from crocoiteeuclaseopalinelaw16 import SPLITS, inputs, path, previous

MODES = ("base", "up", "back", "cover", "wrong", "now", "simple", "blend", "fast", "slow", "repeat")


def compile_model():
    with tempfile.TemporaryDirectory(dir=Path.home()) as temp:
        dest = Path(temp) / "test.so"
        src = Path(__file__).with_suffix(".cpp")
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", src, "-o", dest],
            check=True,
            timeout=15,
        )
        call = ctypes.CDLL(str(dest)).evolve
        real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        call.argtypes = [ctypes.c_int, real, integer, real, *([ctypes.c_double] * 3), real]
        call.restype = ctypes.c_int
        return call


def propagate(call, b, x, boost, first, second, later):
    rate = np.ascontiguousarray(x.transpose(0, 3, 1, 2), dtype=np.float64)
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    gain = np.ascontiguousarray(np.broadcast_to(boost, x.shape[:-1]), dtype=np.float64)
    assert not x[~b["mask"]].any() and np.isfinite(rate).all() and rate.min() >= 0
    assert np.isfinite(gain).all() and gain.min() >= 0
    out = np.zeros((len(x), 1024))
    result = call(len(x), rate, roster, gain, first, second, later, out)
    if result:
        raise ValueError(result)
    np.testing.assert_allclose(out.sum(1), 1, atol=1e-9)
    assert out.min() >= 0
    p = out @ BITS
    assert not p[~b["alive"]].any()
    return p, out @ np.eye(36)[GROUP]


def settings():
    with np.load(DATA) as f:
        cover = f["full"][..., 1].astype(float)
        wrong = f["wrong"][..., 1].astype(float)
        now = f["now"][..., 1].astype(float)
    return dict(
        base=(1, 1, 1, 1),
        up=(1, 1.1, 1.1, 1.1),
        back=(1.5, 1, 1, 1),
        cover=(1 + cover, 1, 1, 1),
        wrong=(1 + wrong, 1, 1, 1),
        now=(1 + now, 1, 1, 1),
        simple=(1.5, 1.075, 1.1, 1.1),
        blend=(1.35 + cover * 0.65, 1.075, 1.1, 1.1),
        fast=(1, 1.075, 1.3, 1.3),
        slow=(1, 1.075, 1, 1),
        repeat=(1.5, 1.075, 1, 1),
    )


def main():
    b = inputs()
    call = compile_model()
    config = settings()
    out = {}
    with np.load(previous("base")) as f, np.load(path("order")) as check:
        for split in SPLITS:
            k = split + "_"
            for name in MODES:
                p, pmf = propagate(call, b, f[split], *config[name])
                if name in ("base", "up"):
                    with np.load(path("law" + name)) as ref:
                        np.testing.assert_allclose(p, ref[k + "raw"], atol=2e-7)
                        np.testing.assert_allclose(pmf, ref[k + "pmf"], atol=2e-7)
                if k + name in check:
                    # First two transitions determine zero and exactly one casualty.
                    np.testing.assert_allclose(pmf[:, [0, 6, 1]], check[k + name][:, -1, :3], atol=2e-7)
                out[k + name] = np.c_[p, pmf]
                print(split, name)
    np.savez(path("chain"), **out)


if __name__ == "__main__":
    main()
