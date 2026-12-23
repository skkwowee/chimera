"""Partition full trajectories by their first two casualties."""

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from crocoiteeuclaseopalall16 import OUT, SPLITS

FILE = OUT / "crocoiteeuclaseopaltags-local.npz"


def compile_process(*, by_count=False, responder=False):
    with tempfile.TemporaryDirectory(dir=Path.home()) as temp:
        lib = Path(temp) / "opal.so"
        source = Path(__file__).with_name("crocoiteeuclaseopaltags16.cpp")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-fPIC",
                "-shared",
                "-O3",
                *(["-DCH16_BY_COUNT"] if by_count else []),
                *(["-DCH16_RESPONDER"] if responder else []),
                source,
                "-o",
                lib,
            ],
            check=True,
            timeout=15,
        )
        call = ctypes.CDLL(str(lib)).partition
        real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        call.argtypes = [ctypes.c_int, ctypes.c_int, real, integer, *([integer] if responder else []), real]
        call.restype = ctypes.c_int
        return call


from crocoiteeuclaseopalscore16 import graph, law, load, net, solve


def main():
    call = compile_process()
    b, *_ = load()
    *_, normal, reply, again = graph(b)
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    out = {}
    with np.load(net.FILE) as a:
        for split in SPLITS:
            k = split + "_split"
            p = a[k]
            v = a[k + "_rate"]
            x = np.zeros((len(p), 6, 46))
            status = call(len(p), 4, np.ascontiguousarray(v.transpose(0, 3, 1, 2), dtype=float), roster, x)
            if status:
                raise ValueError(status)
            np.testing.assert_allclose(x.sum(1), np.c_[p[:, 39:], p[:, :10]], atol=1e-8)
            mass = x[:, :, :36].sum(2)
            np.testing.assert_allclose(mass[:, 2:4], solve(v)[:, -1, :2], atol=1e-8)
            t, _ = law(a[k + "_seq"], normal | reply | again, reply)
            u = mass[:, 2]
            out[split + "_raw"] = x.sum(1)
            for name, start in [("free", 0), ("active", 1), ("two", 2)]:
                total = mass[:, start:].sum(1)
                target = np.minimum(t, total)
                target = np.where((u > 0) & (total > u), target, u)
                print(split, name, (t > total + 1e-5).sum())
                rest = x[:, start:].sum(1) - x[:, 2]
                y = (
                    x[:, :start].sum(1)
                    + x[:, 2] * (target / np.maximum(u, 1e-100))[:, None]
                    + rest * ((total - target) / np.maximum(total - u, 1e-100))[:, None]
                )
                assert y.min() > -1e-8
                np.testing.assert_allclose(y[:, :36].sum(1), 1, atol=1e-8)
                out[split + "_" + name] = y
                out[split + "_" + name + "_trade"] = target
            out[split + "_raw_trade"] = u
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
