"""Propagate the frozen-motion controls and retain aggregate laws locally."""

import numpy as np
from crocoiteeuclasehelixlaw16 import DATA, SPLITS, compile_process, predict
from crocoiteeuclaseindigopeek16 import FILE as CAST
from crocoiteeuclaseindigopeek16 import MODES, OUT

FILE = OUT / "crocoiteeuclaseindigoproject-local.npz"


def main():
    call = compile_process()
    out = {}
    with np.load(DATA) as a, np.load(CAST) as f:
        live, k = a["alive"], a["killer"]
        for split in SPLITS:
            key = split + "_"
            for mode in MODES:
                out[key + mode] = predict(call, f[key + mode], live, k)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
