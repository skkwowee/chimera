"""Integrate the two-phase link intensities with the same roster solver."""

import numpy as np
from crocoiteeuclasehelixlaw16 import DATA, ROOT, SPLITS, compile_process, predict
from crocoiteeuclasehelixpulse16 import FILE as PULSE
from crocoiteeuclasehelixpulse16 import MODES

FILE = ROOT / "crocoiteeuclasehelixpath-local.npz"


def main():
    call = compile_process()
    out = {}
    with np.load(DATA) as a, np.load(PULSE) as f:
        live, k = a["alive"], a["killer"]
        for split in SPLITS:
            key = split + "_"
            for mode in MODES:
                v = f[key + mode]
                if mode == "first":
                    np.testing.assert_array_equal(v[:, :, :, :4], v[:, :, :, 4:])
                out[key + mode] = predict(call, v[:, :, :, :4], live, k, v[:, :, :, 4:])
                if mode in ("shift", "react"):
                    out[key + mode + "_flat"] = predict(call, v[:, :, :, :4], live, k)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
