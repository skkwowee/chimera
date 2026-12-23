"""One latent draw per landmark, retained across all bins and deaths."""

import numpy as np
from crocoiteeuclasehelixcast16 import FILE as CAST
from crocoiteeuclasehelixlaw16 import compile_process, predict
from crocoiteeuclaseindigonet16 import DATA, MODES, OUT, SPLITS, factors
from crocoiteeuclaseindigonet16 import FILE as NET

FILE = OUT / "crocoiteeuclaseindigolaw-local.npz"


def main():
    call = compile_process()
    out = {}
    with np.load(DATA) as a, np.load(NET) as f, np.load(CAST) as c:
        live, k = a["alive"], a["killer"]
        for split in SPLITS:
            key = split + "_"
            for mode in MODES:
                v = f[key + mode]
                out[key + mode] = np.mean([predict(call, v * w, live, k) for w in factors(mode)], axis=0)
                if mode == "half":
                    out[key + "mean"] = predict(call, v, live, k)
                    out[key + "post"] = np.mean(
                        [predict(call, c[key + "project"] * w, live, k) for w in factors(mode)], axis=0
                    )
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
