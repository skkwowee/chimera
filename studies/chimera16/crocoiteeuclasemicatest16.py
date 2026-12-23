"""Compare the analytical first-two-event law with the independent
uniformization over complete rosters and most recent shooter."""

import numpy as np
from crocoiteeuclaseindigopath16 import compile_process, predict
from crocoiteeuclasemicamark16 import rotate, solve
from crocoiteeuclasemicanet16 import DATA, FILE


def main():
    call = compile_process()
    with np.load(DATA) as a, np.load(FILE) as f:
        b = dict(a)
        ids = np.random.default_rng(8823).choice(len(b["s"]), 256, replace=False)
        live = b["alive"][ids]
        p = b["killer"][ids]
        perm = rotate(live)
        rate = f["strict_one_rate"][ids].astype(float)
        for name in ("plain", "soft", "double", "strong", "wrong", "global", "late", "fast", "repeat"):
            v = np.repeat(rate[..., None], 4, -1)
            if name == "global":
                v[..., 1:] *= 1.3
            elif name == "repeat":
                v[..., 3] *= 2
            elif name == "late":
                v[..., 2:, 2] *= 2
            elif name == "fast":
                v[..., :2, 2] *= 2
            else:
                v[..., 2] *= {"plain": 1, "soft": 1.5, "strong": 2.75}.get(name, 2.0)
            for h in (1, 2, 3, 4):
                w = v.copy()
                w[:, :, :, h:] = 0
                ref = predict(call, w, live, p, name == "wrong")
                pred = solve(rate, perm, name)[:, h - 1]
                np.testing.assert_allclose(pred[:, [0, 1, 3]], ref[:, 31:34], atol=1e-9)
            print(name, flush=True)


if __name__ == "__main__":
    main()
