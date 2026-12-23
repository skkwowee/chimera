"""Joint law of first opposing gun death interval and final team losses.
Subtract the subdistribution with no earlier event, using an unchanged
starting roster conditional on surviving the earlier intervals."""

import numpy as np
from crocoiteeuclasemicanet16 import DATA, OUT, SPLITS, compile_process, integrate
from crocoiteeuclasemicanet16 import FILE as NET

FILE = OUT / "crocoiteeuclasemicatime-local.npz"


def main():
    export = compile_process(rosters=True)
    with np.load(DATA) as f, np.load(NET) as a:
        b = dict(f)
        out = {}
        for split in SPLITS:
            for mode in ("one", "four"):
                key = split + "_" + mode
                v = a[key + "_rate"].astype(float)
                full = a[key][:, 39:]
                prior = full
                parts = []
                for h in range(1, 5):
                    w = v.copy()
                    w[..., :h] = 0
                    surv = np.exp(-v[..., :h].sum((1, 2, 3)))
                    post = integrate(export, w, b)[:, 39:] * surv[:, None]
                    assert (prior - post).min() > -1e-9
                    parts.append((prior - post).clip(min=0))
                    prior = post
                parts.append(prior)
                law = np.stack(parts, 1)
                np.testing.assert_allclose(law.sum(1), full, atol=1e-9)
                np.testing.assert_allclose(law[:, :4, 0], 0, atol=1e-9)
                np.testing.assert_allclose(law[:, 4, 1:], 0, atol=1e-9)
                out[key] = law
                print(key, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
