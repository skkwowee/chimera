"""Independent integration test plus replay alert deadline and calibration audit."""

import numpy as np
import pandas as pd
from crocoiteeuclasegalereturn16 import OUT, SPLITS, first, load, response


def check():
    rng = np.random.default_rng(16)
    n = 80
    v = rng.exponential(0.05, (n, 10, 5, 4))
    v[:10] = 0
    v[10:20, :, 1:] = 0
    k = np.arange(n) % 10
    rate = np.zeros((n, 10, 10, 4))
    i = np.arange(10)[:, None]
    j = (1 - i // 5) * 5 + np.arange(5)
    rate[:, i, j] = v
    goal = np.zeros((n, 5, 3))
    nodes, weights = np.polynomial.legendre.leggauss(20)
    ix = np.arange(n)
    opp = (1 - k // 5)[:, None] * 5 + np.arange(5)
    before = rate.sum((1, 2))
    rate[ix, k] = 0
    rate[ix, :, k] = 0
    after = rate.sum((1, 2))
    for t, weight in zip((nodes + 1) / 2, weights / 2, strict=True):
        for h in range(2):
            mass = v[ix, k, :, h] * (weight * np.exp(-before[:, :h].sum(1) - t * before[:, h]))[:, None]
            chance = np.zeros_like(mass)
            remain = np.ones(n)
            for lag, duration in enumerate((1 - t, 1.0, t)):
                lam = after[:, h + lag]
                fall = -np.expm1(-duration * lam)
                death = rate[ix[:, None], opp, :, h + lag].sum(2)
                chance += death * (remain * fall / lam.clip(1e-12))[:, None]
                remain *= 1 - fall
            goal += np.stack([mass, mass * (1 - chance), mass * chance], 2)
    np.testing.assert_allclose(goal, response(v, k), atol=1e-11, rtol=1e-11)


def main():
    check()
    b, z, d, plan = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    t = z["t"][s]
    lag = z["plant"][s] - t
    rows = []
    with np.load(OUT / "crocoiteeuclasegalecompare-local.npz") as f:
        for split in SPLITS:
            for key in ("strong", "bare", "line"):
                p = f[split + "_" + key + "_plant"]
                ix = first(r, t, p >= 0.65, p)
                for low, high in [(0, 1.1), (0.65, 0.75), (0.75, 0.85), (0.85, 1.1)]:
                    a = ix[(p[ix] >= low) & (p[ix] < high)]
                    rows.append(
                        dict(
                            split=split,
                            model=key,
                            low=low,
                            n=len(a),
                            mean=p[a].mean(),
                            hits=(lag[a] <= 768).sum(),
                            late2=((lag[a] > 768) & (lag[a] <= 896)).sum(),
                            later=((lag[a] > 896) & (lag[a] <= z["remaining"][s[a]])).sum(),
                            none=(lag[a] > z["remaining"][s[a]]).sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasegaleverify.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
