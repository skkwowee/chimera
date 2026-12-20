"""Stage decomposition on scored development pair forecasts.

Elapsed seconds since freeze end. Full means 25 opposing pairs. Pair
weights match gappool. Each marginal partition and the crossed partition
sum independently to the overall gain. Resample series jointly.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    fire = np.load(OUT / "nextfire-local.npy", mmap_mode="r")
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    ref = pd.read_csv(OUT / "gappool.csv")
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"gappool-{split}-local.npz")
        z = np.load(OUT / f"gaptimely-{split}-local.npz")
        r, e, i, j = [z[k] for k in ("r", "e", "i", "j")]
        assert r.max() < len(d)
        np.testing.assert_array_equal(z["forward"], p["forward"])
        safe = ~((fire[r] > 0) & (fire[r] < 32)).any(1)
        t = gun[r, :, :, 0]
        lag = np.where(t > 0, t, 193)
        y = (np.minimum(lag[e, i, j], lag[e, j, i]) <= 192) & safe[e]
        sec = d.seconds.to_numpy()[r]
        full = np.bincount(e) == 25
        g = pd.factorize(d.series.iloc[r])[0][e]
        n = g.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        den = w @ np.bincount(g)
        errors = {k: (p[k] - y) ** 2 for k in ("total", "count", "forward")}
        for model, ctrl in [("total", "forward"), ("count", "forward"), ("total", "count")]:
            delta = errors[ctrl] - errors[model]
            line = ref[(ref.split == split) & (ref.model == model) & (ref.ref == "forward")].iloc[0]
            np.testing.assert_allclose(errors[model].mean(), line.brier)
            for stage, m in dict(all=sec >= 0, early=sec < 30, mid=(sec >= 30) & (sec < 60), late=sec >= 60).items():
                for status, h in dict(all=sec >= 0, full=full, depleted=~full).items():
                    use = (m & h)[e]
                    if not use.any():
                        continue
                    total = w @ np.bincount(g, weights=delta * use, minlength=n)
                    count = w @ np.bincount(g[use], minlength=n)
                    lower, upper = np.quantile(total[count > 0] / count[count > 0], [0.025, 0.975])
                    lo, hi = np.quantile(total / den, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            model=model,
                            control=ctrl,
                            stage=stage,
                            status=status,
                            windows=(m & h).sum(),
                            pairs=use.sum(),
                            events=y[use].sum(),
                            series=np.unique(g[use]).size,
                            brier=errors[model][use].mean(),
                            reference=errors[ctrl][use].mean(),
                            gain=delta[use].mean(),
                            gain_lo=lower,
                            gain_hi=upper,
                            contribution=delta[use].sum() / len(e),
                            low=lo,
                            high=hi,
                            share=delta[use].sum() / delta.sum(),
                        )
                    )
    out = pd.DataFrame(rows)
    np.testing.assert_allclose(
        out.query("stage!='all' and status!='all'").groupby(["split", "model", "control"]).share.sum(), 1
    )
    out.to_csv(OUT / "gapstage.csv", index=False)
    print(
        out.query("model=='total' and (stage=='all' or status=='all')")[
            ["split", "control", "stage", "status", "pairs", "events", "gain", "contribution", "low", "high", "share"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
