"""Historical XY endpoint error from anchors 1 and 1.5 seconds before cutoff.
Both sides quiet in 32 ticks ending at anchor, at least two living each.
Prior 0.5 s horizontal displacement clipped at 125 before multiplying.
No collision correction. Endpoints require survival and a sampled round
through cutoff. Report deaths separately. Mean distances weight surviving
player-windows equally. Intervals resample entire scored series.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = np.load(OUT.parent / "chimera12/history.npy", mmap_mode="r")[:n]
    shots = np.load(OUT / "fireclock-local.npz")["counts"][:n]
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    ids = pd.factorize(dev.series)[0]
    rows = []
    for steps in (2, 3):
        anchor = -1 - steps
        live = h[:, anchor, :, 5] > 0
        quiet = ~shots[:, anchor].any(1)
        eligible = quiet & (live.reshape(n, 2, 5).sum(2) >= 2).all(1)
        r, j = np.where(eligible[:, None] & live)
        assert (h[r, anchor - 1, j, 5] > 0).all()
        survived = h[r, -1, j, 5] > 0
        x = h[r, anchor, j, :2].astype(float)
        v = x - h[r, anchor - 1, j, :2]
        dist = np.linalg.norm(v, axis=1)
        v *= np.minimum(1, 125 / dist.clip(min=1))[:, None]
        actual = h[r, -1, j, :2] - x
        errors = {
            key: np.linalg.norm(actual - scale * v, axis=1)
            for key, scale in dict(hold=0, constant=steps, scale16=1.6, scale20=2.0).items()
        }
        if steps == 2:
            np.testing.assert_array_equal(errors["constant"], errors["scale20"])
        post = h[r, anchor, 0, 13] > 0
        for name, m in dict(
            all=live[r, j],
            still=dist < 10,
            moving=dist >= 10,
            medium=(dist >= 10) & (dist < 70),
            fast=dist >= 70,
            pre=~post,
            post=post,
            ct=j >= 5,
            t_side=j < 5,
        ).items():
            a = m & survived
            series = ids[r[a]]
            counts = np.bincount(series)
            assert len(counts) == 16 and counts.min() > 0
            draw = np.random.default_rng(16).integers(16, size=(5000, 16))
            for model, err in errors.items():
                v0 = err[a]
                diff = errors["constant"][a] - v0
                by = np.bincount(series, weights=diff)
                lo, hi = np.quantile(by[draw].sum(1) / counts[draw].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        horizon=steps / 2,
                        group=name,
                        model=model,
                        scale=dict(hold=0, constant=steps, scale16=1.6, scale20=2.0)[model],
                        eligible=m.sum(),
                        deaths=(m & ~survived).sum(),
                        players=a.sum(),
                        windows=np.unique(r[a]).size,
                        rounds=np.unique(rd[r[a]]).size,
                        clipped=(dist[a] > 125).sum(),
                        mean_error=v0.mean(),
                        median_error=np.median(v0),
                        rmse=np.sqrt((v0**2).mean()),
                        p90=np.quantile(v0, 0.9),
                        within64=(v0 <= 64).mean(),
                        gain_vs_hold=(errors["hold"][a] - v0).mean(),
                        gain_vs_constant=diff.mean(),
                        lower=lo,
                        upper=hi,
                        series_better=(by > 0).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapdecay.csv", index=False)
    print(
        out.query("group in ['all','medium','fast']")[
            [
                "horizon",
                "group",
                "model",
                "players",
                "deaths",
                "mean_error",
                "median_error",
                "rmse",
                "gain_vs_constant",
                "lower",
                "upper",
                "series_better",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
