"""Frozen development winner adjustments from hidden-player damage risk.
Sum forecast risks within side (expected number hit), subtract T from CT.
Contrast also isolates long minus move. High imbalance uses a fixed absolute
difference of 0.1 expected players. Only all-window gains get series intervals.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import interval, weights


def main(repaired=False):
    tag = "prior" if repaired else ""
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"delayrisk{tag}-{split}-local.npz")
        base = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"].astype(float)
        assert base.shape == (n,)
        r, j = cache["r"], cache["j"]
        assert len(r) == len(np.unique(10 * r + j)) == 48153 and r.max() < n
        ok = np.bincount(r, minlength=n) > 0
        sign = np.where(j >= 5, 1, -1)
        loss = (base - y) ** 2
        for target, k in [("early", 1), ("delayed", 2), ("any", 0)]:
            risk = {}
            for key in ("long", "move"):
                p = cache[key][:, k]
                risk[key] = np.bincount(r, weights=sign * (p if k else 1 - p), minlength=n)
            risk["contrast"] = risk["long"] - risk["move"]
            for scale in (0.05, 0.1):
                moved = np.clip(base + scale * risk["move"], 0, 1)
                for model, x in risk.items():
                    pred = np.clip(base + scale * x, 0, 1)
                    np.testing.assert_array_equal(pred[~ok], base[~ok])
                    new = (pred - y) ** 2
                    for scope, a in dict(all=np.ones(n, bool), eligible=ok, ct_high=x >= 0.1, t_high=x <= -0.1).items():
                        if not a.any():
                            continue
                        v = w[a] / w[a].sum()
                        row = dict(
                            split=split,
                            target=target,
                            model=model,
                            scale=scale,
                            scope=scope,
                            windows=a.sum(),
                            rounds=len(dev.loc[a].drop_duplicates(["series", "demo", "round"])),
                            series=dev.series[a].nunique(),
                            mass=w[a].sum(),
                            risk=v @ x[a],
                            t_win=v @ y[a],
                            forecast=v @ base[a],
                            residual=v @ (y[a] - base[a]),
                            residual_product=v @ (x[a] * (y[a] - base[a])),
                            baseline=v @ loss[a],
                            brier=v @ new[a],
                            gain=v @ (loss[a] - new[a]),
                        )
                        if scope == "all":
                            row.update(interval(dev, w, loss - new))
                            if model == "long":
                                row.update(
                                    {
                                        "vs_move_" + key: value
                                        for key, value in interval(dev, w, (moved - y) ** 2 - new).items()
                                    }
                                )
                        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"delayresid{tag}.csv", index=False)
    print(
        out.query("scope=='all' and scale==.1")[["split", "target", "model", "gain", "lower", "upper", "vs_move_gain"]]
        .round(7)
        .to_string(index=False)
    )
    print(
        out.query("scope in ['ct_high','t_high'] and scale==.1 and model=='long' and split=='maps'")[
            ["target", "scope", "windows", "residual", "risk"]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
