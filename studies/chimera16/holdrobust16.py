"""Frozen winner corrections: concentration, leverage and calibration.

Reuse full-development weights, renormalized over retained observations.
Leverage tails use absolute prediction shift, independent of winner labels.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from swing15 import weights


def calibration(p, y, w):
    b = np.minimum((p * 10).astype(int), 9)
    residual = np.bincount(b, weights=w * (p - y), minlength=10)
    mass = np.bincount(b, weights=w, minlength=10)
    return abs(residual).sum(), (residual**2 / mass.clip(min=1e-12)).sum()


def main():
    dev = load_forecasts()[0]
    y = dev.win.to_numpy()
    w = weights(dev)
    rows = []
    rounds = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    subsets = [("overall", "all", np.ones(len(y), bool))]
    for col in ["map", "series"]:
        for key in dev[col].unique():
            flag = dev[col].to_numpy() == key
            subsets.extend([(col, key, flag), ("omit_" + col, key, ~flag)])
    for split in ("teams", "maps"):
        preds = dict(np.load(OUT / f"holdwin-{split}-local.npz"))
        for name, p in preds.items():
            if name == "ref":
                continue
            assert p.shape == y.shape and p.min() >= 0 and p.max() <= 1
            for control in ("ref", "control"):
                if name == control:
                    continue
                q = preds[control]
                diff = abs(p - q)
                loss0 = (q - y) ** 2
                loss1 = (p - y) ** 2
                gain = loss0 - loss1
                groups = list(subsets)
                for pct in (1, 5, 10):
                    top = diff >= np.percentile(diff, 100 - pct)
                    groups.extend([("top_shift", pct, top), ("omit_top_shift", pct, ~top)])
                agg = np.bincount(rounds, weights=w * gain)
                for k in [1, 5, 10]:
                    groups.append(("omit_influential_rounds", k, ~np.isin(rounds, np.argsort(abs(agg))[-k:])))
                for kind, key, m in groups:
                    if not m.any():
                        continue
                    mass = w[m].sum()
                    v = w[m] / mass
                    old, rold = calibration(q[m], y[m], v)
                    new, rnew = calibration(p[m], y[m], v)
                    rows.append(
                        dict(
                            split=split,
                            model=name,
                            baseline=control,
                            kind=kind,
                            key=key,
                            n=m.sum(),
                            mass=mass,
                            base_brier=v @ loss0[m],
                            brier=v @ loss1[m],
                            gain=v @ gain[m],
                            contribution=w[m] @ gain[m],
                            base_ece=old,
                            ece=new,
                            base_reliability=rold,
                            reliability=rnew,
                            base_bias=v @ (q[m] - y[m]),
                            bias=v @ (p[m] - y[m]),
                            shift=v @ diff[m],
                            max_shift=diff[m].max(),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "holdrobust.csv", index=False)
    for key, g in table[table.baseline == "ref"].groupby(["split", "model"]):
        print(
            key,
            *[
                round(g[g.kind == k].gain.min() * 1e6, 2)
                for k in ("overall", "omit_series", "omit_map", "omit_top_shift", "omit_influential_rounds")
            ],
            (g[g.kind == "map"].gain > 0).sum(),
            g[g.kind == "overall"].ece.iloc[0],
        )


if __name__ == "__main__":
    main()
