"""Audit pressure_player using development forecasts only, without refitting.

Map and phase slices condition on the original evaluation weights. First
uses one earliest scored window per round and equal series weight. Omissions
remove one series from scoring at a time, not from model fitting.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0].reset_index(drop=True)
    n = len(dev)
    y = dev.win.to_numpy()
    np.testing.assert_array_equal(y, d.win.to_numpy()[:n])
    keys = ["series", "demo", "round"]
    assert not dev.duplicated(keys + ["seconds"]).any()
    rnd = dev.groupby(keys).ngroup().to_numpy()
    sid = dev.groupby("series").ngroup().to_numpy()
    first = dev.seconds.eq(dev.groupby(keys).seconds.transform("min")).to_numpy()
    assert first.sum() == len(np.unique(rnd))
    plant = h[:n, -1, 0, 13] > 0
    slices = dict(all=np.ones(n, bool), first=first, pre=~plant, post=plant)
    slices.update({f"map_{k}": dev["map"].eq(k).to_numpy() for k in sorted(dev["map"].unique())})
    w = weights(dev)
    reference = pd.read_csv(OUT / "territorymix.csv")
    rows = []
    for split in ("teams", "maps"):
        preds = np.load(OUT / f"territorymix-{split}-local.npz")
        p = preds["pressure_player"]
        loss = (p - y) ** 2
        ref = reference.loc[(reference.split == split) & (reference.model == "pressure_player"), "brier"].item()
        np.testing.assert_allclose(w @ loss, ref, atol=1e-10)
        for key in ("incumbent", "pressure", "pressure_dense", "pressure_peer"):
            delta = (preds[key] - y) ** 2 - loss
            for scope, mask in slices.items():
                v = weights(dev[mask]) if scope == "first" else w[mask] / w[mask].sum()
                numer = np.bincount(sid[mask], weights=v * delta[mask])
                denom = np.bincount(sid[mask], weights=v)
                good = denom > 0
                gain = numer.sum()
                omit = (gain - numer[good]) / (1 - denom[good]) if good.sum() > 1 else np.array([np.nan])
                rows.append(
                    dict(
                        split=split,
                        baseline=key,
                        scope=scope,
                        windows=mask.sum(),
                        rounds=len(np.unique(rnd[mask])),
                        series=good.sum(),
                        positive=(numer > 0).sum(),
                        brier=v @ loss[mask],
                        gain=gain,
                        omit_min=omit.min(),
                        omit_max=omit.max(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "routeaudit.csv", index=False)


if __name__ == "__main__":
    main()
