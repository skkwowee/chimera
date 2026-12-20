"""Score one spectator call per eligible round at each plant horizon.

Filter to outside the current carrier zone *after* the first crossing.
A first crossing inside the zone cannot be retried. Recall is conditional
on at least one eligible outside window within horizon before plant.
Use --check20 for a read-only test with plantweight's cached window fit.
"""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def evaluate(check20=False):
    d = load_forecasts()[0]
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"][: len(d)] > 0)
    f = d.iloc[ix].reset_index(drop=True)
    rid = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    assert (inv.sum(1) == 1).all()
    outside = ~np.load(OUT / "zones-local.npy", mmap_mode="r")[ix, -1, inv.argmax(1)].astype(bool)
    sec = f.seconds.to_numpy()
    lag = np.load(OUT / "plantregion-local.npz")["delay"][ix]
    assert (lag > 0).all()
    check = pd.read_csv(OUT / "plantweightcalls.csv")
    rows = []
    for split in ("teams", "maps"):
        if check20:
            probs = {20: np.load(OUT / f"plantweight-{split}-local.npz")["window"][:, 1]}
        else:
            with np.load(OUT / f"planthorizon-{split}-local.npz") as cache:
                probs = {k: cache[f"p{k}"] for k in (5, 10, 20, 40)}
        for horizon, p in probs.items():
            assert p.shape == ix.shape and ((p >= 0) & (p <= 1)).all()
            for threshold in (0.6, 0.4):
                selected = np.flatnonzero(p >= threshold)
                ranked = selected[np.argsort(sec[selected], kind="stable")]
                first = ranked[np.unique(rid[ranked], return_index=True)[1]]
                use = first[outside[first]]
                assert np.unique(rid[use]).size == len(use)
                t = lag[use]
                good = t <= horizon
                lead = t[good]
                possible = np.unique(rid[outside & (lag <= horizon)]).size
                record = dict(
                    split=split,
                    horizon=horizon,
                    threshold=threshold,
                    eligible=np.unique(rid).size,
                    possible=possible,
                    inside_first=len(first) - len(use),
                    calls=len(use),
                    hits=len(lead),
                    false_alerts=(~good).sum(),
                    late_plant=(~good & np.isfinite(t)).sum(),
                    no_plant=np.isinf(t).sum(),
                    early=(lead >= 5).sum(),
                    lead10=(lead >= 10).sum(),
                    mean=p[use].mean() if len(use) else np.nan,
                    precision=good.mean() if len(use) else np.nan,
                    recall=len(lead) / possible if possible else np.nan,
                    median_lead=np.median(lead) if len(lead) else np.nan,
                )
                assert record["late_plant"] + record["no_plant"] == record["false_alerts"]
                if horizon == 20 and threshold == 0.6:
                    ref = check[(check.split == split) & (check.model == "window")].iloc[0]
                    for name in ("calls", "hits", "false_alerts", "early", "precision", "median_lead"):
                        np.testing.assert_allclose(record[name], ref[name], rtol=0, atol=1e-8)
                rows.append(record)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check20", action="store_true")
    args = parser.parse_args()
    data = evaluate(args.check20)
    if not args.check20:
        data.to_csv(OUT / "horizonalert.csv", index=False)
    print(data.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
