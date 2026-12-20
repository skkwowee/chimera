"""First 20s plant calls in development, excluding first crossings inside the zone.

Each round has one chance. Compare shared alert times in seconds and count
alerts added or lost relative to direct. --check-direct uses only plantweight
and never writes output.
"""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def evaluate(check_direct=False):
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
    ref = pd.read_csv(OUT / "plantweightcalls.csv")
    rows = []
    for split in ("teams", "maps"):
        direct = np.load(OUT / f"plantweight-{split}-local.npz")["window"]
        if check_direct:
            preds = {"direct": direct}
        else:
            with np.load(OUT / f"planthazard-{split}-local.npz") as cache:
                preds = dict(cache)
            np.testing.assert_allclose(preds["direct"], direct, atol=1e-8)
        for name, p in preds.items():
            assert p.shape == (len(ix), 3) and ((p >= 0) & (p <= 1)).all(), name
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        for threshold in (0.60, 0.70):
            calls = {}
            for name, p in preds.items():
                selected = np.flatnonzero(p[:, 1] >= threshold)
                ranked = selected[np.argsort(sec[selected], kind="stable")]
                first = ranked[np.unique(rid[ranked], return_index=True)[1]]
                use = first[outside[first]]
                calls[name] = pd.Series(use, index=rid[use])
            ctrl = calls["direct"]
            for name, called in calls.items():
                use = called.to_numpy()
                t = lag[use]
                good = t <= 20
                lead = t[good]
                shared = called.index.intersection(ctrl.index)
                dt = sec[called.loc[shared].to_numpy()] - sec[ctrl.loc[shared].to_numpy()]
                row = dict(
                    split=split,
                    threshold=threshold,
                    model=name,
                    calls=len(use),
                    hits=len(lead),
                    false_alerts=(~good).sum(),
                    late_plant=(~good & np.isfinite(t)).sum(),
                    no_plant=np.isinf(t).sum(),
                    early=(lead >= 5).sum(),
                    lead10=(lead >= 10).sum(),
                    mean=preds[name][use, 1].mean() if len(use) else np.nan,
                    precision=good.mean() if len(use) else np.nan,
                    median_lead=np.median(lead) if len(lead) else np.nan,
                    added=len(use) - len(shared),
                    lost=len(ctrl) - len(shared),
                    earlier=(dt < 0).sum(),
                    same=(dt == 0).sum(),
                    later=(dt > 0).sum(),
                    mean_time_shift=dt.mean() if len(dt) else np.nan,
                )
                if name == "direct" and threshold == 0.60:
                    baseline = ref[(ref.split == split) & (ref.model == "window")].iloc[0]
                    for key in ("calls", "hits", "false_alerts", "early", "mean", "precision", "median_lead"):
                        np.testing.assert_allclose(row[key], baseline[key], atol=1e-8)
                rows.append(row)
    df = pd.DataFrame(rows)
    for key in ("hits", "false_alerts", "precision", "median_lead"):
        base = df[key].where(df.model == "direct").groupby([df.split, df.threshold]).transform("first")
        df["delta_" + key] = df[key] - base
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-direct", action="store_true")
    args = parser.parse_args()
    data = evaluate(args.check_direct)
    if not args.check_direct:
        data.to_csv(OUT / "hazardalert.csv", index=False)
    print(data.round(4).to_string(index=False))
