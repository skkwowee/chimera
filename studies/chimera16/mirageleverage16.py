"""Post-score influence diagnostics, no fitting or changing forecasts.

Rank groups separately in each scope by signed contribution to weighted
Brier improvement. Preserve original relative scoring weights after omission.
Dropping adverse outcomes is diagnostic only and biases results upward.
"""

import numpy as np
import pandas as pd
from finalaudit16 import losses
from history16 import OUT, load_forecasts
from order16 import weights


def main():
    d = load_forecasts()[0]
    w = weights(d)
    y = d.win.to_numpy()
    sid = d.series.to_numpy()
    rid = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    mirage = d["map"].eq("mirage").to_numpy()
    matched = np.isin(sid, sid[mirage])
    check = pd.read_csv(OUT / "finalaudit.csv")
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        patch = np.load(OUT / f"phasepatch-{split}-local.npz")["combined"]
        z = np.load(OUT / f"freezescore-{split}-local.npz")
        base = np.clip(patch + 0.5 * (z["freeze_weapons"] - z["both"]), 0, 1)
        old = np.load(OUT / f"clockweights-{split}-local.npz")["window"][1]
        decay = np.load(OUT / f"prefixfit-{split}-local.npz")["decay"]
        p = np.clip(base + 0.5 * (decay - old), 0, 1)
        left, right = losses(ref, y), losses(p, y)
        gain = (left - right)[:, 0]
        for scope, mask in dict(mirage=mirage, other=~mirage, other_same_series=~mirage & matched).items():

            def groups(key, mask=mask, gain=gain):
                return pd.Series(w[mask] * gain[mask]).groupby(key[mask]).sum().sort_values()

            series = groups(sid)
            rounds = groups(rid)
            if scope != "other_same_series":
                label = "map" if scope == "mirage" else "omit_map"
                known = check.loc[
                    (check.split == split) & (check.scope == label) & (check.label == "mirage"), "brier_gain"
                ].iloc[0]
                np.testing.assert_allclose(np.average(gain[mask], weights=w[mask]), known, atol=1e-10, rtol=0)
            tests = {"all": mask}
            for k in (1, 2):
                tests[f"omit_series_{k}"] = mask & ~np.isin(sid, series.index[:k])
            for k in (1, 5, int(np.ceil(len(rounds) / 5))):
                tests[f"omit_rounds_{k}"] = mask & ~np.isin(rid, rounds.index[:k])
            for s in series.index:
                tests[f"series_{s}"] = mask & (sid == s)
            for rule, use in tests.items():
                m = w[use]
                a, b = np.average(left[use, :2], weights=m, axis=0), np.average(right[use, :2], weights=m, axis=0)
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        rule=rule,
                        series=len(np.unique(sid[use])),
                        rounds=len(np.unique(rid[use])),
                        windows=use.sum(),
                        positive_series=(groups(sid, mask=use) > 0).sum(),
                        positive_rounds=(rounds.loc[np.unique(rid[use])] > 0).sum(),
                        mass=m.sum(),
                        ref_brier=a[0],
                        brier=b[0],
                        gain=a[0] - b[0],
                        logloss_gain=a[1] - b[1],
                        contribution=m @ gain[use],
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "mirageleverage.csv", index=False)


if __name__ == "__main__":
    main()
