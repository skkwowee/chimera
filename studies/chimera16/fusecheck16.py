"""Challenge exact-plant CT win forecasts with direct regularization controls.
Hold all scenario probabilities fixed. Compare single and averaged models.
Alert cutoffs and examples are descriptive development checks.
"""

import numpy as np
import pandas as pd
from fuserisk16 import sets
from fusevalue16 import frame
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, t, live, base, _, _, _ = frame()
    truth = 1 - d.win.to_numpy()[r]
    with np.load(OUT / "fuseclock-local.npz") as z:
        np.testing.assert_array_equal((r, t), (z["r"], z["tick"]))
        wait = z["wait"]
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        y = truth[use]
        with np.load(OUT / f"fusevalue-{split}-local.npz") as z:
            np.testing.assert_array_equal(idx, z["r"])
            p = {k: z["win_" + k] for k in ("direct", "lean", "lean_full_5", "direct_full_5", "direct_roster_5")}
        for key in ("direct", "lean"):
            for c in (0.01, 0.1, 0.4):
                pred = np.full(len(r), np.nan)
                x = base[key]
                for a, b in sets(d, n, r, split):
                    sc = StandardScaler().fit(x[a])
                    fit = LogisticRegression(C=c, max_iter=400).fit(sc.transform(x[a]), truth[a])
                    pred[b] = fit.predict_proba(sc.transform(x[b]))[:, 1]
                p[key + str(c)] = pred[use]
        p["simple"] = (p["lean"] + p["direct"]) / 2
        p["mixed"] = (p["lean_full_5"] + p["direct_full_5"]) / 2
        roster = live[use].reshape(-1, 2, 5).sum(2)
        for scope, mask in dict(
            all=idx >= 0,
            level=roster[:, 0] == roster[:, 1],
            behind=roster[:, 0] > roster[:, 1],
            ahead=roster[:, 0] < roster[:, 1],
        ).items():
            diff = setup(d, idx[mask])
            losses = {k: (v[mask] - y[mask]) ** 2 for k, v in p.items()}
            for key, v in p.items():
                assert np.isfinite(v).all()
                row = dict(
                    split=split,
                    scope=scope,
                    model=key,
                    n=mask.sum(),
                    forecast=v[mask].mean(),
                    rate=y[mask].mean(),
                    brier=losses[key].mean(),
                )
                for ref in ("direct", "simple", "direct0.01", "direct0.1", "lean0.1", "direct_roster_5"):
                    row.update({ref + "_" + a: b for a, b in diff(losses[ref] - losses[key]).items()})
                rows.append(row)
        for key in ("mixed", "direct_full_5"):
            v = p[key]
            for cut in (0.5, 0.65, 0.8):
                mask = v >= cut
                hit = mask & (y == 1)
                assert (wait[use][hit] > 0).all()
                rows.append(
                    dict(
                        split=split,
                        scope="alert",
                        model=key,
                        n=mask.sum(),
                        forecast=v[mask].mean(),
                        rate=y[mask].mean(),
                        cut=cut,
                        hits=hit.sum(),
                        miss=(mask & ~hit).sum(),
                        wins=y.sum(),
                        lead_to_first_attempt=np.median(wait[use][hit]) / 64,
                    )
                )
                if cut == 0.65:
                    for good in (True, False):
                        eligible = np.flatnonzero(mask & (y == good))
                        if len(eligible):
                            j = eligible[np.argmax(v[eligible])]
                            rec = d.iloc[idx[j]]
                            print(
                                split,
                                key,
                                rec.demo,
                                rec["round"],
                                t[use][j],
                                v[j],
                                y[j],
                                wait[use][j] / 64 if wait[use][j] >= 0 else "no attempt",
                                roster[j],
                            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusecheck.csv", index=False)
    print(out.query("scope=='all' and model=='mixed'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
