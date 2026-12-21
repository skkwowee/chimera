"""Nonlinear direct reference against next-casualty integration.

Use identical data and one fixed boosting recipe. Refit direct and
conditional plant forecasts on every outer split. Hold predicted
casualty scores constant. All development spectators.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from radarwin16 import OUT, development, folds, grid, load_forecasts, mass, opening, transfer
from sklearn.ensemble import HistGradientBoostingClassifier


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    r, live, forms = grid(d, h)
    x = forms["move"]
    q = opening(h)[1][r] + 1
    pl = np.load(OUT / "plantregion-local.npz")["delay"][r] <= 20
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        ctrl = mass(split, idx, live[use])
        pred = np.full((len(r), 11), np.nan)
        direct = np.full(len(r), np.nan)
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert np.isnan(pred[b]).all()
            for branch in (False, True):
                m = HistGradientBoostingClassifier(
                    max_iter=65,
                    max_leaf_nodes=8,
                    learning_rate=0.08,
                    l2_regularization=4,
                    early_stopping=False,
                    random_state=16,
                    max_bins=64,
                )
                m.fit(x[np.flatnonzero(a), q[a] if branch else 0], pl[a])
                if branch:
                    pred[b] = m.predict_proba(x[b].reshape(-1, x.shape[2]))[:, 1].reshape(-1, 11)
                else:
                    direct[b] = m.predict_proba(x[b, 0])[:, 1]
        assert np.array_equal(np.isfinite(pred).all(1), use)
        with np.load(OUT / f"radarwin-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            prob = dict(logit=z["plant_move"], logit_next=z["plant_move_next"])
        prob.update(
            tree=direct[use],
            tree_next=(pred[use] * ctrl["actual"]).sum(1),
            tree_team=(pred[use] * ctrl["same_side"]).sum(1),
        )
        prob["blend"] = (prob["tree_next"] + prob["logit_next"]) / 2
        prob["plain"] = (prob["tree"] + prob["logit"]) / 2
        diff = setup(d, idx)
        loss = {k: (p - pl[use]) ** 2 for k, p in prob.items()}
        for key, p in prob.items():
            row = dict(
                split=split, model=key, n=len(idx), brier=loss[key].mean(), forecast=p.mean(), rate=pl[use].mean()
            )
            for base in ["tree", "tree_team", "plain", "logit_next"]:
                row.update({base + "_" + k: v for k, v in diff(loss[base] - loss[key]).items()})
            rows.append(row)
        np.savez_compressed(OUT / f"radartree-{split}-local.npz", r=idx, **prob)
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "radartree.csv", index=False)
    print(out.query("split=='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
