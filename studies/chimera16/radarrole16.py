"""Why does assigning the next casualty to a specific player help?

Hold the total chance that T or CT suffers the first death fixed.
Reintroduce carrier risk, noncarrier allocation or defender allocation
one at a time. Compare the carrier allocation with one made using a
rotated living teammate as the focal slot. Spectator development only.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from radarwin16 import OUT, development, fit, folds, grid, load_forecasts, mass, opening, transfer


def controls(cases, live, c):
    p = cases["actual"]
    same = cases["same_side"]
    other = c[np.arange(len(c))[:, None], rotate(live)] & live
    np.testing.assert_array_equal(c.sum(1), other.sum(1))

    def focus(mask):
        t = live[:, :5] & ~mask[:, :5]
        prob = same.copy()
        v = p[:, 1:6]
        prob[:, 1:6] = np.where(t, (v * t).sum(1, keepdims=True) / t.sum(1, keepdims=True).clip(min=1), v)
        return prob

    keep = np.c_[p[:, :6], same[:, 6:]]
    guard = np.c_[same[:, :6], p[:, 6:]]
    ctrl = dict(actual=p, team=same, holder=focus(c), wrong=focus(other), attack=keep, guard=guard)
    for v in ctrl.values():
        np.testing.assert_allclose(v[:, 1:].reshape(-1, 2, 5).sum(2), p[:, 1:].reshape(-1, 2, 5).sum(2))
        assert not v[:, 1:][~live].any()
    return ctrl


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    r, live, forms = grid(d, h)
    q = opening(h)[1][r] + 1
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1] > 0
    c = c[:, :, 0]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1] > 0
    pl = np.load(OUT / "plantregion-local.npz")["delay"][r] <= 20
    y = d.win.to_numpy()[r]
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        ctrl = controls(mass(split, idx, live[use]), live[use], c[use])
        pred = np.full((len(r), 11, 3), np.nan)
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            if b.any():
                assert np.isnan(pred[b]).all()
                pred[b] = fit(forms["move"], q, pl, y, a, b)
        assert np.array_equal(np.isfinite(pred).all((1, 2)), use)
        with np.load(OUT / f"radarwin-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            ref = z["plant_move_next"]
            direct = z["plant_move"]
        prob = {k: (pred[use, :, 0] * v).sum(1) for k, v in ctrl.items()}
        np.testing.assert_allclose(prob["actual"], ref, atol=1e-9)
        prob["direct"] = direct
        g = pd.factorize(d.series.iloc[idx])[0]
        m = g.max() + 1
        boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, 10000)
        known = c[use].any(1)
        outside = known & ~(zone[use] & c[use]).any(1)
        many = live[use, :5].sum(1) >= 3
        rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[idx]
        weight = 1 / np.bincount(rd)[rd]
        carrier = (ctrl["actual"][:, 1:] * c[use]).sum(1)
        for group, mask in dict(
            all=np.ones(len(idx)),
            round=weight,
            outside=outside,
            three=outside & many,
            unheld=~known,
            threatened=outside & (carrier >= 0.15),
            ten=live[use].all(1),
            other=d["map"].to_numpy()[idx] != "nuke",
        ).items():
            den = boot @ np.bincount(g, mask, minlength=m)
            loss = {k: (p - pl[use]) ** 2 for k, p in prob.items()}
            for key, p in prob.items():
                row = dict(
                    split=split,
                    scope=group,
                    model=key,
                    n=(mask > 0).sum(),
                    brier=np.average(loss[key], weights=mask),
                    forecast=np.average(p, weights=mask),
                    rate=np.average(pl[use], weights=mask),
                )
                for base in ["team", "wrong", "holder", "attack", "direct"]:
                    by = np.bincount(g, mask * (loss[base] - loss[key]), minlength=m)
                    lo, hi = np.quantile((boot @ by)[den > 0] / den[den > 0], [0.025, 0.975])
                    row.update(
                        {
                            base + "_gain": by.sum() / mask.sum(),
                            base + "_low": lo,
                            base + "_high": hi,
                            base + "_improved": (by > 0).sum(),
                        }
                    )
                rows.append(row)
        np.savez_compressed(OUT / f"radarrole-{split}-local.npz", r=idx, branch=pred[use, :, 0], risk=carrier, **prob)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "radarrole.csv", index=False)
    print(
        table.query("scope=='all' and model in ('actual','holder','attack','guard')")
        .iloc[:, :18]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
