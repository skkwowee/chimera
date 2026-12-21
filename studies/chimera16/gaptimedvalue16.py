"""Advance the postplant clock for each possible next victim and timing.

Fit the observed training scenario, then average over all held scenarios
at the same death tick as gapobject. For no reply, keep time unchanged.
For a reply, use the midpoint of the forecast interval. This does not
infer future movement, plant events or defuse completion. Development.
"""

import numpy as np
import pandas as pd
from gapcornerfit16 import aggregate
from gapcornerval16 import values
from gapdouble16 import setup
from gaplanehold16 import transfer
from gapobject16 import inputs
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts


def main():
    d, h, _, _ = development()
    t = timeline(h)
    n = len(load_forecasts()[0])
    r = np.flatnonzero(t["first_tick"] > 0)
    y = d.win.to_numpy()[r]
    forms, _, post, age, _ = inputs(d, t, r)
    gear = forms["gear"]
    np.testing.assert_allclose(gear[:, 0, -4], age)
    cases = [gear[:, :1]]
    for lag in (0.25, 0.75, 1.50):
        v = gear[:, 1:].copy()
        v[:, :, 0] += lag
        v[:, :, 2] += lag * post[:, None]
        v[:, :, -4] += lag * post[:, None]
        v[:, :, -3] = (v[:, :, -4] - 20).clip(min=0)
        cases.append(v)
    grid = np.concatenate(cases, axis=1)
    gap = t["second_tick"][r] - t["first_tick"][r]
    label = 1 + t["second_victim"][r] + 10 * np.searchsorted([32, 64], gap, side="right")
    np.testing.assert_array_equal(label == 0, gap <= 0)
    out = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        est = np.full(grid.shape[:2], np.nan)
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            if b.any():
                assert np.isnan(est[b]).all()
                est[b] = values(grid, y, label, a, b)
        assert np.array_equal(np.isfinite(est).all(1), use)
        with np.load(OUT / f"gapobject-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            pred = dict(frozen=z["gear_actual"], direct=z["gear_direct"])
        with np.load(OUT / f"gapracetime-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            e, b = z["e"], z["b"]
            for k in ("role", "cues", "clock", "hazard", "reversed"):
                p = z[k] if k != "reversed" else z["cues"][:, ::-1]
                mass = aggregate(idx, e.repeat(3), (b[:, None] + np.arange(3) * 10).ravel(), p.ravel(), 30)
                pred[k] = (mass * est[use]).sum(1)
        for scope, mask in dict(all=np.ones(len(idx), bool), post=post[use]).items():
            diff = setup(d, idx[mask])
            loss = {k: (v[mask] - y[use][mask]) ** 2 for k, v in pred.items()}
            for k in ("cues", "hazard", "clock"):
                for ref in ("direct", "frozen", "role", "reversed"):
                    out.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=k,
                            ref=ref,
                            n=mask.sum(),
                            brier=loss[k].mean(),
                            mean_move=np.abs(pred[k] - pred[ref])[mask].mean(),
                            **diff(loss[ref] - loss[k]),
                        )
                    )
    table = pd.DataFrame(out)
    table.to_csv(OUT / "gaptimedvalue.csv", index=False)
    print(table.query("model=='cues' and ref in ['frozen','reversed']").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
