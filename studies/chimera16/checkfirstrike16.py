"""Score first live-pair hits, event calibration and heuristic winner transfer."""

import numpy as np
import pandas as pd
from firstrike16 import I, J, labels
from history16 import OUT, development, folds, load_forecasts
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    y = labels(valid)
    dead = np.load(OUT / "outcomes-local.npz")["when"] > 0
    hit = 1 - y[:n, -1].astype(float)
    w = weights(dev)
    win = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        p = dict(np.load(OUT / f"firstrike-{split}-local.npz"))
        joint = p["direct"][:, :-1].reshape(n, 2, 5, 5)
        product = (
            joint.sum(3, keepdims=True) * joint.sum(2, keepdims=True) / joint.sum((2, 3), keepdims=True).clip(min=1e-30)
        )
        for axis in (2, 3):
            np.testing.assert_allclose(product.sum(axis), joint.sum(axis), atol=1e-12)
        p["product"] = np.column_stack([product.reshape(n, 50), p["direct"][:, -1]])
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        effect = (raw[..., 23] - raw[:, :, 0, 24, None]).mean(0)[:, J]
        rate = np.full(n, np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            mass = y[tr, :-1]
            rate[te] = (mass * dead[tr][:, J]).sum() / mass.sum()
        assert ((rate > 0) & (rate < 1)).all()
        base = np.load(OUT / f"spotfit-{split}-local.npz")["timing"]
        inc = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"]
        pred = {"inc": inc}
        loss = {}
        for key, q in p.items():
            assert np.isfinite(q).all() and q.min() >= 0
            np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
            assert q[:, :-1][~valid[:n]].max() < 1e-10
            delta = ((q[:, :-1] - p["context"][:, :-1]) * effect).sum(1) * rate
            pred[key] = np.clip(base + delta, 0, 1)
            loss[key] = ((q - y[:n]) ** 2).sum(1)
        np.testing.assert_allclose(pred["product"], pred["direct"], atol=1e-12)
        pred["product"] = pred["direct"]  # Remove floating-point noise after checking equivalence.
        np.testing.assert_array_equal(pred["context"], base)
        for key in p:
            for control in ("context", "rotated", "direct", "inc", "product"):
                if "product" in (key, control) and (key, control) != ("direct", "product"):
                    continue
                if control == key:
                    continue
                for task in ("pair", "winner"):
                    if task == "pair" and control == "inc":
                        continue
                    if task == "pair":
                        a, b = loss[control], loss[key]
                        cal = score(1 - p[key][:, -1], hit, w)
                    else:
                        a, b = (pred[control] - win) ** 2, (pred[key] - win) ** 2
                        cal = score(pred[key], win, w)
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            recipe=key,
                            control=control,
                            reference=w @ a,
                            brier=w @ b,
                            ece=cal["ece"],
                            auc=cal["auc"],
                            **interval(dev, w, a - b),
                        )
                    )
        np.savez(OUT / f"strikeblend-{split}-local.npz", **pred)
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-12)
    print(
        table[(table.recipe == "direct") | ((table.recipe == "social") & (table.control == "direct"))]
        .round(7)
        .to_string(index=False)
    )
    table.to_csv(OUT / "firstrike.csv", index=False)


if __name__ == "__main__":
    main()
