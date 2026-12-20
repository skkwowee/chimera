"""Separate one-sided gunfire from formation and prior-site placement in preplant winner models."""

import numpy as np
import pandas as pd
from formgate16 import signals
from formsite16 import features
from formwin16 import design
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression


def design_blocks(d, h):
    x, pre, _ = design(d, h)
    opts, shoot = signals(d, h)
    side = shoot[:, 0].astype(float) - shoot[:, 1]
    intact = (h[:, -3, :, 5] == h[:, -1, :, 5]).all(1)
    early = d.seconds.to_numpy() < 40
    sight = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, -1] > 0
    live = h[:, -1, :, 5] > 0
    contact = ((sight | sight.transpose(0, 2, 1)) & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)).any(2)
    unseen = ~(contact & fire & live).any(1)
    z = features(d, h)
    available = z["site"][:, 0] > 0
    state = x["state"]
    formation = opts["actual"]
    shots = np.c_[
        side, shoot, side * intact, side * early, side * unseen, side * intact * unseen, side * intact * unseen * early
    ]
    context = np.c_[state, shots]
    site = np.c_[context, z["site"]]
    movement = np.c_[site, z["rotation"]]
    pressure = np.c_[movement, z["pressure"]]
    variants = dict(
        state=state,
        formation=np.c_[state, formation],
        one=np.c_[state, side],
        shots=context,
        combined=np.c_[context, formation],
        site=site,
        movement=movement,
        pressure=pressure,
        opposite=np.c_[movement, z["opposite"]],
        full=np.c_[pressure, formation],
        uniform=np.c_[pressure, opts["fire"]],
    )
    return variants, pre, available, (side < 0) & intact & unseen & early


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = d.win.to_numpy()
    variants, pre, available, special = design_blocks(d, h)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        pred = {k: np.full(n, np.nan) for k in variants}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = tr[pre[tr]], te[pre[te]]
            if not len(b):
                continue
            assert not set(d.series.iloc[a]) & set(d.series.iloc[b])
            for key, x in variants.items():
                fit = LogisticRegression(C=0.1, max_iter=500).fit(x[a], y[a])
                assert fit.n_iter_.max() < 500 and np.isnan(pred[key][b]).all()
                pred[key][b] = fit.predict_proba(x[b])[:, 1]
        np.testing.assert_allclose(pred["state"], np.load(OUT / f"formwin-{split}-local.npz")["state"], equal_nan=True)
        assert all(np.array_equal(np.isfinite(p), pre[:n]) for p in pred.values())
        np.savez(OUT / f"formdefense-{split}-local.npz", **pred)
        for key, ctrl in [
            ("formation", "state"),
            ("one", "state"),
            ("shots", "state"),
            ("shots", "one"),
            ("combined", "shots"),
            ("combined", "formation"),
            ("site", "shots"),
            ("movement", "site"),
            ("pressure", "movement"),
            ("pressure", "opposite"),
            ("full", "pressure"),
            ("full", "uniform"),
        ]:
            p, q = pred[key], pred[ctrl]
            diff = np.where(pre[:n], (q - y[:n]) ** 2 - (p - y[:n]) ** 2, 0)
            update = np.clip(ref + np.where(pre[:n], 0.5 * (p - q), 0), 0, 1)
            gain = (ref - y[:n]) ** 2 - (update - y[:n]) ** 2
            rows.append(
                dict(
                    split=split,
                    model=key,
                    control=ctrl,
                    with_sites=w @ (diff * available[:n]),
                    without_sites=w @ (diff * ~available[:n]),
                    early_ct=w @ (diff * special[:n]),
                    **interval(dev, w, diff),
                    **{"transfer_" + k: v for k, v in interval(dev, w, gain).items()},
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "formdefense.csv", index=False)
    print(
        out[["split", "model", "control", "gain", "lower", "upper", "with_sites", "early_ct", "transfer_gain"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
