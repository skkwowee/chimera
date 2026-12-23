"""Test change in forecast casualty margin against the original combat
forecast. Only use forecasts for the same report, never later updates."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import FILE, board, combat, development, g, m, sample
from crocoiteflashvalue16 import BASE, clocks, cohort, curves, predict, score, setup, units, updated


def main():
    d = development()[0]
    z = sample()
    s, h, a, live, rays = board(z)
    b, r, masks = clocks(z, s, h)
    plan = units(b, r, {k: masks[k] for k in ("all", "later", "last")})
    x = combat(d, z, s, h, a, live, rays)
    old = updated(d, z)[s]
    y = d.win.to_numpy()[z["r"][s]].astype(float)
    whole = setup(z)[0]
    idx = np.searchsorted(np.flatnonzero(cohort(z)), s)
    start = np.searchsorted(s, s)
    assert (h[start] == 16).all()
    lead = live[:, :5].sum(1) - live[:, 5:].sum(1)
    rows = []
    with np.load(FILE) as f, np.load(BASE) as prior:
        np.testing.assert_array_equal(f["s"], s)
        np.testing.assert_array_equal(f["h"], h)
        q, u = f["q"], f["u"]
        sign = np.where(u < 5, -1.0, 1.0)

        def margin(v):
            return np.bincount(q, weights=sign * v, minlength=len(s))

        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            base = curves(prior, whole, split)["prior"][idx]
            current = predict(x, y, cv)
            stale = predict(old, y, cv)
            update = (base + current - stale).clip(0, 1)
            pred = dict(prior=base, update=update, current=current)
            # Infer slope of one additional casualty on train only.
            # Use log odds to keep the update small at extreme priors.
            truth = margin(f["y"][:, 0])
            slope = np.zeros(len(y))
            for train, test in zip(*cv, strict=True):
                mat, _ = m.transform(x, train)
                slope[test] = 4 * m.logistic(np.c_[mat, 4 * truth[train]], y[train], penalty=120)[-1]
            p = base.clip(0.0001, 0.9999)
            logit = np.log(p / (1 - p))
            change = lead - lead[start]

            def reprice(v, logit=logit, slope=slope):
                return m.expit(logit + slope * v)

            pred["count"] = reprice(change)
            for name in ("full", "simple", "base", "peer", "mute"):
                v = f[split + "_" + name]
                risk = margin(v[:, 0])
                delta = risk - risk[start]
                pred[name] = reprice(change + delta)
                if name == "full":
                    pred["reverse"] = reprice(change - delta)
                    pred["partial"] = reprice(change + 0.5 * delta)
                    pred["blend"] = (update + pred[name]) / 2
                    pred["risk"] = reprice(delta)
                    quick = margin(v[:, 4])
                    pred["quick"] = reprice(change + quick - quick[start])
                    pressure = -margin(v[:, 1])
                    pred["kill"] = reprice(change + pressure - pressure[start])
            for name in ("base", "simple", "peer", "mute", "count", "prior", "reverse"):
                pred["blend_" + name] = (update + pred[name]) / 2
            loss = {k: ((v - y) ** 2)[:, None] for k, v in pred.items()}
            for ref in ("prior", "update", "full", "blend"):
                score(rows, d, plan, split, ref, loss, ["win"], ref)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteflashchange.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
