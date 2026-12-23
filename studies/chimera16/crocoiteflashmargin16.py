"""Project player risks into expected side differences and reprice
combat. Fit on realized margins, deploy on forecasts. Keep direct models
and the frozen combat forecast on identical eligible updates."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import FILE, board, combat, development, g, m, sample
from crocoiteflashvalue16 import BASE, clocks, cohort, curves, predict, score, setup, units, updated


def main():
    d = development()[0]
    z = sample()
    s, h, a, live, rays = board(z)
    b, r, masks = clocks(z, s, h)
    plan = units(b, r, masks)
    x = combat(d, z, s, h, a, live, rays)
    old = updated(d, z)[s]
    y = d.win.to_numpy()[z["r"][s]].astype(float)
    whole = setup(z)[0]
    idx = np.searchsorted(np.flatnonzero(cohort(z)), s)
    rows = []
    with np.load(FILE) as f, np.load(BASE) as prior:
        np.testing.assert_array_equal(f["s"], s)
        np.testing.assert_array_equal(f["h"], h)
        q, u = f["q"], f["u"]
        sign = np.where(u < 5, -1.0, 1.0)

        def margin(v):
            return np.column_stack([np.bincount(q, weights=col * sign, minlength=len(s)) for col in v.T])

        truth = margin(f["y"])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            base = curves(prior, whole, split)["prior"][idx]
            current = predict(x, y, cv)
            stale = predict(old, y, cv)
            update = (base + current - stale).clip(0, 1)
            bank = {k.removeprefix(split + "_"): margin(f[k]) for k in f.files if k.startswith(split + "_")}
            pred = dict(current=current, prior=base, update=update)
            for key, cols in dict(death=[0], kill=[1], quick=[4], trade=[6], pair=[0, 1], all=list(range(7))).items():
                designs = {
                    name: v[:, cols]
                    for name, v in bank.items()
                    if (key == "death" or name in ("full", "base", "simple")) and v.shape[1] > max(cols)
                }
                est = {name: np.zeros(len(y)) for name in designs}
                for train, test in zip(*cv, strict=True):
                    mat, st = m.transform(x, train)
                    beta = m.logistic(np.c_[mat, 4 * truth[train][:, cols]], y[train], penalty=120)
                    initial = st(x[test]) @ beta[: -len(cols)]
                    for name, v in designs.items():
                        est[name][test] = m.expit(initial + 4 * v[test] @ beta[-len(cols) :])
                for name, v in est.items():
                    pred[key + "_" + name] = v
                    if name == "full":
                        pred["correct_" + key] = (update + v - current).clip(0, 1)
            loss = {k: ((v - y) ** 2)[:, None] for k, v in pred.items()}
            for ref in ("current", "update", "death_full"):
                score(rows, d, plan, split, ref, loss, ["win"], ref)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteflashmargin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
