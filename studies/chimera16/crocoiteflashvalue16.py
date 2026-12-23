"""Refresh the same combat covariates at each update. Score one vote
per eligible opening. Current direct logistic is trained on the same
eligible clocks as casualty pricing. Keep the old combat prior separate."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import board, combat, development, g, m, sample
from crocoitefocusbase16 import BASE, curves, setup
from crocoitemapsitenet16 import cohort
from crocoitepivothelp16 import opening
from crocoitepivotscore16 import score, units
from crocoitepulsevalue16 import updated


def clocks(z, s, h):
    q = opening(z)[0]
    idx = np.full(len(z["r"]), -1)
    idx[q] = np.arange(len(q))
    r = idx[s]
    ok = r >= 0
    return (
        dict(r=z["r"][q]),
        r,
        dict(all=ok, start=ok & (h == 16), later=ok & (h > 16), second=ok & (h == 32), last=ok & (h == 64)),
    )


def predict(x, y, cv):
    out = np.zeros(len(y))
    for a, t in zip(*cv, strict=True):
        fit, st = m.transform(x, a)
        out[t] = m.expit(st(x[t]) @ m.logistic(fit, y[a], penalty=120))
    return out


def main():
    d = development()[0]
    z = sample()
    s, h, a, live, rays = board(z)
    b, r, masks = clocks(z, s, h)
    design = combat(d, z, s, h, a, live, rays)
    old = updated(d, z)[s]
    np.testing.assert_allclose(design[h == 16], old[h == 16], atol=1e-5)
    y = d.win.to_numpy()[z["r"][s]].astype(float)
    whole = setup(z)[0]
    idx = np.searchsorted(np.flatnonzero(cohort(z)), s)
    np.testing.assert_array_equal(whole["r"][idx], z["r"][s])
    # units needs nonnegative ids, unused reports have all masks false.
    plan = units(b, r, masks)
    rows = []
    with np.load(BASE) as core:
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            initial = curves(core, whole, split)
            frozen = initial["prior"][idx]
            current = predict(design, y, cv)
            stale = predict(old, y, cv)
            hp = predict(np.c_[design[:, :-7], old[:, -7:]], y, cv)
            view = predict(np.c_[old[:, :-7], design[:, -7:]], y, cv)
            gains = dict(
                current=current,
                old=stale,
                hp=hp,
                view=view,
                prior=frozen,
                update=(frozen + current - stale).clip(0, 1),
                history=predict(np.c_[design, old[:, -7:]], y, cv),
            )
            loss = {k: ((p - y) ** 2)[:, None] for k, p in gains.items()}
            for ref in ("current", "prior"):
                score(rows, d, plan, split, ref, loss, ["win"], ref)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteflashvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
