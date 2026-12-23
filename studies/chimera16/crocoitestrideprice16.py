"""Anchored changes in expected player advantage. Compare the same
deadline, a rolling horizon and a direct state refresh at matched clocks."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import FILE as OLD
from crocoiteflashten16 import board, combat, development, g, m, sample
from crocoiteflashvalue16 import BASE, clocks, cohort, curves, predict, score, setup, units, updated
from crocoitestrideend16 import FILE, ROOT

BANK = ROOT / "crocoitestrideprice-round-local.npz"


def main():
    d = development()[0]
    z = sample()
    s, h, a, live, rays = board(z)
    b, r, masks = clocks(z, s, h)
    plan = units(b, r, {k: masks[k] for k in ("all", "later", "last")})
    x = combat(d, z, s, h, a, live, rays)
    y = d.win.to_numpy()[z["r"][s]].astype(float)
    whole = setup(z)[0]
    use = np.flatnonzero(cohort(z))
    idx = np.searchsorted(use, s)
    np.testing.assert_array_equal(use[idx], s)
    start = np.searchsorted(s, s)
    assert (h[start] == 16).all()
    stale = updated(d, z)[s]
    np.testing.assert_allclose(x[start], stale, atol=1e-5)
    lead = live[:, :5].sum(1) - live[:, 5:].sum(1)
    change = lead - lead[start]
    rows = []
    out = dict(s=s, h=h)
    with np.load(FILE) as f, np.load(BASE) as prior, np.load(OLD) as old:
        for key in ("s", "h", "q", "u"):
            np.testing.assert_array_equal(f[key], old[key])
        np.testing.assert_array_equal(f["s"], s)
        np.testing.assert_array_equal(f["h"], h)
        q, u = f["q"], f["u"]
        sign = np.where(u < 5, -1.0, 1.0)

        def margin(v):
            return np.bincount(q, weights=sign * v, minlength=len(s))

        targets = f["y"]
        for j in (0, 2):
            truth = lead + margin(targets[:, j])
            np.testing.assert_array_equal(truth, truth[start])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            base = curves(prior, whole, split)["prior"][idx]
            current = predict(x, y, cv)
            direct = (base + current - current[start]).clip(0, 1)
            pred = dict(prior=base, direct=direct, shrink=(direct + base) / 2)
            # Keep common slope to separate changes in risk from changes in valuation.
            truth = margin(targets[:, 1])
            slope = np.zeros(len(y))
            for train, test in zip(*cv, strict=True):
                mat, _ = m.transform(x, train)
                slope[test] = 4 * m.logistic(np.c_[mat, 4 * truth[train]], y[train], penalty=120)[-1]

            def reprice(v, base=base, slope=slope):
                odds = np.exp(slope * v)
                return base * odds / (1 - base + base * odds)

            def diff(v, start=start):
                risk = margin(v)
                return risk - risk[start]

            full = f[split + "_full"]
            delta = diff(full[:, 0])
            moves = dict(
                fixed=change + delta,
                rolling=change + diff(full[:, 1]),
                short=change + diff(full[:, 2]),
                count=change,
                reverse=change - delta,
                partial=change + 0.5 * delta,
                previous=change + diff(old[split + "_full"][:, 0]),
            )
            for name in ("none", "simple", "peer", "base", "wrong", "nostride"):
                if split + "_" + name in f:
                    moves[name] = change + diff(f[split + "_" + name][:, 0])
            for name, v in moves.items():
                p = reprice(v)
                pred["only_" + name] = p
                pred[name] = (p + direct) / 2
            for name, p in pred.items():
                np.testing.assert_allclose(p[start], base[start], atol=1e-10)
                out[split + "_" + name] = p
            loss = {k: ((v - y) ** 2)[:, None] for k, v in pred.items()}
            for ref in ("prior", "fixed", "direct"):
                score(rows, d, plan, split, ref, loss, ["win"], ref)
    np.savez(BANK, **out)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitestrideprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
