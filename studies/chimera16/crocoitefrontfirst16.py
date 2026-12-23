"""Chronological first eligible rows. Compare models on identical clocks."""

import numpy as np
import pandas as pd
from crocoitecontestscore16 import OUT, score, units
from crocoitecontestvalue16 import integrate
from crocoitedenseboard16 import FILE, development, g, sample
from crocoitedensescene16 import FILE as SCENE
from crocoitedenseseed16 import FILE as SEED


def earliest(z, s, h, w, p, eligible):
    r = z["r"][s]
    tick = z["t"][s] + h
    j = np.flatnonzero(eligible)
    order = j[np.lexsort((p[j], w[j], s[j], tick[j], r[j]))]
    mask = np.zeros(len(s), bool)
    mask[order[np.unique(r[order], return_index=True)[1]]] = True
    return mask


def margin(b, seed, split, mode):
    prob = b[split + "_" + mode][:, -9:].astype(float).reshape(-1, 3, 3).sum(2)
    return (prob / prob.sum(1, keepdims=True) + seed[split + "_" + mode]) / 2


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as b, np.load(SCENE) as c, np.load(SEED) as seed:
        s, h, w, p, x, net = [b[k] for k in ("s", "h", "w", "p", "pressure", "margin")]
        for k in ("s", "w", "p"):
            np.testing.assert_array_equal(b[k], seed[k])
            np.testing.assert_array_equal(b[k], c[k])
        live = c["x"][:, :, 5] > 0
        elapsed = (z["t"][s] + h - z["start"][s]) / 64
        first = earliest(z, s, h, w, p, s >= 0)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        assert first.sum() == len(ids)
        side = (w >= 5).astype(int)
        y = d.win.to_numpy()[z["r"][s]].astype(float)
        sign = 1 - 2 * side
        a = b["fresh"]
        region = np.c_[x, sign, sign[:, None] * (a[:, 5:18] - a[:, 18:31]), h, elapsed, live.sum(1)]
        named = dict(
            all=s >= 0,
            first=first,
            early=first & (elapsed <= 45),
            late=first & (elapsed > 45),
            intact=first & live.all(1),
            even=first & (live[:, :5].sum(1) == live[:, 5:].sum(1)),
        )
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = {}
            for name, mat in (("pressure", x), ("actors", region)):
                direct, board = integrate(mat, y, (tr[:, s], te[:, s]), net + 3 * side, 6)
                board = board.reshape(len(s), 2, 3)[np.arange(len(s)), side]
                pred[name] = direct
                for mode in ("full", "bare", "none"):
                    pred[name + "_" + mode] = (board * margin(b, seed, split, mode)).sum(1)
            masks = named.copy()
            shift = pred["pressure_full"] - pred["pressure"]
            for cut in (0.025, 0.05, 0.075, 0.1):
                masks[f"shift{cut}"] = earliest(z, s, h, w, p, abs(shift) >= cut)
            for name, j in masks.items():
                if not j.any():
                    continue
                up = np.where(shift[j] >= 0, 1, -1)
                rows.append(
                    dict(
                        panel="sample",
                        split=split,
                        scope=name,
                        n=j.sum(),
                        possible=len(ids),
                        seconds=np.median(elapsed[j]),
                        alive=live[j].sum(1).mean(),
                        change=np.mean(abs(shift[j])),
                        observed=np.mean(up * (y[j] - pred["pressure"][j])),
                    )
                )
            plan = units(dict(r=ids), r, masks)
            loss = {k: ((v - y) ** 2)[:, None] for k, v in pred.items()}
            for ref in ("pressure_full", "actors_full"):
                score(rows, d, plan, split, "price_" + ref, loss, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitefrontfirst.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
