"""Preserve the same forecast of casualty balance when testing whether
contact identity buys anything in held round pricing."""

import numpy as np
import pandas as pd
from crocoitecontestvalue16 import integrate
from crocoiteonairpair16 import OUT, score, units
from crocoitetakejoint16 import FILE, NAMES, development, g, sample


def normalized(x):
    return x / x.sum(1, keepdims=True).clip(1e-9)


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, v, x, y, cell, margin, joint, count, labels = [
            f[k] for k in ("s", "v", "pressure", "win", "cell", "margin", "joint", "count", "y")
        ]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(
            dict(r=ids), r, dict(all=s >= 0, options=count > 0, shooter=v == z["i"][s], receiver=v != z["i"][s])
        )
        side = (v >= 5).astype(int)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            direct, board = integrate(x, y, cv, joint + 12 * side, 24)

            def cond(index, dim, cv=cv):
                _, odds = integrate(x, y, cv, index + dim * side, 2 * dim)
                return odds.reshape(len(y), 2, dim)[np.arange(len(y)), side]

            all_cells = board.reshape(len(y), 2, 12)[np.arange(len(y)), side]
            coarse = cond(margin, 3)
            two = cond(margin * 2 + (cell > 0), 6)
            price = cond(cell, 4)
            pred = dict(pressure=direct)
            losses = {}
            process = {}
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            for mode, w in bank.items():
                if mode != "event":
                    pred[mode] = np.where(side == 0, w[:, 0], 1 - w[:, 0])
                if mode == "direct":
                    continue
                contact = normalized(w if mode == "event" else w[:, 1:5])
                losses[mode] = ((contact - labels[:, 1:5]) ** 2).sum(1, keepdims=True)
                if mode == "event":
                    continue
                process[mode] = (w[:, : len(NAMES)] - labels[:, : len(NAMES)]) ** 2
                prob = normalized(w[:, len(NAMES) :])
                table = prob.reshape(len(y), 3, 4)
                collapsed = np.stack([table[:, :, 0], table[:, :, 1:].sum(2)], 2).reshape(len(y), 6)
                pred[mode + "_joint"] = (prob * all_cells).sum(1)
                pred[mode + "_coarse"] = (table.sum(2) * coarse).sum(1)
                pred[mode + "_binary"] = (collapsed * two).sum(1)
                pred[mode + "_contact"] = (contact[:, [3, 0, 1, 2]] * price).sum(1)
            score(rows, d, plan, split, "events", process, NAMES, "full")
            score(rows, d, plan, split, "recovery", losses, ["sum"], "full")
            loss = {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}
            for ref in ("pressure", "full_coarse", "full_binary"):
                score(rows, d, plan, split, "win_" + ref, loss, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitetakevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
