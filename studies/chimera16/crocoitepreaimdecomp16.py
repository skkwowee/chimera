"""Log loss for three mutually exclusive outcomes has two additive terms.
Report exchange uncertainty and order uncertainty on the same round weights."""

import numpy as np
import pandas as pd
from crocoitecontestscore16 import OUT, score, units
from crocoitepreaimablate16 import FILE, development, g, sample
from crocoitepreaimcombat16 import FILE as COMBAT
from crocoitepreaimstage16 import FILE as STAGE


def logloss(p, y):
    return -np.log(np.where(y, p, 1 - p).clip(1e-8, 1))


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(STAGE) as h, np.load(COMBAT) as b:
        for key in ("s", "w", "p", "cell"):
            np.testing.assert_array_equal(f[key], h[key])
            np.testing.assert_array_equal(f[key], b[key])
        s, w, v, vacant, cell = [b[k] for k in ("s", "w", "v", "vacant", "cell")]
        hit = cell > 0
        first = (cell >= 1) & (cell <= 4)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        masks = dict(all=s >= 0, original=w == v, relief=vacant & (w != v))
        plan = units(dict(r=ids), r, masks)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            np.testing.assert_array_equal(f[split + "_full"], h[split + "_base"])
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            loss = {}
            for mode, a in bank.items():
                exchange = a[:, 0]
                win = a[:, 1]
                prob = exchange * win
                arrival = logloss(exchange, hit)
                order = logloss(win, first) * hit
                joint = -np.log(np.where(first, prob, np.where(hit, exchange * (1 - win), 1 - exchange)).clip(1e-16))
                np.testing.assert_allclose(joint, arrival + order, atol=1e-5)
                loss[mode] = np.c_[
                    arrival,
                    order,
                    joint,
                    (exchange - hit) ** 2,
                    (prob - first) ** 2,
                    (exchange * bank["full"][:, 1] - first) ** 2,
                    (win * bank["full"][:, 0] - first) ** 2,
                ]
            score(
                rows,
                d,
                plan,
                split,
                "loss",
                loss,
                ["arrival", "order", "joint", "exchange", "first", "vary_exchange", "vary_order"],
                "full",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitepreaimdecomp.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
