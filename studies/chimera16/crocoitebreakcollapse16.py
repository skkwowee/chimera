"""Round odds from predicted contact states or two second casualties.
Split contact outcomes by the receiving side. No realized state at test."""

import numpy as np
import pandas as pd
from crocoitebreakvalue16 import FILE, development, g, sample
from crocoitecontestvalue16 import integrate
from crocoiteescrowvalue16 import distribution
from crocoiteonairpair16 import OUT, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, v, x, y, status, margin, labels = [f[k] for k in ("s", "v", "pressure", "win", "status", "margin", "labels")]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(dict(r=ids), r, dict(all=s >= 0, t=v < 5, ct=v >= 5))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            side = (v >= 5).astype(int)
            direct, _ = integrate(x, y, cv, margin, 11)
            _, paths = integrate(x, y, cv, status + 7 * side, 14)
            _, coarse = integrate(x, y, cv, np.maximum(0, status - 3) + 4 * side, 8)
            simple = coarse.reshape(-1, 2, 4)[np.arange(len(s)), side]
            contact = paths.reshape(-1, 2, 7)[np.arange(len(s)), side]
            pred = dict(pressure=direct, direct=f[split + "_direct"][:, 0], base=f[split + "_base"][:, 0])
            losses = {}
            for mode in ("full", "none"):
                w = f[split + "_" + mode].astype(float)
                a = w[:, 1:8] / w[:, 1:8].sum(1, keepdims=True)
                b = w[:, 8:19] / w[:, 8:19].sum(1, keepdims=True)
                c = distribution(w[:, 19:])
                pred[mode] = w[:, 0]
                pred[mode + "_path"] = (a * contact).sum(1)
                pred[mode + "_death"] = (np.c_[a[:, :4].sum(1), a[:, 4:]] * simple).sum(1)

                losses[mode] = np.c_[
                    ((a - labels[:, 1:8]) ** 2).sum(1),
                    ((b - labels[:, 8:19]) ** 2).sum(1),
                    ((c - labels[:, 8:19]) ** 2).sum(1),
                    ((w[:, 19:] - labels[:, 19:]) ** 2).mean(1),
                ]
            score(rows, d, plan, split, "process", losses, ["contact", "margin", "slots", "death"], "full")
            loss = {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}
            for ref in ("full_death", "none_death"):
                score(rows, d, plan, split, "win_" + ref, loss, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitebreakcollapse.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
