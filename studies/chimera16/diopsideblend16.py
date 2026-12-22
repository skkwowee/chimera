"""Diopside. Project two ordered sources into helper forecasts.

Compare against removing self hits and renormalizing. Use the
previous Augite gun death proxy and Direct timing when both
events occur. Every test uses the same threats. Development only.
"""

import numpy as np
import pandas as pd
from diopsidescore16 import FILE as RELAY
from diopsidescore16 import OLD, OUT, assess_one, development, merge, models, old, problem, read, stats
from diopsidesource16 import FILE, SELF, paths, project, start


def forecasts(z, m, s, j, masks):
    live = masks["all"]
    raw = models(RELAY, z, m, s)
    src = models(FILE, z, m, s)
    prior = models(OLD, z, m, s)["split"].astype(float)
    direct = raw["direct"].astype(float)
    u = direct[:, :, :15].reshape(-1, 10, 5, 3)
    order = u[..., 1] / u[..., 1:].sum(3).clip(1e-14)
    death = prior[:, :, 10:20].sum(2)
    pred = dict(clock=raw["clock"].astype(float), direct=direct)
    pred.update(old(z, m, s, j, live))
    for k, q in src.items():
        q = q.astype(float)
        if k == "alone":
            p = q[np.arange(len(j))[:, None], j, :5]
            helper = p * (1 - SELF) / (1 - (p * SELF).sum(2, keepdims=True)).clip(1e-14)
        else:
            helper = project(q, j, live)
        pred[k] = merge(helper, death, order, live)
    return pred, src, prior


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    j, y, _, _, _, _, masks = problem(z, m)
    actual = stats(y.astype(float))
    seq = paths(z)[m].astype(float)
    rows = []
    use = np.ones(m.sum(), bool)
    for s in ("strict", "teams", "maps"):
        raw, src, _ = forecasts(z, m, s, j, masks)
        pred = {k: stats(v) for k, v in raw.items()}
        first = {k: start(v) if k != "alone" else v for k, v in src.items()}
        assess_one(rows, here, fr, s, use, "all", "first", start(seq), first, "stage")
        assess_one(rows, here, fr, s, use, "all", "paths", seq, {k: v for k, v in src.items() if k != "alone"}, "stage")
        for tag in ("all", "edge", "killer", "gap"):
            if tag != "all" and s != "strict":
                continue
            h = masks[tag]
            for k, a in actual.items():
                if tag != "all" and k not in ("full", "assist", "help", "alive"):
                    continue
                if k == "death":
                    continue
                mask = h[..., None] if a.ndim == 3 else h
                assess_one(
                    rows, here, fr, s, use, tag, k, a * mask, {name: v[k] * mask for name, v in pred.items()}, "stage"
                )
        print(
            s,
            {k: round(float(((v["full"] - actual["full"]) ** 2).sum((1, 2)).mean()), 7) for k, v in pred.items()},
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT / "diopsideblend.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
