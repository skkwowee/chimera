"""Integrate pair hazards without access to the next event, scoring all eligible landmarks."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import NAMES, costs
from crocoiteeuclaseyarrownet16 import SPLITS, prev
from crocoiteeuclaseyarrowtime16 import (
    anchor,
    baseline,
    bins,
    estimates,
    marginal,
    old,
    score,
    unit,
    units,
    wake,
)
from crocoiteeuclaseyarrowtime16 import store as last
from crocoiteeuclasezephyrnet16 import OUT, load, path, store


def cumulative(net, split, tag, ends):
    surv = 1.0
    total = 0.0
    for h in ends:
        q = net[f"{split}_{tag}_{h}"]
        total = total + surv * q
        surv = surv * (1 - q.sum(1, keepdims=True))
        np.testing.assert_allclose(total.sum(1, keepdims=True) + surv, 1)
        yield total


def loss(a, y, m, h):
    mask = (a["lag"] <= h)[:, None]
    v, s = marginal(m)
    u = y * mask
    observed = marginal(u)[1]
    target = dict(a, y=a["y"] & mask)
    quiet = (m.sum(1) - u.sum(1)) ** 2
    return np.c_[costs(target, v), quiet + ((m - u) ** 2).sum(1), quiet + ((s - observed) ** 2).sum(1)]


END = NAMES + ["pair", "shooter"]


def reference(split, a):
    with (
        np.load(last("net")) as net,
        np.load(prev("race")) as race,
        np.load(prev("pair")) as pair,
        np.load(prev("branch")) as branch,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
        np.load(prev("data")) as f,
    ):
        row, col = np.where(f["mask"])
        _, prior = baseline(g[split] * 1.025, 32)
        p, _ = anchor(prior, duel, split)
        prob, _, who = estimates(split, p, pair, race, net)
        return [bins(who * prob, row, col, branch, split, h, "help") for h in (1, 2, 3)]


def splitmix(q, p):
    a = q.sum(1, keepdims=True)
    b = p.sum(1, keepdims=True)
    return dict(
        raw=q,
        old=p,
        timing=unit(p) * a,
        identity=unit(q) * b,
        mix=(p + q) / 2,
        heavy=0.25 * p + 0.75 * q,
        light=0.75 * p + 0.25 * q,
    )


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("data")) as f:
        y = f["y"].astype(float)
    groups = units(dict(r=ids), r, dict(all=a["32_valid"] & a["ok"]))
    ends = (64, 96, 128)
    with np.load(store("net")) as net:
        for split in SPLITS:
            ref = reference(split, a)
            models = {k: list(cumulative(net, split, k, ends)) for k in ("cue", "help", "shuffle")}
            for j, h in enumerate(ends):
                p = ref[j]
                q = models["cue"][j]
                choices = splitmix(q, p)
                choices.update({k: v[j] for k, v in models.items() if k != "cue"})
                vals = {name: loss(a, y, m, h) for name, m in choices.items()}
                for tag in ("old", "raw"):
                    score(rows, d, groups, split, "tick" + str(h), vals, END, tag)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezephyrscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
