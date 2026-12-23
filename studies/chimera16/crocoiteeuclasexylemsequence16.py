"""Compare absolute second-event, trade, repeat and round probabilities against matched controls."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalinerace16 import table, truth
from crocoiteeuclasexylembranch16 import MODES, V
from crocoiteeuclasexylemscore16 import (
    OUT,
    SPLITS,
    TAIL,
    anchor,
    file,
    integrate,
    load,
    local,
    losses,
    marginal,
    old,
    path,
    refs,
    score,
    shift,
    spread,
    store,
    units,
    variants,
    wake,
)


def law(row, col, n, p, after):
    weight = p[row, col]
    side = V[col] // 5
    branch = after * weight[:, None]
    base = row * 2 + side
    bins = np.column_stack([np.bincount(base, weights=w, minlength=n * 2) for w in branch.T]).reshape(n, 2, 4)
    single = np.bincount(base, weights=weight, minlength=n * 2).reshape(n, 2) - bins.sum(2)
    events = np.c_[1 - p.sum(1), single, bins.reshape(n, 8)]
    np.testing.assert_allclose(events.sum(1), 1)
    assert events.min() > -1e-7
    return events


def reduce(y):
    z = y[:, 3:].reshape(-1, 2, 4)
    return np.c_[z.sum((1, 2)), z[:, :, 0].sum(1), z[:, :, 1].sum(1), z[:, :, [0, 2]].sum((1, 2))]


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    n = len(r)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    label, times, valid = truth(b)
    truthlaw = np.eye(11)[label]
    target = reduce(truthlaw)
    with np.load(store("data")) as f:
        row, col = np.where(f["mask"])
    with (
        np.load(store("branch")) as branch,
        np.load(store("pair")) as pair,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
    ):
        for split in SPLITS:
            keep, prior, t, base, health, _, _ = refs(
                b, a, split, 32, g[split] * 1.025, tail[split + "_finish"], hp, f, site
            )
            keep = keep & valid
            price = table(b, split, label, keep)
            groups = units(dict(r=ids), r, dict(all=keep))
            p, q = anchor(prior, duel, split)
            first = pair[split + "_32_help"] * p.sum(1, keepdims=True)
            v, _ = marginal(first)
            side = dict(variants(prior, v, a["live"]))["side"]
            win = shift(health, integrate(t, side), integrate(t, prior), 1)
            vals = {}
            for tag in MODES:
                zhat = law(row, col, n, first, branch[split + "_" + tag + "_branch"])
                events = reduce(zhat)
                pred = (price * zhat).sum(1)
                if tag == "roster":
                    initial = pred
                updated = shift(win, pred, initial, 1)
                vals[tag] = np.c_[((zhat - truthlaw) ** 2).sum(1), (events - target) ** 2, losses(b["win"], updated)]
            for name in ("roster", "help"):
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "sequence",
                    vals,
                    ["law", "second", "reply", "streak", "back", "win", "winlog"],
                    name,
                )
            print(split, keep.sum(), target[keep].sum(0))
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasexylemsequence.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
