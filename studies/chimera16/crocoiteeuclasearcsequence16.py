"""Propagate refined immediate pair risk into the remaining event clock and trade estimates."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcdata16 import store
from crocoiteeuclasezenithnet16 import prior
from crocoiteeuclasezenithnet16 import store as zen
from crocoiteeuclasezephyrscore16 import loss
from crocoiteeuclasezephyrsequence16 import (
    OUT,
    SPLITS,
    TAIL,
    anchor,
    file,
    integrate,
    load,
    local,
    losses,
    old,
    path,
    reduce,
    refs,
    score,
    sequence,
    shift,
    spread,
    table,
    timeline,
    truth,
    units,
    variants,
    wake,
)


def curves(values, bank, split):
    a, b, c = values["clock"]
    yield "clock", [a, b, c]
    for name in ("cross", "team", "plus", "full", "forward"):
        p = bank[split + "_" + name + "_64"]
        ratio = (1 - p.sum(1, keepdims=True)) / (1 - a.sum(1, keepdims=True)).clip(1e-8)
        yield name, [p, p + (b - a) * ratio, p + (c - a) * ratio]
        start = np.minimum(c, p)
        cond = (b - a) / (c - a).clip(1e-12)
        yield name + "_fixed", [start, start + (c - start) * cond, c]


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    label, _, valid = truth(b)
    rows = []
    target = np.eye(11)[label]
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        y = f["y"].astype(float)
        row, col = np.where(f["mask"])
    with (
        np.load(prior("branch")) as branch,
        np.load(prior("net")) as net,
        np.load(zen("precision")) as original,
        np.load(store("net")) as arc,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
    ):
        bank = {**dict(original), **dict(arc)}
        for split in SPLITS:
            keep, risk, t, base, health, _, _ = refs(
                b, a, split, 32, g[split] * 1.025, tail[split + "_finish"], hp, f, site
            )
            keep = keep & valid
            groups = units(dict(r=ids), r, dict(all=keep))
            price = table(b, split, label, keep)
            _, q = anchor(risk, duel, split)
            win = shift(health, integrate(t, dict(variants(risk, q, a["live"]))["side"]), integrate(t, risk), 1)
            vals = {}
            values = timeline(net, split, a)
            for name, stages in curves(values, bank, split):
                pred = sequence(row, col, stages, branch[split + "_help_bins"])
                p = (price * pred).sum(1)
                if name == "clock":
                    initial = p
                updated = shift(win, p, initial, 1)
                avg = np.mean([loss(a, y, m, h)[:, 0] for m, h in zip(stages, (64, 96, 128), strict=True)], axis=0)
                vals[name] = np.c_[
                    avg, ((pred - target) ** 2).sum(1), (reduce(pred) - reduce(target)) ** 2, losses(b["win"], updated)
                ]
            score(
                rows,
                d,
                groups,
                split,
                "sequence",
                vals,
                ["avg", "law", "second", "reply", "streak", "back", "win", "winlog"],
                "forward",
            )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearcsequence.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
