"""Combine contextual first contact and conditional second-event dynamics."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcbranch16 import inputs, store
from crocoiteeuclasearcroll16 import conditional
from crocoiteeuclasezenithnet16 import prior
from crocoiteeuclasezenithnet16 import store as zen
from crocoiteeuclasezenithsequence16 import curves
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

TAGS = ("roster", "duel", "motion", "cue", "stale", "shuffle")


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    label, t, valid = truth(b)
    rows = []
    target = np.eye(11)[label]
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        pair = dict(f)
    with np.load(store("data")) as f:
        arc = dict(f)
    row, col = np.where(pair["mask"])
    with (
        np.load(prior("branch")) as branch,
        np.load(prior("net")) as net,
        np.load(zen("precision")) as bank,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
        np.load(store("branch")) as params,
    ):
        for split in SPLITS:
            keep, risk, m, base, health, _, _ = refs(
                b, a, split, 32, g[split] * 1.025, tail[split + "_finish"], hp, f, site
            )
            keep = keep & valid
            groups = units(dict(r=ids), r, dict(all=keep))
            observed = keep & pair["y"].any(1)
            ix = np.where(pair["y"][row, col] & observed[row])[0]
            assert np.array_equal(row[ix], np.where(observed)[0])

            price = table(b, split, label, keep)
            _, q = anchor(risk, duel, split)
            win = shift(health, integrate(m, dict(variants(risk, q, a["live"]))["side"]), integrate(m, risk), 1)
            vals = {}

            with np.load(store("gap")) as gap:
                combined = {**dict(bank), **{split + "_forward_64": gap[split + "_context_64"]}}
            graph = timeline(net, split, a)
            paths = dict(curves(graph, bank, split))
            alt = dict(curves(graph, combined, split))
            ref = branch[split + "_help_bins"]
            initial = (price * sequence(row, col, paths["clock"], ref)).sum(1)
            for key in ("help", "cue", "motion", "stale"):
                if key == "help":
                    after = ref
                else:
                    after = conditional(b, pair, row, col, split, inputs(pair, arc, key), params[split + "_" + key])
                for first, stages in (
                    ("forward", paths["forward"]),
                    ("context", alt["forward"]),
                    ("fixed", alt["forward_fixed"]),
                ):
                    pred = sequence(row, col, stages, after)
                    updated = shift(win, (price * pred).sum(1), initial, 1)
                    vals[first + "_" + key] = np.c_[
                        ((pred - target) ** 2).sum(1), (reduce(pred) - reduce(target)) ** 2, losses(b["win"], updated)
                    ]
            for base in ("forward_help", "forward_cue"):
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "joint",
                    vals,
                    ["law", "second", "reply", "streak", "back", "win", "winlog"],
                    base,
                )
            print(split, observed.sum(), keep.sum())
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearcjoint.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
