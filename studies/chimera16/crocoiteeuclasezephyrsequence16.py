"""Hold first-pair probability fixed while varying timing and continuation cover."""

import numpy as np
import pandas as pd
from crocoiteeuclasexylemsequence16 import (
    TAIL,
    anchor,
    file,
    integrate,
    law,
    local,
    losses,
    old,
    reduce,
    refs,
    shift,
    spread,
    table,
    truth,
    variants,
    wake,
)
from crocoiteeuclasezephyrbranch16 import MODES
from crocoiteeuclasezephyrjoin16 import (
    ENDS,
    OUT,
    SPLITS,
    combine,
    cumulative,
    intervals,
    load,
    path,
    reference,
    score,
    store,
    units,
)


def timeline(net, split, a):
    ref = reference(split, a)
    raw = list(cumulative(net, split, "cue", ENDS))
    return dict(combine(ref, raw))


def sequence(row, col, values, after):
    weights = intervals(values)[row, col]
    cond = weights / weights.sum(1, keepdims=True).clip(1e-15)
    probs = (cond[:, :, None] * after).sum(1)
    return law(row, col, len(values[0]), values[-1], probs)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    label, _, valid = truth(b)
    target = np.eye(11)[label]
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("data")) as f:
        row, col = np.where(f["mask"])
        veil = (f["32_utility"][:, :, :4] > 0).any((1, 2))
        flash = (f["32_expired"] & a["live"]).any(1)
    with (
        np.load(store("branch")) as bank,
        np.load(store("net")) as net,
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
            groups = units(dict(r=ids), r, dict(all=keep, utility=keep & (veil | flash)))
            price = table(b, split, label, keep)
            _, q = anchor(prior, duel, split)
            w = shift(health, integrate(t, dict(variants(prior, q, a["live"]))["side"]), integrate(t, prior), 1)
            curves = timeline(net, split, a)
            vals = {}
            for key in ("old", "race", "clock", "balance", "cap"):
                for tag in MODES if key == "clock" else ("help",):
                    pred = sequence(row, col, curves[key], bank[split + "_" + tag + "_bins"])
                    p = (price * pred).sum(1)
                    if key == "old":
                        initial = p
                    win = shift(w, p, initial, 1)
                    vals[key + "_" + tag] = np.c_[
                        ((pred - target) ** 2).sum(1), (reduce(pred) - reduce(target)) ** 2, losses(b["win"], win)
                    ]
            for name in ("old_help", "clock_motion"):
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
            print(split, keep.sum(), (keep & (veil | flash)).sum())
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezephyrsequence.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
