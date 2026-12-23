"""Crocoite. Joint clock and specific competing risks.
One vote per eligible focal slot and miss. Score the first per round
separately. The two clocks are not exclusive. In the same time bin
the order is unknown. Early injury means ticks 1 through 16.
"""

import numpy as np
import pandas as pd
from crocoitenet16 import FILE, LAW, labels, law, rotate
from mimetitefocus16 import development, g, m, read
from seranditescore16 import e


def local(z, data):
    ix = data["ix"]
    return {k: z[k][ix] for k in ("r", "t", "u", "win", "first")}


def scopes(b, data):
    return dict(
        all=np.arange(len(b["r"])),
        first=e.first_crossing(b, np.ones(len(b["r"])), 0),
        actor=np.flatnonzero(b["u"] == data["player"]),
        helper=np.flatnonzero(b["u"] == data["helper"]),
        rival=np.flatnonzero(b["u"] == data["rival"]),
    )


def separate(q):
    v = q.reshape(-1, 3, 3)
    return (v.sum(1, keepdims=True) * v.sum(2, keepdims=True)).reshape(-1, 9)


def predictions(z, bank, f, split):
    pred = {k.split("_")[1]: q for k, q in bank.items() if k.startswith(split + "_") and q.ndim == 2}
    cond = bank[split + "_conditional"]
    joint = law(f, split, bank)
    shuffled = dict(bank)
    peer = rotate(z["live"])
    for k in ("player", "helper"):
        shuffled[k] = peer[bank["ix"], bank[k]]
    pred["swap"] = (law(f, split, shuffled)[:, :, None] * cond).sum(1)
    pred["uncoupled"] = (separate2(joint)[:, :, None] * cond).sum(1)
    pred["independent"] = separate(pred["full"])
    return pred


def separate2(q):
    v = q.reshape(-1, 2, 2)
    return (v.sum(1, keepdims=True) * v.sum(2, keepdims=True)).reshape(-1, 4)


def risks(q):
    v = q.reshape(-1, 3, 3)
    return np.c_[
        v[:, 1:].sum((1, 2)),
        v[:, :, 1:].sum((1, 2)),
        v[:, 1:, 1:].sum((1, 2)),
        v[:, 0, 1:].sum(1),
        v[:, 1:, 0].sum(1),
        v[:, 2, 1],
        v[:, 1, 2],
    ]


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    meta = d.iloc[b["r"]].reset_index(drop=True)
    y = labels(z, bank)[0]
    target = np.eye(9)[y]
    actual = risks(target)
    rows = []
    with np.load(LAW) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = predictions(z, bank, f, split)
            err = {k: np.c_[((p - target) ** 2).sum(1), (risks(p) - actual) ** 2] for k, p in pred.items()}
            print(split, {k: round(float(v[:, 0].mean()), 6) for k, v in err.items()})
            for scope, i in scopes(b, bank).items():
                for name in err:
                    if name == "full":
                        continue
                    g.summarize(
                        rows,
                        meta.iloc[i],
                        "brier",
                        split,
                        scope,
                        name + "_vs_full",
                        [
                            "joint",
                            "hurt",
                            "help",
                            "both",
                            "only_help",
                            "only_hurt",
                            "help_early_hurt_late",
                            "hurt_early_help_late",
                        ],
                        err[name][i],
                        err["full"][i],
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
