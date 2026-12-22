"""Crocidolite. Audit the value of fine crosshair placement.

All +250 ms readings. Split into those with a newly available
head, chest or shoulder estimate in any living directed pair,
a recent step or shot proxy in any pair, and the original killer's
blocked slice. These groups overlap. The same sampled lines and
activity are already available to the base model. Fit every arm
from scratch. Report both the individual finish task and propagation
through the same opponent correction and injury prices. No held
outcomes in the features. Development series intervals.
"""

import numpy as np
import pandas as pd
from crocidoliteaim16 import FILE, MAIN, TEST, bank, development, pack, read, targets
from crocidolitefold16 import FILE as CROSS
from crocidolitefold16 import (
    OUT,
    PRICE,
    assess_one,
    combine,
    injury,
    label,
    reduce,
    selected,
    table_for,
    transfer,
)
from crocidolitescore16 import terms
from lepidocrocitescore16 import team


def masks(z, m):
    b = bank(z)
    open_ = b["base"][:, :, :, [27, 53]] > 0
    fresh = (open_[m] & ~open_[z["anchor"][m]]).any((1, 2, 3))
    step = (b["cue"][m][:, :, :, [0, 6]] > 0).any((1, 2, 3))
    shot = (b["cue"][m][:, :, :, [3, 9]] > 0).any((1, 2, 3))
    return dict(all=np.ones(m.sum(), bool), fresh=fresh, step=step, shot=shot, blocked=z["blocked"][m])


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    subset = masks(z, m)
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    actual = terms(pack(targets(z)[0][m]))
    truth = team(np.eye(36)[idx[m]])
    rows = []
    for s in ("strict", "teams", "maps"):
        raw = selected(FILE, z, s, m, MAIN + TEST)
        cross = selected(CROSS, z, s, m, ["context"])["context"][:, 160:].reshape(-1, 25, 3, 3)
        prices = selected(PRICE, z, s, m, ["rates"])["rates"]
        pred = {}
        for k, v in raw.items():
            table, _, w = table_for(reduce(v), cross)
            law = combine(transfer(table, w))
            a = team(law)
            pred[k] = dict(terms(v), balance=a["balance"], joint=a["joint"], win=(prices * law).sum(1))
        for tag, h in subset.items():
            if tag != "all" and s != "strict":
                continue
            for k in ("full", "finish", "fallen", "death", "switch", "balance", "joint", "win"):
                if tag != "all" and k not in ("full", "finish", "win"):
                    continue
                value = z["win"][m] if k == "win" else (truth if k in ("balance", "joint") else actual)[k]
                assess_one(rows, here, fr, s, h, tag, k, value, {key: a[k] for key, a in pred.items()}, "full")
        print(s, {k: round(float(((v["win"] - z["win"][m]) ** 2).mean()), 7) for k, v in pred.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocidolitecheck.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
