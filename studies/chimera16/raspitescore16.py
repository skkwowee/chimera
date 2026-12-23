"""Raspite. Compare time, identity and motion controls on development.
All readings are scored. First is the first miss in a round.
Average slots within decisions before computing series uncertainty.
"""

import numpy as np
import pandas as pd
from mimetitefocus16 import development, g, m, read
from raspitenet16 import FILE, LAW, rates, rotate, truth
from seranditescore16 import scopes


def mix(p, r):
    return p[:, :, 1] * (1 - r[:, :, None]) + p[:, :, 2] * r[:, :, None]


def arms(z, split, f, bank):
    r = rates(f, split, "stride")
    q = bank[split + "_full"].astype(float)
    pred = dict(direct=q[:, :, 0], peer=mix(q, np.take_along_axis(r, rotate(z["live"]), 1)))
    for k in ("noevents", "current", "reverse"):
        if split + "_" + k in f:
            pred[k] = mix(q, rates(f, split, k))
    for k in ("base", "brake", "turn", "full", "wrong"):
        pred[k] = mix(bank[split + "_" + k].astype(float), r)
    return pred


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    a = truth(z)
    y = np.stack([a[:, :, 4], a[:, :, 0] - a[:, :, 4]], 2)
    live = z["live"]
    actor = np.arange(10) == z["u"][:, None]
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    rows = []
    with np.load(LAW) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = arms(z, split, f, bank)
            errs = {}
            for key, p in pred.items():
                diff = p - y
                errs[key] = np.concatenate([diff**2, diff.sum(2, keepdims=True) ** 2], 2)
            for scope, mask in dict(
                all=live, first=live, actor=live & actor, team=live & ally & ~actor, rival=live & ~ally
            ).items():
                i = scopes(z)["first"] if scope == "first" else np.flatnonzero(mask.any(1))
                scores = {
                    k: ((v * mask[:, :, None]).sum(1) / mask.sum(1).clip(min=1)[:, None])[i] for k, v in errs.items()
                }
                if scope == "all":
                    print(split, {k: v.mean(0).round(7).tolist() for k, v in scores.items()})
                for one, two in [(k, "full") for k in scores if k != "full"] + [("base", "brake"), ("base", "turn")]:
                    g.summarize(
                        rows,
                        meta.iloc[i],
                        "brier",
                        split,
                        scope,
                        one + "_vs_" + two,
                        ["early", "late", "any"],
                        scores[one],
                        scores[two],
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "raspitescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
