"""Separate player survival, multiplicity and erasure on the two second grid."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasewanelaw16 import OUT, S, data, folds, losses, read, store


def scopes(count, n):
    return dict(
        all=count[:, 0] > 0,
        equal=count[:, 0] == count[:, 1],
        multi=count.min(1) > 1,
        lone=count.min(1) == 1,
        late=n["age"] >= 25 * 64,
    )


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    risk = read("risk", store)
    law = read("law", store)
    s = read("slot", store)
    i, v = s["i"], s["v"]
    hurt = s["loss"] > 0
    for k, _, _ in folds(b, src):
        names = ["move", "view", "swap", "lag", "wound", "history", "fake"]
        err = {tag: ((risk[k + tag][i, v] - (s["delay"] <= 128)) ** 2)[:, None] for tag in names}
        tests = [
            ("view", "move"),
            ("view", "swap"),
            ("view", "lag"),
            ("wound", "view"),
            ("history", "wound"),
            ("history", "fake"),
        ]
        for scope, mask in dict(live=i >= 0, hurt=hurt, unhurt=~hurt, peers=count[i, v // 5] > 1).items():
            compare(rows, d, r[i], mask, 0, scope, k[:-1], err, tests, ["death"])
        for h in (64, 128, 256):
            obs = losses(f, h)
            raw = ((f["delay"] <= h) & f["live"]).reshape(-1, 2, 5).sum(2)
            pred = {tag: law[k + tag + str(h)] for tag in ["cue", "access"]}
            pairs = [("cue", "access")]
            if h == 128:
                pred.update({tag: risk[k + tag + "law"] for tag in names})
                pairs += tests + [("view", "cue"), ("history", "cue")]
            values = {}
            for tag, p in pred.items():
                joint = ((p - (np.arange(9) == (obs @ np.array([3, 1]))[:, None])) ** 2).sum(1)
                multi = (p @ (S.max(1) > 1) - (obs.max(1) > 1)) ** 2
                both = (p @ (S.min(1) > 0) - (obs.min(1) > 0)) ** 2
                erased = ((S[None] >= count[:, None]) & (count[:, None] > 1)).any(2)
                wipe = ((p * erased).sum(1) - ((raw >= count) & (count > 1)).any(1)) ** 2
                values[tag] = np.c_[joint, multi, both, wipe]
            for scope, mask in scopes(count, n).items():
                compare(rows, d, r, mask, h, scope, k[:-1], values, pairs, ["joint", "multiple", "exchange", "wipe2"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewanerank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
