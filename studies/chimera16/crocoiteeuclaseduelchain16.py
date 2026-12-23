"""Compose both possible kill directions with teammate-specific replies.
Sum over mutually exclusive responders, then bound the joint mass."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import score, units
from crocoiteeuclaseduelrisk16 import FILE as RISK
from crocoiteeuclaseduelrisk16 import NET, adjust
from crocoiteeuclaseduelscore16 import OUT, development, run, sample
from crocoiteeuclaseduelthird16 import FILE as THIRD


def reduce(a, p):
    row = a["row"]
    return np.bincount(row, weights=p, minlength=len(a["k"])).clip(0, 1)


def combine(a, b, f, split):
    key = split + "_"
    ix = a[key + "index"]
    chosen = 2 * ix[:, None] + np.arange(2)
    pos = np.searchsorted(2 * b["pair"] + b["side"], chosen)
    np.testing.assert_array_equal(2 * b["pair"][pos] + b["side"][pos], chosen)
    p = 0.5 * (f[key + "full"][ix].astype(float) + f[key + "repeat"][ix].astype(float))
    kill = p[:, 7:9]
    x, y = a[key + "x"], a[key + "y"]
    pred = {}
    for mode in ("full", "wrong", "freeze", "direct", "distance", "mute"):
        r = reduce(b, b[key + mode][:, 0])[pos]
        pred[mode] = (kill * r).sum(1)
    pred.update(flat=kill.sum(1) * 0.04, aux=p[:, 1], symmetric=p[:, 13:15].sum(1))
    joint = {mode: adjust(x, y, r + p[:, 2]) for mode, r in pred.items()}
    joint["strong"] = a[key + "joint_strong"]
    joint["independent"] = x * y
    joint["pooled"] = 0.5 * (joint["strong"] + joint["full"])
    return pred, joint


def main():
    z = sample()
    d = development()[0]
    rows = []
    raw = []
    with np.load(RISK) as a, np.load(THIRD) as b, np.load(NET) as f:
        q = a["q"]
        meta = dict(r=z["r"][a["s"]])
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pred, joint = combine(a, b, f, split)
            run(rows, a, d, z, split, joint)
            risk = a[key + "risk"]
            groups = units(meta, q, dict(all=q >= 0, hot=risk >= 0.4))
            target = a[key + "targets"][:, 1]

            def loss(p, target=target):
                return np.c_[(p - target) ** 2, -np.log(np.where(target, p, 1 - p).clip(1e-8)), p - target]

            score(
                raw,
                d,
                groups,
                split,
                "path",
                {k: loss(p.clip(0, 1)) for k, p in pred.items()},
                ["return", "nll", "bias"],
                "full",
            )
            row = b["row"]
            k = b["k"]
            people = units(meta, q[k[row]], dict(candidates=b["train"][row]))
            known = units(meta, q[k], dict(kills=b["train"]))
            probs = {
                mode: b[key + mode][:, 0].astype(float)
                for mode in ("full", "wrong", "freeze", "direct", "distance", "mute")
            }
            truth = b["y"][:, 0]
            score(
                raw,
                d,
                people,
                split,
                "candidate",
                {name: ((v - truth) ** 2)[:, None] for name, v in probs.items()},
                ["return"],
                "full",
            )
            rates = {name: reduce(b, v) for name, v in probs.items()}
            rates["flat"] = np.full(len(k), 0.04)
            score(
                raw,
                d,
                known,
                split,
                "conditional",
                {name: ((v - reduce(b, truth)) ** 2)[:, None] for name, v in rates.items()},
                ["return"],
                "full",
            )
    for dest, table in (("chain", rows), ("conditional", raw)):
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclaseduel" + dest + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
