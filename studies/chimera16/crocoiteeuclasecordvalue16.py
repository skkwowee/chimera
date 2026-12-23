"""Compare fixed-horizon advantage forecasts to direct winner models and integrate outcome-conditioned prices."""

import numpy as np
import pandas as pd
from crocoiteeuclasecordforecast16 import MODES, store
from crocoiteeuclasecordhorizon16 import H
from crocoiteeuclasecordmix16 import OUT, SPLITS, bow, load, losses, score, shift, units
from crocoiteeuclaseopalinerace16 import m


def prob(pred, h):
    up = pred[:, 1 + len(H) + h]
    down = pred[:, 1 + 2 * len(H) + h]
    p = np.c_[down, 1 - up - down, up].clip(0, 1)
    return p / p.sum(1, keepdims=True)


def price(b, f, split):
    result = np.zeros((len(f["net"]), len(H), 3))
    for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
        use = tr & f["keep"]
        x, st = m.transform(f["state"], use)
        test = st(f["state"][te])
        for h in range(len(H)):
            one = np.eye(3)[np.sign(f["net"][:, h]) + 1]
            w = m.logistic(np.c_[x, 4 * one[use]], b["win"][use], penalty=120)
            result[te, h] = m.expit((test @ w[:-3])[:, None] + 4 * w[-3:])
    return result


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(store("horizon")) as f:
        f = dict(f)
    groups = units(dict(r=ids), r, dict(all=f["keep"]))
    rows = []
    with np.load(store("forecast")) as net, np.load(bow("price")) as anchor:
        for split in SPLITS:
            key = split + "_"
            base = anchor[key + "base"]
            direct = {}
            v = price(b, f, split)
            for h, limit in enumerate(H):
                y = f["net"][:, h]
                label = np.eye(3)[np.sign(y) + 1]
                vals = {}
                d0 = prob(net[key + "state"], h)
                raw = (v[:, h] * d0).sum(1)
                for name in MODES:
                    pred = net[key + name]
                    p = prob(pred, h)
                    outcome = (v[:, h] * p).sum(1)
                    winner = shift(base, outcome, raw, 1)
                    vals[name] = np.c_[
                        (pred[:, h + 1] - y) ** 2,
                        ((p - label) ** 2).sum(1),
                        ((p[:, 2] - p[:, 0]) - np.sign(y)) ** 2,
                        (outcome - b["win"]) ** 2,
                        losses(b["win"], winner),
                    ]
                    if h == 0:
                        dx = pred[:, 0] - net[key + "state"][:, 0]
                        direct[name] = np.c_[
                            (pred[:, 0].clip(0, 1) - b["win"]) ** 2, losses(b["win"], (base + dx).clip(0.0001, 0.9999))
                        ]
                for ref in ("state", "geometry", "early"):
                    score(rows, d, groups, split, str(limit), vals, ["net", "law", "signed", "raw", "win", "log"], ref)
            for ref in ("state", "geometry"):
                score(rows, d, groups, split, "direct", direct, ["raw", "win", "log"], ref)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecordvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
