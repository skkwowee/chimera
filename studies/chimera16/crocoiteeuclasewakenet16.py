"""Test frozen poses and constant-velocity alignment across blocked sight lines."""

import numpy as np
from crocoiteeuclasequillnet16 import pack
from crocoiteeuclasevergenet16 import SPLITS, batches, gpu, load, local, path, predict, solve
from crocoiteeuclasewakedata16 import store

MODES = tuple("f" + str(j) for j in range(8)) + (
    "rotate",
    "flat",
    "both",
    "still",
    "turn",
    "target",
    "self",
    "lead",
    "advance",
    "drift",
    "signed",
)


def features(f, g, tick, tag):
    k = str(tick) + "_"
    keys = [tag]
    if tag in ("turn", "target", "self", "both", "still"):
        keys = ["f7", tag]
    if tag == "signed":
        keys = ["f7", "turn", "turnrev", "target", "targetrev", "self", "selfrev"]
    return np.dstack([f[k + "dosemotion"], g[k + "range"]] + [g[k + t] for t in keys])


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"])
    y = gpu(a["y"])
    keep = a["32_valid"] & a["ok"]
    out = {}
    with np.load(local("flash")) as f, np.load(store("data")) as g:
        for tag in MODES:
            for tick in (0, 32):
                x = gpu(features(f, g, tick, tag))
                for split in SPLITS:
                    p = np.zeros_like(a["y"], float)
                    for tr, te in batches(b, split):
                        w = solve(x, live, y, tr & keep)
                        pack(p, predict(x, live, w), te)
                    assert not p[~a["live"]].any() and np.isfinite(p).all()
                    out[f"{split}_{tick}_{tag}"] = p
                print(tag, tick)
    np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
