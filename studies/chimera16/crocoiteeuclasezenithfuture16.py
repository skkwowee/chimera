"""Predict exposure assuming the roster stays unchanged through tick 32."""

import numpy as np
from crocoiteeuclasewakeopen16 import ridge
from crocoiteeuclasexylemdata16 import G, V, rotate
from crocoiteeuclasezenithnet16 import load, path, prior, store
from crocoiteeuclasezephyrscore16 import SPLITS


def future(f, tick, row, col):
    k = str(tick) + "_"
    ray = f[k + "range"][row, col, 2]
    aim = f[k + "aim"][row, col, 0]
    support = f[k + "cover"][row, col, 0].clip(0, 1)
    strike = ray * aim
    counter = ray * f[k + "aim"][row, col, 1]
    return np.column_stack(
        [ray, strike, counter, support, strike * support, strike * (1 - support), f[k + "lead"][row, col, 3] / 1.6]
    ).astype(float)


def inputs(f, row, col):
    def grab(name):
        return f["16_" + name][row, col]

    s = grab("slots")
    x = np.c_[
        np.ones(len(s)),
        s[:, [0, 1, 2, 3, 4, 5, 6, 11, 12, 14, 15, 16, 17, 18, 24, 25]],
        grab("range"),
        grab("aim"),
        grab("aimhelp"),
    ]
    lead = grab("lead")
    h = np.c_[x, lead, lead**2, grab("motion"), grab("cover"), grab("flash"), grab("utility"), grab("leadhelp")]
    yield "state", x
    yield "travel", h
    for tag in ("cue", "shuffle", "stale"):
        yield tag, np.c_[h, grab(tag)]


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as g:
        f = dict(g)
    keep = a["16_valid"] & a["32_valid"] & a["ok"]
    row, col = np.where(f["mask"] & keep[:, None])
    y = future(f, 32, row, col)
    out = dict(row=row, col=col, y=y, carry=future(f, 16, row, col))
    perm = rotate(b["alive"])
    wrong = V[col] * 5 + perm[row, G[col]] % 5
    lookup = np.full_like(f["mask"], -1, int)
    lookup[row, col] = np.arange(len(row))
    out["wrong"] = lookup[row, wrong]
    assert (out["wrong"] >= 0).all()
    for tag, x in inputs(f, row, col):
        for split in SPLITS:
            out[split + "_" + tag] = ridge(x, y, row, b[split + "_tr"], b[split + "_te"]).astype("f")
        print(tag, x.shape)
    np.savez(store("future"), **out)


if __name__ == "__main__":
    main()
