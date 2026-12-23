"""Transfer first-duel direction to the second, allowing for a surviving first shooter."""

import numpy as np
from crocoiteeuclasehingeduel16 import contrasts, fit
from crocoiteeuclasehingeduel16 import store as hinge
from crocoiteeuclasehingekit16 import variants
from crocoiteeuclaseinletchoice16 import INDEX, SPLITS, G, R, T, V, data, load, store

TAGS = ("resource", "action", "turn", "utility", "separate", "shared", "weak")


def extra(h):
    def dif(x):
        return x[:, T] - x[:, R]

    focus = h["focus"] * h["clarity"] * h["view"]
    return (
        np.dstack(
            [
                dif(focus),
                dif(h["view"].astype(float)),
                dif(h["clarity"]),
                dif(h["change"] * h["view"]),
                dif(h["cue"] * focus[:, :, None]),
            ]
        )
        * h["decay"][:, :, None]
    )


def fields(f):
    with np.load(hinge("field")) as k:
        turn = dict(variants(f, dict(k)))["turn"]
    with np.load(store("field")) as h:
        util = np.dstack([turn, extra(h)])
    d = dict(contrasts(f))
    return dict(resource=d["base"], action=d["action"], turn=turn, utility=util, separate=util, shared=util, weak=util)


def main():
    b, _, _, _ = load()
    f = data()
    a, p = np.where(f["y"] & f["keep"][:, None])
    r, q = np.where(f["follow"] & f["keep"][:, None])
    j = f["labels"][r, 0]
    shooter = G[j]
    first = np.r_[np.zeros(len(a)), np.where(shooter < 5, 1.0, -1.0)]
    duel = np.r_[p, q]
    row = np.r_[a, r]
    t = INDEX[duel]
    involved = np.r_[np.zeros(len(a)), (shooter == G[q]) | (shooter == V[q])]
    y = G[duel] < 5
    phase = np.arange(len(row)) >= len(a)
    out = {}
    for name, x in fields(f).items():
        z = x[row, t]
        scale = 0 if name == "shared" else 0.5
        design = np.c_[z, phase, first, first * involved, scale * z * phase[:, None]]
        use = phase if name == "separate" else row >= 0
        for split in SPLITS:
            w = fit(design[use], y[use], b[split + "_tr"][:, row[use]], 15 if name == "weak" else 120)
            k = z.shape[1]
            out[split + "_" + name] = np.c_[
                w[:, 0] + w[:, k + 1], w[:, 1 : k + 1] + scale * w[:, k + 4 :], w[:, k + 2 : k + 4]
            ]
        print(name)
    np.savez(store("orient"), **out)


if __name__ == "__main__":
    main()
