"""Train scheduled win corrections from directional pair changes and latest death roles."""

import numpy as np
from crocoiteeuclaseloomlabel16 import events
from crocoiteeuclasespooltrain16 import data, expit, fit, folds, read, risk, store, weave


def cues(h, z):
    rr, t, a, v, gun, kind, _ = events()
    legal = (kind == 1) & (gun == 1) & (a >= 0) & (v >= 0) & (a < 10) & (v < 10) & (a // 5 != v // 5)
    keys = rr * 10**7 + t
    order = np.flatnonzero(legal)
    order = order[np.argsort(keys[order])]
    start = h["r"].astype(np.int64) * 10**7 + h["tick"]
    idx = np.searchsorted(keys[order], start, "right") - 1
    chosen = order[idx.clip(0)]
    elapsed = start - keys[chosen]
    role = a[chosen]
    i, u, v = h["i"], h["u"], h["v"]
    initial = np.r_[0, np.flatnonzero(np.diff(i)) + 1]

    def peak(x):
        return np.maximum.reduceat(x, initial, axis=0)

    def net(x):
        return peak(x * (u < 5)) - peak(x * (u >= 5))

    def change(tag):
        cur = z["now"][:, 2]
        prior = z[tag][:, 2]
        gain = (cur - prior).clip(0)
        fade = (prior - cur).clip(0)
        return np.c_[net(gain), net(fade)]

    yield "turn", change("fixed")
    yield "move", change("moved")
    yield "swap", change("wrong")
    yield "old", change("old")
    for tag, lo, hi in [("recent", 0, 32), ("later", 33, 96), ("stale", 97, 160)]:
        mask = (elapsed >= lo) & (elapsed <= hi) & (idx >= 0)
        effect = (v == role[i]) & mask[i]
        returner = z["now"][:, 2] * effect
        yield (
            tag,
            np.c_[
                mask * (1 - 2 * (role >= 5).astype(float)),
                net(returner),
                net(z["now"][:, 2] * (u == role[i]) * mask[i]),
            ],
        )


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    base = dict(risk(h, z))["now"]
    r = h["r"]
    n = int(h["size"])
    out = {}
    for tag, extra in cues(h, z):
        x = np.c_[base, extra]
        for k, tr, te in folds(b, h["src"]):
            w = tr / np.bincount(r)[r]
            w *= 500 / w.sum(1, keepdims=True)
            coef = fit(x, h["win"], w, 3)[te[:n]]
            out[k + tag] = expit(coef[:, 0] + (coef[:, 1:] * x[:n]).sum(1))
        print(tag, flush=True)
    np.savez(store("update"), **out)


if __name__ == "__main__":
    main()
