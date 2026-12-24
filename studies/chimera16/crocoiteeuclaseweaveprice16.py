"""Pool value estimates over a 17-way first-kill, time, focal CT and reply tree."""

import numpy as np
from crocoiteeuclaseweavedata16 import heddle
from crocoiteeuclaseweaverace16 import data, expit, fit, folds, read, store


def code(ctloss, early, focal, reply):
    return 1 + 8 * ctloss + 4 * early + 2 * focal + reply


def target(h, g, clock):
    ct = np.maximum(h["actor"], h["victim"])
    reply = h["reply"] + (h["dt"] if clock == "fixed" else 0) <= 128
    return h["yes"] * code(h["victim"] >= 5, h["dt"] <= 64, g["j"] == ct, reply)


def values(g):
    case = np.arange(17)
    c, e, f, t = np.unravel_index((case - 1).clip(0), (2, 2, 2, 2))
    lost = np.stack([1 - c, c], 1) * (case > 0)[:, None]
    ret = lost[:, ::-1] * t[:, None]
    count = g["live"].reshape(-1, 2, 5).sum(2)
    erase = count[:, None, :] <= lost + ret

    def expand(v):
        return np.broadcast_to(v, (len(count), *v.shape))

    first = np.concatenate([expand(lost), count[:, None, :] <= lost], 2)
    trade = np.concatenate([expand(lost), expand(ret), erase], 2)
    margin = g["slack"].max(1).clip(-4, 10) / 10
    full = np.concatenate(
        [trade, expand(lost * f[:, None]), expand(lost * e[:, None]), margin[:, None, None] * expand(lost)], 2
    )
    return dict(first=first, trade=trade, full=full)


def main():
    b, *_ = data()
    h = read("data", store)
    g = read("grid", heddle)
    out = {}
    x = h["rich"]
    n = int(h["size"])
    r = h["r"]
    options = values(g)
    for tag, clock in [("first", "rolling"), ("trade", "rolling"), ("full", "rolling"), ("full", "fixed")]:
        branch = options[tag]
        truth = target(h, g, clock)
        design = np.c_[x, branch[np.arange(len(r)), truth]]
        for k, tr, te in folds(b, h["src"]):
            weights = tr / np.bincount(r)[r]
            weights *= 500 / weights.sum(1, keepdims=True)
            w = fit(design, h["win"], weights, 3)[te[:n]]
            off = 1 + x.shape[1]
            base = w[:, 0] + (w[:, 1:off] * x[:n]).sum(1)
            out[k + tag + clock] = expit(base[:, None] + np.einsum("ijk,ik->ij", branch[:n], w[:, off:]))
        print(tag, clock, flush=True)
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
