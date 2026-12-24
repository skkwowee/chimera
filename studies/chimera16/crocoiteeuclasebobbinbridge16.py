"""Apply the grid damage law to +32 landmarks without using their future in training."""

import numpy as np
from crocoiteeuclasebobbingrid16 import data, expit, fit, folds, labels, read, risk, store, weave
from crocoiteeuclasebobbinimpact16 import design


def main():
    b, *_ = data()
    h = read("data", weave)
    o = read("data", store)
    t = read("task", store)
    f = read("field", store)
    ray = read("ray", store)
    train = dict(risk(h, read("features", weave)))
    base = dict(design(o, t, f))["route"]
    live = o["live"]
    mask = live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    focus = np.exp(-ray["angle0"] / 15) * (1 - ray["flash0"][:, :, None] / 2).clip(0, 1) * mask
    clear = ray["wall0"] & ~ray["smoke0"] & mask

    def side(ids):
        def peak(z):
            return z[:, ids].max((1, 2))

        return np.c_[peak(focus), peak(focus * clear), peak(clear), peak(focus * focus.transpose(0, 2, 1))]

    test = dict(base=base, now=np.c_[base, side(slice(0, 5)), side(slice(5, 10))])
    r = h["r"]
    code = labels(h)
    out = {}
    block = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]])
    for (k, tr, _), (key, _, te) in zip(folds(b, h["src"]), folds(b, o["src"]), strict=True):
        assert k == key
        for fold, m in enumerate(tr):
            assert not np.intersect1d(r[m], o["r"][te == fold]).size
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        a = fit(np.c_[h["rich"], block[code]], h["win"], w, 3)[te]
        prices = expit((a[:, 0] + (base * a[:, 1:-3]).sum(1))[:, None] + a[:, -3:] @ block.T)
        out[k + "price"] = prices
        for tag, x in test.items():
            estimates = []
            for y, keep, pen in [
                (code > 0, r >= 0, 10),
                (code == 3, code > 0, 10),
                (code == 1, (code == 1) | (code == 2), 10),
                (h["win"], r >= 0, 3),
            ]:
                weight = w[:, keep].copy()
                weight *= 500 / weight.sum(1, keepdims=True)
                coef = fit(train[tag][keep], y[keep], weight, pen)[te]
                estimates.append(expit(coef[:, 0] + (x * coef[:, 1:]).sum(1)))
            p, both, single, direct = estimates
            out[k + tag] = np.c_[1 - p, p * (1 - both) * single, p * (1 - both) * (1 - single), p * both]
            out[k + tag + "direct"] = direct
        print(k, flush=True)
    np.savez(store("bridge"), **out)


if __name__ == "__main__":
    main()
