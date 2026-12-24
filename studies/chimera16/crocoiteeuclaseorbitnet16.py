"""Train on plant branches, integrate both destinations without test labels."""

import numpy as np
from crocoiteeuclasenorthnet16 import SPLITS, fit, panel
from crocoiteeuclaseorbitgear16 import north, store
from scipy.special import expit


def predict(x, y, mask, tr, te, site, weights, pen):
    train = np.where(mask)[0]
    w = fit(x[train, site[train] - 1], y[train], tr[:, train], pen)[te]
    p = expit(w[:, 0, None] + np.einsum("ij,ikj->ik", w[:, 1:], x))
    return (p * weights).sum(1), p


def net(b, q, keep, site, plant, fields, g, dest):
    a = keep & (plant <= 768)
    assert np.isin(site[a], [1, 2]).all()
    for split in SPLITS:
        tr = b[split + "_tr"][:, q]
        test = b[split + "_te"][:, q]
        assert np.all(test.sum(0) == 1) and not (test & tr).any()
        te = test.argmax(0)
        k = split + "_"
        d = dest[k + "guard"][:, 2]
        weights = np.c_[d, 1 - d]
        for name, x in fields.items():
            for pen in [20, 120, 480] if name in ("roster", "stock", "hold") else [120]:

                def learn(key, mask=a, x=x, tr=tr, te=te, weights=weights, pen=pen):
                    return predict(x, g[key], mask, tr, te, site, weights, pen)

                direct, raw = learn("defuse")
                touch, pt = learn("touch")
                _, pf = learn("defuse", a & g["touch"])
                blast, _ = learn("blast")
                chain = (pt * pf * weights).sum(1)
                yield k + name + str(pen), np.c_[direct, touch, chain, blast, (raw * weights[:, ::-1]).sum(1)]
            print(split, name, flush=True)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("field")) as a, np.load(store("gear")) as g, np.load(north("net")) as dest:
        fields = dict(a)
        fields["broad"] = np.repeat(base[:, None, :], 2, axis=1)
        out = dict(net(b, q, keep, site, plant, fields, dict(g), dest))
        assert all(np.isfinite(x).all() for x in out.values())
        np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
