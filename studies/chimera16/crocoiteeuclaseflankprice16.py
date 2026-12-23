"""Same-tick winner baseline and prices conditional on a return.
Only train folds receive realized replies. At test, integrate over forecast risk."""

import numpy as np
from crocoitecontestvalue16 import m
from crocoiteeuclaseflanknet16 import DATA, ROOT, development, features, g, sample
from crocoitefeedprice16 import context

FILE = ROOT / "crocoiteeuclaseflankprice-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(DATA) as f:
        b = dict(f)
    s = b["s"]
    y = b["win"]
    x, pressure, sign = context(z, d, 0, s)
    movement = features(b)["move"]
    live = b["live"]

    def summary(raw):
        return (
            np.c_[np.where(live[:, :, None], raw, 0).sum(1), np.where(live[:, :, None], raw, -np.inf).max(1)]
            * sign[:, None]
        )

    aim = movement[:, :, 3]
    near = movement[:, :, 2]
    active = np.exp(-aim - near)
    extra = summary(np.dstack([active, np.exp(-aim), active[:, :, None] * movement[:, :, 5:]]))
    exposed = np.c_[pressure, extra]
    out = dict(sign=sign)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name, values in dict(state=x, pressure=pressure, motion=exposed).items():
            price = np.zeros((len(s), 3))
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                xx, st = m.transform(values, train)
                xt = st(values[test])
                price[test, 0] = m.expit(xt @ m.logistic(xx, y[train], penalty=120))
                label = b["y"][train].any(1) * sign[train]
                beta = m.logistic(np.c_[xx, 4 * label], y[train], penalty=120)
                base = xt @ beta[:-1]
                price[test, 1] = m.expit(base)
                price[test, 2] = m.expit(base + 4 * beta[-1] * sign[test])
            out[split + "_" + name] = price
            print(split, name, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
