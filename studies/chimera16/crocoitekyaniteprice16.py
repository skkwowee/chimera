"""Train outcome prices inside each fold. Evaluate held mixtures."""

import numpy as np
from crocoiteazuritecal16 import FILE as CAL
from crocoiteazuriteduel16 import GRID
from crocoitebondscore16 import context
from crocoitecontestvalue16 import m
from crocoitekyanitenet16 import ROOT, g
from crocoitekyanitescore16 import FILE as NET
from crocoitekyanitescore16 import board, development, models, sample

FILE = ROOT / "crocoitekyaniteprice-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(NET) as a, np.load(CAL) as cal, np.load(GRID) as grid:
        s = a["s"]
        y = d.win.to_numpy()[z["r"][s]].astype(float)
        out = dict(s=s, y=y)
        ix = grid["ix"]
        np.testing.assert_array_equal(cal["s"][ix], s)
        x = context(z, d, 32, s)[1]
        u = a["u"].reshape(-1, 40)
        b = board(a["target"], u)
        multi = (a["target"].sum(2) > 0).sum(1) > 1
        out["multi"] = multi
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            bank = models(a, split)
            direct = np.zeros(len(s))
            price = np.zeros_like(b, dtype=float)
            flat = np.zeros((len(s), 3))
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                xx, st = m.transform(x, train)
                xt = st(x[test])
                direct[test] = m.expit(xt @ m.logistic(xx, y[train], penalty=120))
                for p, labels in (
                    (price, b),
                    (flat, b @ np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])),
                ):
                    k = p.shape[1]
                    beta = m.logistic(np.c_[xx, 4 * labels[train]], y[train], penalty=120)
                    p[test] = m.expit((xt @ beta[:-k])[:, None] + 4 * beta[-k:])
            out[key + "direct"] = direct
            out[key + "combat"] = cal[key + "pathfit"][ix]
            out[key + "calibrated"] = cal[key + "directfit"][ix]
            for name, p in bank.items():
                mass = board(p, u)
                if name == "simple":
                    out[key + name] = (flat * mass).sum(1)
                else:
                    out[key + name] = (price * mass).sum(1)
            mix = out[key + "mute"]
            out[key + "blend"] = (mix + out[key + "combat"]) / 2
            out[key + "prices"] = price
            print(split, price.mean(0))
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
