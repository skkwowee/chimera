"""Refit fresh state at each clock. Fit log odds changes against
nested direct probabilities within each training fold. Apply fixed
slopes to the held combat and direct forecasts separately."""

import numpy as np
from crocoiteazuriteduel16 import GRID
from crocoiteazuritenest16 import FILE as NEST
from crocoiteazuritenest16 import g
from crocoitecontestvalue16 import m
from crocoitephenakitestate16 import FILE as STATE
from crocoitephenakitestate16 import PRICE, ROOT, development, sample
from scipy.special import expit, logit

FILE = ROOT / "crocoitephenakitefit-local.npz"


def fit(x, y, offset, reg):
    beta = np.zeros(x.shape[1])
    for _ in range(20):
        p = expit(offset + x @ beta)
        grad = x.T @ (p - y) + reg * beta
        if np.linalg.norm(grad) < 1e-7:
            return beta
        step = np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]) + np.diag(reg), grad)
        beta -= step / max(1, np.abs(x @ step).max() / 3)
    raise ValueError("update did not converge")


def odds(p):
    return logit(p.astype(float).clip(1e-7, 1 - 1e-7))


def main():
    z = sample()
    d = development()[0]
    with np.load(STATE) as a, np.load(PRICE) as b, np.load(NEST) as n, np.load(GRID) as r:
        s = a["s"]
        ix = r["ix"]
        np.testing.assert_array_equal(s, b["s"])
        np.testing.assert_array_equal(s, n["s"][ix])
        y = a["y"]
        state = a["state"]
        ok = a["ok"]
        out = dict(s=s, y=y, ok=ok)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            held = odds(b[key + "combat"])
            direct = odds(n[key + "direct"][ix])
            inner = n[key + "inner"][:, ix]
            np.testing.assert_array_equal(inner > 0, tr[:, s])
            for j in range(4):
                now = state[:, j + 1]
                base = state[:, 0]
                effect = a["effects"][:, j]
                delta = a["pressure"][:, j]
                designs = dict(
                    hp=effect[:, :1], counts=effect[:, :2], owner=effect[:, :4], gear=effect, aim=np.c_[effect, delta]
                )

                def put(name, test, value, j=j, key=key):
                    out.setdefault(key + name, np.zeros((len(s), 4)))[test, j] = value

                for fold, (train, test) in enumerate(zip(tr[:, s], te[:, s], strict=True)):
                    train = train & ok[:, j]
                    test = test & ok[:, j]
                    if not test.any():
                        continue
                    for name, x in (
                        ("fresh", now),
                        ("paired", np.c_[now, base]),
                        ("old", base),
                        ("compact", np.c_[base, 4 * effect]),
                    ):
                        xx, st = m.transform(x, train)
                        put(name, test, expit(st(x[test]) @ m.logistic(xx, y[train], penalty=120)))
                    for name, x in designs.items():
                        reg = np.array([4, 4, 10, 10, 10, 20, 20, 20, 20])[: x.shape[1]]
                        coef = fit(x[train], y[train], odds(inner[fold, train]), reg)
                        update = x[test] @ coef
                        put(name, test, expit(held[test] + update))
                        put("direct_" + name, test, expit(direct[test] + update))
                        out.setdefault(key + "coef_" + name, np.zeros((len(tr), 4, len(coef))))[fold, j] = coef
            print(split, out[key + "coef_counts"].mean(0), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
