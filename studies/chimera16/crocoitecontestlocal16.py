"""Local association. Learn a conditional odds ratio using the four-cell
likelihood at fixed side risks. A second test also updates marginal risks."""

import numpy as np
import pandas as pd
from crocoitecontestjoint16 import INNER, OUT, TEN, counts, evaluate, fit, four, law, packed, units
from crocoitecontestscore16 import JOINT, development, g, read, sample
from crocoiteonairpair16 import degrees
from scipy.special import logit

FILE = JOINT.parent / "crocoitecontestlocal-law-local.npz"


def association(x, p, q, y, train):
    # For fixed marginals the derivative of the joint event probability
    # with respect to log odds ratio is 1/sum(1/cell). Fisher scoring.
    beta = np.zeros(x.shape[1])
    beta[0] = -1
    reg = np.eye(len(beta)) * 4
    reg[0, 0] = 0.02
    xx = x[train]
    a, b = p[train], q[train]
    label = y[train]
    sign = np.array([1, -1, -1, 1])[label]
    for _ in range(9):
        pm = four(a, b, np.exp(np.clip(xx @ beta, -7, 7))).clip(1e-10)
        w = 1 / (1 / pm).sum(1)
        score = w * sign / pm[np.arange(len(label)), label]
        step = np.linalg.solve((xx.T * w) @ xx + reg, xx.T @ score - reg @ beta)
        beta += step.clip(-0.75, 0.75)
        if abs(step).max() < 1e-5:
            break
    return np.exp((x @ beta).clip(-7, 7))


def main():
    z = sample()
    d = development()[0]
    a = read()
    s, h, u, i, cell = [a[k] for k in ("s", "h", "u", "i", "cell")]
    rows = []
    save = dict(s=s, h=h)
    pos = z["x"][s, np.searchsorted(z["off"], h)]
    live = pos[:, :, 5] > 0
    idx = np.arange(len(s))
    ray = z["view"][s, np.searchsorted(z["hs"], h)]
    aim = ray * np.exp(-degrees(pos) / 10) * (pos[:, :, 14, None] <= 0)
    ids, r = np.unique(z["r"][s], return_inverse=True)
    duel = (np.arange(10) == u[:, None]) | (np.arange(10) == i[:, None])
    reserve = (aim * (~duel)[:, :, None]).sum((1, 2))
    plan = units(
        dict(r=ids), r, dict(all=h >= 0, onset=h == 0, late=h == 32, extra=reserve > 0.15, alone=reserve <= 0.15)
    )
    with np.load(INNER) as inner, np.load(TEN) as f, np.load(JOINT) as saved:
        q, v, y = [f[k] for k in ("q", "v", "y")]
        actual = saved["actual"]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = inner[split]
            raw = f[split + "_full"][:, 0]
            bank = {k: np.zeros((len(s), 6, 6)) for k in ("constant", "coupled", "dynamic", "enriched", "independent")}
            for b, (train, test) in enumerate(zip(tr[:, s], te[:, s], strict=True)):
                p = np.where(train[q], pred[b], raw)
                role = np.c_[v == u[q], v == i[q]].astype(float)
                l = logit(p.astype(float).clip(1e-6, 1 - 1e-6))
                x = np.c_[np.ones(len(q)), l, role, l[:, None] * role, h[q] / 32, v < 5]
                mat = packed(q, v, fit(x, y[:, 0], train[q]), len(s))
                t, c = counts(mat[:, :5]), counts(mat[:, 5:])
                lp = logit(np.c_[1 - t[:, 0], 1 - c[:, 0]].clip(1e-6, 1 - 1e-6))
                side = np.c_[np.ones(len(s)), lp, h / 32, live[:, :5].sum(1), live[:, 5:].sum(1), u < 5]
                pa, pb = [fit(side, (actual[:, j] > 0).astype(float), train) for j in (0, 1)]
                others = mat * ~duel
                contest = np.c_[
                    np.ones(len(s)),
                    mat[idx, u],
                    mat[idx, i],
                    others.sum(1),
                    others.max(1),
                    reserve,
                    aim[idx, i, u],
                    aim[idx, u, i],
                    h / 32,
                    lp.min(1),
                    lp.max(1),
                    np.linalg.norm(pos[idx, u, :3] - pos[idx, i, :3], axis=1) / 1000,
                ]
                rich = np.c_[
                    side,
                    contest[:, 1:],
                    others[:, :5].sum(1),
                    others[:, 5:].sum(1),
                    np.where((u < 5)[:, None], 1.0, -1.0) * contest[:, 1:8],
                ]
                ra, rb = [fit(rich, (actual[:, j] > 0).astype(float), train) for j in (0, 1)]
                for name, lhs, rhs, extra in (
                    ("constant", pa, pb, contest[:, :1]),
                    ("dynamic", pa, pb, contest),
                    ("enriched", ra, rb, contest),
                    ("independent", ra, rb, None),
                ):
                    theta = association(extra, lhs, rhs, cell, train)[test] if extra is not None else 1.0
                    bank[name][test] = law(t[test], c[test], four(lhs[test], rhs[test], theta))
                bank["coupled"][test] = saved[split + "_coupled"][test]
            for axis in (1, 2):
                np.testing.assert_allclose(bank["coupled"].sum(axis), bank["dynamic"].sum(axis), atol=1e-6)
            for name, pm in bank.items():
                save[split + "_" + name] = pm.astype("f")
            evaluate(rows, d, plan, split, bank, actual)
            print(split, flush=True)
    np.savez(FILE, **save)
    pd.DataFrame(rows).to_csv(OUT / "crocoitecontestlocal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
