"""Integrate win estimates over the coupled reported pair and eight
independent categorical outcomes. Use the logistic Fourier integral
E sigmoid(X) = .5 + integral Im E exp(itX) / sinh(pi t) dt over t>0.
Check the quadrature against exact scalar probabilities, deterministic
realized states and the separate discrete margin implementation.
"""

import numpy as np
import pandas as pd
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, m, price, setup, updated
from crocoiterelaychain16 import FILE as CHAIN
from crocoiterelaychain16 import targets
from crocoitetempopair16 import FILE, development, g, outcomes, sample


def nodes(n):
    t, w = np.polynomial.legendre.leggauss(n)
    t = (1 + t) * 4.5
    return t, w * 4.5 / np.sinh(np.pi * t)


def expected(b, live, p, offset, beta, n=72):
    r = np.arange(len(p))
    i, j = b["i"], b["j"]
    unit = p[:, :40].reshape(len(r), 10, 4).astype(float)
    joint = p[:, 40:].reshape(len(r), 4, 4).astype(float)
    unit /= unit.sum(2, keepdims=True).clip(1e-20)
    joint /= joint.sum((1, 2), keepdims=True).clip(1e-20)
    other = live.copy()
    other[r, i] = False
    other[r, j] = False
    unit[~other] = [1, 0, 0, 0]
    t, w = nodes(n)
    phi = np.exp(1j * beta[:, None] * t)
    a = (unit[:, :5] @ phi).prod(1)
    c = (unit[:, 5:] @ phi.conj()).prod(1)
    orient = np.where((i < 5)[:, None, None], joint, joint.transpose(0, 2, 1))
    duel = orient.reshape(len(r), 16) @ (phi[:, None, :] * phi.conj()[None, :, :]).reshape(16, n)
    return 0.5 + (a * c * duel * np.exp(1j * offset[:, None] * t)).imag @ w


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    x = updated(d, z)[use]
    y = d.win.to_numpy()[b["r"]].astype(float)
    sign = np.where(b["j"] < 5, 1.0, -1.0)
    state, live = outcomes(z)
    margin = MARGIN[deaths(z)]
    obs = np.eye(4)[state] * live[:, :, None]
    diff = obs[:, :5].sum(1) - obs[:, 5:].sum(1)
    np.testing.assert_array_equal(diff[:, 2:].sum(1), -margin)
    q = np.arange(len(state))
    i, j = b["i"], b["j"]
    duel = obs[q, i, :, None] * obs[q, j, None, :]
    code = targets(z).argmax(1).clip(0, 2)
    rows = []
    with np.load(FILE) as f, np.load(CHAIN) as prev, np.load(LAW) as h:
        for k in b:
            for bank in (f, h, prev):
                np.testing.assert_array_equal(bank[k], b[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            cost, direct = price(x, y, margin, cv)
            old = (h[split + "_full"][:, :11] * cost).sum(1)
            prior = branch(x, y, sign, code, 3, cv)
            v = prev[split + "_full"]
            trade = (np.c_[v[:, :2], v[:, 2:].sum(1)] * prior).sum(1)
            preds = dict(direct=direct, old=old, prior=(old + trade) / 2)
            keys = ["joint", "zero", "death", "actor"]
            if split == "strict":
                keys += ["wrong", "stale", "flat", "silent", "add"]
            banks = {k: f[split + "_" + k] for k in keys}
            joint = banks["joint"][:, :40].reshape(len(q), 10, 4)
            banks["product"] = np.c_[
                banks["joint"][:, :40], (joint[q, i, :, None] * joint[q, j, None, :]).reshape(len(q), 16)
            ]
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(x, tr)
                test = st(x[te])
                sub = {k: v[te] for k, v in b.items()}
                for label, design in (("margin", np.array([[0, 0, 1, 1]]).T), ("risk", np.eye(4)[:, 1:])):
                    size = design.shape[1]
                    co = m.logistic(np.c_[train, 4 * diff[tr] @ design], y[tr], penalty=120)
                    offset = test @ co[:-size]
                    beta = 4 * design @ co[-size:]
                    if label == "risk" and split == "strict":
                        exact = m.expit(offset + diff[te] @ beta)
                        sure = np.c_[obs[te].reshape(te.sum(), 40), duel[te].reshape(te.sum(), 16)]
                        np.testing.assert_allclose(expected(sub, live[te], sure, offset, beta), exact, atol=1e-6)
                    for k, p in banks.items():
                        if label == "margin" and k != "joint":
                            continue
                        val = expected(sub, live[te], p[te], offset, beta)
                        if label == "risk" and k == "joint":
                            np.testing.assert_allclose(val, expected(sub, live[te], p[te], offset, beta, 96), atol=1e-6)
                        preds.setdefault(label + "_" + k, np.zeros(len(y)))[te] = val
            # Direct finite convolution of casualty differences.
            mass = np.zeros((len(y), 11))
            mass[:, 5] = 1
            for a in range(10):
                p = joint[:, a, 2:].sum(1).astype(float) * live[:, a] * (a != i) * (a != j)
                mass = mass * (1 - p[:, None]) + np.roll(mass, 1 if a >= 5 else -1, axis=1) * p[:, None]
            duel_p = banks["joint"][:, 40:].reshape(len(q), 4, 4)
            delta = np.zeros_like(mass)
            for a in range(4):
                for c in range(4):
                    shift = int(c >= 2) - int(a >= 2)
                    delta += duel_p[:, a, c, None] * np.where(
                        (i < 5)[:, None], np.roll(mass, shift, axis=1), np.roll(mass, -shift, axis=1)
                    )
            np.testing.assert_allclose((delta * cost).sum(1), preds["margin_joint"], atol=1e-6)
            for k in banks:
                preds["blend_" + k] = (preds["risk_" + k] + trade) / 2
            preds["blend_margin"] = (preds["margin_joint"] + trade) / 2
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a = {k: reduce(((p - y) ** 2)[:, None]) for k, p in preds.items()}
                for k, w in a.items():
                    ref = "risk_joint" if k.startswith(("margin_", "risk_")) or k == "old" else "blend_joint"
                    if k != ref:
                        g.summarize(rows, meta, "win", split, scope, k + "_vs_" + ref, ["win"], w, a[ref])
                if scope == "round":
                    print(split, {k: round(float(v.mean()), 7) for k, v in a.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitetempoprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
