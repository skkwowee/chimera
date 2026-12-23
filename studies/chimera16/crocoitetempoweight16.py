"""Does the round value of a casualty vary by gear or tactical role?
Price a signed sum of player-specific effects inside a logistic link.
Compare shuffled role assignment and identical direct state controls.
"""

import numpy as np
import pandas as pd
from crocoitepulsenet16 import at, degrees, refresh, rotate
from crocoitetempoprice16 import (
    CHAIN,
    FILE,
    branch,
    development,
    g,
    m,
    nodes,
    outcomes,
    sample,
    setup,
    targets,
    updated,
)


def integrate(b, live, p, offset, beta):
    r = np.arange(len(p))
    i, j = b["i"], b["j"]
    unit = p[:, :40].reshape(len(r), 10, 4).astype(float)
    joint = p[:, 40:].reshape(len(r), 4, 4).astype(float)
    prob = unit[:, :, 2:].sum(2).clip(0, 1) * live
    prob[r, i] = 0
    prob[r, j] = 0
    joint /= joint.sum((1, 2), keepdims=True)
    t, w = nodes(64)
    phi = np.exp(1j * beta[:, :, None] * t)
    a = (1 + prob[:, :, None] * (phi - 1)).prod(1)
    both = joint[:, 2:, 2:].sum((1, 2))
    left = joint[:, 2:, :].sum((1, 2))
    right = joint[:, :, 2:].sum((1, 2))
    u, v = phi[r, i] - 1, phi[r, j] - 1
    coupled = 1 + u * left[:, None] + v * right[:, None] + u * v * both[:, None]
    return 0.5 + (a * coupled * np.exp(1j * offset[:, None] * t)).imag @ w


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    x = updated(d, z)[use]
    y = d.win.to_numpy()[b["r"]].astype(float)
    sign = np.where(b["j"] < 5, 1.0, -1.0)
    state, live = outcomes(z)
    code = targets(z).argmax(1).clip(0, 2)
    pose = at(z, 16)[use]
    row = np.arange(len(y))
    side = np.where(np.arange(10) < 5, 1.0, -1.0)
    other = side[:, None] != side
    aim = refresh(z)[use, 1, :, :, 0] * other * np.exp(-degrees(pose) / 10) * (pose[:, :, 14, None] <= 0)
    values = np.stack(
        [np.ones_like(live), pose[:, :, 5] / 100 - 0.5, pose[:, :, 7] / 5000 - 0.5, aim.max(1), aim.max(2)], 2
    )
    shifted = values[row[:, None], rotate(live)]
    wide = np.c_[x, (values[:, :, 1:] * (live * side)[:, :, None]).sum(1)]
    rows = []
    with np.load(FILE) as f, np.load(CHAIN) as prior:
        for k in b:
            for bank in (f, prior):
                np.testing.assert_array_equal(bank[k], b[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            p = f[split + "_joint"]
            old = prior[split + "_full"]
            price = branch(x, y, sign, code, 3, cv)
            trade = (np.c_[old[:, :2], old[:, 2:].sum(1)] * price).sum(1)
            pred = {}
            for tr, te in zip(*cv, strict=True):
                base, st = m.transform(wide, tr)
                test = st(wide[te])
                pred.setdefault("direct", np.zeros(len(y)))[te] = m.expit(test @ m.logistic(base, y[tr], penalty=120))
                for name, features in (
                    ("count", values[:, :, :1]),
                    ("gear", values[:, :, :3]),
                    ("all", values),
                    ("wrong", shifted),
                ):
                    a = features * side[None, :, None]
                    val = ((state[tr] >= 2)[:, :, None] * a[tr]).sum(1)
                    coef = m.logistic(np.c_[base, 4 * val], y[tr], penalty=120)
                    n = val.shape[1]
                    offset = test @ coef[:-n]
                    beta = 4 * (a[te] @ coef[-n:])
                    sub = {k: v[te] for k, v in b.items()}
                    estimate = integrate(sub, live[te], p[te], offset, beta)
                    assert ((estimate >= 0) & (estimate <= 1)).all()
                    pred.setdefault(name, np.zeros(len(y)))[te] = estimate
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a = {k: reduce(np.c_[(v - y) ** 2, ((trade + v) / 2 - y) ** 2]) for k, v in pred.items()}
                for k, v in a.items():
                    if k != "all":
                        g.summarize(rows, meta, "weight", split, scope, k + "_vs_all", ["win", "blend"], v, a["all"])
                if scope == "round":
                    print(split, {k: v.mean(0).round(7).tolist() for k, v in a.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitetempoweight.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
