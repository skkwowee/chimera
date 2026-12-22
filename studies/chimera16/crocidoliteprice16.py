"""Crocidolite. Do the finishers survive the reply?

Add one flag per side to the Akaganeite team states. If any
victim on that side lost a gun fight and the finisher fell by
any cause within 96 ticks of their kill, mark that loss state.
This yields nine states per team. Fit the same round odds model
as Akaganeite with two additional flags. Predict the two fates
in each matched pair independently given each recipient's own
gun death, then convolve across pairs. Finisher identities are
marginalized. This does not enforce cross-kill consistency.

Use one random reading per original kill for fitting the prices.
Pool uses only the training fraction of deaths followed by the
finisher falling. Swap cycles these risks across live teammates.
Cost omits the new flags from the price while keeping the same
distribution over injuries. All forecasts held on development.
"""

import numpy as np
import pandas as pd
from akaganeiteprice16 import CACHE, branches, choose_rows, design, groups, price
from crocidolitefinish16 import pack, targets
from crocidolitefold16 import (
    FILE,
    FINISH,
    MAIN,
    OUT,
    PRICE,
    assess_one,
    combine,
    development,
    injury,
    label,
    read,
    reduce,
    selected,
    table_for,
    transfer,
)
from lepidocrocitescore16 import TRANSITION

SAVE = CACHE / "crocidoliteprice-fates-local.npz"
I, J = np.arange(81) // 9, np.arange(81) % 9
BACK = np.where(I >= 6, I - 3, I) * 6 + np.where(J >= 6, J - 3, J)


def kernel():
    x, y = np.indices((9, 5))
    prior = np.where(x >= 6, x - 3, x)
    code = TRANSITION.argmax(2)[prior, np.minimum(y, 3)]
    out = code + 3 * ((x >= 6) | (y == 4))
    return np.eye(9)[out].reshape(45, 9)


def spread(table, seq, risk):
    n = len(seq)
    row = np.arange(n)[:, None]
    a = risk[row, seq // 5]
    b = risk[row, 5 + seq % 5]

    def divide(x, r):
        last = x[:, :, :, 3:4]
        return np.concatenate([x[:, :, :, :3], last * (1 - r[:, :, None, None]), last * r[:, :, None, None]], 3)

    x = divide(table, b)
    x = divide(x.transpose(0, 1, 3, 2), a).transpose(0, 1, 3, 2)
    trans = kernel()
    out = np.zeros((n, 9, 9))
    out[:, 0, 0] = 1.0
    for i in range(0, n, 512):
        part = out[i : i + 512]
        for j in range(5):
            v = np.einsum("nij,nab->niajb", part, x[i : i + 512, j], order="C").reshape(-1, 45, 45)
            part[:] = trans.T @ (v @ trans)
    q = out.reshape(n, 81)
    np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
    return q


def odds(v):
    p = v[:, :, 10:20].reshape(-1, 10, 5, 2).sum(2)
    return p[:, :, 1] / p.sum(2).clip(1e-20)


def shift(risk, active):
    order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
    ok = active.reshape(-1, 5)
    donor = (np.arange(5) + 1 + ok[:, order].argmax(2)) % 5
    return risk.reshape(-1, 5)[np.arange(len(ok))[:, None], donor].reshape(-1, 10)


def distribution(raw, cross, pool):
    full = {}
    costs = {}
    for k, v in raw.items():
        q = reduce(v)
        table, seq, w = table_for(q, cross)
        table = transfer(table, w)
        costs[k] = combine(table)
        risk = odds(v)
        full[k] = spread(table, seq, risk)
        if k == "flat":
            ok = q[:, :, :15].sum(2) > 1e-20
            full["swap"] = spread(table, seq, shift(risk, ok))
            full["pool"] = spread(table, seq, np.broadcast_to(pool[:, None], risk.shape))
    for k, v in full.items():
        np.testing.assert_allclose(v @ np.eye(36)[BACK], costs.get(k, costs["flat"]), atol=2e-6)
    return full, costs


def main():
    z = read()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    x = design(z, d)[0]
    select = choose_rows(z)
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    actual = pack(targets(z)[0])
    fallen = actual[:, :, 11:20:2].reshape(-1, 2, 25).sum(2)
    dead = actual[:, :, 10:20].sum((1, 2))
    left = idx // 6 + 3 * (fallen[:, 0] > 0)
    right = idx % 6 + 3 * (fallen[:, 1] > 0)
    index = 9 * left + right
    np.testing.assert_array_equal(BACK[index], idx)
    truth = np.eye(81)[index]
    feature = branches(z, True)[:, BACK]
    flags = np.c_[I >= 6, J >= 6] * 4.0
    feature = np.concatenate([feature, np.broadcast_to(flags, (*feature.shape[:2], 2))], 2)
    m = z["dt"] == 16
    fr = frame.iloc[m].reset_index(drop=True)
    here = dict(r=z["r"][m])
    rows = []
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        pool = np.full(len(idx), np.nan)
        for tr, te in zip(*cv, strict=True):
            assert not (tr & te).any()
            pool[te] = fallen[tr & select].sum() / dead[tr & select].sum()
        assert np.isfinite(pool).all()
        rates = price(z, x, feature, truth, select, cv)[m]
        raw = selected(FINISH, z, s, m, MAIN)
        cross = selected(FILE, z, s, m, ["context"])["context"][:, 160:].reshape(-1, 25, 3, 3)
        full, costs = distribution(raw, cross, pool[m])
        old = selected(PRICE, z, s, m, ("rates", "ferberite", "state"))
        pred = {k: (rates * v).sum(1) for k, v in full.items()}
        pred.update({k + "_cost": (v * old["rates"]).sum(1) for k, v in costs.items()})
        pred.update(ferberite=old["ferberite"], state=old["state"])
        pred["blend"] = (pred["flat"] + pred["ferberite"]) * 0.5
        age = np.ones(m.sum(), bool)
        assess_one(rows, here, fr, s, age, "all", "win", z["win"][m], pred, "flat")
        for task, fn in (
            ("joint", lambda p: p),
            ("reply", lambda p: p @ ((I >= 6) | (J >= 6))),
            ("side", lambda p: p @ np.eye(4)[2 * (I >= 6) + (J >= 6)]),
        ):
            assess_one(rows, here, fr, s, age, "all", task, fn(truth[m]), {k: fn(v) for k, v in full.items()}, "flat")
        save.update({s + "_" + k: v for k, v in pred.items()})
        save[s + "_rates"] = rates
        print(s, {k: round(float(((v - z["win"][m]) ** 2).mean()), 7) for k, v in pred.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocidoliteprice.csv", index=False, float_format="%.9f")
    np.savez(SAVE, **save)


if __name__ == "__main__":
    main()
