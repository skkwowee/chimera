"""Akaganeite. Should opposite players' gun deaths be independent?

Find the pair with the largest product of reciprocal first-source
and subsequent gun-death probabilities. Under the independent
per-player forecasts they can both die in this window. Reduce
that mass by the reciprocal product, capped by the probability of
neither taking gun damage. Transfer equal mass from neither and
both to the two single deaths. This preserves every marginal.
This is only a soft penalty. First source need not be the killer.

Use the remaining eight independent marginals to propagate the
joint effect to all 36 team states. Controls choose by death risk
without identity, by a second pair, or reverse the correction.
Also test expanding the penalty from death to any gun damage.
Apply at +250 ms including all readings. High selects at least
two percent initial reciprocal mass without inspecting the result.
Compare round probabilities with unchanged fitted branch prices.
Exploratory development only, holds predictions fixed for intervals.
"""

import numpy as np
import pandas as pd
from akaganeiteprice16 import FILE as PRICE
from akaganeiteprice16 import OUT, assess_one, development, injury, label, read
from akaganeitescore16 import HARM, TEAM, TRANSITION, independent, person, team
from akaganeitetempo16 import FILE as TEMPO


def projected(q):
    a = person(q)["injury"].reshape(len(q), 2, 5, 4)
    pair = q[:, :, :15].reshape(len(q), 2, 5, 5, 3)
    selfrisk = pair[:, 0, :, :, 2] * pair[:, 1, :, :, 2].transpose(0, 2, 1)
    naive = a[:, 0, :, 3, None] * a[:, 1, None, :, 3]
    hit = pair[:, 0].sum(3) * pair[:, 1].sum(3).transpose(0, 2, 1)
    return a, selfrisk.reshape(len(q), 25), naive.reshape(len(q), 25), hit.reshape(len(q), 25)


def other_players(a, indices):
    n = len(a)
    out = np.zeros((n, 6))
    out[:, 0] = 1
    for j in range(5):
        updated = np.einsum("bi,bj,ijk->bk", out, a[:, j], TRANSITION, optimize=True)
        out = np.where((indices == j)[:, None], out, updated)
    return np.einsum("bi,ijk->bjk", out, TRANSITION, optimize=True)


def change(a, rank, mass, second=False, invert=False, hit=False):
    row = np.arange(len(a))
    order = np.argsort(-rank, axis=1, kind="stable")[:, int(second)]
    i, j = order // 5, order % 5
    left = a[row, 0, i]
    right = a[row, 1, j]
    joint = left[:, :, None] * right[:, None, :]
    if hit:
        influence = np.minimum(mass[row, order], joint[:, 0, 0])

        def contrast(p):
            u = p[:, 1:] / p[:, 1:].sum(1, keepdims=True).clip(1.0e-12)
            return np.c_[-np.ones(len(a)), u]

        x, y = contrast(left), contrast(right)
        joint -= influence[:, None, None] * x[:, :, None] * y[:, None, :]
    else:
        if invert:
            influence = -np.minimum.reduce([mass[row, order], joint[:, 0, 3], joint[:, 3, 0]])
        else:
            influence = np.minimum(mass[row, order], joint[:, 0, 0])
        joint[:, 0, 0] -= influence
        joint[:, 3, 3] -= influence
        joint[:, 0, 3] += influence
        joint[:, 3, 0] += influence
    assert joint.min() >= -1e-7
    np.testing.assert_allclose(joint.sum(2), left, atol=1e-6)
    np.testing.assert_allclose(joint.sum(1), right, atol=1e-6)
    l = other_players(a[:, 0], i)
    r = other_players(a[:, 1], j)
    return (l.transpose(0, 2, 1) @ joint @ r).reshape(len(a), 36)


def adjustments(q):
    a, mutual, naive, hit = projected(q)
    base = independent(q)
    corrected = change(a, mutual, mutual)
    for axis in [1, 2]:
        np.testing.assert_allclose(base.reshape(-1, 6, 6).sum(axis), corrected.reshape(-1, 6, 6).sum(axis), atol=1.0e-6)
    p = dict(
        product=base,
        corrected=corrected,
        partial=(corrected + base) / 2,
        other=change(a, mutual, mutual, second=True),
        reverse=change(a, mutual, mutual, invert=True),
        simple=change(a, naive, naive),
        hit=change(a, hit, hit, hit=True),
    )
    return p, mutual.max(1)


def selected(path, z, s, m, names):
    with np.load(path) as f:
        for k in ("r", "tick", "killer", "dt"):
            np.testing.assert_array_equal(f[k], z[k])
        return {k: f[s + "_" + k][m].astype(float) for k in names if s + "_" + k in f}


def main():
    z = read()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    m = z["dt"] == 16
    fr = frame.iloc[m].reset_index(drop=True)
    here = dict(r=z["r"][m])
    allrows = np.ones(m.sum(), bool)
    truth = team(np.eye(36)[idx[m]])
    rows = []
    for s in ("strict", "teams", "maps"):
        tempo = selected(TEMPO, z, s, m, ("tempo", "blank", "fire", "old", "borrowed", "steps", "wounds", "lines"))
        raw = selected(HARM, z, s, m, ("direct", "stage"))
        models = {k: person(v) for k, v in (tempo | raw).items()}
        for task, b in person(y[m]).items():
            assess_one(rows, here, fr, s, allrows, "player", task, b, {k: p[task] for k, p in models.items()}, "tempo")
        old = selected(PRICE, z, s, m, ("rates", "ferberite", "state"))
        base = selected(TEAM, z, s, m, ("wound", "direct", "death"))
        prob, strength = adjustments(tempo["tempo"])
        prob.update(base)
        prob.update({k + "_product": independent(q) for k, q in (tempo | raw).items() if k != "tempo"})
        pred = {k: team(v) for k, v in prob.items()}
        win = {k: (v * old["rates"]).sum(1) for k, v in prob.items()}
        win.update(state=old["state"], ferberite=old["ferberite"])
        for tag, ok in (("all", allrows), ("high", strength >= 0.02)):
            for task, b in truth.items():
                assess_one(rows, here, fr, s, ok, tag, task, b, {k: p[task] for k, p in pred.items()}, "corrected")
            assess_one(rows, here, fr, s, ok, tag, "win", z["win"][m], win, "corrected")
            print(
                s,
                tag,
                ok.sum(),
                {
                    k: round(float(((v[ok] - truth["joint"][ok]) ** 2).sum(1).mean()), 6)
                    for k, v in prob.items()
                    if k in ("corrected", "product", "wound", "simple", "hit")
                },
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUT / "akaganeitelink.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
