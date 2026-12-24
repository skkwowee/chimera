"""Marginalize individual teammate forecasts over the predicted first firearm hit."""

import argparse

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtunedwin16 import OUT, compare
from crocoiteeuclasecalicofit16 import fit
from scipy.special import expit
from worlddata16 import panel
from worldedges16 import labels
from worldnet16 import fit as neural


def triples(arrays, records, truth):
    x, _, e, live = arrays[:4]
    idx = np.arange(10)
    a0 = np.arange(50) // 5
    b0 = (1 - a0 // 5) * 5 + np.arange(50) % 5
    legal = live[:, a0] & live[:, b0]
    same = (idx // 5 == b0[:, None] // 5) & (idx != b0[:, None])
    possible = legal[:, :, None] & same[None] & live[:, None]
    i, k, u = np.where(possible)
    a, b = a0[k], b0[k]
    count = possible.sum(2)[i, k]
    y = np.zeros((len(live), 10, 2), "f")
    for j, _, _, _, support, trade in records:
        y[j, support, 0] = 1
        y[j, trade, 1] = 1
    known = truth[i, k, 0] == 1
    assert (possible.sum((1, 2)) > 0).any()
    np.testing.assert_array_equal(y[i[known], :, 0].max(1), truth[i[known], k[known], 1])
    np.testing.assert_array_equal(y[i[known], :, 1].max(1), truth[i[known], k[known], 3])
    pair = np.c_[np.ones(len(i)), x[i, a, 1:3], x[i, b, 2], count, e[i, a, b, 1:7], x[i, a, 8], x[i, b, 8]]
    space = np.c_[
        pair, x[i, u, 2], x[i, u, 8], x[i, u, 7], e[i, u, a, 1], e[i, u, a, 4:6], e[i, u, a, 7], e[i, u, b, 1]
    ]
    context = np.c_[space, e[i, u, a, 2:4], e[i, u, a, 6]]
    return i, k, u, count, known, y, dict(pair=pair, space=space, context=context)


def integrate(args, r, tr, te, p):
    i, k, u, count, known, y, models = args
    idx = i[known]
    w = tr[:, idx] / count[known] / np.bincount(r[np.unique(idx)])[r[idx]]
    assert not tr[te[idx], idx].any()
    for name, z in models.items():
        results = []
        for target in y[idx, u[known]].T:
            coef = fit(z[known], target * 0.998 + 0.001, np.arange(len(idx)), w, True, pen=8)
            proba = expit(np.einsum("ij,ij->i", coef[te[i]], z))
            log = np.bincount(50 * i + k, np.log1p(-proba.clip(max=0.999999)), minlength=len(r) * 50)
            any_help = -np.expm1(log.reshape(-1, 50))
            results.append(p[:, :50] * any_help)
        yield name, np.stack(results, 2)


def main(split):
    d, r, splits, arrays = panel()
    records = []
    truth = labels(r, arrays[3], records)
    args = triples(arrays, records, truth)
    tr, te = splits[split]
    pred = np.mean([neural(arrays, r, splits[split], "directed", seed, pairs=truth) for seed in (17, 43)], 0)
    seq = pred[:, 1:].reshape(truth.shape)
    p = seq[:, :, 0]
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    joint = dict(integrate(args, r, tr, te, p))
    joint["neural"] = p[:, :50, None] * seq[:, :50, [1, 3]]
    true = truth[:, :50, :1] * truth[:, :50, [1, 3]]
    assert (true[:, :, 1] <= true[:, :, 0]).all()
    y = true.sum(1)
    weights = tr / np.bincount(r)[r]
    rate = ((weights @ y) / (weights @ (1 - truth[:, 50, 0]))[:, None])[te]
    losses = {k: (a.sum(1) - y) ** 2 for k, a in joint.items()}
    losses["rate"] = ((1 - p[:, 50, None]) * rate - y) ** 2
    rows = []
    compare(
        rows,
        d,
        r,
        r >= 0,
        128,
        "grid",
        split,
        losses,
        [("context", m) for m in losses if m != "context"],
        ["support", "trade"],
    )
    # Fit conditional winner on training outcomes only. Enumerate hypothetical events at scoring.
    win = arrays[-1]
    x = np.c_[np.ones(len(r)), arrays[4]]
    signed = np.where(np.arange(50) < 25, 1.0, -1.0)
    obs = np.einsum("ijk,j->ik", true, signed)
    base = np.c_[x, truth[:, :50, 0] @ signed]
    z = np.c_[base, obs]
    coef = fit(z, win * 0.998 + 0.001, np.arange(len(r)), weights, True, pen=12)[te]
    baseline = np.einsum("ij,ij->i", coef[:, : x.shape[1]], x)
    with np.load(OUT / "crocoiteeuclasepoplinvalue-local.npz") as f:
        np.testing.assert_array_equal(f["y"], win)
        warp = f[split + "_warp"]
    values = dict(warp=warp)
    for key, prob in joint.items():
        value = p[:, 50] * expit(baseline)
        for sign in [-1, 1]:
            take = signed == sign
            hit = p[:, :50][:, take].sum(1)
            support, trade = prob[:, take].sum(1).T
            trade = np.minimum(support, trade)
            for j, mass in enumerate([hit - support, support - trade, trade]):
                value += mass * expit(baseline + sign * coef[:, x.shape[1] : x.shape[1] + 1 + j].sum(1))
        values[key] = value
    values["update"] = (warp + 0.5 * (values["context"] - values["pair"])).clip(0.001, 0.999)
    compare(
        rows,
        d,
        r,
        r >= 0,
        128,
        "grid",
        split,
        {k: ((v - win) ** 2)[:, None] for k, v in values.items()},
        [("context", "pair"), ("context", "neural"), ("update", "warp")],
        ["win"],
    )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / f"worldmix16_{split}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["maps", "teams", "strict"], default="maps")
    main(**vars(p.parse_args()))
