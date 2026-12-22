"""Jasper. Price which players survive and the space they hold.

Fit logistic win prices on actual training survivors. Apply them to
hypothetical rosters, integrating all 1024 subsets exactly. Resource
and site values use predicted means given individual survival before
the sigmoid. Primary strict win Brier for Space vs matched Count.
Same terms for initial equipment and current site proximity. Frozen
holds current HP and proximity through the horizon under Space. Direct
learns a neural residual over material with the same actor graph.
Pair uses a joint set law. Spectator-only analysis.
"""

import numpy as np
import pandas as pd
from ilmeniteprice16 import counts, logistic, scale
from jasperbank16 import ledger, pool
from jasperfield16 import MAIN, OUT, SPLITS, TEST, labels, load, path
from jasperpair16 import basis
from jasperpair16 import path as exact
from jasperprice16 import bootstrap, development, read
from scipy.special import expit
from sumacbuy16 import evaluate


def stocks(z, mode, forecast=None):
    now = z["ten_x"][:, -1]
    hp = now[:, :, 5] / 100
    gear = now[:, :, 7] / 4000
    armor = now[:, :, 6] / 100
    access = z["available"]
    loss, tail = (z["fraction"], z["tail"]) if forecast is None else (forecast[:, :, 12], forecast[:, :, 13:15])
    if mode == "frozen":
        loss = loss * 0
        tail = access
    return np.stack([hp * (1 - loss), gear, armor, tail[:, :, 0], tail[:, :, 1]], 2)


def columns(z, ally, mode):
    x = ledger(z)
    approach = z["available"] * z["ten_live"][:, :, None]
    share = pool(z, approach)
    edge = (approach * (ally[:, :, None])).max(1) - (approach * (~ally[:, :, None])).max(1)
    return x if mode == "ledger" else np.c_[x, share, edge]


def card(z, ally, s, mode):
    x = columns(z, ally, mode)
    y = z["win"].astype("f")
    true = z["holding"]
    item = stocks(z, mode)
    outcomes = pool(z, item * true[:, :, None])
    a, b = np.indices((6, 6)).reshape(2, -1)
    code = (true & ally).sum(1) * 6 + (true & ~ally).sum(1)
    state = np.c_[
        a, b, a - b, (a - b) / (a + b + 1), np.log((a + 0.4) / (b + 0.4)), a == 0, b == 0, a == 1, b == 1
    ].astype("f")
    weights = np.zeros((len(y), 10), "f")
    score = np.empty((len(y), 36), "f")
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        base = scale(x, tr)(x)
        active = mode in ("space", "vital")
        w = np.ones(10, "f") * active
        if mode == "vital":
            w[[3, 4, 8, 9]] = 0
        u = np.c_[base[tr], 2 * state[code[tr]], outcomes[tr] * w * 2]
        par = logistic(u, y[tr])
        weights[te] = 2 * w * par[-10:]
        score[te] = (base[te] @ par[:-19])[:, None] + 2 * (state @ par[-19:-10])[None]
    return score, weights


def subset(z, ally, mask):
    live = z["ten_live"]
    residual = np.maximum(0, (live & ally).sum(1)[:, None] - (live & ally).astype("f") @ mask.T)
    enemy = np.maximum(0, (live & ~ally).sum(1)[:, None] - (live & ~ally).astype("f") @ mask.T)
    return (residual * 6 + enemy).astype(int)


def score(z, s, ally, p, old):
    base, terms = basis()
    mask = base[:, :10]
    idx = subset(z, ally, mask)
    rows = np.arange(len(idx))[:, None]
    live = z["ten_live"]
    invalid = (~live).astype("f") @ mask.T > 0
    pg = np.where(live, p[:, :, 2], 0.5).clip(1.0e-7, 1 - 1.0e-7).astype("f")
    prob = np.exp(np.log(pg) @ mask.T + np.log1p(-pg) @ (1 - mask).T)
    prob[invalid] = 0
    prob *= 2.0 ** (~live).sum(1)[:, None]
    np.testing.assert_allclose(prob.sum(1), 1, atol=4.0e-6)
    q = read(z, exact(s, "pair")).astype("f")
    law = np.zeros_like(prob)
    for seed in q:
        raw = seed[:, 47:-1] @ base.T
        law += np.exp(np.where(invalid, -np.inf, raw - seed[:, -1, None])) / len(q)
    np.testing.assert_allclose(law.sum(1), 1, atol=4.0e-5)
    result = {}
    for mode in ("ledger", "count", "space", "vital", "frozen"):
        if mode != "frozen":
            table, w = card(z, ally, s, mode)
            if mode == "space":
                both = table, w
        else:
            table, w = both
        item = stocks(z, mode, p)
        slot = (item * np.where(ally[:, :, None], w[:, None, :5], w[:, None, 5:])).sum(2) * live
        conditional = expit(table[rows, idx] + slot @ (1 - mask).T)
        result[mode] = (conditional * prob).sum(1)
        if mode == "space":
            result["pair"] = (conditional * law).sum(1)
    np.testing.assert_allclose(old, result["ledger"], atol=1.0e-5)
    return result


def main():
    z = load()
    ally = np.arange(10)[None, :] // 5 == z["side"][:, None]
    d = development()[0].iloc[z["r"]].reset_index(drop=True)
    rows = []
    for s in SPLITS:
        with np.load(OUT / f"jasperprice-{s}-local.npz") as f:
            roll = f["roll"]
            bank = {k: f[k] for k in ("linked", "stock", "graph", "ilmenite")}
        checked = expit((z["test_" + s] * z["offset_" + s]).sum(0))
        np.testing.assert_allclose(checked, bank["stock"], atol=1.0e-6)
        for k in MAIN + (TEST if s == "strict" else ()):
            f = read(z, path(s, k))
            if k != "action":
                bank["head_" + k] = f[:, -1]
            if k == "direct":
                continue
            p = f[:, :170].reshape(-1, 10, 17)
            law = counts(z["ten_live"], p[:, :, 2], z["side"])
            bank[k] = (law * roll).sum(1)
            if k == "field":
                bank.update(score(z, s, ally, p, bank[k]))
                for j, name in [(12, "injury"), (13, "approach"), (15, "occupy")]:
                    truth = labels(z)[:, :, j]
                    base = 0 if j == 12 else z["available"][:, :, 0] if j == 13 else z["location"][:, :, 4]
                    mask = z["holding"]
                    a = (((truth - base) ** 2) * mask).sum(1) / mask.sum(1).clip(1)
                    b = (((truth - p[:, :, j]) ** 2) * mask).sum(1) / mask.sum(1).clip(1)
                    rows.append(
                        dict(
                            split=s,
                            task=name,
                            ref="current",
                            model="field",
                            n=len(a),
                            base=a.mean(),
                            score=b.mean(),
                            **bootstrap(development()[0], z["r"])(a - b),
                        )
                    )
        tests = [(k, "space") for k in bank if k != "space"]
        tests += [("stock", "head_direct"), ("stock", "field"), ("head_direct", "field"), ("linked", "count")]
        evaluate(rows, s, "spectator", "all", d, z["win"].astype(float), bank, tests, np.ones(len(d)))
        np.savez(OUT / f"jasperposition-{s}-local.npz", r=z["r"], v=z["v"], tick=z["tick"], **bank)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "jasperposition.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and ref in ('count','stock','head_direct')").to_string(index=False))


if __name__ == "__main__":
    main()
