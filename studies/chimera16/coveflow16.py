"""Test whether pairing the formation with the C4 helps forecast the round.

Fit the passage models with one additional input group, the formation
near the site selected at cutoff, and interactions with the C4 state.
Truth enters training as a condition or target. At held pauses integrate
56 x 4 x 6 possibilities using covejoint, without seeing future samples.
The terminal and deadline rules are shared with passageflow. The product
control keeps the casualty distribution and both conditional marginal
forecasts. Attack swaps only the opening-death distribution. Standalone
uses the earlier baymix formation odds independent of everything else.
Development only. No actual held branch enters a predictive score.
"""

import argparse

import numpy as np
import pandas as pd
from breachfield16 import fields
from breachgrid16 import grid
from breachvalue16 import changes
from commitjoint16 import data, fitlog
from commitstrict16 import compare
from covejoint16 import GROUP, couple, get
from history16 import OUT, development, load_forecasts
from leanclock16 import weights
from passageflow16 import ACCESS, LOST, inputs, labels, losses
from passagegrid16 import read
from scipy.special import expit
from strandfit16 import SPLITS
from volleyfirst16 import folds


def path(s):
    return OUT / f"coveflow-{s}-local.npz"


def attributes():
    c, y = np.indices((4, 6)).reshape(2, -1)
    s = 2 * np.eye(6)[y]
    return np.c_[ACCESS[c], s, 1.5 * np.eye(24)].reshape(4, 6, -1)


def design(t, b, f, g):
    truth = labels(t)
    plant = truth[:, 1]
    end = truth[:, 2:].sum(1)
    win = t["win"]
    settled = end > 0
    x = inputs(f, t)
    h = losses(f)
    impact = changes(g)
    at = GROUP[get("baymix", "strict", g["r"], "y").astype(int)]
    codes = attributes()
    v = codes[b["state"], at]
    i = np.arange(len(plant))
    for raw, y, sel, change, reg, price in [
        (x[0], plant, b["state"] != 3, h, 0.12, False),
        (x[1], end, (plant == 0) & (t["left"] > 15), h, 0.12, False),
        (x[2], truth[:, 3], settled, h, 0.12, False),
        (t["base"], win, ~settled, impact, 0.04, True),
    ]:
        train = np.c_[raw, change[i, b["code"]], v]
        if price:
            train = np.c_[train, 3 * plant]
        yield raw, y, sel, change, reg, price, train, at


def fit(rows, a, v, b):
    result = []
    for raw, y, sel, change, reg, price, train, at in rows:
        use = a & sel
        m = fitlog(train[use], y[use], reg)
        beta = m.coef_[0]
        n = raw.shape[1]
        j = n + change.shape[2]
        scores = (raw[v] @ beta[:n] + m.intercept_[0])[:, None] + change[v] @ beta[n:j]
        shift = attributes() @ beta[j : j + attributes().shape[2]]
        extra = 3 * beta[-1] if price else 0
        # Check indexing on training rows using standard predict_proba.
        k = np.flatnonzero(use)[:64]
        check = raw[k] @ beta[:n] + m.intercept_[0] + change[k, b["code"][k]] @ beta[n:j] + shift[b["state"][k], at[k]]
        if price:
            check += beta[-1] * train[k, -1]
        np.testing.assert_allclose(expit(check), m.predict_proba(train[k])[:, 1], atol=1e-9)
        result.append((scores, shift, extra))
    return result


def predict(models, sl, remain, deadline):
    def logits(which):
        m, f, _ = models[which]
        return m[sl, :, None, None] + f

    plant = expit(logits(0))
    end = expit(logits(1))
    win = expit(logits(2))
    payoff = logits(3)
    t_out, ct_out = (remain <= 0).transpose(2, 0, 1)
    wipe = t_out | ct_out
    plant[wipe] = 0
    plant[:, :, 3] = 1
    end[wipe] = 1
    end[deadline] = 1
    win[t_out] = 0
    win[ct_out] = 1
    finish = (1 - plant) * end
    live = (1 - plant) * (1 - end)
    tw = finish * win
    odds = tw + live * expit(payoff) + plant * expit(payoff + models[3][2])
    return (live, plant, finish - tw, tw, odds)


def build(s):
    d = development()[0]
    g, t0 = data()
    b = grid()
    f = fields()
    t = read()
    r = t["r"]
    for a in (g, b, f, t0):
        np.testing.assert_array_equal(a["r"], r)
    use, groups = folds(d, r, len(load_forecasts()[0]), s)
    loc = r[use]
    models = list(design(t, b, f, g))
    local = get("covejoint", s, loc, "local")
    local /= local.sum(2, keepdims=True)
    kernel = get("covejoint", s, loc, "kernel")
    standalone = get("baymix", s, loc, "learn") @ np.eye(6)[GROUP]
    expected = get("covejoint", s, loc, "full")
    h = get("breachgrid", s, loc, "pressure")
    attack = get("breachgrid", s, loc, "attack")
    bomb = get("breachflow", s, loc, "table")
    bomb /= bomb.sum(2, keepdims=True)
    out = {k: np.full((len(loc), 5), np.nan) for k in ["full", "product", "attack", "standalone", "reverse"]}
    for it, (a, v) in enumerate(groups):
        assert not (a & v).any()
        beta = fit(models, a, v, b)
        test = np.flatnonzero(v[use])
        orig = np.flatnonzero(v)
        np.testing.assert_array_equal(loc[test], r[orig])
        for start in range(0, len(test), 192):
            sl = slice(start, start + 192)
            ids = test[sl]
            j = orig[sl]
            remain = f["state"][j, None, 3:5] - LOST
            pred = predict(beta, sl, remain, t["left"][j] <= 15)
            late = t["left"][j] <= 5
            p = couple(bomb[ids], local[ids], kernel[ids], late)
            np.testing.assert_allclose((p * h[ids, :, None, None]).sum(1), expected[ids], atol=1e-7)
            q = couple(bomb[ids], local[ids], kernel[ids][:, [0, 2, 1, 3]], late)
            product = bomb[ids, :, :, None] * p.sum(2)[:, :, None, :]
            for name, alpha, w in [
                ("full", p, h),
                ("attack", p, attack),
                ("product", product, h),
                ("standalone", bomb[ids, :, :, None] * standalone[ids, None, None, :], h),
                ("reverse", q, h),
            ]:
                mass = alpha * w[ids, :, None, None]
                out[name][ids] = np.column_stack([np.einsum("ijkl,ijkl->i", mass, u) for u in pred])
        if it % 20 == 0:
            print(s, it, flush=True)
    for k, src in [("passage", "full"), ("direct", "direct"), ("alt", "attack")]:
        out[k] = np.c_[get("passageflow", s, loc, src), get("passagevalue", s, loc, src)]
    for v in out.values():
        assert ((v >= -1e-7) & (v <= 1 + 1e-7)).all()
        np.testing.assert_allclose(v[:, :4].sum(1), 1, atol=1e-6)
    np.savez(path(s), r=loc, **out)


def grades(d, t, after, s, bank, r, pairs):
    ix = np.searchsorted(t["r"], r)
    np.testing.assert_array_equal(t["r"][ix], r)
    answer = np.c_[labels(t), t["win"]][ix]
    rows = []
    for scope, take in dict(
        all=r >= 0,
        deadline=t["left"][ix] <= 15,
        normal=t["left"][ix] > 15,
        observed=after[ix] >= 0,
        early=t["left"][ix] >= 45,
    ).items():
        if s != "strict" and scope != "all":
            continue
        frame = d.iloc[r[take]]
        for task, cols in dict(outcome=slice(0, 4), plant=slice(1, 2), finish=slice(2, 4), win=slice(4, 5)).items():
            if scope != "all" and task == "finish":
                continue
            w = weights(frame) if task == "win" else np.ones(len(frame)) / len(frame)
            err = {k: ((p[take, cols] - answer[take, cols]) ** 2).sum(1) for k, p in bank.items()}
            for model, ref in pairs:
                if scope != "all" and (ref not in ["passage", "product"] or model != "full"):
                    continue
                delta = err[ref] - err[model]
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        task=task,
                        model=model,
                        ref=ref,
                        n=len(frame),
                        base=w @ err[ref],
                        brier=w @ err[model],
                        gain=w @ delta,
                        **compare(frame, delta, w),
                    )
                )
    return rows


def score():
    d = development()[0]
    t = read()
    after = data()[1]["after"]
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as f:
            bank = dict(f)
        r = bank.pop("r")
        pairs = [("full", k) for k in bank if k != "full"] + [("attack", "alt"), ("attack", "passage")]
        rows += grades(d, t, after, s, bank, r, pairs)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "coveflow.csv", index=False)
    print(
        df.query("scope=='all' and split=='strict' and task in ['win','outcome']")[
            ["task", "model", "ref", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    opt = parser.parse_args()
    if not opt.score:
        for s in [opt.split] if opt.split else SPLITS:
            build(s)
    if not opt.split:
        score()
