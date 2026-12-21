"""Which tactical groups carry the injury-tick round-win gain?

Reuse the development clocks and logistic offset of deltavalue16. After
converging the roster, role, proximity and movement baseline, take one
penalized Newton step with all coefficients free for each of 32 subsets.
This reuses one Hessian. Check approximation against fully converged
direct probabilities from that study. Shapley contributions average
out-of-sample Brier changes over every ordering of five blocks. These
are allocations within this design, not independent interventions.

Pose includes both sides' aim and estimated visibility. Advance includes
projected lines AND aim. Action includes current and earlier heading and
lines along with recent gunfire, steps and damage. Cover uses supporting
lines and ally activity. Reaction links potential cues to subsequent
heading changes. Focal and away pool the two original players or the
remaining living players, retaining each actor's interactions with the
whole field. Split keeps these two groups distinct. Wrong rotates live
teammate headings, reverse mirrors motion, shuffle cycles cue emitters.
Trade adds prior kills and eligible return pressure. Series intervals
hold predictions fixed. Equal series, then rounds, then injuries.
"""

import argparse
from math import comb

import numpy as np
import pandas as pd
from commitstrict16 import compare
from deltagrid16 import read
from deltarisk16 import SPLITS, design
from deltatrade16 import opportunity
from deltavalue16 import context, path
from history16 import OUT, development, load_forecasts
from inletrole16 import fit, intercept
from leanwarn16 import first
from order16 import weights
from scipy.special import expit
from volleyfirst16 import folds

GROUPS = ["pose", "advance", "action", "cover", "reaction"]


def pooled(blocks, live, select=None):
    i, j = np.where(live)
    sign = np.where(j < 5, 1, -1)
    if select is not None:
        sign = sign * select[live]
    out = {}
    for k, block in blocks.items():
        v = np.zeros((len(live), block.shape[1]))
        np.add.at(v, i, block * sign[:, None])
        out[k] = v
    return out


def variants(z):
    blocks, _ = design(z)
    with np.load(OUT / "deltatrade-local.npz") as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        np.testing.assert_array_equal(z["tick"], f["tick"])
        blocks["trade"] = opportunity(z, f["age"], False)
        blocks["fake"] = opportunity(z, f["age"], True)
    live = z["live"]
    pair = (z["i"][:, None] == np.arange(10)) | (z["j"][:, None] == np.arange(10))
    focal = pooled({k: blocks[k] for k in GROUPS}, live, pair)
    pool = pooled(blocks, live)
    pool["focal"] = np.column_stack(list(focal.values()))
    pool["away"] = np.column_stack([pool[k] - focal[k] for k in GROUPS])
    del pool["base"]
    # Replace all aim-sensitive controls together when testing rotation
    # of the two geometric groups. The other three are omitted there.
    cases = {str(n): [k for j, k in enumerate(GROUPS) if n & (1 << j)] for n in range(32)}
    cases.update(
        focal=["focal"],
        away=["away"],
        split=["focal", "away"],
        reverse=["pose", "reverse"],
        wrong=["rotate", "turned"],
        dry=["dry"],
        shuffle=GROUPS[:-1] + ["shuffle"],
        trade=GROUPS + ["trade"],
        fake=GROUPS + ["fake"],
        backward=["pose", "reverse", *GROUPS[2:]],
    )
    return pool, cases


def standard(x, a):
    t = x[a]
    return ((x - t.mean(0)) / t.std(0).clip(0.06)).clip(-5, 5)


def updates(base, beta, prior, target, a, b, pool, cases):
    # At the baseline optimum only the new coordinates have nonzero
    # gradient. Standardize and clip everything on training rows alone.
    indices = {}
    columns = [base]
    pos = base.shape[1]
    for key, block in pool.items():
        indices[key] = np.arange(pos, pos + block.shape[1])
        pos += block.shape[1]
        columns.append(0.20 * standard(block, a))
    x = np.column_stack(columns)
    train = x[a]
    test = x[b]
    eta = prior + base @ beta
    p = expit(eta[a])
    grad = train.T @ (target[a] - p)
    assert abs(grad[0]) < 1e-4
    grad[: base.shape[1]] = 0
    hessian = train.T @ (train * (p * (1 - p))[:, None])
    hessian.flat[:: pos + 1] += 140
    hessian[0, 0] -= 140
    out = {}
    for key, names in cases.items():
        idx = np.concatenate([np.arange(base.shape[1])] + [indices[name] for name in names])
        coef = np.linalg.solve(hessian[np.ix_(idx, idx)], grad[idx])
        out[key] = expit(eta[b] + test[:, idx] @ coef)
    return out


def build(split):
    d, h = development()[:2]
    z = read()
    raw, here, geo, vital, _ = context(d, h, z)
    pool, cases = variants(z)
    r = z["r"]
    y = d.win.to_numpy(float)
    use0, groups = folds(d, np.arange(len(d)), len(load_forecasts()[0]), split)
    use = use0[r]
    out = {k: np.full(len(r), np.nan) for k in cases}
    for it, (aa, bb) in enumerate(groups):
        a, b = aa[r], bb[r]
        if not b.any():
            continue
        train = raw[aa]
        mu = train.mean(0)
        sd = train.std(0).clip(0.05)
        co = fit(intercept((train - mu) / sd), y[aa], 120)
        prior = intercept(((here - mu) / sd).clip(-8, 8)) @ co
        base = intercept(np.c_[prior, 0.45 * standard(here, a), 0.55 * standard(geo, a), 0.35 * standard(vital, a)])
        beta = fit(base[a], y[r[a]], 140, prior[a])
        result = updates(base, beta, prior, y[r], a, b, pool, cases)
        for k, p in result.items():
            assert np.isnan(out[k][b]).all()
            out[k][b] = p
        if it % 20 == 0:
            print(split, it, flush=True)
    with np.load(path(split)) as f:
        np.testing.assert_array_equal(r[use], f["r"])
        np.testing.assert_allclose(out["0"][use], f["base"], atol=1e-7)
        pred = {k: p[use] for k, p in out.items()}
        pred["direct"] = f["direct"]
    assert all(np.isfinite(v).all() for v in pred.values())
    np.savez(OUT / f"estuaryvalue-{split}-local.npz", r=r[use], tick=z["tick"][use], **pred)


def shapley(loss):
    result = {}
    for j, key in enumerate(GROUPS):
        result[key] = sum(
            (loss[str(i)] - loss[str(i + (1 << j))]) / (5 * comb(4, i.bit_count()))
            for i in range(32)
            if not i & (1 << j)
        )
    np.testing.assert_allclose(sum(result.values()), loss["0"] - loss["31"], atol=1e-10)
    return result


def score():
    rows = []
    d = development()[0]
    z = read()
    for split in SPLITS:
        with np.load(OUT / f"estuaryvalue-{split}-local.npz") as f:
            p = dict(f)
        r = p.pop("r")
        tick = p.pop("tick")
        use = np.isin(z["r"], r)
        np.testing.assert_array_equal(z["r"][use], r)
        level = np.diff(z["live"][use].reshape(-1, 2, 5).sum(2), axis=1).ravel() == 0
        firstcase = np.zeros(len(r), bool)
        firstcase[first(r >= 0, r, tick)] = True
        y = d.win.to_numpy()[r]
        loss = {k: (v - y) ** 2 for k, v in p.items()}
        gains = shapley(loss)
        for scope, mask in dict(all=r >= 0, level=level, first=firstcase, unequal=~level).items():
            if split != "strict" and scope != "all":
                continue
            frame = d.iloc[r[mask]]
            w = weights(frame)
            for key, gain in gains.items():
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        n=len(frame),
                        ref="shapley",
                        model=key,
                        gain=w @ gain[mask],
                        **compare(frame, gain[mask], w),
                    )
                )
            for ref, key in [
                ("0", "31"),
                ("31", "direct"),
                ("0", "1"),
                ("1", "3"),
                ("3", "31"),
                ("0", "focal"),
                ("0", "away"),
                ("away", "31"),
                ("focal", "31"),
                ("focal", "split"),
                ("31", "split"),
                ("wrong", "3"),
                ("reverse", "3"),
                ("dry", "1"),
                ("backward", "31"),
                ("shuffle", "31"),
                ("31", "trade"),
                ("fake", "trade"),
            ]:
                diff = (loss[ref] - loss[key])[mask]
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        n=len(frame),
                        ref=ref,
                        model=key,
                        base=w @ loss[ref][mask],
                        score=w @ loss[key][mask],
                        gain=w @ diff,
                        **compare(frame, diff, w),
                    )
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "estuaryvalue.csv", index=False, float_format="%.9f")
    print(
        tab.loc[
            (tab.scope == "all") & (tab.split == "strict"),
            ["ref", "model", "base", "score", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    arg = parser.parse_args()
    if not arg.score:
        for split in [arg.split] if arg.split else SPLITS:
            build(split)
    if not arg.split:
        score()
