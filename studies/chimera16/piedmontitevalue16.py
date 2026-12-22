"""Piedmontite. Value the survivor who is left when another gun goes down.

Primary: strict spectator win Brier of Links vs Count on Willowfin
impact clocks. Direct knows roster, objective, sightlines and current
aggregates of pair opportunities. Count adds the two casualty counts
through +128. Links adds terms for which player disappears while another
survives. All three use exactly the same regular-clock prior trained
on the legal training fold. Train on realized losses only within that
fold, then price all 1,024 hypothetical sets under Viburnumstart's held
joint distribution. Compare pure (unblended) probabilities. Pair Brier
uncertainty by series at fixed forecasts, no multiplicity adjustment.

For every ordered pair of currently living players, evaluate frozen
geometry and support. On losing player i, what could survivor j gain
or lose? j may be relieved of incoming pressure, finish off an enemy,
lose a ready partner covering the same enemy, or be near a stronger
loadout than their own. These are opportunity proxies. Gear measures
total equipment, not a transferable gun. No actual pickup, attribution
or behavioral counterfactual. Readiness uses active ammo, reload, and
recent shots, with approximate sight, smoke and flash as in Salal.
Includes both teams' hidden information. No perception claims.

Center each term within live donor-side and recipient-side blocks,
so random assignments at the same counts have zero expected link
terms. Separate row and column main effects from genuine pair-specific
residuals by least squares on valid block entries only. Main terms can
reward general exposure and supporting value, irrespective of pairing.
NoPair refits with main effects only. Flat and Only retain coefficients
but remove residuals or main effects. Swap rotates learned prices
within living slots on both sides. NoGear suppresses replacement only.
Late, immediate lethal and live subgroups are overlapping at cutoff.
Strict excludes clubs, tournament and map; Clean also excludes shared
players from training. Teams permits common maps. Maps may overlap
series. First selects one injury per round. Development only.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from willowfinvalue16 import (
    BITS,
    CACHE,
    LEFT,
    OUT,
    RIGHT,
    count_grid,
    counts,
    design,
    evaluate,
    first,
    fit,
    folds,
    intercept,
    load,
    offset,
    setup,
    splits,
)

FLAG = (BITS[:, :, None] * (1 - BITS[:, None, :])).reshape(1024, 100).astype("f")
STATE = (LEFT + 6 * RIGHT).astype(int)


def components(x, live):
    """OLS projections within each ordered block using shared masks."""
    group = live.astype(int) @ (2 ** np.arange(10))
    center = np.zeros_like(x)
    additive = np.zeros_like(x)
    i, j = np.where(~np.eye(10, dtype=bool))
    for code in np.unique(group):
        take = np.where(group == code)[0]
        ok = live[take[0]]
        for a in (0, 1):
            for b in (0, 1):
                valid = ok[i] & ok[j] & (i // 5 == a) & (j // 5 == b)
                u, v = i[valid], j[valid]
                if len(u) < 2:
                    continue
                ind = (take[:, None], u, v)
                data = x[ind]
                h = data - data.mean(axis=1, keepdims=True)
                m = np.c_[np.eye(10)[u], np.eye(10)[v]]
                proj = (m @ np.linalg.pinv(m)).astype("f")
                center[ind] = h
                additive[ind] = proj @ h
    return additive, center - additive


def opportunities(z):
    t = z["t"]
    live = t["live"]
    x = t["pos"][:, :, 3]
    side = np.arange(10) // 5
    ally = side[:, None] == side
    rival = ~ally
    valid = live[:, :, None] & live[:, None, :] & ~np.eye(10, dtype=bool)
    geom = t["geom"][:, 3]
    old = t["geom"][:, 1]
    shot = t["signal"][:, :, 2:4, 0].max(2)
    loaded = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    capable = loaded * np.exp(-np.minimum(1, x[:, :, 14].clip(0)))
    hp = x[:, :, 5] / 100
    gear = x[:, :, 7].clip(0, 7000) / 5000
    sight = geom[:, :, :, 3]
    distance = geom[:, :, :, 0]
    beam = (0.65 * geom[:, :, :, 6] + 0.35 * geom[:, :, :, 7]) * valid * rival
    active = beam * capable[:, :, None]
    fresh = active * (1 - old[:, :, :, 3])
    push = active * shot[:, :, None]
    # i and j can both threaten the same living opponent.
    cross = np.zeros_like(beam)
    cover = np.zeros_like(beam)
    for k in range(10):
        cross = np.maximum(cross, np.minimum(active[:, :, k, None], active[:, None, :, k]))
        cover = np.maximum(cover, np.minimum(active[:, :, k, None], beam[:, None, k, :]))
    # Plausible access to higher-valued equipment. Same-level, close
    # and physically open routes receive higher scores.
    height = abs(x[:, :, None, 2] - x[:, None, :, 2])
    physical = distance**2 * np.exp(-height / 100) * (0.2 + 0.8 * geom[:, :, :, 1])
    upgrade = (gear[:, :, None] - gear[:, None, :]).clip(0) * physical
    risk = (1 - hp[:, None, :] * 0.5) * active
    ready = capable[:, None, :] * distance * ally * (1 - capable[:, :, None])
    sign = np.where(side == 0, 1, -1)
    joint = np.stack(
        [
            active,
            active.transpose(0, 2, 1),
            push,
            fresh,
            risk,
            cover * ally,
            cross * ally,
            ready,
            upgrade * ally,
            upgrade * rival,
        ],
        -1,
    )
    joint = (joint * valid[..., None] * sign[None, None, :, None]).astype("f")
    # Include the same tactical information in all direct controls.
    direct = np.c_[
        joint.sum((1, 2)),
        np.abs(joint).sum((1, 2)),
        joint.max((1, 2)),
        joint.min((1, 2)),
        (sight * rival * valid).sum((1, 2)),
    ]
    major, residual = components(joint, live)
    factor = np.array([2, 2, 2, 2, 2, 3, 3, 2, 4, 4], "f")
    a, b = [(x * factor).reshape(len(x), 100, -1) for x in (major, residual)]
    print("opportunity", np.round((abs(joint).sum((1, 2)) > 0).mean(0), 3), flush=True)
    z.update(
        add=a, pair=b, raw=direct, hot=active.max((1, 2)) > 0.5, loot=np.abs(joint[:, :, :, -2:]).max((1, 2, 3)) > 0.1
    )


def study(z, s):
    t, r, d, y = z["t"], z["r"], z["d"], z["y"]
    a, b = splits(d, t, s)
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    loss = z["loss"]
    label = counts(z["count"], loss[:, :5].sum(1), loss[:, 5:].sum(1))
    event = loss.astype(int) @ (2 ** np.arange(10))
    known = FLAG[event]
    major, residual = z["add"], z["pair"]
    main = np.einsum("ij,ijk->ik", known, major)
    pair = np.einsum("ij,ijk->ik", known, residual)
    with np.load(OUT / f"willowfinvalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        pred = {k: f[k] for k in ("objective", "half", "pure")}
    law, _ = load(t, s, "joint")
    assert law.shape == (len(y), 1024)
    for k in ("direct", "count", "nopair", "links", "swap", "flat", "only", "nogear", "blend"):
        pred[k] = np.full(len(y), np.nan)
    seen = np.zeros(len(y), int)
    for fold, (trainrows, testrows) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            trainrows = trainrows & ~(z["overlap"][np.unique(ids[testrows])].max(0)[ids] > 0)
        u, v = trainrows[r], testrows[r]
        assert not np.any(u & v)
        np.testing.assert_array_equal(u, a[fold])
        np.testing.assert_array_equal(v, b[fold])
        seen += v
        pre = offset(z, trainrows, False)
        x = intercept(np.c_[design(z["source"]["objective"], u), 0.45 * design(z["raw"], u)])
        direct = fit(x[u], y[u], 300, pre[u])
        pred["direct"][v] = expit(pre[v] + x[v] @ direct)
        grid = count_grid(z["count"][v])
        size = x.shape[1]
        start = size + label.shape[1]
        for model, cols in [("count", label), ("nopair", np.c_[label, main]), ("links", np.c_[label, main, pair])]:
            w = fit(np.c_[x[u], cols[u]], y[u], 300, pre[u])
            base = (pre[v] + x[v] @ w[:size])[:, None] + (grid @ w[size:start])[:, STATE]

            def price(name, coef=None, base=base, v=v):
                addon = 0 if coef is None else coef.astype("f") @ FLAG.T
                pred[name][v] = np.einsum("ij,ij->i", law[v], expit(base + addon))

            if model == "count":
                price(model)
                continue
            mainval = major[v] @ w[start : start + main.shape[1]]
            if model == "nopair":
                price(model, mainval)
                continue
            jointval = residual[v] @ w[start + main.shape[1] :]
            total = mainval + jointval
            price("links", total)
            price("flat", mainval)
            price("only", jointval)
            peer = z["peer"][v]
            index = peer[:, :, None] * 10 + peer[:, None, :]
            price("swap", np.take_along_axis(total, index.reshape(len(peer), 100), axis=1))
            beta = w[start:].reshape(2, -1)
            price("nogear", major[v, :, :-2] @ beta[0, :-2] + residual[v, :, :-2] @ beta[1, :-2])
    assert (seen == 1).all()
    pred["blend"] = 0.5 * (pred["direct"] + pred["links"])
    for p in pred.values():
        assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    return pred, law


def main():
    assert CACHE.exists()
    z = setup()
    opportunities(z)
    frame = z["d"].iloc[z["r"]].reset_index(drop=True)
    t = z["t"]
    idx = np.arange(len(frame))
    one = first(z["r"], t["clock"], -idx)
    rows = []
    for s in ("strict", "teams", "maps", "clean"):
        p, law = study(z, s)
        print(s, {k: round(float(np.mean((v - z["y"]) ** 2)), 8) for k, v in p.items()}, flush=True)
        masks = dict(all=idx, first=one)
        if s == "strict":
            assert abs(np.mean((p["half"] - z["y"]) ** 2) - 0.1518163125) < 1e-7
            masks.update(
                hot=idx[z["hot"]],
                loot=idx[z["loot"]],
                late=idx[z["clock"] >= 90],
                fatal=idx[z["fatal"]],
                live=idx[~z["fatal"]],
            )
            for sign in (1, -1):
                h = np.argmax(sign * (p["links"] - p["count"]))
                print(
                    "example",
                    frame.iloc[h]["map"],
                    frame.iloc[h]["round"],
                    z["r"][h],
                    t["clock"][h],
                    t["j"][h],
                    t["i"][h],
                    p["links"][h],
                    p["count"][h],
                    z["y"][h],
                    np.round(law[h] @ BITS, 2),
                    z["loss"][h],
                    flush=True,
                )
        for scope, j in masks.items():
            tests = [
                (k, "links") for k in ("direct", "count", "nopair", "swap", "pure", "half", "flat", "only", "nogear")
            ]
            tests.extend([("direct", "count"), ("half", "blend")])
            evaluate(
                rows,
                s,
                "impact",
                scope,
                frame.iloc[j],
                z["y"][j],
                {k: v[j] for k, v in p.items()},
                tests,
                np.ones(len(j)),
            )
    pd.DataFrame(rows).to_csv(OUT / "piedmontitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
