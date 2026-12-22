"""Bayberry. Price a named bomb recovery under alternative casualty sets.

Primary before scoring. Compare Bay vs Aster Certain on all development
impact clocks under strict transfer. Change predictions only if no living
carrier holds C4 and a historical release exists. Base prices, including
initial injury blending, use the same fold logic as Certain. No held
probability is used during training. Recovery and survival are training
labels only. Current and earlier inputs use an estimated bomb location
based on release, not actual perception or player intent.

For each of 1024 hypothetical 2 s death masks, reweight 21 outcomes
from the held AsterPick forecast (five T players, early or late through
tick 320, with or without survival through pickup +128 or round end,
plus none). Suppress safe outcomes for casualties. Renormalize within
each death mask, preserving the full casualty distribution. This is an
approximation to dependence, not a simulation. Unsuccessful recoveries
may happen before death. Future outcomes are never used in this coupling.

Fit separate impact models of 15 s plant, end without plant given no
plant, and round win within each branch. Compare release geometry alone,
adding recovery to transitions, and Bay adding it to conditional prices
as well. Wrong rotates the estimated collector to another living T before
coupling. Independent retains incompatible safe outcomes. Still uses
the frozen no-motion collector model. Additional fixed calibration checks
shrink log odds by five percent vs the same control on Certain. An
exploratory early gate replaces 0.5 on first ticks by the probability
two draws agree on the 2 s casualty class (no casualties, tied losses,
injured team loses more, injured team loses fewer). Reverse uses its
complement. Both leave later forecasts unchanged. First
takes one earliest eligible injury per round. Intervals resample series,
not the development search or refitting process. Splits overlap.
"""

import numpy as np
import pandas as pd
from asterbank16 import BANK
from astervalue16 import (
    BITS,
    INDEX,
    OUT,
    count_grid,
    counts,
    design,
    evaluate,
    features,
    first,
    fit,
    folds,
    inputs,
    intercept,
    load,
    offset,
    roles,
    setup,
    splits,
    state_head,
    value_head,
)
from scipy.special import expit, logit


def recovery(z, b, ok):
    n = len(ok)
    t = z["t"]
    who = b["who"]
    label = np.where(who < 5, 4 * who + 2 * (b["acquire"] >= 64) + b["safe"], 20)
    assert np.all((label >= 0) & (label <= 20))
    rows = np.arange(n)[:, None]
    idx = t["order"][:, :5]
    x = t["pos"][rows, idx, 3]
    live = x[:, :, 5] > 0
    # Four collector states for each possible T.
    route, prior, _, line = b["reach"][:, 1, :5].transpose(2, 0, 1)
    near = np.exp(-route / 450)
    site = np.exp(-z["dist"][:, :, :5].min(1) / 700)
    progress = ((prior - route) / 60).clip(-1, 1)
    basis = np.stack([x[:, :, 5] / 100, x[:, :, 7] / 5000, near, site, line, progress], axis=2)
    mean = (basis * live[:, :, None]).sum(1) / live.sum(1)[:, None].clip(1)
    basis = (basis - mean[:, None]) * live[:, :, None]
    timing = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 0, 1]])
    rush = np.exp((z["clock"].clip(max=115) - 115) / 20)
    reward = np.zeros((n, 21, 11))
    reward[:, :20, :3] = np.tile(timing, (5, 1))
    reward[:, :20, 3:5] = rush[:, None, None] * reward[:, :20, 1:3]
    reward[:, :20, 5:] = basis.repeat(4, axis=1)
    reward *= 4 * ok[:, None, None]
    return label, reward


def held(z, s, key):
    with np.load(OUT / f"asterpick-{s}-{key}-local.npz") as f:
        np.testing.assert_array_equal(f["e"], z["t"]["e"])
        q = f["pred"][:, :21].astype(float).clip(0, 1)
    np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
    return q / q.sum(1)[:, None]


def logits(mask, y, v, x, shift, terms, grid, role, actual, reward, observed):
    matrix = np.c_[x[mask], terms[mask], actual[mask], observed[mask]]
    beta = fit(matrix, y[mask].astype(float), 300, shift[mask])
    k = x.shape[1]
    m = k + terms.shape[1]
    base = ((shift[v] + x[v] @ beta[:k])[:, None] + grid @ beta[k:m])[:, INDEX]
    if role is not None:
        base += (role[v] @ beta[m : m + role.shape[2]]) @ BITS.T
    return base, reward[v] @ beta[-reward.shape[2] :]


def collapse(z, v, law, chain, still, heads, grid_prices, forced, took, drawn, mask_prices=None):
    # Evaluate only nonzero joint-law states. Preserve null when no
    # feasible recovery has positive mass.
    row, mask = np.nonzero(law)
    weight = law[row, mask]
    n = len(law)
    t = z["t"]
    original = t["order"][v, :5]
    dead = BITS[mask[:, None], original[row]].astype(bool)
    swap = z["peer"][v][np.arange(n)[:, None], original] % 5
    np.testing.assert_array_equal(np.sort(swap, axis=1), np.tile(np.arange(5), (n, 1)))
    wrong = chain.copy()
    wrong[:, :20] = chain[:, :20].reshape(n, 5, 4)[np.arange(n)[:, None], swap].reshape(n, 20)
    # Values under the hypothetical state for each possible recovery.
    p, q, a, b, c = [expit(base[row, mask, None] + effect[row]) for base, effect in heads]
    fixed = forced[row, mask, None]
    p = np.where(fixed & ~drawn[row, None], 0, p)

    def blend(pa, pb, pc):
        return p * pa + (1 - p) * np.where(fixed, took[row, mask, None], q * pb + (1 - q) * pc)

    prices = blend(a, b, c)
    old = blend(*(g[row, mask, None] for g in grid_prices))
    result = {}
    for name, dist in [("bay", chain), ("still", still), ("wrong", wrong), ("independent", chain)]:
        local = dist[row]
        if name != "independent":
            local[:, 1:20:2] *= ~dead.repeat(2, axis=1)
            scale = local.sum(1)
            local[scale == 0, -1] = 1
            local /= local.sum(1)[:, None]

        def average(score, local=local):
            return np.bincount(row, weight * (local * score).sum(1), minlength=n)

        if name == "bay" and mask_prices is not None:
            mask_prices[row, mask] = (local * prices).sum(1)
        result[name] = average(prices)
        result["p_" + name] = average(p)
        if name == "bay":
            result["move"] = average(old)
            result["e_bay"] = average((1 - p) * np.where(fixed, 1, q))
    return result


def panel(z, s, data, role, trans, weight, ok, events, reward, geom, mask_prices=None):
    raw, state, plant, end = data
    t, d, r, y = z["t"], z["d"], z["r"], z["y"]
    n = len(r)
    with np.load(OUT / f"zinniavalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        bank = {k: f[k] for k in ["objective", "transit", "named"]}
    base = bank["objective"]
    bank["matched"] = base + 2 * weight * (bank["transit"] - base)
    keys = [
        "certain",
        "ground",
        "bay",
        "independent",
        "still",
        "wrong",
        "move",
        "p_certain",
        "p_ground",
        "p_bay",
        "p_wrong",
        "p_independent",
        "p_still",
        "e_bay",
        "e_certain",
    ]
    for k in keys:
        bank[k] = np.full(n, np.nan)
    law = load(t, s, "joint")[0]
    chain = held(z, s, "chain")
    still = held(z, s, "still")
    loss = z["loss"]
    terms = counts(z["count"], loss[:, :5].sum(1), loss[:, 5:].sum(1))
    orient = np.c_[terms[:, :6] * z["side"][:, None], terms[:, 6:]]
    personal = (loss[:, :, None] * role).sum(1)
    extra = (loss[:, :, None] * trans).sum(1)
    observed = reward[np.arange(n), events]
    benefit = reward * z["side"][:, None, None]
    payoff = observed * z["side"][:, None]
    a, b = splits(d, t, s)
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    dummy = np.zeros(n)
    for j, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        u, v = tr[r], te[r]
        np.testing.assert_array_equal(u, a[j])
        np.testing.assert_array_equal(v, b[j])
        prior = offset(z, tr, False)
        grid = count_grid(z["count"][v])
        alt = grid.copy()
        alt[:, :, :6] *= z["side"][v, None, None]
        gx = intercept(design(state, u))
        x = intercept(design(raw, u))
        g = (v, gx, orient, alt, trans, extra, z["peer"])
        p = state_head(u, plant, *g)[0]
        q = state_head(u & ~plant, end, *g)[0]
        masks = (plant, end, ~(plant | end))
        prices = [value_head(u & m, y, v, x, prior, terms, grid, personal)[:, INDEX] for m in masks]
        pa, pb, pc = prices
        no = q * pb + (1 - q) * pc
        initial = (law[v] * (p * pa + (1 - p) * no)).sum(1)
        np.testing.assert_allclose(initial, 2 * bank["transit"][v] - base[v], atol=1e-7)
        depleted = z["count"][v, None, :] == np.stack([np.arange(36) % 6, np.arange(36) // 6], axis=1)[None]
        forced = depleted.sum(2)[:, INDEX] == 1
        took = depleted[:, :, 1][:, INDEX]
        drawn = state[v, 1] > 0
        reject = forced & ~drawn[:, None]
        fixed = np.where(forced, took, no)
        p = np.where(reject, 0, p)
        if mask_prices is not None:
            mask_prices[v] = p * pa + (1 - p) * fixed
        value = (law[v] * (p * pa + (1 - p) * fixed)).sum(1)
        bank["certain"][v] = base[v] + weight[v] * (value - base[v])
        bank["p_certain"][v] = (law[v] * p).sum(1)
        bank["e_certain"][v] = (law[v] * (1 - p) * np.where(forced, 1, q)).sum(1)
        for key in keys:
            bank[key][v] = bank[
                "p_certain" if key.startswith("p_") else "e_certain" if key.startswith("e_") else "certain"
            ][v]
        local = ok[v]
        f = v & ok
        if not f.any():
            continue
        rich = intercept(design(np.c_[state, geom], u))
        angles = (f, rich, orient, alt[local], trans, extra, z["peer"])
        p0 = state_head(u, plant, *angles)[0]
        q0 = state_head(u & ~plant, end, *angles)[0]
        p0[reject[local]] = 0
        no0 = np.where(forced[local], took[local], q0 * pb[local] + (1 - q0) * pc[local])
        score = (law[f] * (p0 * pa[local] + (1 - p0) * no0)).sum(1)
        bank["ground"][f] = base[f] + weight[f] * (score - base[f])
        bank["p_ground"][f] = (law[f] * p0).sum(1)
        trargs = (f, rich, dummy, orient, alt[local], trans, extra, reward, observed)
        heads = [logits(u, plant, *trargs), logits(u & ~plant, end, *trargs)]
        for mask in masks:
            heads.append(logits(u & mask, y, f, x, prior, terms, grid[local], None, personal, benefit, payoff))
        subset_prices = np.zeros_like(law[f]) if mask_prices is not None else None
        out = collapse(
            z,
            f,
            law[f],
            chain[f],
            still[f],
            heads,
            [g[local] for g in prices],
            forced[local],
            took[local],
            drawn[local],
            subset_prices,
        )
        if mask_prices is not None:
            mask_prices[f] = subset_prices
        for key, value in out.items():
            bank[key][f] = value if key.startswith(("p_", "e_")) else base[f] + weight[f] * (value - base[f])
    for key in ["certain", "bay"]:
        bank[key + "95"] = expit(0.95 * logit(bank[key].clip(1e-7, 1 - 1e-7)))
    left, right = BITS[:, :5].sum(1), BITS[:, 5:].sum(1)
    category = np.select([left > right, left < right, left > 0], [1, 2, 3], default=0)
    concentration = np.square(law @ np.eye(4)[category]).sum(1).clip(0, 1)
    for key, amount in [("gate", concentration), ("reverse", 1 - concentration)]:
        bank[key] = np.where(weight == 0.5, base + 2 * amount * (bank["bay"] - base), bank["bay"])
    assert all(np.all((p >= 0) & (p <= 1)) for p in bank.values())
    return bank


def main():
    z = setup()
    with np.load(BANK) as f:
        b = dict(f)
    np.testing.assert_array_equal(b["e"], z["t"]["e"])
    np.testing.assert_array_equal(b["held"], z["carried"])
    ok = b["active"] & ~b["held"]
    age, loc, _, _ = features(z)
    events, reward = recovery(z, b, ok)
    data = inputs(z)
    role, trans = roles(z)
    r = z["r"]
    k = np.arange(len(r))
    clock = z["t"]["clock"]
    earliest = np.full(len(z["d"]), np.inf)
    np.minimum.at(earliest, r, clock)
    weight = np.where(clock > earliest[r], 1.0, 0.5)
    frame = z["d"].iloc[r].reset_index(drop=True)
    scopes = dict(all=k, first=first(r, clock, -k), free=k[ok], late=k[z["clock"] >= 90])
    rows = []
    for s in ("strict", "clean", "teams", "maps"):
        bank = panel(z, s, data, role, trans, weight, ok, events, reward, np.c_[age, loc])
        np.savez(OUT / f"bayberryvalue-{s}-local.npz", r=r, e=z["t"]["e"], ok=ok, **bank)
        for scope, ix in scopes.items():
            tests = [
                ("certain", "bay"),
                ("matched", "bay"),
                ("ground", "bay"),
                ("wrong", "bay"),
                ("bay", "bay95"),
                ("certain95", "bay95"),
            ]
            if scope in ("first", "all"):
                tests.extend([("bay", "gate"), ("reverse", "gate")])
            if scope in ("free", "all"):
                tests.extend([("certain", "ground"), ("move", "bay"), ("independent", "bay"), ("still", "bay")])
            compare = [("win", z["y"], tests)]
            if scope == "free":
                compare.extend(
                    [
                        (
                            "plant15",
                            data[2],
                            [("p_" + key, "p_bay") for key in ("certain", "ground", "still", "wrong", "independent")],
                        ),
                        ("end15", data[3], [("e_certain", "e_bay")]),
                    ]
                )
            for task, target, pairs in compare:
                evaluate(
                    rows,
                    s,
                    "impact",
                    scope,
                    frame.iloc[ix].reset_index(drop=True),
                    target[ix].astype(float),
                    {k: v[ix] for k, v in bank.items()},
                    pairs,
                    np.ones(len(ix)),
                    task=task,
                )
                for row in rows[-len(pairs) :]:
                    if scope in ("all", "free") or row["ref"] == "certain":
                        print(
                            s,
                            scope,
                            row["ref"],
                            row["model"],
                            *(round(row[k], 7) for k in ("base", "score", "gain", "low", "high", "base_ece", "ece")),
                            flush=True,
                        )
    pd.DataFrame(rows).to_csv(OUT / "bayberryvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
