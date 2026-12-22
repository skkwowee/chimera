"""Zinnia. Does losing a particular player's site access matter at impact?

Fixed primary before scoring is injured-side round Brier for Named vs
Yarrowbay Branch on strict development impacts. Named keeps Branch's
equal Objective blend, impact covariates, casualty counts, 15 s plant,
no-plant end and unresolved state heads, and state-specific win models.
It adds prices for WHO falls in the first 128 ticks to every head.
Average over all 1024 loss sets under the same held joint forecast.
The overlapping time intervals describe a distribution, not a causal
sequence. The logit models use observed future states and deaths only on
outer training episodes. Held predictions never enter the fits.

Center attributes within each surviving team so equal-value players
have zero effect given counts. Use HP, gear, carrier, kit, wounded player,
shooter, and current route access to the likely site and to contested
areas at both sites. The latter two are radar proxies. No player intent,
actual perception, causal influence or dropped-bomb position is inferred.
At inference Wrong cycles the prices across living teammates, Sitewrong
cycles only C4, kit and access, and Center ignores centered contrasts.
Accesswrong rotates only site access, Stockwrong only carrier and kit,
Loadwrong only HP and equipment, Focalwrong only shooter and victim.
These preserve each joint casualty distribution and all model weights.
Transit suppresses player effects only in win heads, Pay only in the
transition heads. Direct uses a single win model conditional on named
losses, for comparison with Count. Plant and end are unconditional,
mutually exclusive events within 15 seconds with planting taking priority.

Additional exploratory checks after primary scoring include blend weights
75 and 100 percent instead of 50, and Urgency. The latter adds fixed
15-second horizon and equipment interactions, roster depletion indicators
under each hypothetical count and side-specific loss totals to both
transition logits. Impact features and hypothetical losses only. End
timing is not imposed by hard rules in case of unusual round lengths.

First is earliest eligible per round. Late is at least 90 s after freeze.
Repeated development impacts have equal mass. Clean additionally removes
all demos sharing a player. Series intervals are paired, without refitting,
on overlapping development panels. No independent confirmation.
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
from yarrowbayvalue16 import inputs

INDEX = (LEFT + 6 * RIGHT).astype(int)


def roles(z):
    t = z["t"]
    n = len(z["r"])
    row = np.arange(n)
    live = t["live"]
    order = t["order"]
    with np.load(CACHE) as f:
        hand = f["fields"][row[:, None], order, 0] & live
    assert np.all((order < 5) | ~hand)
    route = z["dist"].transpose(0, 2, 1)[row[:, None], order]
    reach = np.exp(-route / 600) * live[:, :, None]
    hp = t["pos"][:, :, 3, 5] / 100
    ability = reach * hp[:, :, None]
    focus = (route * hand[:, :, None]).sum(1).argmin(1)
    strength = ability.reshape(n, 2, 5, 2).sum(2)
    support = np.repeat(strength, 5, axis=1) - ability
    opposition = np.repeat(strength[:, ::-1], 5, axis=1)
    unique = ability * np.exp(-2 * support.clip(0))
    contested = expit(3 * (support + ability - opposition)) - expit(3 * (support - opposition))
    selected = reach[row, :, focus] * hand.any(1)[:, None]
    site = np.stack(
        [selected, selected * hp, unique.max(2), contested.max(2), (opposition * unique).sum(2), reach.max(2)], axis=2
    )
    mean = site.reshape(n, 2, 5, -1).sum(2) / z["count"][:, :, None].clip(1)
    centered = (site - np.repeat(mean, 5, axis=1)) * live[:, :, None]
    signs = np.repeat([-1.0, 1.0], 5)
    role = np.concatenate([z["unit"], 3 * centered * signs[None, :, None]], axis=2)
    np.testing.assert_allclose(role.reshape(n, 2, 5, -1).sum(2), 0, atol=1e-5)
    assert np.all(role[~live] == 0)
    # T side and CT side receive separate transition terms since the end
    # of a round need not favor the side with the earlier casualty.
    transition = np.concatenate([role * (order < 5)[:, :, None], role * (order >= 5)[:, :, None]], axis=2)
    transition *= z["side"][:, None, None]
    return role, transition


def price_head(w, v, x, y, prior, terms, grid, role, personal, peer, one=False):
    matrix = np.c_[x[w], terms[w], personal[w]]
    beta = fit(matrix, y[w].astype(float), 300, prior[w])
    m = x.shape[1]
    k = m + terms.shape[1]
    base = (prior[v] + x[v] @ beta[:m])[:, None] + grid @ beta[m:k]
    base = base[:, INDEX]
    duty = role[v] * beta[k:]
    if one:
        return expit(base + duty.sum(2) @ BITS.T)
    objective = np.isin(np.arange(role.shape[2]) % 12, [2, 3, 6, 7, 8, 9, 10, 11])
    assert role.shape[2] in (12, 24)
    slot = duty.sum(2)
    access = duty[:, :, objective].sum(2)
    ii = np.arange(len(slot))[:, None]
    swapped = slot[ii, peer[v]]
    swapped_site = slot - access + access[ii, peer[v]]
    out = [expit(base + val @ BITS.T) for val in (slot, swapped, swapped_site)]
    out.append(expit(base))
    for group in [range(6, 12), [2, 3], [0, 1], [4, 5]]:
        val = duty[:, :, np.isin(np.arange(role.shape[2]) % 12, group)].sum(2)
        out.append(expit(base + (slot - val + val[ii, peer[v]]) @ BITS.T))
    return out


def depletion(sizes, losses, side):
    # Both [N,1,2] and [N,36,2] scenarios, in injured-team order.
    remain = sizes[:, None, :] - losses
    stats = np.stack([np.broadcast_to(losses, remain.shape), remain == 0, remain == 1], axis=-1)
    stats = np.where(side[:, None, None, None] > 0, stats, stats[:, :, ::-1, :])
    return 3 * stats.reshape(*stats.shape[:2], -1)


def panel(z, s, pressure, state, plant, end, role, transition):
    d, r, t, y = z["d"], z["r"], z["t"], z["y"]
    n = len(r)
    with np.load(OUT / f"yarrowbayvalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        np.testing.assert_array_equal(f["r"], r)
        bank = {key: f[key] for key in ("objective", "half", "count", "branch", "plant", "end")}
    keys = ("named", "wrong", "sitewrong", "center", "accesswrong", "stockwrong", "loadwrong", "focalwrong")
    for name in [
        *keys,
        "urgent",
        "p_urgent",
        "e_urgent",
        "transit",
        "pay",
        "direct",
        "directwrong",
        *["p_" + k for k in keys],
        *["e_" + k for k in keys],
    ]:
        bank[name] = np.full(n, np.nan)
    law = load(t, s, "joint")[0]
    loss = z["loss"]
    terms = counts(z["count"], loss[:, :5].sum(1), loss[:, 5:].sum(1))
    orient = np.c_[terms[:, :6] * z["side"][:, None], terms[:, 6:]]
    named = (loss[:, :, None] * role).sum(1)
    tnamed = (loss[:, :, None] * transition).sum(1)
    limits = np.arange(36)
    hypothetical = np.stack([limits % 6, limits // 6], axis=1)[None]
    known = loss.reshape(n, 2, 5).sum(2)[:, None]
    training = np.c_[orient, depletion(z["count"], known, z["side"])[:, 0]]
    # Initial state columns 0:4 are held C4, drawn, in zone, both.
    remaining = 115 - z["clock"]
    urgency = expit(15 - remaining)
    richer = np.c_[
        state,
        urgency,
        remaining <= 15,
        urgency[:, None] * state[:, :4],
        state[:, 0, None] * state[:, 8:12],
        (remaining <= 4),
    ]
    a, b = splits(d, t, s)
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    hits = np.zeros(n)
    for j, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        u, v = tr[r], te[r]
        np.testing.assert_array_equal(u, a[j])
        np.testing.assert_array_equal(v, b[j])
        hits[v] += 1
        prior = offset(z, tr, False)
        grid = count_grid(z["count"][v])
        tgrid = grid.copy()
        tgrid[:, :, :6] *= z["side"][v, None, None]
        x = intercept(design(pressure, u))
        g = intercept(design(state, u))
        value = (v, x, y, prior, terms, grid, role, named, z["peer"])
        trans = (np.zeros(n), orient, tgrid, transition, tnamed, z["peer"])
        p = price_head(u, v, g, plant, *trans)
        hazard = price_head(u & ~plant, v, g, end, *trans)
        q = [(1 - pp) * h for pp, h in zip(p, hazard, strict=True)]
        win = [price_head(u & mask, *value) for mask in [plant, end, ~(plant | end)]]
        direct = price_head(u, *value)[:2]
        richer_grid = np.concatenate([tgrid, depletion(z["count"][v], hypothetical, z["side"][v])], axis=2)
        utrans = (np.zeros(n), training, richer_grid, transition, tnamed, z["peer"])
        gx = intercept(design(richer, u))
        pu = price_head(u, v, gx, plant, *utrans, one=True)
        qu = (1 - pu) * price_head(u & ~plant, v, gx, end, *utrans, one=True)
        weight = law[v]
        base = bank["objective"][v]
        bank["p_urgent"][v] = (pu * weight).sum(1)
        bank["e_urgent"][v] = (qu * weight).sum(1)
        bank["urgent"][v] = 0.5 * (
            base + ((pu * win[0][0] + qu * win[1][0] + (1 - pu - qu) * win[2][0]) * weight).sum(1)
        )
        for i, key in enumerate(keys):
            bank["p_" + key][v] = (p[i] * weight).sum(1)
            bank["e_" + key][v] = (q[i] * weight).sum(1)
        for key, i, k in [(key, l, l) for l, key in enumerate(keys)] + [("transit", 0, 3), ("pay", 3, 0)]:
            expected = win[2][k] + p[i] * (win[0][k] - win[2][k]) + q[i] * (win[1][k] - win[2][k])
            bank[key][v] = 0.5 * (base + (expected * weight).sum(1))
        for key, prob in zip(["direct", "directwrong"], direct[:2], strict=True):
            bank[key][v] = 0.5 * (base + (prob * weight).sum(1))
    np.testing.assert_array_equal(hits, 1)
    for key in ("branch", "named"):
        for pct in (75, 100):
            bank[key + str(pct)] = bank["objective"] + (pct / 50) * (bank[key] - bank["objective"])
    assert all(np.all((p >= 0) & (p <= 1)) for p in bank.values())
    return bank


def main():
    z = setup()
    data = inputs(z)
    role, transition = roles(z)
    frame = z["d"].iloc[z["r"]].reset_index(drop=True)
    rows = []
    k = np.arange(len(frame))
    scopes = dict(all=k, first=first(z["r"], z["t"]["clock"], -k), late=k[z["clock"] >= 90])
    for s in ["strict", "clean", "teams", "maps"]:
        bank = panel(z, s, *data, role, transition)
        np.savez(OUT / f"zinniavalue-{s}-local.npz", r=z["r"], e=z["t"]["e"], **bank)
        for key, idx in scopes.items():
            tests = [("branch", "named"), ("wrong", "named"), ("sitewrong", "named"), ("count", "direct")]
            tests.extend(
                [
                    ("branch", "transit"),
                    ("named", "urgent"),
                    ("named", "named75"),
                    ("named", "named100"),
                    ("branch75", "named75"),
                    ("branch100", "named100"),
                ]
            )
            compare = ["", "wrong"]
            if key == "all":
                tests.extend(
                    [
                        ("center", "named"),
                        ("transit", "named"),
                        ("pay", "named"),
                        ("directwrong", "direct"),
                        ("direct", "named"),
                    ]
                )
                groups = ["accesswrong", "stockwrong", "loadwrong", "focalwrong"]
                compare.extend(["sitewrong", "center", *groups])
                tests.extend([(group, "named") for group in groups])
            for task, target, checks in [
                ("win", z["y"], tests),
                (
                    "plant15",
                    data[2],
                    [("p_" + k if k else "plant", "p_named") for k in compare] + [("p_named", "p_urgent")],
                ),
                (
                    "end15",
                    data[3],
                    [("e_" + k if k else "end", "e_named") for k in compare] + [("e_named", "e_urgent")],
                ),
            ]:
                evaluate(
                    rows,
                    s,
                    "impact",
                    key,
                    frame.iloc[idx].reset_index(drop=True),
                    target[idx].astype(float),
                    {k: v[idx] for k, v in bank.items()},
                    checks,
                    np.ones(len(idx)),
                    task=task,
                )
                for row in rows[-len(checks) :]:
                    if key == "all" or row["ref"] == "branch":
                        print(
                            s,
                            key,
                            row["ref"],
                            row["model"],
                            *(round(row[a], 7) for a in ("base", "score", "gain", "low", "high", "base_ece", "ece")),
                            flush=True,
                        )
    pd.DataFrame(rows).to_csv(OUT / "zinniavalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
