"""Diaspore. Do recent gun classes change conversion after the first contact?

Rebuild Lazulite Net Mix and Chrysoberyl Sequence on development only.
Primary: Arms vs Sequence on the later decisions, each round equally
weighted. For every possible next gun killer and victim, compare odds the
killer's side sustains a five-second net casualty advantage given that pair.
The clock starts at the read and ends after five seconds or at earlier
round end. Second and unrelated losses, including other causes, count.
No unique first opposing gun kill means no change to the existing odds.

Camellia reports the active gun and helmet at the previous kill, half a
second before the read. Not a current inventory. Unknown includes non-guns.
Use live slots at the read, current HP, armor, clip, reload, flash and
scope. A loaded clip does not rule out switching or a firing cooldown.
Earlier uses class a further 16 ticks back. Swap cycles weapon and helmet
records among living teammates, keeping HP, equipment value and current
exposure attached to the actual player. Roster drops identity assignments.
Role removes current readiness and HP interactions from the weapon block.
All forecasts use spectator information. No claim about perception or cause.

Fit the baseline cash and readiness model and expanded models only on
observed training first pairs. Score held conditional odds separately.
T_gain and CT_gain evaluate the unconditional joint event of that side
getting the unique gun opener and a net gain on all preplant reads.
Price retention via a training logistic with material context assuming
the hypothetical killer wins the next engagement. At inference average
the change in conversion odds times the conditional win spread over all
held Cassiterite Chain first-pair probabilities. No held score enters any
fit. Apply the update only before plant. Also repeat on Lazulite, reverse
the extra update, and compare with a direct conditional win fit. Intervals
resample whole series at fixed forecasts. Development splits overlap.
"""

import numpy as np
import pandas as pd
from benitoiterays16 import RAYS, TIMES
from chrysoberylvalue16 import (
    OUT,
    SPLIT,
    danger,
    development,
    expit,
    features,
    fit,
    intercept,
    labels,
    lanes,
    lanescores,
    load,
    prepare,
    probe,
    report,
    rounds,
    run,
    saved,
    stages,
    targets,
)
from gapfresh16 import rotate


def guns(z, u, old, live):
    parts = []
    for k in range(4):
        with np.load(OUT / f"camelliacue-{k}-local.npz") as f:
            parts.append({name: f[name] for name in ("kills", "weapon", "helmet", "x")})
    table = {name: np.concatenate([b[name] for b in parts]) for name in parts[0]}
    lookup = {tuple(a): i for i, a in enumerate(table["kills"])}
    rows = np.array(
        [lookup[k] for k in zip(z["r"][u], z["tick"][u] - 32, z["initiator"][u], z["fallen"][u], strict=True)]
    )
    np.testing.assert_allclose(table["x"][rows, 1][live], old[live], atol=1e-4)
    gun = table["weapon"][rows]
    helmet = table["helmet"][rows]
    print("living gun class coverage", live.sum(), ((gun[:, 1] != "") & live).sum(), flush=True)
    return gun, helmet


def indicators(name, helmet):
    awp = name == "awp"
    ak = name == "ak47"
    colt = np.isin(name, ["m4a1", "m4a1_silencer"])
    rifle = np.isin(name, ["aug", "famas", "galilar", "sg556", "ssg08", "scar20", "g3sg1"])
    sniper = np.isin(name, ["awp", "ssg08", "scar20", "g3sg1"])
    pistol = np.isin(
        name, ["deagle", "revolver", "usp_silencer", "glock", "hkp2000", "p250", "elite", "fiveseven", "tec9", "cz75a"]
    )
    smg = np.isin(name, ["mp5sd", "mp7", "mp9", "mac10", "p90", "ump45", "bizon"])
    return np.stack([awp, ak, colt, rifle, pistol, name == "deagle", smg, sniper, name == "", helmet], 2).astype(float)


def design(z, u, g, data, post):
    obs, previous, alive, *_ = data
    order = ~post
    x = obs[order]
    live = alive[order]
    us = u[order]
    np.testing.assert_array_equal(live, g["live"])
    gun, helm = guns(z, us, previous[order], live)
    n = len(x)
    a, id = np.where(g["possible"])
    i = id // 5
    j = id % 5 + (i < 5) * 5
    assert live[a, i].all() and live[a, j].all()
    real = (g["a"][a] == i) & (g["v"][a] == j)
    assert real.sum() == (g["a"] < 10).sum()
    slots = np.arange(10)
    team = slots // 5 == i[:, None] // 5
    own = live[a] & team & (slots != i[:, None])
    other = live[a] & ~team & (slots != j[:, None])
    count = live.reshape(n, 2, 5).sum(2)
    row = np.arange(n)
    with np.load(RAYS) as f:
        np.testing.assert_array_equal(f["tick"][us], z["tick"][us])
        q = f["rays"][us].astype("f")
    q[:, 1] = q[:, 1].swapaxes(1, 2).copy()
    q = q[row[:, None], z["order"][us, ::5] // 5]
    threat = np.zeros((n, 10, 10), "f")
    line = q[..., 0] * (1 - q[..., 1]) * (0.12 + 0.88 * q[..., 2]) / (1 + np.asarray(TIMES) / 64)
    threat[:, :5, 5:] = line[:, 0].max(-1)
    threat[:, 5:, :5] = line[:, 1].max(-1)
    dist = np.linalg.norm(x[:, :, :3][:, :, None] - x[:, None, :, :3], axis=-1)
    near = np.exp(-dist / 650)
    offer = threat[a, :, i] + 0.12 * near[a, :, i]
    counter = threat[a, i, :] + 0.12 * near[a, i, :]
    hp = x[:, :, 5] / 100
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    basic = np.stack(
        [
            hp,
            x[:, :, 6] / 100,
            x[:, :, 7] / 4500,
            ready,
            (hp <= 0.3),
            x[:, :, 10],
            x[:, :, 14] > 0,
            (x[:, :, 8] <= 4),
            x[:, :, 9],
            np.minimum(x[:, :, 8], 30) / 30,
        ],
        2,
    )

    def pool(fields):
        total = (fields * live[:, :, None]).reshape(n, 2, 5, -1).sum(2)
        return np.c_[total[a, i // 5], total[a, j // 5]]

    def local(power):
        return np.c_[
            (power[a] * other * offer).max(1),
            (power[a] * other * offer).sum(1),
            (power[a] * own * support).max(1),
            power[a, i] * (counter * other).max(1),
        ]

    support = (threat[a, :, :] * other[:, None, :]).max(-1) * own
    back = (threat[a, :, :] * own[:, None, :]).max(-1) * other
    state = np.c_[
        i < 5,
        count[a, i // 5],
        count[a, j // 5],
        pool(basic),
        basic[a, i],
        basic[a, j],
        near[a, i, j],
        threat[a, i, j],
        threat[a, j, i],
        (offer * other).max(1),
        (counter * other).max(1),
        support.max(1),
        back.max(1),
        local(x[:, :, 7] / 4500 * ready),
        local(hp),
        z["time"][us[a]] / 100,
    ]

    def block(k, swap=False):
        guns = indicators(gun[:, k], helm[:, k])
        if swap:
            guns = guns[row[:, None], rotate(live)]
        long = guns[:, :, :4].sum(2)
        snipe = guns[:, :, 0]
        high = guns[:, :, 0:2].sum(2)
        roster = pool(guns)
        role = np.c_[roster, guns[a, i], guns[a, j], local(long), local(snipe)]
        strength = (0.2 + 0.8 * ready) * (0.6 + 0.4 * hp) * long
        cost = 1 - 0.6 * near[a, i, :]
        return dict(
            roster=roster,
            role=role,
            full=np.c_[
                role,
                pool(np.stack([strength, high * ready, snipe * ready], 2)),
                local(strength),
                strength[a, i],
                (other * offer * strength[a] * cost).max(1),
                (support * strength[a]).max(1),
                (other * offer * high[a] * ready[a] * (hp[a, i, None] <= 0.9)).max(1),
            ],
        )

    b = block(1)
    return (
        a,
        id,
        i,
        real,
        state,
        dict(arms=b["full"], earlier=block(0)["full"], swap=block(1, True)["full"], roster=b["roster"], role=b["role"]),
    )


def price(z, u, g, s, post, inputs, y, p, fr, rows, first):
    a, _, i, real, state, blocks = inputs
    mass = load(f"cassiteritenext-{s}-chain", u[~post])["pred"][:, 0].astype(float) / 65535
    sub = np.flatnonzero(real)
    r = np.flatnonzero(~post)[a]
    mass /= np.bincount(r, weights=mass)[r].clip(1)
    sign = np.where(i < 5, 1.0, -1.0)
    kept = (g["gap"][a[sub]] * sign[sub] > 0).astype(float)
    delta = {k: np.zeros(len(y)) for k in (*blocks, "direct_arms")}
    cond = {k: np.full(len(sub), np.nan) for k in ("base", *blocks)}
    joint = {k: np.full(len(a), np.nan) for k in cond}
    for tr, te in zip(*z[s], strict=True):
        train = tr[u[r[sub]]]
        test = te[u[r[sub]]]
        t = sub[train]
        v = np.flatnonzero(te[u[r]])
        assert np.array_equal(v[real[v]], sub[test])

        def mats(x, t=t, v=v):
            l = x[t]
            mu = l.mean(0)
            sd = l.std(0).clip(0.05)
            return ((l - mu) / sd).clip(-5, 5), ((x[v] - mu) / sd).clip(-5, 5)

        a0, b0 = map(intercept, mats(state))
        coef = fit(np.c_[a0, kept[train] * sign[t]], y[r[t]], 140)
        raw = b0 @ coef[:-1]
        spread = expit(raw + coef[-1] * sign[v]) - expit(raw)
        q0 = expit(b0 @ fit(a0, kept[train], 250))
        joint["base"][v] = q0
        cond["base"][test] = q0[real[v]]

        def update(k, change, v=v):
            delta[k] += np.bincount(r[v], weights=mass[v] * change, minlength=len(y))

        for k, x in blocks.items():
            b, c = mats(x)
            l, m = np.c_[a0, b], np.c_[b0, c]
            q = expit(m @ fit(l, kept[train], 250))
            joint[k][v] = q
            cond[k][test] = q[real[v]]
            update(k, (q - q0) * spread)
            if k == "arms":
                update("direct_arms", expit(m @ fit(l, y[r[t]], 250)) - expit(b0 @ fit(a0, y[r[t]], 250)))
    for name, side in [("T_gain", 1), ("CT_gain", -1)]:
        out = {k: np.bincount(r, weights=mass * q * (sign == side), minlength=len(y)) for k, q in joint.items()}
        target = np.zeros(len(y))
        target[r[sub]] = kept * (sign[sub] == side)
        for key in blocks:
            report(rows, s, name, ~post, key, "base", out, target, fr)
    idx = r[sub]
    for tag, k in dict(
        all=np.ones(len(idx), bool), first=first[idx], later=~first[idx], slow=g["lag"][a[sub]] >= 64
    ).items():
        for key in blocks:
            report(rows, s, "kept_" + tag, k, key, "base", cond, kept, fr.iloc[idx])
    for k, v in delta.items():
        p[k] = (p["sequence"] + v).clip(0, 1)
    p["reverse"] = (p["sequence"] - delta["arms"]).clip(0, 1)
    p["laz_arms"] = (p["net_mix"] + delta["arms"]).clip(0, 1)
    if s == "strict":
        j = np.argmax(abs(delta["arms"]) * (~first))
        print(
            fr.iloc[j][["series", "demo", "round"]].to_dict(),
            z["tick"][u[j]],
            p["sequence"][j],
            p["arms"][j],
            y[j],
            flush=True,
        )
    print(s, "retained", kept.mean(), {k: np.mean((v - kept) ** 2) for k, v in cond.items()}, flush=True)


def main():
    z = saved()
    d, h = development()[:2]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    assert len(u) == 9020
    prepared = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)
    first = prepared[4]["first"]
    post = prepared[-1]
    data = probe(z, u, post)
    paths = lanes(data, features(data))["live"]
    plant, other, _ = targets(z, u, data, post, d)
    coarse = danger(z, u, data)["coarse"]
    cover = lanescores(z, u, data)["screen"]
    stage, _, _ = labels(z, u)
    r = z["r"][u]
    g = load("lazulitebank-labels", u[~post])
    np.testing.assert_array_equal(g["win_t"], y[~post])
    b = load("cassiteriteflow-events", u[~post])
    truth = np.zeros((len(u), 2, 6))
    truth[~post] = stages(np.concatenate([g["y"][..., :1], b["y"]], axis=2).astype(float))
    assert truth.min() == 0 and truth.max() == 1
    np.testing.assert_array_equal(truth[~post].sum((1, 2)), g["a"] < 10)
    np.testing.assert_array_equal(truth[~post, :, 1].sum(1), (g["a"] == b["who"]) & (g["a"] < 10))
    np.testing.assert_array_equal(truth[~post, 0].sum(1), g["a"] < 5)
    np.testing.assert_array_equal(
        truth[~post, :, 3].sum(1), (b["gone"] == g["a"]) & (b["who"] < 10) & (b["who"] == g["reply"])
    )
    print("counts", truth.sum((0, 1)), flush=True)
    rows = []
    inputs = design(z, u, g, data, post)
    for s in SPLIT:
        p, ref, law = run(z, d, u, s, prepared, paths, plant, other, coarse, cover, stage, g, truth)
        if s == "strict":
            assert abs(((p["net_mix"][first] - y[first]) ** 2).mean() - 0.179584932) < 1e-8
        price(z, u, g, s, post, inputs, y, p, fr, rows, first)
        for tag, k in dict(first=first, later=~first, all=np.ones(len(y), bool)).items():
            for key, base in [
                ("laz_arms", "net_mix"),
                ("arms", "direct_arms"),
                ("arms", "swap"),
                ("arms", "role"),
                ("arms", "roster"),
                ("arms", "earlier"),
                *((key, "sequence") for key in ("arms", "earlier", "role", "swap", "roster", "reverse", "direct_arms")),
            ]:
                report(rows, s, tag, k, key, base, p, y, fr)
                if tag != "first":
                    rounds(rows, s, k, tag + "_round", p, key, base, y, fr, r)
            if tag == "later":
                print(s, rows[-14], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "diasporevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
