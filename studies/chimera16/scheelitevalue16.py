"""Scheelite: can a teammate deny a trade before a lane opens?

Spectator development. Refit Arrival after an opposing gun death +32 ticks.
Primary: Screen vs Arrival T-win Brier, strict first eligible read per round.
At each read forecast one of five paths through three seconds or round end:
no unique first opposing gun kill, or either side taking it and its killer
surviving or falling (any cause). Ties go to no unique first. A falling
killer need not have been traded. Cover by a third teammate might prevent
a return kill, including when both primary opponents have a line of fire.

For i attacking j, estimate the strongest other opponent k threatening i.
Can an ally h of i already target that particular k? Proxy readiness from
capped straight motion and availability of a clear projected ray, angular
error, flash, ammunition, HP and equipment. No measured future trajectory.
Peak and collective pressure across each side enter a five-class ridge
forecast projected to the probability simplex. Fit a conditional logistic
price for each path using training outcomes, interacting with strength
and surviving counts. At inference, update Arrival only by the price
difference between the extended and the baseline five-class forecast.
Direct applies the same extra features to the win target instead. Also
score a stand-alone marginalization with the identical conditional prices.
All adjustments only on preplant clocks. Pressure retained postplant.

Alone ignores helper threats, Unscreened ignores their counter-coverage.
Rotate substitutes a different target for h's covering aim when possible.
Static freezes both sides. Signed changes are clipped to probability bounds.
Exploratory factorization after primary result: fit four logistic models,
for a unique first gun kill, killer side given one, and killer survival
given each side. Factor reprices all three stages. Pace, Direction and
Survival sequentially isolate their shifts relative to the baseline law.
Survival is the incremental effect after updating pace and side, Direction
after updating pace. Balance uses both of the last two increments alone.
Gate uses Static on first reads and Screen later. Reverse inverts the gate.
To isolate Direction, hold projected encounter probability fixed and
replace only the conditional killer-side model with the matching control.
Round balances all decisions in each round to weight each round once.
Conditional side scoring is restricted to observed unique gun kills only
after scoring. Slow requires the first opposing gun kill after 32 ticks retrospectively.
All exploratory panels share the same development data.
Retrospective strata are evaluation only. Comparisons overlap and bootstrap
intervals condition on fitted models. No perception or causal claims.
"""

import numpy as np
import pandas as pd
from petalitevalue16 import (
    OUT,
    RAYS,
    SPLIT,
    TIMES,
    danger,
    development,
    expit,
    features,
    fit,
    intercept,
    lanes,
    logistic,
    prepare,
    probe,
    report,
    rotate,
    saved,
    scale,
    stats,
    targets,
    update,
)


def labels(z, u):
    dead = z["dead"][u]
    source = z["killer"][u]
    fatal = np.where(source < 10, dead, 999)
    first = fatal.min(1)
    row = np.arange(len(u))
    shooter = source[row, fatal.argmin(1)]
    fallen = dead[row, shooter.clip(max=9)] <= 192
    unique = (first <= 192) & ((fatal == first[:, None]).sum(1) == 1)
    return np.where(unique, 1 + shooter // 5 + 2 * fallen, 0), first, shooter


def lanescores(z, u, data):
    x, _, live, *_ = data
    n = len(u)
    ix = np.arange(n)
    slot = np.arange(10)
    peer = rotate(live)
    valid = (live[:, :, None] & live[:, None, :]) & (slot[:, None] // 5 != slot // 5)
    with np.load(RAYS) as f:
        np.testing.assert_array_equal(f["tick"][u], z["tick"][u])
        q = f["rays"][u].astype("f")
    q[:, 1] = q[:, 1].swapaxes(1, 2).copy()
    q = q[ix[:, None], z["order"][u, ::5] // 5]
    raw = np.zeros((n, 10, 10, len(TIMES), 3), "f")
    raw[:, :5, 5:] = q[:, 0]
    raw[:, 5:, :5] = q[:, 1]
    clear, smoke, aim = raw.transpose(4, 0, 1, 2, 3)
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    near = np.exp(-dist / 850)
    gear = (x[:, :, 7] / 4200).clip(0, 1.3)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    hp = x[:, :, 5] / 100
    liveaim = (clear > 0) & (smoke == 0)
    urgency = 1 / (1 + np.asarray(TIMES) / 40)
    focus = (0.12 + 0.88 * aim) * liveaim * urgency
    power = (0.5 + 0.5 * gear) * (0.5 + 0.5 * ready)
    weak = 1.25 - 0.5 * hp

    def estimate(f):
        return (valid * power[:, :, None] * weak[:, None, :] * (0.10 * near + 0.9 * f)).clip(0, 1)

    def other(a):
        # For each aggressor i, find the strongest attacking slot excluding j.
        row = ix[:, None, None]
        first = a.argmax(2)
        b = a.copy()
        np.put_along_axis(b, first[:, :, None], -1, axis=2)
        second = b.argmax(2)
        pick = np.where(first[:, :, None] == slot, second[:, :, None], first[:, :, None])
        return a[row, slot[None, :, None], pick], pick

    def scores(a, mode):
        # Matrix rows represent the player potentially shooting.
        rival = a.swapaxes(1, 2)
        risk, k = other(rival)
        # h -> k excluding i: for each k take the max over h other than i.
        guard = other(rival)[0].swapaxes(1, 2)
        if mode == "rotate":
            k = peer[ix[:, None, None], k]
        cover = np.take_along_axis(guard, k, axis=2)
        if mode == "unscreened":
            cover = np.zeros_like(risk)
        if mode == "alone":
            risk = np.zeros_like(risk)
        effective = risk * (1 - cover)
        advantage = a / (1 + 2 * rival)
        safe = advantage / (1 + 3 * effective)

        def pool(b):
            hit = b.max(1).reshape(n, 2, 5)[:, ::-1]
            return np.c_[hit.max(2), hit.sum(2)]

        return np.c_[pool(advantage), pool(safe), pool(advantage * effective)]

    move = estimate(focus.max(3))
    static = estimate(focus[..., 0])
    return {
        key: scores(static if key == "static" else move, key)
        for key in ("screen", "static", "unscreened", "alone", "rotate")
    }


def simplex(q):
    a = np.sort(q, axis=1)[:, ::-1]
    cut = ((a.cumsum(1) - 1) / np.arange(1, 6)).max(1)
    p = (q - cut[:, None]).clip(0)
    np.testing.assert_allclose(p.sum(1), 1.0)
    return p


def effects(x, t, v, extra, stage, y, prior, count):
    # Multitarget regression with shared ridge and intercept, then path-specific logit.
    values = np.eye(5)[stage]
    target = np.c_[values, y]
    xt = x[t]
    a = xt.T @ xt + 150 * np.eye(x.shape[1])
    a[0, 0] -= 150
    beta = np.linalg.solve(a, xt.T @ target[t])
    base = x[v] @ beta
    paths = {"plain": simplex(base[:, :5])}
    gap = count[:, 0] - count[:, 1]
    context = np.c_[np.ones(len(y)), gap, count == 1, count.min(1) / 3]
    interaction = values[:, 1:, None] * context[:, None, :]
    priced = np.c_[xt, interaction[t].reshape(t.sum(), -1)]
    coef = fit(priced, y[t], 140, prior[t])
    common = prior[v] + x[v] @ coef[: x.shape[1]]
    offsets = context[v] @ coef[x.shape[1] :].reshape(4, -1).T
    price = expit(common[:, None] + np.c_[np.zeros(v.sum()), offsets])

    def marginal(p):
        return (p * price).sum(1)

    plain = marginal(paths["plain"])
    pred = {"branch": plain}
    residual = target[t] - xt @ beta
    for key, b in extra.items():
        block = scale(b, t)
        proj = np.linalg.solve(a, xt.T @ block[t])
        rem = block[t] - xt @ proj
        diff = (block[v] - x[v] @ proj) @ np.linalg.solve(rem.T @ rem + 300 * np.eye(b.shape[1]), rem.T @ residual)
        paths[key] = simplex(base[:, :5] + diff[:, :5])
        pred[key] = marginal(paths[key]) - plain
        if key == "screen":
            pred["integrated"] = marginal(paths[key])
            pred["direct"] = diff[:, 5]

    def chain(raw):
        hit = stage > 0
        is_t = stage % 2 == 1
        safe = stage <= 2

        def head(train, label):
            return logistic(raw, train, v, label.astype(float), 300, np.zeros(len(stage)))

        return head(t, hit), head(t & hit, is_t), head(t & is_t, safe), head(t & hit & ~is_t, safe)

    def combine(r, p, a, b):
        return np.c_[1 - r, r * p * a, r * (1 - p) * b, r * p * (1 - a), r * (1 - p) * (1 - b)]

    r0, p0, a0, b0 = chain(x)
    r1, p1, a1, b1 = chain(np.c_[x, scale(extra["screen"], t)])
    paths["reduced"] = combine(r0, p0, a0, b0)
    paths["factor"] = combine(r1, p1, a1, b1)
    coarse = marginal(paths["reduced"])
    pace = marginal(combine(r1, p0, a0, b0))
    side = marginal(combine(r1, p1, a0, b0))
    final = marginal(paths["factor"])
    pred.update(
        factor=final - coarse, pace=pace - coarse, direction=side - pace, survival=final - side, balance=final - pace
    )
    for mode in ("static", "rotate", "unscreened", "alone"):
        raw = np.c_[x, scale(extra[mode], t)]
        alt = logistic(raw, t & (stage > 0), v, (stage % 2 == 1).astype(float), 300, np.zeros(len(stage)))
        pred["side_" + mode] = marginal(combine(r1, alt, a0, b0)) - pace
        paths["side_" + mode] = combine(r1, alt, a0, b0)
    return pred, paths


def run(z, d, u, s, prepared, paths, plant, other, coarse, blocks, stage):
    reg, here, _, _, p, post = prepared
    r = z["r"][u]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    y = d.win.to_numpy(float)
    target = y[r]
    current = p["aim"][:, :7]
    base = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], current, current * p["first"][:, None]]
    keys = ["arrival", "branch", "direct", "integrated", "factor", "pace", "direction", "survival", "balance", *blocks]
    keys += ["side_" + k for k in blocks if k != "screen"]
    out = {k: np.full(len(r), np.nan) for k in keys}
    race = {
        k: np.full((len(r), 5), np.nan)
        for k in ["plain", "reduced", "factor", *blocks, *[j for j in keys if j.startswith("side_")]]
    }
    null = np.zeros(len(r))
    for train, test in zip(*z[s], strict=True):
        fitset, held = train[u], test[u]
        legal = np.isin(demos, np.unique(demos[r[fitset]]))
        assert not legal[r[held]].any()
        prior = update(reg, here, legal, y, 100)
        x = intercept(scale(base, fitset))
        direct = logistic(x, fitset, held, target, 300, prior)
        for a in out.values():
            a[held] = direct
        t = fitset & ~post
        v = held & ~post
        yes = t & plant
        no = t & ~plant
        raw = intercept(scale(np.c_[base, paths[:, 0], paths[:, 1]], t))
        alternate = logistic(raw, yes, v, other, 100, null)
        gap = paths[:, 0] - paths[:, 1]
        gap = (gap / gap[yes].std(0).clip(0.05)).clip(-5, 5)
        priced = np.c_[raw[yes], gap[yes] * (1.0 - 2.0 * other[yes, None])]
        beta = fit(priced, target[yes], 300, prior[yes])
        a = prior[v] + raw[v] @ beta[: raw.shape[1]]
        b = gap[v] @ beta[raw.shape[1] :]
        converted = expit(a + b) * (1 - alternate) + expit(a - b) * alternate
        x = intercept(scale(base, t))
        nb = logistic(x, no, v, target, 300, prior)
        q = np.c_[x, scale(coarse, t)]
        prob = logistic(q, t, v, plant, 125, null)
        arrival = prob * converted + (1 - prob) * nb
        out["arrival"][v] = arrival
        shift, law = effects(q, t, v, blocks, stage, target, prior, p["count"])
        for key, b in shift.items():
            out[key][v] = b if key in ("integrated", "branch") else (arrival + b).clip(0, 1)
        for key, b in law.items():
            race[key][v] = b
    out["gate"] = np.where(p["first"], out["static"], out["screen"])
    out["reverse"] = np.where(p["first"], out["screen"], out["static"])
    assert np.isfinite(list(out.values())).all()
    return out, race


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
    blocks = lanescores(z, u, data)
    stage, lag, shooter = labels(z, u)
    truth = np.eye(5)[stage]
    groups = dict(
        first=first,
        all=np.ones(len(u), bool),
        later=~first,
        clear32=first & (z["dead"][u].min(1) > 32),
        nine=first & (prepared[4]["count"].sum(1) == 9),
    )
    rows = []
    print("first preplant counts", truth[first & ~post].sum(0), flush=True)
    for s in SPLIT:
        p, law = run(z, d, u, s, prepared, paths, plant, other, coarse, blocks, stage)
        print(s, {k: round(float(((b[first] - y[first]) ** 2).mean()), 7) for k, b in p.items()}, flush=True)
        for tag, sel in groups.items():
            if s != "strict" and tag not in ("first", "all"):
                continue
            for ref in ("arrival", "static", "unscreened", "alone", "rotate", "direct", "integrated"):
                report(rows, s, tag, sel, "screen", ref, p, y, fr)
            for key, ref in (("integrated", "branch"), ("integrated", "arrival"), ("direct", "arrival")):
                report(rows, s, tag, sel, key, ref, p, y, fr)
            for key in ("static", "gate", "reverse", "factor", "pace", "direction", "survival", "balance"):
                report(rows, s, tag, sel, key, "arrival", p, y, fr)
            if tag in ("first", "all"):
                k = sel & ~post
                cond = k & (stage > 0)
                who = {key: b[:, [1, 3]].sum(1) / (1 - b[:, 0]).clip(1e-10) for key, b in law.items()}
                for alt in ["side_static", "side_rotate", "side_unscreened", "side_alone"]:
                    report(rows, s, tag, sel, "direction", alt, p, y, fr)
                    if s == "strict":
                        report(rows, s, "given_" + tag, cond, "factor", alt, who, (stage % 2).astype(float), fr)
                report(rows, s, "given_" + tag, cond, "factor", "reduced", who, (stage % 2).astype(float), fr)
                if s == "strict":
                    report(
                        rows,
                        s,
                        "slow_" + tag,
                        cond & (lag > 32),
                        "factor",
                        "reduced",
                        who,
                        (stage % 2).astype(float),
                        fr,
                    )
                for ref in ("reduced", "screen"):
                    l1 = ((law["factor"][k] - truth[k]) ** 2).sum(1)
                    l0 = ((law[ref][k] - truth[k]) ** 2).sum(1)
                    rows.append(
                        dict(
                            scope="path_" + tag,
                            n=k.sum(),
                            split=s,
                            model="factor",
                            ref=ref,
                            score=l1.mean(),
                            base=l0.mean(),
                            gain=(l0 - l1).mean(),
                            **stats(fr[k], l0 - l1),
                        )
                    )
                for ref in ("plain", "static", "unscreened", "alone", "rotate"):
                    l1 = ((law["screen"][k] - truth[k]) ** 2).sum(1)
                    l0 = ((law[ref][k] - truth[k]) ** 2).sum(1)
                    rows.append(
                        dict(
                            scope="path_" + tag,
                            n=k.sum(),
                            split=s,
                            model="screen",
                            ref=ref,
                            score=l1.mean(),
                            base=l0.mean(),
                            gain=(l0 - l1).mean(),
                            **stats(fr[k], l0 - l1),
                        )
                    )
                    if s == "strict" or ref == "plain":
                        for j, task in [([1, 3], "lead_T"), ([1, 2], "survive"), ([3, 4], "fall"), ([0], "none")]:
                            fc = {key: a[:, j].sum(1) for key, a in law.items()}
                            report(rows, s, task + "_" + tag, k, "screen", ref, fc, truth[:, j].sum(1), fr)
        for name, ref in [
            ("direction", "arrival"),
            ("balance", "arrival"),
            ("gate", "arrival"),
            ("direction", "side_rotate"),
            ("direction", "side_alone"),
            ("direction", "side_static"),
        ]:
            scores = (
                pd.DataFrame(
                    dict(index=z["r"][u], series=fr.series.to_numpy(), score=(y - p[name]) ** 2, base=(y - p[ref]) ** 2)
                )
                .groupby("index")
                .agg(dict(series="first", score="mean", base="mean"))
            )
            delta = (scores.base - scores.score).to_numpy()
            rows.append(
                dict(
                    split=s,
                    model=name,
                    ref=ref,
                    scope="round",
                    n=len(delta),
                    score=scores.score.mean(),
                    base=scores.base.mean(),
                    gain=delta.mean(),
                    **stats(scores, delta),
                )
            )
        if s == "strict":
            assert abs(((y[first] - p["arrival"][first]) ** 2).mean() - 0.179949922) < 1e-8
            for sign in (1, -1):
                i = np.argmax(np.where(first & ~post & (lag > 32), sign * (p["direction"] - p["arrival"]), -1))
                print(
                    fr.iloc[i][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[i]],
                    lag[i],
                    shooter[i],
                    stage[i],
                    y[i],
                    {
                        j: round(float(p[j][i]), 4)
                        for j in ["arrival", "screen", "direction", "side_static", "side_rotate"]
                    },
                    np.round(law["reduced"][i], 3),
                    np.round(law["factor"][i], 3),
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "scheelitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
