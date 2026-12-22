"""Apatite. Whose side keeps the next gun kill after the quiet-pair read?

Reproduce Scheelite Direction and Arrival on development. Primary test:
Split vs Direction, T-win Brier with each round of later decisions given
equal weight. First is the earliest eligible decision, not necessarily
the first kill. Retain the same already-planted prediction. Additional
panels use equal clock weights and overlap across folds and comparisons.

Forecast incidence of a unique opposing gun kill in three seconds and
whether the killer remains alive at the horizon (earlier round end counts
as survival). A subsequent death need not be a trade, and survival is a
stricter criterion than no exact return kill. Refit Direction exactly, then
reverse the chain order. Given the encounter and killer survival, update
the probability of which side got the kill. Marginalize with predicted
encounter and survival probabilities and logistic win prices trained on
realized branches in the training fold only. Add the CHANGE due to richer
geometry to Arrival. Split updates both survival strata, Keep updates
only surviving killers. Minimal keeps Scheelite optics in the new order.

Additional lane features separate single and overlapping aimed threats
to each victim in the same projected frame. Discount pressure where an
attacker also faces a return threat from a third player, including readiness.
Current retains only the first frame of the added features. Desync peaks
independently over time. Mismatch uses an alternate living target when
assigning support. Extra changes the original order with the new features.
Projections assume current orientation and utility, capped velocity and
static geometry. They imply neither player awareness nor causation.
All clocks spectator only. Conditional panels for unique encounters
and actual survivor stratum score held predictions only after the fit.
Secondary after primary: replace the personal outcome with the whole
team's net casualty differential through three seconds. Net prices the
side losing fewer players when the counts differ. Durable restricts this
to cases where the first opposing gun killer's side also retains a lead
in net losses. Prices interact with the count at the read. Ties,
non-firearm deaths and later deaths are included in the net counts.
Policy uses Direction at the first read and Split on later decisions.
Unreturned scoring uses unique first gun kills with no observed opposing
gun trade by +192 and within 96 ticks after the kill. Require a distinct
teammate of the victim surviving the return tick. Later kills have less
time for a return. Full96 restricts to kills through +96 and at least
one second of observed time before the horizon or an earlier round end.
Early round end is terminal. Slow requires a first kill after 32 ticks.
These are retrospective scoring subsets, never inputs to any forecast.
All specifications are exploratory. Whole-series intervals condition
on these development fits.
"""

import numpy as np
import pandas as pd
from scheelitevalue16 import (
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
    labels,
    lanes,
    lanescores,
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


def overlap(z, u, data):
    x, _, live, *_ = data
    n = len(u)
    ix = np.arange(n)
    peer = rotate(live)
    with np.load(RAYS) as f:
        np.testing.assert_array_equal(f["tick"][u], z["tick"][u])
        q = f["rays"][u].astype("f")
    q[:, 1] = q[:, 1].swapaxes(1, 2).copy()
    q = q[ix[:, None], z["order"][u, ::5] // 5]
    raw = np.zeros((n, 10, 10, len(TIMES), 3), "f")
    raw[:, :5, 5:] = q[:, 0]
    raw[:, 5:, :5] = q[:, 1]
    clear, smoke, aim = raw.transpose(4, 0, 1, 2, 3)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    gun = (x[:, :, 7] / 4200).clip(0, 1.2)
    hp = x[:, :, 5] / 100
    active = clear * (1 - smoke) * (0.2 + 0.8 * aim) * (0.25 + 0.75 * ready[:, :, None, None])
    active *= (0.50 + 0.5 * gun)[:, :, None, None] * (1.30 - 0.6 * hp)[:, None, :, None]
    active *= 1 / (1 + np.asarray(TIMES) / 48)

    def pooled(mode):
        a = active
        if mode == "current":
            a = a[..., :1]
        if mode == "desync":
            a = a.max(3, keepdims=True)
        # Incoming on i other than its chosen target j.
        opp = a.swapaxes(1, 2)
        tot = opp.sum(2, keepdims=True) - opp
        cover = a / (1 + 3 * tot.clip(0))
        top = cover.max(1)
        second = (cover.sum(1) - top).clip(0)
        if mode == "mismatch":
            second = second[ix[:, None], peer]
        duo = np.sqrt(top * second)
        combined = top + duo

        def pool(b):
            risk = b.max(2).reshape(n, 2, 5)[:, ::-1]
            return np.c_[risk.max(2), risk.sum(2)]

        return np.c_[pool(top), pool(duo), pool(combined)]

    return {key: pooled(key) for key in ["split", "desync", "current", "mismatch"]}


def revisions(x, t, v, extra, stage, y, prior, count, net):
    values = np.eye(5)[stage]
    gap = count[:, 0] - count[:, 1]
    context = np.c_[np.ones(len(y)), gap, count == 1, count.min(1) / 3]
    interaction = values[:, 1:, None] * context[:, None, :]
    priced = np.c_[x[t], interaction[t].reshape(t.sum(), -1)]
    coef = fit(priced, y[t], 140, prior[t])
    common = prior[v] + x[v] @ coef[: x.shape[1]]
    offsets = context[v] @ coef[x.shape[1] :].reshape(4, -1).T
    price = expit(common[:, None] + np.c_[np.zeros(v.sum()), offsets])
    screen = np.c_[x, scale(extra["screen"], t)]
    hit = stage > 0
    tside = stage % 2 == 1
    keeps = hit & (stage <= 2)
    falls = stage > 2

    def head(raw, train, label):
        return logistic(raw, t & train, v, label.astype(float), 300, np.zeros(len(stage)))

    meet = head(screen, t, hit)
    chance = head(screen, hit, keeps)
    a = head(x, hit & tside, keeps)
    b = head(x, hit & ~tside, keeps)
    value_t = a * price[:, 1] + (1 - a) * price[:, 3]
    value_ct = b * price[:, 2] + (1 - b) * price[:, 4]
    change = meet * (value_t - value_ct)
    first = head(x, hit, tside)
    pred = {}
    probs = {}
    pred["direction"] = change * (head(screen, hit, tside) - first)
    amount = meet * chance * (price[:, 1] - price[:, 2])
    cost = meet * (1 - chance) * (price[:, 3] - price[:, 4])

    def read(f):
        return head(f, keeps, tside), head(f, falls, tside)

    good, bad = read(x)
    probs.update(base=good)
    for key in ["minimal", "split", "desync", "current", "mismatch"]:
        full = screen if key == "minimal" else np.c_[screen, scale(extra[key], t)]
        keep, fall = read(full)
        keep_effect = amount * (keep - good)
        lost_effect = cost * (fall - bad)
        pred[key] = keep_effect + lost_effect
        probs[key] = keep
        if key == "split":
            pred["keep"] = keep_effect
            pred["fall"] = lost_effect
            pred["extra"] = change * (head(full, hit, tside) - first)
            probs["direction"] = head(screen, hit, tside)
    full = np.c_[screen, scale(extra["split"], t)]
    for key, active in [("net", net != 0), ("durable", hit & np.where(tside, net > 0, net < 0))]:
        branch = np.c_[active & (net > 0), active & (net < 0)]
        priced = np.c_[x[t], (branch[t, :, None] * context[t, None, :]).reshape(t.sum(), -1)]
        coef = fit(priced, y[t], 140, prior[t])
        a = prior[v] + x[v] @ coef[: x.shape[1]]
        b = context[v] @ coef[x.shape[1] :].reshape(2, -1).T
        price = expit(a[:, None] + b)
        chance = head(full, t, active)
        amount = chance * (price[:, 0] - price[:, 1])
        base = head(x, active, net > 0)
        enhanced = head(full, active, net > 0)
        pred[key] = (enhanced - base) * amount
        if key == "net":
            pred["net_min"] = (head(screen, active, net > 0) - base) * amount
            probs["net"] = enhanced
            probs["net_base"] = base
    return pred, probs


def run(z, d, u, s, prepared, paths, plant, other, coarse, blocks, stage, net):
    reg, here, _, _, p, post = prepared
    r = z["r"][u]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    y = d.win.to_numpy(float)
    target = y[r]
    current = p["aim"][:, :7]
    base = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], current, current * p["first"][:, None]]
    keys = [
        "arrival",
        "direction",
        "minimal",
        "split",
        "desync",
        "current",
        "mismatch",
        "keep",
        "fall",
        "extra",
        "net",
        "net_min",
        "durable",
    ]
    out = {k: np.full(len(r), np.nan) for k in keys}
    law = {
        k: np.full(len(r), np.nan)
        for k in ["direction", "minimal", "split", "desync", "current", "mismatch", "base", "net", "net_base"]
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
        correction, predict = revisions(q, t, v, blocks, stage, target, prior, p["count"], net)
        for name, b in correction.items():
            out[name][v] = (arrival + b).clip(0, 1)
        for name, b in predict.items():
            law[name][v] = b
    out["policy"] = np.where(p["first"], out["direction"], out["split"])
    assert np.isfinite(list(out.values())).all()
    return out, law


def rounds(rows, s, mask, scope, p, key, ref, y, fr, r):
    scores = (
        pd.DataFrame(
            dict(
                index=r[mask],
                series=fr.series.to_numpy()[mask],
                score=(y[mask] - p[key][mask]) ** 2,
                base=(y[mask] - p[ref][mask]) ** 2,
            )
        )
        .groupby("index")
        .agg(dict(series="first", score="mean", base="mean"))
    )
    delta = (scores.base - scores.score).to_numpy()
    rows.append(
        dict(
            split=s,
            model=key,
            ref=ref,
            scope=scope,
            n=len(delta),
            score=scores.score.mean(),
            base=scores.base.mean(),
            gain=delta.mean(),
            **stats(scores, delta),
        )
    )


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
    blocks = overlap(z, u, data)
    blocks["screen"] = lanescores(z, u, data)["screen"]
    stage, lag, shooter = labels(z, u)
    losses = (z["dead"][u] <= 192).reshape(len(u), 2, 5).sum(2)
    net = losses[:, 1] - losses[:, 0]
    index = np.arange(len(u))
    dead = z["dead"][u]
    killer = z["killer"][u]
    ii = shooter.clip(max=9)
    ret = dead[index, ii]
    helper = killer[index, ii]
    victim = np.where(killer < 10, dead, 999).argmin(1)
    traded = (
        (stage > 0)
        & (helper < 10)
        & (helper != victim)
        & (ret > lag)
        & (ret - lag <= 96)
        & (dead[index, helper.clip(max=9)] > ret)
    )
    free = (stage > 0) & ~traded
    assert not (traded & (stage <= 2)).any()
    groups = dict(first=first, all=np.ones(len(u), bool), later=~first)
    rows = []
    r = z["r"][u]
    print("sizes", len(u), first.sum(), (~first & ~post).sum(), flush=True)
    for s in SPLIT:
        p, law = run(z, d, u, s, prepared, paths, plant, other, coarse, blocks, stage, net)
        if s == "strict":
            assert abs(((y[first] - p["arrival"][first]) ** 2).mean() - 0.179949922) < 1e-8
            assert abs(((y[first] - p["direction"][first]) ** 2).mean() - 0.179802576) < 1e-8
        for tag, mask in groups.items():
            if tag in ("later", "first"):
                print(
                    s,
                    tag,
                    {key: round(float(((a[mask] - y[mask]) ** 2).mean()), 7) for key, a in p.items()},
                    flush=True,
                )
            pairs = [("direction", "arrival"), ("split", "arrival"), ("extra", "direction"), ("minimal", "direction")]
            pairs.extend(
                [("split", k) for k in ("direction", "keep", "minimal", "extra", "mismatch", "current", "desync")]
            )
            pairs.extend([(a, b) for a in ("net", "durable", "policy") for b in ("arrival", "direction", "split")])
            pairs.append(("net", "net_min"))
            for key, ref in pairs:
                report(rows, s, tag, mask, key, ref, p, y, fr)
                if tag != "first":
                    rounds(rows, s, mask, "round_" + tag, p, key, ref, y, fr, r)
            if tag == "all":
                continue
            report(
                rows,
                s,
                "advantage_" + tag,
                mask & ~post & (net != 0),
                "net",
                "net_base",
                law,
                (net > 0).astype(float),
                fr,
            )
            cond = mask & ~post & (stage > 0) & (stage <= 2)
            if s == "strict":
                print(tag, "trades/unique", sum(mask & ~post & traded), sum(mask & ~post & (stage > 0)), flush=True)
                for sub, k in dict(unreturned=free, full96=free & (lag <= 96), slow=free & (lag > 32)).items():
                    report(
                        rows,
                        s,
                        sub + "_" + tag,
                        mask & ~post & k,
                        "split",
                        "direction",
                        law,
                        (stage % 2).astype(float),
                        fr,
                    )
                report(rows, s, "late_or_none_" + tag, mask & ~post & (lag > 32), "split", "direction", p, y, fr)
                report(rows, s, "late_or_none_" + tag, mask & ~post & (lag > 32), "split", "arrival", p, y, fr)
            for ref in ["base", "minimal", "direction", "mismatch", "current", "desync"]:
                report(rows, s, "survivor_" + tag, cond, "split", ref, law, (stage % 2).astype(float), fr)
        if s == "strict":
            for sign in (1, -1):
                k = np.argmax(np.where(~first & ~post & (lag > 32), sign * (p["split"] - p["direction"]), -1))
                print(
                    fr.iloc[k][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[k]],
                    lag[k],
                    shooter[k],
                    stage[k],
                    y[k],
                    {j: round(float(p[j][k]), 4) for j in ["arrival", "direction", "split", "minimal"]},
                    {j: round(float(law[j][k]), 4) for j in ["base", "split"]},
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "apatitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
