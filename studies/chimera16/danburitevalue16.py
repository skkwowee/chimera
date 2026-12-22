"""Danburite. Separate the value of resolving a round before the plant.

Primary: first eligible Benitoite read (gun kill +32 ticks), strict
development T-win Brier of Resolve against Pressure. Reproduce Anchor
using the tactical site assignment and post-plant prices from Kornerupine.
Instead of the ordinary round-win prior, learn two logit offsets: chance
of a plant and T chance conditional on no plant. Learn each from
ordinary unplanted clocks in the outer training demos only. Update
these at the kill reads using the Pressure terms with a new danger block
for short-handed teams, live threats and their spare firepower. Forecast
the three mutually exclusive outcomes and integrate conditional win
prices over them. Retain Pressure on any already planted reads. Exact
rules proxy the C4 holder and kit assignments at the kill tick as in Iolite.
Predictions are spectator-only and cannot identify perception or intent.

Refit the danger block without first-stage offsets (Action), the
offsets without that block (Prior), and the same added block directly
on victory (Direct). Peer cycles risks over living teammate slots before
applying personal HP, equipment and role terms. Stale replaces current
ammo, reload, flash and gaze in danger with those observed at the kill,
preserving current positions and lines. Entry and End replace only
Anchor's chance of a plant or only conversion without plant. Blend
averages Resolve with Pressure. No held forecasts enter any fit.

After primary results, test whether the race is primarily about
exposure of the right player or simply mutual proximity. Coarse adds
nearest-enemy proximity summaries, HP and carrier interactions to Anchor.
These are straight-line gaps including walls. Range applies those same
terms directly to victory. Lag uses the kill-time positions of the same
currently surviving players only.
Duel adds current unobstructed shot pressure, flashes and heading,
progress over the previous 32 ticks and assignment to the C4. Cycle
reassigns movement and orientation within living sides in this added
block. Unarmed omits the angular and displacement information. Counter
is a matched direct win fit. Mix keeps Duel for plant probability and
uses Action's terminal price. Exploratory diagnostics share development
data. Intervals omit the effect of model search.

Race rows sum three marginal Brier losses. Plant scores a plant
before round end. Denial scores a CT win without a plant. Sweep scores
a T win without a plant. Conditional scores conversion among actual
no-plant rounds only. Other rows score T-win Brier on matched clocks.
Later deaths only define retrospective strata. Equal decision weights,
paired fixed-forecast series intervals. Panels overlap, development only.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from garnetcue16 import stats
from iolitevalue16 import RAYS
from kornerupinevalue16 import (
    OUT,
    SPLIT,
    development,
    expit,
    features,
    fit,
    intercept,
    lanes,
    prepare,
    probe,
    report,
    saved,
    scale,
    targets,
)


def danger(z, u, data):
    now, old, live, c4, *_ = data
    n = len(u)
    slots = np.arange(10)
    row = np.arange(n)
    count = live.reshape(n, 2, 5).sum(2)
    # Unpack static light in T then CT order with shooter as row.
    with np.load(RAYS) as f:
        light, smoke, _ = np.moveaxis(f["rays"][u, :, :, :, 0, :].astype(float), -1, 0)
    ray = light * (1 - smoke)
    ray[:, 1] = ray[:, 1].swapaxes(1, 2).copy()
    ray = ray[row[:, None], z["order"][u, ::5] // 5]
    base = now[:, :, :3].copy()
    base[:, :, 2] += 45 - 14 * now[:, :, 11]
    eye = base.copy()
    eye[:, :, 2] += 19 - 4 * now[:, :, 11]
    delta = base.reshape(n, 2, 5, 3)[:, ::-1, None] - eye.reshape(n, 2, 5, 1, 3)
    dist = np.linalg.norm(delta, axis=4)
    hp = now[:, :, 5] / 100
    gear = now[:, :, 7] / 4500

    def team(x):
        return (x * live).reshape(n, 2, 5).sum(2)

    def build(state, wrong=False):
        yaw, pitch = np.deg2rad(state[:, :, 3:5]).transpose(2, 0, 1)
        face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
        cosine = (delta * face.reshape(n, 2, 5, 1, 3)).sum(4) / dist.clip(1)
        aim = np.exp(-np.rad2deg(np.arccos(cosine.clip(-1, 1))) / 18)
        ready = ((state[:, :, 8] > 0) & (state[:, :, 9] == 0)) * (state[:, :, 14] <= 0)
        threat = aim * ray * (0.2 + 0.8 * ready.reshape(n, 2, 5, 1))
        # Potential second shooter against a player who is already engaging.
        front = threat.max(3)
        incoming = threat[:, ::-1].max(2)
        extra = threat[:, ::-1].sum(2) - incoming
        d = dist.copy()
        d[~live.reshape(n, 2, 5)[:, ::-1, None, :].repeat(5, 2)] = 9000
        nearest = np.exp(-d.min(3) / 550)
        alert = np.maximum(0.25 * nearest, incoming)
        risk = (alert * (1 - 0.65 * front) + 0.3 * extra).clip(0, 1).reshape(n, 10) * live
        if wrong:
            risk = risk[row[:, None], rotate(live)] * live
        reserve = (1 - risk) * (0.5 + 0.5 * hp) * (0.5 + 0.5 * gear.clip(0, 1.4))
        power = team(reserve)
        danger = team(risk)
        weakest = np.where(c4, risk, 0).max(1)
        focal = slots == z["initiator"][u, None]
        return np.c_[
            danger,
            danger / count,
            danger * (count == 1),
            power,
            power[:, 0] * power[:, 1],
            power[:, 0] - power[:, 1],
            power.min(1),
            team(risk * (1 - hp)),
            team(risk * gear),
            team(risk * focal),
            weakest,
            (power[:, 0] - power[:, 1]) * danger.sum(1),
        ]

    rival_live = live.reshape(n, 2, 5)[:, ::-1, None, :]
    closest = np.where(rival_live, dist, 9000).min(3).reshape(n, 10)
    near = np.exp(-closest / 550) * live

    def average(x):
        return team(x) / count

    coarse = np.c_[
        average(near),
        average(near**2),
        near.max(1),
        average(near * hp),
        team(near > 0.4),
        (near * c4).sum(1),
        near.reshape(n, 2, 5).max(2),
    ]
    lagbase = old[:, :, :3].copy()
    lagbase[:, :, 2] += 45 - 14 * old[:, :, 11]
    lageye = lagbase.copy()
    lageye[:, :, 2] += 19 - 4 * old[:, :, 11]
    olddist = np.linalg.norm(lagbase.reshape(n, 2, 5, 3)[:, ::-1, None] - lageye.reshape(n, 2, 5, 1, 3), axis=4)
    past = np.exp(-np.where(rival_live, olddist, 9000).min(3).reshape(n, 10) / 550) * live
    lag = np.c_[
        average(past),
        average(past**2),
        past.max(1),
        average(past * hp),
        team(past > 0.4),
        (past * c4).sum(1),
        past.reshape(n, 2, 5).max(2),
    ]

    def pair(shift=False, dry=False):
        idx = rotate(live) if shift else np.broadcast_to(slots, live.shape)
        state = now[row[:, None], idx]
        yaw, pitch = np.deg2rad(state[:, :, 3:5]).transpose(2, 0, 1)
        face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
        cos = (delta * face.reshape(n, 2, 5, 1, 3)).sum(4) / dist.clip(1)
        speed = state[:, :, :2] - old[row[:, None], idx, :2]
        toward = ((delta[..., :2] * speed.reshape(n, 2, 5, 1, 2)).sum(-1) / dist.clip(1) / 125).clip(-1, 1)
        readiness = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (now[:, :, 14] <= 0)
        influence = ray * np.exp(-dist / 1150)
        if not dry:
            influence *= (0.25 + 0.75 * np.maximum(cos, 0) ** 4) * (0.35 + 0.65 * readiness.reshape(n, 2, 5, 1))
        exposure = influence.max(3).reshape(n, 10)
        threatened = influence[:, ::-1].max(2).reshape(n, 10)
        carry = c4.astype(float)
        base = np.c_[
            average(exposure),
            average(threatened),
            team(threatened * gear),
            (threatened * carry).sum(1),
            team(exposure * threatened),
        ]
        if dry:
            return np.c_[coarse, base]
        go = (toward * np.exp(-dist / 900) * rival_live).sum(3).reshape(n, 10)
        return np.c_[coarse, base, average(go), average(np.abs(go)), (go * carry).sum(1)]

    return dict(
        live=build(now),
        stale=build(old),
        peer=build(now, True),
        coarse=coarse,
        lag=lag,
        duel=pair(),
        cycle=pair(True),
        unarmed=pair(dry=True),
    )


def ordinary(d):
    with np.load(OUT / "passagegrid-local.npz") as f:
        o = f["r"]
        plant = np.isfinite(f["delay"])
    assert len(o) == 24968
    ix = d.reset_index().groupby(["series", "demo", "round"])["index"].transform("min").to_numpy()
    with np.load(OUT / "fuseclock-local.npz") as f:
        np.testing.assert_array_equal(plant, np.isin(ix[o], f["r"]))
    return o, plant


def update(reg, here, legal, target, penalty):
    a = reg[legal]
    mu = a.mean(0)
    sd = a.std(0).clip(0.05)
    x = intercept(((a - mu) / sd).clip(-5, 5))
    return intercept(((here - mu) / sd).clip(-5, 5)) @ fit(x, target[legal], penalty)


def logistic(x, u, v, y, reg, offset):
    return expit(offset[v] + x[v] @ fit(x[u], y[u], reg, offset[u]))


def run(z, d, u, s, prepared, paths, plant, other, extra):
    reg, here, _, _, p, post = prepared
    r = z["r"][u]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    y = d.win.to_numpy(float)
    target = y[r]
    current = p["aim"][:, :7]
    base = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], current, current * p["first"][:, None]]
    o, pl = ordinary(d)
    groups = ["pressure", "anchor", "direct", "resolve", "prior", "action", "entry", "end"]
    groups += ["range", "counter", "mix", "duel", "coarse"]
    if s == "strict":
        groups += ["unarmed", "cycle", "lag"]
    variants = ["live"] + (["peer", "stale"] if s == "strict" else [])
    out = {k: np.full(len(r), np.nan) for k in groups + variants[1:]}
    race = {k: np.full((len(r), 3), np.nan) for k in out if k not in ("pressure", "direct", "counter", "range")}
    null = np.zeros(len(r))
    for train, test in zip(*z[s], strict=True):
        fitset, held = train[u], test[u]
        legal = np.isin(demos, np.unique(demos[r[fitset]]))
        assert not legal[r[held]].any()
        prior = update(reg, here, legal, y, 100)
        occurrence = update(reg[o], here, legal[o], pl, 100)
        closing = update(reg[o], here, legal[o] & ~pl, y[o], 100)
        x = intercept(scale(base, fitset))
        direct = logistic(x, fitset, held, target, 300, prior)
        for a in out.values():
            a[held] = direct
        t = fitset & ~post
        v = held & ~post
        yes = t & plant
        no = t & ~plant
        # Same conditional plant price as Anchor on all routes.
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
        pb = logistic(x, t, v, plant, 125, null)
        nb = logistic(x, no, v, target, 300, prior)
        pairs = dict(
            anchor=(pb, nb), prior=(logistic(x, t, v, plant, 300, occurrence), logistic(x, no, v, target, 300, closing))
        )
        for key in variants:
            rich = np.c_[x, scale(extra[key], t)]
            pe = logistic(rich, t, v, plant, 300, occurrence)
            ne = logistic(rich, no, v, target, 300, closing)
            if key != "live":
                pairs[key] = (pe, ne)
                continue
            out["direct"][v] = logistic(rich, t, v, target, 300, prior)
            pairs.update(
                resolve=(pe, ne),
                entry=(pe, nb),
                end=(pb, ne),
                action=(logistic(rich, t, v, plant, 125, null), logistic(rich, no, v, target, 300, prior)),
            )
        for key in ["coarse", "duel"] + (["unarmed", "cycle", "lag"] if s == "strict" else []):
            q = np.c_[x, scale(extra[key], t)]
            pairs[key] = (logistic(q, t, v, plant, 125, null), logistic(q, no, v, target, 300, prior))
            if key == "coarse":
                out["range"][v] = logistic(q, t, v, target, 300, prior)
            if key == "duel":
                out["counter"][v] = logistic(q, t, v, target, 300, prior)
        pairs["mix"] = (pairs["duel"][0], pairs["action"][1])
        for key, (prob, terminal) in pairs.items():
            race[key][v] = np.c_[prob, (1 - prob) * terminal, (1 - prob) * (1 - terminal)]
            out[key][v] = prob * converted + (1 - prob) * terminal
    out["blend"] = (out["pressure"] + out["resolve"]) * 0.5
    assert np.isfinite(list(out.values())).all()
    for a in race.values():
        np.testing.assert_allclose(a[~post].sum(1), 1)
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
    lag = z["dead"][u].min(1)
    post = prepared[-1]
    data = probe(z, u, post)
    paths = lanes(data, features(data))["live"]
    plant, other, delay = targets(z, u, data, post, d)
    extra = danger(z, u, data)
    truth = np.c_[plant, ~plant & (y == 1), ~plant & (y == 0)]
    groups = dict(
        first=first,
        all=np.ones(len(u), bool),
        clear32=first & (lag > 32),
        nine=first & (prepared[4]["count"].sum(1) == 9),
        pre=~post,
    )
    rows = []
    for s in SPLIT:
        p, law = run(z, d, u, s, prepared, paths, plant, other, extra)
        print(s, {k: round(float(((b[first] - y[first]) ** 2).mean()), 7) for k, b in p.items()}, flush=True)
        for tag, sel in groups.items():
            if s != "strict" and tag not in ("first", "all", "clear32"):
                continue
            comparisons = [("resolve", k) for k in ["pressure", "anchor", "prior", "action", "direct"]] + [
                ("blend", "pressure")
            ]
            comparisons += [
                ("action", "anchor"),
                ("action", "pressure"),
                ("duel", "pressure"),
                ("duel", "anchor"),
                ("duel", "action"),
                ("duel", "counter"),
                ("duel", "coarse"),
                ("mix", "anchor"),
            ]
            if s == "strict":
                comparisons += [
                    ("coarse", "lag"),
                    ("duel", "cycle"),
                    ("duel", "unarmed"),
                    ("resolve", "peer"),
                    ("resolve", "stale"),
                ]
            comparisons.extend([("coarse", k) for k in ("pressure", "anchor", "range", "action")])
            for name, ref in comparisons:
                report(rows, s, tag, sel, name, ref, p, y, fr)
            if tag in ("first", "all"):
                for model, ref in [
                    ("resolve", "anchor"),
                    ("resolve", "prior"),
                    ("action", "anchor"),
                    ("duel", "anchor"),
                    ("duel", "coarse"),
                    ("coarse", "anchor"),
                ] + ([("duel", "cycle")] if s == "strict" else []):
                    k = sel & ~post
                    l1 = ((law[model][k] - truth[k]) ** 2).sum(1)
                    l0 = ((law[ref][k] - truth[k]) ** 2).sum(1)
                    rows.append(
                        dict(
                            scope="race_" + tag,
                            n=k.sum(),
                            split=s,
                            model=model,
                            ref=ref,
                            score=l1.mean(),
                            base=l0.mean(),
                            gain=(l0 - l1).mean(),
                            **stats(fr[k], l0 - l1),
                        )
                    )
                    for j, task in enumerate(["plant", "sweep", "denial", "conditional"]):
                        fc = {key: a[:, j] if j < 3 else a[:, 1] / (1 - a[:, 0]).clip(1e-10) for key, a in law.items()}
                        report(
                            rows,
                            s,
                            task + "_" + tag,
                            k if j < 3 else k & ~plant,
                            model,
                            ref,
                            fc,
                            truth[:, j] if j < 3 else y,
                            fr,
                        )
        if s == "strict":
            assert abs(((y[first] - p["pressure"][first]) ** 2).mean() - 0.18187693) < 1.0e-8
            assert abs(((y[first] - p["anchor"][first]) ** 2).mean() - 0.180948239) < 1.0e-8
            for arena in sorted(fr["map"].unique()):
                report(
                    rows, s, "omit_" + arena, first & (fr["map"].to_numpy() != arena), "coarse", "pressure", p, y, fr
                )
            for seek in [1, 2]:
                i = np.argmax(np.where(first & ~post & (lag > 32), law["coarse"][:, seek], -1))
                print(
                    "race",
                    fr.iloc[i][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[i]],
                    lag[i],
                    y[i],
                    delay[i],
                    data[0][i, :, 5],
                    np.round(law["anchor"][i], 3),
                    np.round(law["coarse"][i], 3),
                    flush=True,
                )
            for direction in [1, -1]:
                i = np.argmax(np.where(first & ~post & (lag > 32), direction * (p["resolve"] - p["anchor"]), -1))
                print(
                    fr.iloc[i][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[i]],
                    lag[i],
                    y[i],
                    delay[i],
                    data[0][i, :, 5],
                    {j: round(float(p[j][i]), 3) for j in ["anchor", "pressure", "resolve", "prior"]},
                    np.round(law["anchor"][i], 3),
                    np.round(law["resolve"][i], 3),
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "danburitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
