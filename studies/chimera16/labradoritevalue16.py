"""Labradorite. Do wounded survivors still have physical support?

Development only, all Garnet +16 landmarks. Strict primary friendly
win Brier of Linked vs Ilmenite Conversion. Forecast the chance of an
intact line between wounded player and another surviving teammate.
Requires a live round 112 ticks after the pause, static eye-to-eye ray
and distance <=600 units then, with both players surviving through the
two-second forecast or earlier round end. This aligns the +128 injury
pose sample with the +144 injury death accounting of Conversion. A
terminated round before sampling, or a casualty, is not counted as
an intact pair. Also score a split, an ongoing snapshot with victim
and at least one teammate surviving but no such connection. A ray
does not imply awareness, a tradable duel or shared intent. No smoke
or flash adjustments to the static ray, no enemy sound or pose.
Friendly steps and gunfire are replay events, not proof of hearing.

Retain the full 18-branch casualty law as in Ilmenite and Jasper.
For each predicted state with victim and one teammate left model
the link and split probabilities. Remainder covers an expired round.
Conditional fit uses only legal training states. Marginalize over
each hypothetical roster, victim outcome, and opposing purchase tier.
No fitted stack and no hidden attacker feature at prediction. Test
pricing with victim survival only and with predicted linkage added.
Static is a same-landmark direct conversion using current connection
features and future roster/victim scenarios but no future link.
Direct integrates inferred purchases only. Controls for link estimates
keep roster predictions and purchase probabilities fixed. Range uses
current distances. Wall adds static team rays. Motion adds movement.
View adds current and turning posture. Sound adds friendly steps and
gunfire to Motion. Full combines these. Earlier replaces recent changes
by those ending at injury while keeping current geometry. Rotate
assigns motion, yaw and sound of the next living helper. Direct for Link or Split
uses the same full inputs to directly predict the outcome without the
forecast casualty branches. Diagnostics split on current connectivity
and first wound per team and round, never a future label. Series
intervals are paired at fixed scores. Refit team and map subsets
overlap. Secondary Named allocates the same Full forecast to the
closest linked survivor by conditional logistic regression fit on
training links. Summed multiclass Brier includes null as a fifth
outcome. Name_only scores the shares retrospectively only among
observed links with two or more possible helpers at forecast.
Closeness ties resolve by lowest slot. Accuracy rows hold calls
fixed at Full's first named probability >=.40 (Any40), or >=.15
when initially disconnected (Open15), per team-round. Coverage
uses all eligible team-rounds. Absent means no link and Other means
a different nearest linked teammate. Gap compares named accuracy
on these same calls. Forecast at +16 predicts the +128 sample,
112 ticks (1.75 seconds) later, with both surviving to +144.
 Maps allows other maps in the same series and Map_series
also removes these. Only training data enters each transformation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from epidotecue16 import eye
from ilmenitevalue16 import (
    OUT,
    POSSIBLE,
    SHORT,
    US,
    VALUE,
    build,
    dataset,
    events,
    expand,
    features,
    first,
    hazard,
    intervals,
    logistic,
    mixprob,
    report,
    rest,
    scale,
    survivors,
)
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene


def outcome(t, raw, end):
    with np.load(OUT / "refugegrid-local.npz") as f:
        keys = pd.MultiIndex.from_arrays((f["r"], f["tick"], f["j"]))
        target = pd.MultiIndex.from_arrays((t["r"], t["tick"], t["v"]))
        ix = keys.get_indexer(target)
        assert (ix >= 0).all()
        dt = np.flatnonzero(f["off"] == 128).item()
        poses = f["x"][ix, dt]
        active = f["remaining"][ix] > 128
    deaths = raw[(raw[:, 5] == 1) & (raw[:, 3] >= 0)]
    lo, hi = np.searchsorted(deaths[:, 0], [t["r"], t["r"] + 1])
    dead = np.zeros((len(ix), 10), bool)
    for i, (a, b) in enumerate(zip(lo, hi, strict=True)):
        stamp = deaths[a:b, 1] - t["tick"][i]
        dead[i, deaths[a:b, 3][(stamp > 16) & (stamp <= 144)]] = True
    g = t["g"]
    v = np.arange(len(ix)), t["v"]
    h = g, t["person"]
    alive = ~dead[v]
    helpers = ~dead[h]
    np.testing.assert_array_equal(alive.astype(int) + np.add.reduceat(helpers, t["begin"]), US[end])
    allowed = alive & (US[end] >= 2)
    ok = active[g] & alive[g] & helpers
    assert np.all(poses[v][g[ok], 5] > 0)
    assert np.all(poses[h][ok, 5] > 0)
    return poses[v][g], poses[h], ok, allowed, active, alive


def norm(x):
    return np.linalg.norm(x, axis=-1)


def cast(t, cases):
    result = np.zeros((len(cases), len(t["g"])), bool)
    maps = t["frame"]["map"].to_numpy()[t["g"]]
    for arena in np.unique(maps):
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for z, (a, b, valid) in enumerate(cases):
            q = np.flatnonzero((maps == arena) & valid)
            if len(q):
                result[z, q] = clear(scene, eye(a[q]), eye(b[q]))
        del mesh, scene, tri
    return result


def geometry(t, raw, end):
    g = t["g"]
    v = t["injured"][g]
    a = t["track"]
    vic, helper, ok, eligible, ongoing, alive = outcome(t, raw, end)
    wall, future = cast(t, [(v[:, -1], a[:, -1], np.ones(len(g), bool)), (vic, helper, ok)])
    begin = t["begin"]

    def best(x):
        return np.maximum.reduceat(x, begin, axis=0)

    def total(x):
        return np.add.reduceat(x, begin, axis=0)

    link = best(ok & future & (norm(vic[:, :3] - helper[:, :3]) <= 600))
    split = eligible & ongoing & ~link
    assert not (link & ~(eligible & ongoing)).any()
    gap = a[:, -1, :3] - v[:, -1, :3]
    dist = norm(gap)
    dx = gap / np.maximum(dist[:, None], 1)
    proximity = np.exp(-dist / 500)
    visible = proximity * wall
    current = best(wall & (dist <= 600))
    distance = np.c_[
        best(proximity),
        total(proximity),
        total(dist <= 600),
        best(proximity * a[:, -1, 5] / 100),
        best(np.exp(-abs(dist - 600) / 100)),
    ]
    body = np.c_[distance, current, total(visible), best(visible), total(wall & (dist <= 600))]
    print(
        "links",
        link.sum(),
        "split",
        split.sum(),
        "expired",
        sum(eligible & ~ongoing),
        "current",
        sum(current),
        flush=True,
    )
    blocks = {"range": distance, "wall": body}
    rank = np.c_[dist.clip(max=1500) / 600, proximity, dist <= 600, a[:, -1, 5] / 100, a[:, -1, 7] / 4000]
    fixed = np.c_[rank, wall, visible]
    local = {"range": rank, "wall": fixed}
    adj = np.where(ok & future, norm(vic[:, :3] - helper[:, :3]), np.inf)
    col = np.arange(len(g)) - begin[g]
    sep = np.full((len(current), 4), np.inf)
    sep[g, col] = adj
    np.testing.assert_array_equal(sep.min(1) <= 600, link)
    labels = np.eye(5)[np.where(link, 1 + sep.argmin(1), 0)]

    for key, when in (("full", -1), ("earlier", -2), ("rotate", -1)):
        role = t["wrong"] if key == "rotate" else np.arange(len(g))
        h = a[role, when]
        p = v[:, when]
        dh = h[:, :3] - a[role, when - 1, :3]
        dp = p[:, :3] - v[:, when - 1, :3]
        closing = (dx * (dp - dh)).sum(1).clip(-120, 120) / 100
        predicted = np.exp(-norm(gap + 2 * (dh - dp)) / 500)
        m = np.c_[
            body,
            best(predicted),
            total(predicted),
            best(predicted * wall),
            total(proximity * closing),
            total(visible * closing),
            best(proximity * norm(dp) / 80),
            best(proximity * norm(dh) / 80),
        ]

        def yaw(x):
            rad = np.deg2rad(x[:, 3])
            return np.c_[np.cos(rad), np.sin(rad), np.zeros(len(rad))]

        toward = (-yaw(h) * dx).sum(1)
        delta = (-(yaw(h) - yaw(a[role, when - 1])) * dx).sum(1)
        orientation = np.c_[
            best(visible * (toward + 1)),
            total(proximity * delta),
            total(proximity * (yaw(h) * yaw(p)).sum(1)),
            total(visible * delta),
            total(proximity * (yaw(p) * dx).sum(1)),
        ]
        noise = (t["now"] if when == -1 else t["old"])[role, :4]
        vs = (t["vnow"] if when == -1 else t["victim"])[:, :4]
        sound = np.c_[total(noise * proximity[:, None]), total(noise * visible[:, None]), vs]
        if key == "full":
            blocks.update(motion=m, view=np.c_[m, orientation], sound=np.c_[m, sound])
        blocks[key] = np.c_[m, orientation, sound]
        mov = np.c_[fixed, predicted, closing, closing * proximity, norm(dh), norm(dp)]
        gaze = np.c_[toward, delta, (yaw(h) * yaw(p)).sum(1), visible * toward]
        if key == "full":
            local.update(motion=mov, view=np.c_[mov, gaze], sound=np.c_[mov, noise])
        local[key] = np.c_[mov, gaze, noise]
    return blocks, link, split, alive, current, local, labels


def project(z, tr, te):
    x, public, moves, buy, fate, initial, code, end, blocks, link, split, alive, y = z
    q = buy[tr]
    transform = scale(public, tr)
    xr = transform(public[tr])
    w = np.stack([logistic(xr, 1 - q[:, 0]), logistic(xr, q[:, 2])], 1)
    high, low = np.sort(expit(transform(public[te]) @ w), axis=1).T
    b = np.c_[1 - low, low - high, high]
    mat = scale(x, tr)
    extra = scale(moves, tr)
    lhs, rhs = mat(x[tr]), mat(x[te])
    a = np.c_[lhs, extra(moves[tr])[:, 1:]]
    v = np.c_[rhs, extra(moves[te])[:, 1:]]
    states = (fate[tr, 0] * 3 + fate[tr, 1] + fate[tr, 2]).astype(int)
    branch = 3 * states + fate[tr, 4].astype(int)
    net = rest(a, v, q, fate[tr], states, x[te, 1])
    mass, _ = mixprob(a, v, q, b, fate[tr])
    prob = (mass[:, :, :, None] * net).reshape(len(v), 3, 18)
    law = expand(code[tr])
    score, _ = hazard(a, v, q, branch, initial[tr], code[tr])
    score *= POSSIBLE[initial[te], None, :]
    full = np.zeros((len(v), 3, 2, 36))
    for k in np.unique(initial[te]):
        ids = initial[te] == k
        for d, h in enumerate((slice(0, 9), slice(9, 18))):
            full[ids, :, d] = prob[ids, :, h] @ SHORT[k, h] + (prob[ids, :, h] * score[ids, :, h]) @ (
                law[k, h] - SHORT[k, h]
            )
    np.testing.assert_allclose(full.sum((1, 2, 3)), 1, atol=1e-5)
    counts = end[tr]
    ok = alive[tr] & (US[counts] >= 2)
    remaining = VALUE[counts]
    yn = y[tr]
    available = np.array([1.0, 0.0])[None, None, :, None]

    def integrate(probability):
        return (probability * full).sum((1, 2, 3))

    def eta(test, w):
        n = test.shape[1]
        return (test @ w[:n])[:, None, None, None] + 4 * w[None, n : n + 3, None, None] + (VALUE @ w[n + 3 : n + 9])

    base = np.c_[lhs, 4 * q, remaining]
    plain = logistic(base, yn)
    win = dict(conversion=integrate(expit(eta(rhs, plain))))
    roster = np.c_[base, 3 * alive[tr]]
    wc = logistic(roster, yn)
    win["survive"] = integrate(expit(eta(rhs, wc) + 3 * available * wc[-1]))
    sx = scale(blocks["full"], tr)
    fullx = sx(blocks["full"])[:, 1:]
    w = logistic(np.c_[lhs, fullx[tr], 4 * q, remaining, 3 * alive[tr]], yn)
    win["static"] = integrate(expit(eta(np.c_[rhs, fullx[te]], w) + 3 * available * w[-1]))
    w = logistic(np.c_[a, fullx[tr], 4 * q], yn)
    win["direct"] = (expit((np.c_[v, fullx[te]] @ w[:-3])[:, None] + 4 * w[-3:]) * b).sum(1)
    # Permit a different physical link effect on T and CT.
    side = np.c_[1 - x[:, 7], x[:, 7]] * 3
    coeff = logistic(np.c_[roster, link[tr, None] * side[tr]], yn)
    low = eta(rhs, coeff) + 3 * available * coeff[-3]
    up = expit(low + (side[te] @ coeff[-2:])[:, None, None, None])
    down = expit(low)
    scores = {}
    for name in ("range", "wall", "motion", "sound", "view", "full", "earlier", "rotate"):
        feature = blocks[name]
        if name in ("earlier", "rotate"):
            train = fullx[tr]
            test = sx(feature[te])[:, 1:]
        else:
            sub = scale(feature, tr)
            train = sub(feature[tr])[:, 1:]
            test = sub(feature[te])[:, 1:]
        model = np.c_[lhs, train, 4 * q, remaining]
        test = np.c_[rhs, test]
        if name not in ("earlier", "rotate"):
            w = logistic(model[ok], link[tr][ok])
        # Earlier and rotate intentionally reuse the preceding full model.
        conditional = expit(eta(test, w)) * available * (US >= 2)
        scores[name] = integrate(conditional)
        win["linked" if name == "full" else name] = integrate(down + (up - down) * conditional)
    # Non-branch direct and disappearance beyond the initial wound.
    w = logistic(np.c_[a, fullx[tr], 4 * q], link[tr])
    scores["direct"] = (expit((np.c_[v, fullx[te]] @ w[:-3])[:, None] + 4 * w[-3:]) * b).sum(1)
    isolated = {}
    for name in ("wall", "full"):
        sub = scale(blocks[name], tr)
        mat = sub(blocks[name])[:, 1:]
        w = logistic(np.c_[lhs, mat[tr], 4 * q, remaining][ok], split[tr][ok])
        isolated[name] = integrate(expit(eta(np.c_[rhs, mat[te]], w)) * available * (US >= 2))
    w = logistic(np.c_[a, fullx[tr], 4 * q], split[tr])
    isolated["direct"] = (expit((np.c_[v, fullx[te]] @ w[:-3])[:, None] + 4 * w[-3:]) * b).sum(1)
    return dict(win=win, link=scores, split=isolated)


def pick(t, labels, local, tr, te):
    from scipy.special import softmax

    g = t["g"]
    slot = np.arange(len(g)) - t["begin"][g]
    feasible = np.arange(4) < t["size"][:, None]
    use = tr & (labels[:, 0] == 0) & (t["size"] > 1)

    def scaled(data):
        sx = scale(data, tr[g])

        def encode(z):
            block = np.zeros((len(tr), 4, z.shape[1]))
            block[g, slot] = sx(z)[:, 1:]
            return block

        return encode

    def choice(logits, mask):
        return softmax(np.where(mask, logits, -np.inf), axis=1)

    outputs = {}
    for name in ("range", "wall", "motion", "view", "sound", "full", "rotate", "earlier"):
        if name not in ("rotate", "earlier"):
            encode = scaled(local[name])
            train = encode(local[name])[use]
            mask = feasible[use]
            w = np.zeros(train.shape[-1])
            for _ in range(7):
                p = choice(train @ w, mask)
                mean = np.sum(p[:, :, None] * train, 1)
                center = (train - mean[:, None, :]).reshape(-1, len(w))
                grad = (train * (labels[use, 1:] - p)[:, :, None]).sum((0, 1)) - 30 * w
                hess = (center.T * p.ravel()) @ center + 30 * np.eye(len(w))
                w += np.linalg.solve(hess, grad)
        outputs[name] = choice(encode(local[name])[te] @ w, feasible[te])
    outputs["uniform"] = feasible[te] / t["size"][te, None]
    return outputs


def alerts(t, s, bank, current, labels, rows):
    block = t["r"] * 2 + t["side"]
    pool = len(np.unique(block))
    scores = {k: q[:, 1:] for k, q in bank.items()}
    top = scores["full"].max(1)
    for key, cut, allow in (("any40", 0.4, np.ones(len(top), bool)), ("open15", 0.15, ~current)):
        idx = first(block, t["tick"], top, allow & (top >= cut))
        if not len(idx):
            continue
        actual = labels[idx, 1:]
        named = {k: v[idx].argmax(1) for k, v in scores.items()}
        right = {k: actual[np.arange(len(idx)), v] for k, v in named.items()}
        vals = {k: v[idx].max(1) for k, v in scores.items()}
        frame = t["frame"].iloc[idx].reset_index(drop=True)
        for name in ("wall", "motion", "rotate", "earlier"):
            gain = right["full"] - right[name]
            ci = intervals(frame, np.ones(len(idx)) / len(idx), gain[:, None])
            rows.append(
                dict(
                    split=s,
                    task="accuracy",
                    scope=key,
                    ref=name,
                    model="full",
                    n=len(idx),
                    series=frame.series.nunique(),
                    eligible=pool,
                    coverage=len(idx) / pool,
                    act_reference=right[name].mean(),
                    rate=right["full"].mean(),
                    mean=vals["full"].mean(),
                    correct=int(right["full"].sum()),
                    absent=int(labels[idx, 0].sum()),
                    other=int((1 - labels[idx, 0] - right["full"]).sum()),
                    gap=gain.mean(),
                    lo=ci["series_low"][0],
                    hi=ci["series_high"][0],
                )
            )


def main():
    data = dataset()
    d, _, _, raw = data
    t = build(data, 16)
    stock, public, moves, buy = features(t, d)
    fate, _ = events(t, raw)
    code, end = survivors(t, raw, fate)
    y = t["win"].astype("f")
    initial = ((t["size"] + 1) * 6 + t["other"]).astype(int)
    blocks, link, split, alive, current, local, labels = geometry(t, raw, end)
    np.testing.assert_array_equal(~alive, fate[:, 0])
    np.testing.assert_array_equal(stock[:, 7], t["side"])
    z = stock, np.c_[stock, public], moves[0], buy, fate, initial, code, end, blocks, link, split, alive, y
    init = first(t["r"] * 2 + t["side"], t["tick"], np.zeros(len(y)), np.ones(len(y), bool))
    masks = dict(
        all=np.arange(len(y)),
        first=init,
        later=np.setdiff1d(np.arange(len(y)), init),
        open=np.flatnonzero(~current),
        together=np.flatnonzero(current),
    )
    targets = dict(win=y, link=link, split=split, named=labels, name_only=labels[:, 1:])
    series = t["frame"].series.to_numpy()
    ids = series[np.unique(t["group"], return_index=True)[1]]
    t["folds"]["map_series"] = [(a & ~np.isin(ids, ids[b]), b) for a, b in t["folds"]["maps"]]
    rows = []
    for s, folds in t["folds"].items():
        output = {k: {} for k in targets}
        for train, test in folds:
            tr, te = train[t["group"]], test[t["group"]]
            if s != "maps":
                assert not np.intersect1d(series[tr], series[te]).size
            bank = project(z, tr, te)
            shares = pick(t, labels, local, tr, te)
            p = bank["link"]["full"]
            bank["named"] = {k: np.c_[1 - p, p[:, None] * v] for k, v in shares.items()}
            bank["name_only"] = shares
            for task, scores in bank.items():
                for key, value in scores.items():
                    output[task].setdefault(key, np.zeros_like(targets[task], dtype=float))[te] = value
        for task, label in targets.items():
            scores = {k: round(float(((v - label) ** 2).mean()), 8) for k, v in output[task].items()}
            if task in ("win", "link"):
                print(s, task, scores, flush=True)
            if task == "win":
                ref = dict(strict=0.16381523, teams=0.16211470, maps=0.16394228, map_series=0.16483022)
                assert abs(scores["conversion"] - ref[s]) < 1e-6
            model = "linked" if task == "win" else "full"
            pairs = [(k, model) for k in scores if k != model]
            for key, ix in masks.items():
                if task == "name_only":
                    ix = ix[link[ix] & (t["size"][ix] > 1)]
                frame = t["frame"].iloc[ix].reset_index(drop=True)
                report(
                    rows,
                    s,
                    task,
                    key,
                    frame,
                    label[ix].astype(float),
                    {k: v[ix] for k, v in output[task].items()},
                    pairs,
                )
        alerts(t, s, output["named"], current, labels, rows)
    pd.DataFrame(rows).to_csv(OUT / "labradoritevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
