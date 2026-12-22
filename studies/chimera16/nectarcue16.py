"""Nectar. Do quiet teammates turn after a teammate dies?

Use Salal preplant injuries on development only. Anchor at an unambiguous
opposing gun HP event with a 64-tick gap for the victim, a living shooter
and another living teammate. Select the nearest living teammate to the
last pre-impact victim position. Keep that person only if they had no
gun discharge over ticks -31..0. No substitution based on later action.
Matched audit contrasts immediate loss with surviving the initial hit.
Primary change is reduction in absolute yaw error toward the shooter's
initial bearing over +16..48, minus the same change over -32..0. Match
within map, series and side across different rounds, without replacement
of observations. All late deaths and round ends stay in the main audit.
No turn credited after a helper dies. This is not a randomized comparison.

Match within map, series and side by minimum squared standardized
imbalance with fixed scales, without reusing an injury. The controls
match clock, distances, HP, equipment, initial sight, aim and motion,
recent gunfire and prior damage. No_follow removes nonfatal hits
followed by any death of the injured player by +64. This comparison
conditions on later outcomes, serving only as sensitivity. The wrong
target bearing is the closest other living enemy or the actual source
if none. Spare requires an alternative. Already aligned and turned
labels use horizontal error relative to the direction between the same
two locations frozen at the original hit. Movement alone cannot reduce
this angle. There is no claim about subjective awareness or intention.

Forecasts are separate from the matching study. At +16 and +32 retain
the same quiet player with no additional gunfire or pair damage, both
members alive, and round in progress at cutoff. Only forecast clocks
are selected, never the next firefight or who returns. Fire is any
discharge by the helper in the following 64 ticks. Duel is either
player doing firearm damage to the other by original tick +128.
First requires the helper to deal that pair's first damage without
a tie. Safe requires the original shooter to kill the injured player
by firearm before the chosen helper kills that shooter by firearm and
survives through +128 or round end. Trade omits only helper survival.
Late variants require >=64 ticks from the update until that first hit
or return kill. Earlier occurrences are misses. Calls use the first
threshold crossing per round with higher score, then lower slot at
same time. Report seconds to event for correct calls. Signed gains in
call rows are realized frequency minus forecast. Audit turns counts
fire outcomes. Response windows and development checks overlap.

All forecasts know the clock, health, team resources, original damage,
current roster, recent shot and step emissions, death status and
original Xylia route opportunities. Static includes current angles,
motion and estimated sight, using wall, smoke, flash and field-of-view
approximations. Stale freezes these geometry channels at the injury.
History adds the original view, activity, movement and prior sight of
the victim. New adds changes in angle and movement toward the original
shooter. Switched means a reduction >=15 degrees into <=15. Locked
means both observations within 15. Prior shifts the new motion features
into a matched prior interval. Wrong substitutes the alternative bearing
for those angle terms only. Ridge logistic fits use scaling from each
training fold only. Primary forecast comparison is New versus History
for First at +16. Strict excludes held teams, event and map. Other
development splits overlap with strict. Positive score gains reduce
Brier. Intervals resample series, holding predictions and matches fixed.

First_shot in the change table compares a first helper gun discharge by
+32 against any in -63..-32. The quiet window between is required by
design. Switch rows contrast Switched with Locked. Raw rates use actual
outcomes, residual rows subtract the indicated held prediction, and
the interval resamples whole series across both groups. The exploratory
chain forecast for First and Safe multiplies the estimated chance of
a new duel by the chance of the outcome given that duel, fitted on
training duels only. It receives no realized duel indicator at inference.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from quincecue16 import logistic, normalize
from salalbank16 import geometry
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import expit
from teakcue16 import stats


def length(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / length(x)[..., None].clip(1)


def dot(a, b):
    return (a * b).sum(-1)


def bearing(x):
    return np.degrees(np.arctan2(x[..., 1], x[..., 0]))


def error(yaw, direction):
    return np.abs((yaw - direction + 180) % 360 - 180)


def read():
    with np.load(OUT / "salalbank-local.npz") as f:
        z = {
            k: f[k]
            for k in [
                "r",
                "e",
                "clock",
                "i",
                "j",
                "order",
                "hero",
                "threat",
                "ally",
                "signal",
                "taken",
                "dead",
                "source",
                "dt",
                "outcome",
                "won",
                "context",
            ]
        }
        g = f["geom"]
    with np.load(OUT / "refugegrid-local.npz") as f:
        e = z["e"]
        np.testing.assert_array_equal(z["r"], f["r"][e])
        np.testing.assert_array_equal(z["clock"], f["tick"][e])
        x = f["x"][e]
        offsets = f["off"]
        z.update(time=(z["clock"] - f["start"][e]) / 64, remaining=f["remaining"][e], dmg=f["dmg"][e])
    with np.load(OUT / "islegrid-local.npz") as f:
        idx = np.searchsorted(f["r"], z["r"])
        np.testing.assert_array_equal(z["r"], f["r"][idx])
        folds = {k: (f[k + "_train"][:, idx], f[k + "_test"][:, idx]) for k in ("strict", "maps", "teams", "extra")}
    r = np.arange(len(e))
    z["frame"] = development()[0].iloc[z["r"]].reset_index(drop=True)
    a = z["i"]
    b = z["j"]
    v = x[r, 4, b]
    assert np.all(v[:, 5] > 0)
    spacing = length(x[:, 5, :, :3] - v[:, None, :3])
    close = np.where(z["ally"], spacing[r[:, None], z["order"][:, :5]], np.inf).argmin(1)
    c = z["order"][r, close]
    assert np.all(c != b)
    z["helper"] = c
    z["slot"] = close
    z["fatal"] = z["taken"] == 0
    z["quiet"] = ~z["signal"][r, close, :4, 0].astype(bool).any(1)
    z["pos"] = x[r, :, c]
    z["killer"] = x[r, :, a]
    z["lost"] = z["dt"][r, close]
    z["spacing"] = spacing[r, c]
    z["anchor"] = v
    z["tick"] = {n: k for k, n in enumerate(offsets)}
    z["x"] = x
    z["folds"] = folds
    assert np.all((z["pos"][:, 5, 5] > 0) & (z["killer"][:, 5, 5] > 0))
    vc = z["threat"]
    z["firearm"] = g[r, 3, close, vc]
    z["return"] = g[r, 3, vc, close]
    z["sight"] = g[r, 2, close, z["hero"], 3]
    z["rays"] = {0: (z["firearm"], z["return"]), 16: (g[r, 5, close, vc], g[r, 5, vc, close])}
    with np.load(OUT / "xyliabank-local.npz") as f:
        np.testing.assert_array_equal(e, f["e"])
        z["route"] = f["routes"][r, 5 * close + vc % 5, 0]
    with np.load(OUT / "salalpath-local.npz") as f:
        np.testing.assert_array_equal(e, f["e"])
        z["probe"] = f["motion3"][r, close]
    u = x[:, 5]
    opposite = (np.arange(10) // 5 == a[:, None] // 5) & (np.arange(10) != a[:, None]) & (u[:, :, 5] > 0)
    gap = length(u[:, :, :3] - u[r, c, None, :3])
    rival = np.where(opposite, gap, np.inf).argmin(1)
    z["spare"] = opposite.any(1)
    z["other"] = np.where(z["spare"], rival, a)
    events(z)
    return z


def events(z):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(z["r"])
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    size = hi - lo
    k = np.repeat(np.arange(n), size)
    ids = np.arange(len(k)) + np.repeat(lo - size.cumsum() + size, size)
    dt = ev[ids, 1] - z["clock"][k]
    good = (dt >= -63) & (dt <= 128)
    k = k[good]
    dt = dt[good]
    i, j, gun, kind, hp = ev[ids[good], 2:].T
    a, b, c = (z[key][k] for key in ("i", "j", "helper"))
    fire = (kind == 2) & (gun == 1)
    hit = (kind == 0) & (hp > 0) & (gun == 1)
    kill = (kind == 1) & (gun == 1)

    def soon(test, after=0):
        valid = test & (dt > after)
        out = np.full(n, 999)
        np.minimum.at(out, k[valid], dt[valid])
        return out

    def count(test, lo, hi):
        return np.bincount(k[test & (dt > lo) & (dt <= hi)], minlength=n)

    z["fire"] = soon(fire & (i == c))
    z["hurt"] = soon(hit & (i == c) & (j == a))
    z["cost"] = soon(hit & (i == a) & (j == c))
    z["killed"] = soon(kill & (i == c) & (j == a))
    z["first"] = np.minimum(z["hurt"], z["cost"])
    np.testing.assert_array_equal(z["quiet"], count(fire & (i == c), -32, 0) == 0)
    z["prior_own"] = count(fire & (i == c), -64, -32)
    z["prior_severe"] = count(hit & (j == c), -32, 0) > 0
    z["trade"] = (z["killed"] <= 128) & (z["outcome"] == 3) & (z["source"] == z["helper"])
    z["safe"] = z["trade"] & (z["lost"] > 128)
    z["pulse"] = {}
    for age in (0, 16, 32):
        z["pulse"][age] = np.column_stack(
            [
                count(f, -32 + age, age)
                for f in (
                    fire & (i == a),
                    fire & (i == b),
                    hit & (i == a),
                    hit & (j == a),
                    hit & (j == c),
                    (kind == 3) & (i == a),
                    (kind == 3) & (i == c),
                    (kind == 3) & (i == b),
                )
            ]
        )
    print("anchors", n, z["quiet"].sum(), (z["quiet"] & z["fatal"]).sum(), flush=True)


def behavior(z):
    x = z["pos"].copy()
    r = np.arange(len(x))
    # Only the trajectory audit carries the last observed pose forward.
    # Never fill past missing samples from future observations.
    for k in range(1, x.shape[1]):
        idx = x[:, k, 5] <= 0
        x[idx, k] = x[idx, k - 1]
    z["complete"] = (z["pos"][:, 1:6, 5] > 0).all(1)
    initial = x[:, 5, :2]
    delta = z["killer"][:, 5, :2] - initial
    other = z["x"][r, 5, z["other"], :2] - initial
    er = error(x[:, :, 3], bearing(delta)[:, None])
    bad = error(x[:, :, 3], bearing(other)[:, None])
    # Frozen bearing, and separately movement toward the initial position.
    z["error"] = er
    z["bad"] = bad
    z["toward"] = dot(x[:, :, :2] - initial[:, None, :], unit(delta)[:, None, :])
    z["speed"] = length(x[:, 5, :2] - x[:, 1, :2])
    initial = z["x"][:, 5]
    c = z["helper"]
    a = z["i"]
    ta = z["killer"][:, 5, :3]
    ca = z["pos"][:, 5, :3]
    b = z["anchor"]
    separation = length(ca - ta)
    z["range"] = separation
    look = error(initial[r, a, 3], bearing(ca[:, :2] - ta[:, :2]))
    state = pd.DataFrame(
        dict(
            seconds=z["time"],
            range=np.log1p(separation),
            spacing=np.log1p(z["spacing"]),
            duel=np.log1p(length(ta - b[:, :3])),
            angle=er[:, 5],
            turn=er[:, 1] - er[:, 5],
            speed=z["speed"],
            advance=-z["toward"][:, 1],
            reverse=look,
            sight=z["sight"],
            clear=z["firearm"][:, 3],
            hp=b[:, 5],
            weapon=initial[r, a, 7],
            hero=initial[r, c, 7],
            blind=initial[r, c, 14] > 0,
            fired=z["pulse"][0][:, 1] > 0,
            gun=z["pulse"][0][:, 0].clip(max=6),
            count=z["ally"].sum(1),
            seen_before=z["prior_severe"],
        )
    )
    changes = {}
    tick = z["tick"]
    for label, lo, hi in [
        ("turn", 16, 48),
        ("early", 0, 8),
        ("quarter", 0, 16),
        ("half", 0, 32),
        ("second", 0, 64),
        ("late", 32, 64),
        ("placebo", -16, 0),
    ]:
        u, v = tick[lo], tick[hi]
        w, m = (
            (tick[-32], tick[0])
            if hi - lo == 32
            else (
                (tick[-64], tick[0])
                if hi - lo == 64
                else ((tick[-32], tick[-16]) if hi - lo == 16 else (tick[-16], tick[-8]))
            )
        )
        changes[label] = er[:, u] - er[:, v], er[:, w] - er[:, m]
    u, v = tick[16], tick[48]
    w, m = tick[-32], tick[0]
    for label, vals in (("wrong", bad), ("move", -z["toward"])):
        changes[label] = vals[:, u] - vals[:, v], vals[:, w] - vals[:, m]
    changes["clipped"] = tuple(np.clip(d, -30, 30) for d in changes["turn"])
    changes["join"] = (er[:, u] - er[:, v] >= 15) & (er[:, v] <= 15), (er[:, w] - er[:, m] >= 15) & (er[:, m] <= 15)
    changes["first_shot"] = z["fire"] <= 32, z["prior_own"] > 0
    return state, changes


def match(z, state, select):
    frame = z["frame"]
    cols = dict(
        seconds=30,
        range=0.75,
        spacing=0.65,
        duel=0.9,
        angle=30,
        turn=30,
        speed=65,
        advance=65,
        reverse=50,
        sight=1,
        clear=1,
        hp=60,
        weapon=3500,
        hero=3500,
        blind=1,
        fired=1,
        gun=3,
        count=1.4,
        seen_before=1,
    )
    f = state[list(cols)].to_numpy(float) / np.array(list(cols.values()))
    pair = []
    for _, idx in frame.groupby(["series", "map", z["j"] < 5]).indices.items():
        a = idx[select[idx] & z["fatal"][idx]]
        b = idx[select[idx] & ~z["fatal"][idx]]
        if len(a) * len(b) == 0:
            continue
        dist = cdist(f[a], f[b], "sqeuclidean")
        dist[z["r"][a, None] == z["r"][b]] = 1e7
        i, j = linear_sum_assignment(dist)
        val = dist[i, j]
        ok = val < 1e7
        pair.extend(zip(a[i[ok]], b[j[ok]], val[ok], strict=True))
    a, b, cost = map(np.asarray, zip(*pair, strict=True))
    assert np.all(z["r"][a] != z["r"][b])
    np.testing.assert_array_equal(frame.series.to_numpy()[a], frame.series.to_numpy()[b])
    return a, b, cost


def comparisons(z, frame, changes, rows):
    q = z["quiet"] & z["complete"]
    for name, select in dict(
        all=q,
        ct=q & (z["j"] >= 5),
        outside=q & (z["error"][:, 5] > 20),
        hidden=q & (z["firearm"][:, 3] == 0),
        spare=q & z["spare"],
        no_follow=q & (z["fatal"] | (z["taken"] > 64)),
    ).items():
        a, b, cost = match(z, frame, select)
        print("match", name, len(a), np.median(cost).round(2), (z["taken"][b] <= 64).sum(), flush=True)

        def contrast(task, key, after, before, a=a, b=b, name=name):
            u, v = after.astype(float), before.astype(float)
            diff = (u[a] - v[a]) - (u[b] - v[b])
            item = dict(
                task=task,
                scope=name,
                label=key,
                n=len(a),
                post=u[a].mean(),
                pre=v[a].mean(),
                control=u[b].mean(),
                prior=v[b].mean(),
                gain=diff.mean(),
                **stats(z["frame"].iloc[a], diff),
            )
            rows.append(item)
            if task == "change" and key in ("turn", "early", "wrong", "join", "move", "first_shot"):
                print(
                    name,
                    key,
                    np.round(
                        [item[k] for k in ("post", "pre", "control", "prior", "gain", "series_low", "series_high")], 3
                    ),
                )

        for key, (after, before) in changes.items():
            contrast("change", key, after, before)
        if name == "all":
            for col in frame:
                contrast("balance", col, frame[col].to_numpy(), np.zeros(len(frame)))


def compute(z, age):
    n = len(z["r"])
    r = np.arange(n)
    c = z["helper"]
    a = z["i"]
    b = z["j"]
    k = z["tick"][age]
    x = z["x"][:, k]
    live = x[:, :, 5] > 0
    eligible = z["quiet"] & z["complete"] & (z["fire"] > age) & (z["first"] > age) & (z["remaining"] > age)
    eligible &= (z["lost"] > age) & (z["dead"] > age) & live[r, c] & live[r, a]
    # Fresh rays at a half-second update, using only current state.
    if age not in z["rays"]:
        use = np.flatnonzero(eligible)
        times = (z["time"][use] + age / 64)[:, None]
        v = geometry(z["frame"], x[use, None], use, times)[:, 0]
        fg = np.zeros((n, 8))
        ret = np.zeros((n, 8))
        fg[use] = v[np.arange(len(use)), c[use], a[use]]
        ret[use] = v[np.arange(len(use)), a[use], c[use]]
        z["rays"][age] = fg, ret
    # No helper gunfire, no opposing pair damage through this observation.
    active = ~live[r, b]
    same = (z["j"] // 5)[:, None] == np.arange(10) // 5
    team = (live & same).sum(1)
    opponents = live.sum(1) - team
    route = z["route"][:, [1, 5, 7, 11]]
    f = x[r, c]
    s = x[r, a]
    slot = np.arange(10)
    other = (slot != a[:, None]) & ~same & live
    dist = length(x[:, :, :3] - f[:, None, :3])
    alt = np.where(other, np.exp(-dist / 500), 0).max(1)
    actor = np.c_[
        z["time"],
        z["j"] < 5,
        team,
        opponents,
        z["fatal"],
        active,
        z["dmg"].clip(0, 105),
        f[:, [5, 7, 8, 9, 14]],
        s[:, [5, 8, 14]],
        z["pulse"][age][:, [0, 1, 3, 4, 5, 6]],
        np.exp(-z["spacing"] / 450),
        route,
        alt,
    ]

    def current(now, g, back):
        actor = z["tick"][now]
        obs = z["x"][:, actor]
        before = z["x"][:, z["tick"][now - 16]]
        vec = unit(obs[r, a, :3] - obs[r, c, :3])
        motion = obs[:, :, :3] - before[:, :, :3]
        speed = length(motion[r, c]).clip(0, 64)
        approach = dot(motion[r, c], vec).clip(-64, 64)
        spread = dot(motion[r, a], vec).clip(-64, 64)
        return np.c_[speed, approach, spread, g[:, [0, 1, 2, 3, 4, 6]], back[:, [3, 4, 6]]]

    stage = current(age, *z["rays"][age])
    old = current(0, *z["rays"][0])
    init = z["firearm"]
    static = np.c_[actor, stage]
    history = np.c_[static, old[:, [3, 6, 7, 8]], z["sight"], z["speed"], z["pulse"][0][:, [0, 1, 5, 6]]]

    def turn(deviation, offset):
        mid = z["tick"][offset]
        start = z["tick"][offset - age]
        first = deviation[:, start]
        last = deviation[:, mid]
        gain = first - last
        facing = last <= 15
        align = facing & (gain >= 15)
        locked = facing & (first <= 15)
        progress = z["toward"][:, mid] - z["toward"][:, start]
        return np.c_[
            np.clip(gain, -30, 30),
            facing,
            align,
            locked,
            align * z["fatal"],
            locked * z["fatal"],
            progress.clip(-125, 125),
            np.exp(-last / 10) * np.maximum(progress, 0).clip(max=125),
        ]

    reaction = turn(z["error"], age)
    fields = dict(
        static=static,
        stale=np.c_[actor, old],
        history=history,
        new=np.c_[history, reaction],
        prior=np.c_[history, turn(z["error"], 0)],
        wrong=np.c_[history, turn(z["bad"], age)],
    )
    assert all(np.isfinite(x).all() for x in fields.values())
    hit = z["hurt"] < z["cost"]
    live_return = z["safe"]
    # Only terminal events through +128, even at the later update.
    labels = dict(
        first=hit,
        fire=z["fire"] <= age + 64,
        duel=z["first"] <= 128,
        safe=live_return,
        late_first=hit & (z["hurt"] >= age + 64),
        late_safe=live_return & (z["killed"] >= age + 64),
    )
    for key in ("first", "safe", "late_first", "late_safe"):
        assert not (labels[key] & eligible & (z["fire"] <= age)).any()
    turn_in = reaction[:, 2] > 0
    aligned = reaction[:, 3] > 0
    unconverged = (z["error"][:, 5] > 15) & (z["error"][:, k] > 15)
    groups = dict(
        all=eligible,
        ct=eligible & (b >= 5),
        loss=eligible & z["fatal"],
        still=eligible & ~active,
        switched=eligible & turn_in,
        locked=eligible & aligned,
        off=eligible & unconverged,
        outside=eligible & (z["error"][:, 5] > 20),
        spare=eligible & z["spare"],
        hidden=eligible & (init[:, 3] == 0) & (z["rays"][age][0][:, 3] == 0),
    )
    print(
        "cohort",
        age,
        eligible.sum(),
        [y[eligible].sum() for y in labels.values()],
        groups["switched"].sum(),
        groups["locked"].sum(),
        flush=True,
    )
    return labels, groups, fields


def evaluate(z, age, labels, groups, fields, split, rows):
    train, test = z["folds"][split]
    take = groups["all"]
    use = test.any(0) & take
    # Reuse fold-specific feature scaling across outcomes.
    fits = {}
    for name in fields:
        if name in ("history", "new"):
            keys = list(labels) if split == "strict" else ["first", "safe", "fire", "duel"]
        elif split != "strict":
            continue
        elif name in ("static", "stale"):
            keys = ["first", "fire", "safe", "duel"]
        else:
            keys = ["first", "safe", "fire"]
        for key in keys:
            fits.setdefault(key, {})[name] = np.zeros(len(use))
    chain = {k: np.zeros(len(use)) for k in ("first", "safe")}
    assert np.all((~labels["safe"] | labels["duel"])[take])
    for fit, te in zip(train, test, strict=True):
        fit = fit & take
        te = te & take
        if not te.any():
            continue
        assert not (te & fit).any()
        for name, x in fields.items():
            keys = [k for k in fits if name in fits[k]]
            if not keys:
                continue
            f = normalize(x, fit)
            tr, held = f[fit], f[te]
            for key in keys:
                fits[key][name][te] = expit(held @ logistic(tr, labels[key][fit], penalty=80))
            if name == "new":
                duel = fit & labels["duel"]
                m = normalize(x, duel)
                for key in chain:
                    cond = expit(m[te] @ logistic(m[duel], labels[key][duel], penalty=80))
                    chain[key][te] = fits["duel"]["new"][te] * cond
    qs = {}
    for key, y in labels.items():
        if key not in fits:
            continue
        p = fits[key]
        if key in chain:
            p["chain"] = chain[key]
        names = list(p)
        qs[key] = p
        for ref in names:
            if ref == "new":
                continue
            for tag, scope in groups.items():
                if tag != "all" and not (ref == "history" and split == "strict" and key in ("first", "safe", "fire")):
                    continue
                q = use & scope
                obs = y[q]
                current = p["new"][q]
                prior = p[ref][q]
                diff = (obs - prior) ** 2 - (obs - current) ** 2
                bins = np.searchsorted([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7], current)
                ece = np.abs(np.bincount(bins, weights=obs - current)).sum() / len(obs)
                rows.append(
                    dict(
                        task="score",
                        age=age,
                        scope=tag,
                        split=split,
                        label=key,
                        model="new",
                        ref=ref,
                        n=q.sum(),
                        events=obs.sum(),
                        rate=obs.mean(),
                        forecast=current.mean(),
                        ece=ece,
                        score=np.mean((obs - current) ** 2),
                        prior_score=np.mean((obs - prior) ** 2),
                        gain=diff.mean(),
                        **stats(z["frame"].iloc[q], diff),
                    )
                )
                if tag == "all" and (ref == "history" or (key == "first" and split == "strict")):
                    print(
                        "score",
                        age,
                        split,
                        key,
                        ref,
                        obs.sum(),
                        np.round(
                            [rows[-1][f] for f in ("prior_score", "score", "gain", "series_low", "series_high")], 6
                        ),
                        flush=True,
                    )
    return qs


def summarize(z, age, labels, groups, p, rows):
    d = z["frame"]
    for name, scope in groups.items():
        rows.append(
            dict(
                task="audit",
                age=age,
                scope=name,
                n=scope.sum(),
                loss=z["fatal"][scope].sum(),
                hits=labels["first"][scope].sum(),
                turns=labels["fire"][scope].sum(),
                trade=z["trade"][scope].sum(),
                safe=z["safe"][scope].sum(),
                late=labels["late_safe"][scope].sum(),
                lost=(z["lost"][scope] <= 128).sum(),
                duel=labels["duel"][scope].sum(),
                win=z["won"][scope].sum(),
            )
        )
    for key, y in labels.items():
        timing = z[
            dict(first="hurt", fire="fire", duel="first", safe="killed", late_first="hurt", late_safe="killed")[key]
        ]
        for name, scores in p[key].items():
            if name not in ("new", "static", "history", "chain"):
                continue
            for level in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
                choices = np.flatnonzero(groups["all"] & (scores >= level))
                if not len(choices):
                    continue
                order = np.lexsort((z["helper"][choices], -scores[choices], z["clock"][choices], z["r"][choices]))
                ix = choices[order]
                ix = ix[np.r_[True, np.diff(z["r"][ix]) != 0]]
                good = ix[y[ix]]
                delay = (timing[good] - age) / 64
                assert (delay > 0).all()
                miss = y[ix] - scores[ix]
                rows.append(
                    dict(
                        task="call",
                        age=age,
                        model=name,
                        label=key,
                        threshold=level,
                        n=len(ix),
                        events=len(good),
                        rate=y[ix].mean(),
                        forecast=scores[ix].mean(),
                        gain=miss.mean(),
                        lead=np.median(delay) if len(good) else np.nan,
                        second=(delay >= 1).sum(),
                        safe=z["safe"][ix].sum(),
                        lost=(z["lost"][ix] <= 128).sum(),
                        **stats(d.iloc[ix], miss),
                    )
                )
    contrast(z, age, labels, groups, p, rows)
    if age == 32:
        for k in ("switched", "locked"):
            for good in (True, False):
                q = groups[k] & z["fatal"] & (labels["safe"] == good)
                values = p["safe"]["new"]
                ix = np.flatnonzero(q)
                for h in ix[np.argsort(-values[ix])[:2]]:
                    meta = d.iloc[h]
                    print(
                        "case",
                        k,
                        good,
                        z["r"][h],
                        z["clock"][h],
                        meta.demo,
                        meta["round"],
                        z["i"][h],
                        z["j"][h],
                        z["helper"][h],
                        np.round(z["error"][h, [5, 7, 9]], 2),
                        z["fire"][h],
                        z["hurt"][h],
                        z["cost"][h],
                        z["killed"][h],
                        z["lost"][h],
                        np.round([p[u]["new"][h] for u in ("first", "fire", "safe")], 3),
                        flush=True,
                    )


def contrast(z, age, labels, groups, p, rows):
    series, idx = np.unique(z["frame"].series, return_inverse=True)
    n = len(series)
    draw = np.random.default_rng(437).multinomial(n, np.ones(n) / n, size=3000)
    for name, sel in dict(all=groups["all"], ct=groups["ct"], death=groups["loss"], hidden=groups["hidden"]).items():
        a = groups["switched"] & sel
        b = groups["locked"] & sel
        for key in ("first", "safe", "fire", "duel"):
            for method in ("raw", "static", "history", "new"):
                val = labels[key].astype(float)
                if method != "raw":
                    val -= p[key][method]
                means = []
                for keep in (a, b):
                    sums = draw @ np.bincount(idx, keep * val, minlength=n)
                    count = draw @ np.bincount(idx, keep, minlength=n)
                    means.append(sums / np.where(count > 0, count, np.nan))
                ci = np.nanpercentile(means[0] - means[1], [2.5, 97.5])
                rows.append(
                    dict(
                        task="switch",
                        age=age,
                        scope=name,
                        label=key,
                        model=method,
                        n=a.sum(),
                        controls=b.sum(),
                        post=val[a].mean(),
                        control=val[b].mean(),
                        gain=val[a].mean() - val[b].mean(),
                        series_n=n,
                        series_low=ci[0],
                        series_high=ci[1],
                    )
                )


def main():
    z = read()
    frame, changes = behavior(z)
    rows = []
    comparisons(z, frame, changes, rows)
    for age in (16, 32):
        labels, groups, fields = compute(z, age)
        for split in ("strict", "maps", "teams", "extra"):
            p = evaluate(z, age, labels, groups, fields, split, rows)
            if split == "strict":
                summarize(z, age, labels, groups, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "nectarcue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
