"""Orchid. Can another opponent catch a quiet trader before the original duel?

At each Iris gun death, choose the living victim teammate nearest to the
killer who has not discharged a gun in the last 32 ticks (cutoff included).
Retain the name for a second read at +32 ticks if still quiet throughout,
both still alive, round active and no prior qualifying contact. All clocks
end at +128 or round end. No future death, contact or duration eligibility.

Third means any other enemy damages the named player with a firearm before
the player and original killer exchange firearm HP in either direction.
Pair requires that exchange first. Exact ties and no event count as neither.
This race ignores shots at others, and continues even if a different player
kills the original killer. Safe separately requires the named player to
kill the original killer with a gun and survive to the endpoint. Delayed
targets require strictly over one second of lead. Earlier events are misses.

Primary strict binary Brier for Third at the kill. Project vs Static adds
wall-clipped forward movement into crossfire to current mutual sight, gun
activity, aim, actions, readiness and moving navigation opportunities against
all opponents. Probe the last 16 ticks' horizontal velocity for up to one
second at four steps. Freeze all enemies. Test sight to projected head or
torso, approximating active smoke by ellipsoids. Reverse mirrors movement.
Flat omits facing alignment on projected lines. Pair_only has original
killer geometry plus counts and player context. Stale uses only kill-time
features on the exact refreshed rows with the same refreshed labels.
Nav probes always refer to the death tick. No actual perception, intention,
feasible travel or causation is identified.

Present means at least one other opponent has a nominal view of the
selected player. Newline means no such view now, but a future ray opens
under projection. Crossfire requires an open geometric line from both
the killer and a different opponent to the same projected location.
Survival conditions retrospectively on actual trades to study subsequent
loss by +128 or round end. Fits use only cutoff data. Descriptive time
strata use realized trade delay and have no prospective interpretation.

Actor rows use a conditional softmax fit among other opponents alive at
the read. Score identity among hits only and joint identity plus null
across clocks, using the same Project third-party probability, forced
to zero without alternatives. If several opponents land that first hit,
assign to the lower slot. Call actor counts give correct names using Fit,
nearest enemy, present aim and sight, or projected sight and readiness.
Fit uses the all-time third-party name model even for delayed alerts.
The actor counts are subsets of correctly called Third events.

Development only. All other endpoints and panels exploratory. Refit logistic
ridge on each training fold only. Sides, events and maps are excluded together
in strict. Separate endpoints are binary probabilities, not a normalized
multiclass forecast. Positive gain = Brier reduction. Paired resampling uses
whole series with predictions fixed. Alerts are the first threshold crossing
per round and target, ties to greater score then lower killer slot. The same
round can contribute several observations outside alert summaries.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from gentiancue16 import frames
from iriscue16 import OUT, data, stats
from jasminecue16 import history
from magnoliacue16 import aim, dot, forecast_data, unit
from quincecue16 import logistic, normalize
from redbudcue16 import identity
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured


def labels(t):
    r = t["r"]
    n = len(r)
    q = np.arange(n)
    a = t["hero"]
    x = t["x"]
    quiet = t["mates"] & (t["events"][:, :, 0] == 0)
    near = np.linalg.norm(x[:, :, :3] - x[q, a, None, :3], axis=-1)
    b = np.argmin(np.where(quiet, near, np.inf), axis=1)
    b = np.where(quiet.any(1), b, np.argmax(t["mates"], axis=1))
    ev = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    size = hi - lo
    k = np.repeat(q, size)
    ix = np.arange(len(k)) + np.repeat(lo - size.cumsum() + size, size)
    dt = ev[ix, 1] - t["origin"][k]
    use = (dt > 0) & (dt <= 128)
    k, dt = k[use], dt[use]
    i, j, gun, kind, hp = ev[ix[use], 2:].T
    hit = (kind == 0) & (gun == 1) & (hp > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)

    def soon(mask):
        ok = mask & hit
        v = np.full(n, 999)
        np.minimum.at(v, k[ok], dt[ok])
        return v

    outgoing = soon((i == b[k]) & (j == a[k]))
    incoming = soon((i == a[k]) & (j == b[k]))
    pair = np.minimum(outgoing, incoming)
    thirdmask = (j == b[k]) & (i != a[k])
    third = soon(thirdmask)
    other = np.full(n, 10)
    ok = thirdmask & hit & (dt == third[k])
    np.minimum.at(other, k[ok], i[ok])
    trade = np.where(t["trader"] == b, t["finish"], 999)
    death = t["death"][q, b]
    safe = np.where(death > 128, trade, 999)
    assert (outgoing <= trade).all()
    t.update(
        b=b,
        third=third,
        pair=pair,
        other=other,
        quiet=quiet.any(1),
        trade=trade,
        loss=death,
        safe=safe,
        outgoing=outgoing,
        incoming=incoming,
    )


def project(df, x, prev, a, b, enemy):
    n = len(a)
    head = x[:, :, :3].copy()
    chest = x[:, :, :3].copy()
    head[:, :, 2] += 64 - 18 * x[:, :, 11]
    chest[:, :, 2] += 45 - 14 * x[:, :, 11]
    r = np.arange(n)
    v = x[r, b, :3] - prev[r, b, :3]
    v[:, 2] = 0
    v /= np.linalg.norm(v, axis=-1, keepdims=True).clip(min=62.5) / 62.5
    look = aim(x)
    smoke = clouds(df)
    value = np.zeros((n, 2, 4, 10, 4), "f")
    for name, sub in df.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for di, sign in enumerate((1, -1)):
            rows = sub[np.linalg.norm(v[sub], axis=-1) > 2]
            for step in range(4):
                if not len(rows):
                    break
                delta = sign * v[rows]
                p = head[rows, b[rows]] + step * delta
                c = chest[rows, b[rows]] + step * delta
                valid = clear(scene, p, p + delta) & clear(scene, c, c + delta)
                rows = rows[valid]
                k, j = np.where(enemy[rows])
                if not len(k):
                    break
                ix = rows[k]
                start = head[ix, j]
                end = (c + delta)[valid][k]
                top = (p + delta)[valid][k]
                open_ = clear(scene, start, end) | clear(scene, start, top)
                open_ &= ~obscured(smoke, ix, start, end)
                ray = unit(end - start)

                def align(src, direction):
                    angle = np.rad2deg(np.arccos(dot(src, direction).clip(-1, 1)))
                    return np.exp(-angle / 15)

                danger = align(look[ix, j], ray) * (x[ix, j, 14] <= 0) * (x[ix, j, 9] <= 0) * (x[ix, j, 8] > 0)
                facing = align(look[ix, b[ix]], -ray)
                toward = unit(chest[ix, a[ix]] - end)
                wide = dot(toward, -ray) < np.cos(np.pi / 6)
                value[ix, di, step, j] = open_[:, None] * np.column_stack([np.ones(len(ix)), danger, facing, wide])
        del mesh, scene, tri

    def summary(di):
        allv = value[:, di]
        killer = allv[r, :, a]
        allv[r, :, a] = 0
        worst = allv.max(axis=2)
        anyline = worst[:, :, 0]
        cross = anyline * killer[:, :, 0]
        discount = np.exp(-np.arange(4) / 3)

        def high(x):
            return (x * discount).max(1)

        first_k = np.where(killer[:, :, 0] > 0, np.arange(4), 4).min(1)
        first_o = np.where(anyline > 0, np.arange(4), 4).min(1)
        flat = np.c_[
            high(anyline), anyline.mean(1), high(cross), high(worst[:, :, 3]), first_o < first_k, high(killer[:, :, 0])
        ]
        return flat, np.c_[
            flat,
            high(worst[:, :, 1]),
            high(worst[:, :, 2]),
            high(worst[:, :, 1] * killer[:, :, 2]),
            high(worst[:, :, 1] * (1 - worst[:, :, 2])),
            high(killer[:, :, 2]),
        ]

    flat, forward = summary(0)
    _, backward = summary(1)
    # Rank third opponents using only current geometry at projected endpoints.
    # summary has zeroed the original killer. Break ties by lower slot.
    risk = value[:, 0, :, :, 0] + value[:, 0, :, :, 1]
    risk = (risk * np.exp(-np.arange(4) / 3)[None, :, None]).max(1)
    weighted = value * np.exp(-np.arange(4) / 3)[None, None, :, None, None]
    return forward, backward, flat, risk, weighted.max(axis=2)


def features(z, t, g, sel, age):
    h = t["h"][sel]
    a = t["hero"][sel]
    b = t["b"][sel]
    row = np.arange(len(h))
    ix = 3 + age // 8
    x = z["grid"][h, ix]
    prev = z["grid"][h, ix - 2]
    now = g[h, age // 8]
    df = t["frame"].iloc[sel].reset_index(drop=True)
    df["seconds"] += age / 64
    enemy = (np.arange(10) // 5 == a[:, None] // 5) & (x[:, :, 5] > 0)
    assert np.all(enemy[row, a]) and np.all(x[row, b, 5] > 0)
    other = enemy & (np.arange(10) != a[:, None])
    ev = history(z, t, age)[sel]
    motion = x[:, :, :3] - prev[:, :, :3]
    distance = np.linalg.norm(x[:, :, :3] - x[row, b, None, :3], axis=2)
    close = np.exp(-distance / 600)
    slot = np.arange(10)
    src = slot[None, :] * 5 + b[:, None] % 5
    nav = z["paths"][h[:, None], src, 0]
    nd = z["paths"][h[:, None], 5 * b[:, None] + slot[None, :] % 5, 0]
    heading = unit(x[row, b, None, :3] - x[:, :, :3])
    arrival = dot(heading, motion - motion[row, b, None])
    pct = np.linalg.norm(motion, axis=2)
    toward = dot(heading, -motion[row, b, None])
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] <= 0) & (x[:, :, 14] <= 0)
    incoming = now[row, :, b]
    outgoing = now[row, b]
    pair = np.c_[
        enemy.sum(1),
        (x[:, :, 5] > 0).sum(1),
        b // 5,
        x[row, b][:, [5, 7, 8, 9, 14]],
        x[row, a][:, [5, 7, 8, 9, 14]],
        ev[row, a, :4],
        ev[row, b, 1:4],
        close[row, a],
        pct[row, b],
        pct[row, a],
        toward[row, a],
        arrival[row, a],
        outgoing[row, a, :7],
        incoming[row, a, :7],
        nav[row, a][:, [1, 2, 3, 7, 11]],
        nd[row, a][:, [1, 2, 3, 7, 11]],
    ]
    v = incoming[:, :, 3]
    allied = outgoing[:, :, 3]
    cross = (v * other).sum(1)
    wide = dot(heading, heading[row, a, None]) < np.cos(np.pi / 6)

    def best(y):
        return np.where(other, y, 0).max(axis=1)

    static = np.c_[
        pair,
        cross,
        cross * incoming[row, a, 3],
        best(wide * v),
        best(close),
        best(close * ready),
        best(v * ready),
        best(allied),
        best(v * (1 - allied)),
        best(incoming[:, :, 4]),
        best(incoming[:, :, 6]),
        best(incoming[:, :, 7]),
        best(outgoing[:, :, 6]),
        best(incoming[:, :, 1]),
        best(incoming[:, :, 2]),
        best(close * ev[:, :, 0]),
        best(ev[:, :, 0] * v),
        best(ev[:, :, 1] * close),
        best(v * ev[:, :, 2]),
        best(close * toward),
        best(close * arrival),
        best(close * pct),
        best(nav[:, :, 1]),
        best(nav[:, :, 5]),
        best(nav[:, :, 7]),
        best(nav[:, :, 11]),
        best(nd[:, :, 3]),
        best(nd[:, :, 5]),
    ]
    fwd, back, flat, risk, per = project(df, x, prev, a, b, enemy)
    models = dict(
        pair_only=pair, static=static, project=np.c_[static, fwd], reverse=np.c_[static, back], flat=np.c_[static, flat]
    )
    flags = dict(
        present=cross > 0,
        newline=(cross == 0) & (fwd[:, 0] > 0),
        crossfire=fwd[:, 2] > 0,
        facing=fwd[:, 6] > 0.1,
        killer=incoming[row, a, 3] > 0,
    )
    names = dict(
        project=np.where(other, risk + 0.001 * close, -1).argmax(1),
        near=np.where(other, close, -1).argmax(1),
        sight=np.where(other, incoming[:, :, 6] + 0.1 * v + 0.001 * close, -1).argmax(1),
    )
    acting = np.concatenate(
        [
            incoming,
            outgoing,
            ev[:, :, :4],
            nav[:, :, [1, 5, 7, 11]],
            nd[:, :, [3, 7]],
            np.stack([wide, close, toward, arrival, pct, x[:, :, 5], ready], axis=-1),
        ],
        axis=2,
    )
    actor = dict(
        static=acting,
        project=np.concatenate([acting, per[:, 0]], axis=2),
        reverse=np.concatenate([acting, per[:, 1]], axis=2),
    )
    return models, flags, names, actor, other


def cohort(z, t, age):
    q = np.arange(len(t["r"]))
    at = (
        t["quiet"]
        & (z["remaining"][t["h"]] > age)
        & (t["pair"] > age)
        & (t["third"] > age)
        & (t["loss"] > age)
        & (t["death"][q, t["hero"]] > age)
        & (history(z, t, age)[q, t["b"], 0] == 0)
    )
    if age == 0:
        assert np.array_equal(at, t["quiet"])
    return at


def fit(z, h, models, y, split):
    train = z["train"][split][:, h]
    test = z["test"][split][:, h]
    held = test.any(0)
    assert test.sum(0).max() == 1 and not (train & test).any()
    scores = {}
    for name in models:
        if name in ("static", "project"):
            keys = list(y) if split == "strict" else ["third", "pair", "safe"]
        elif split != "strict":
            continue
        elif name in ("reverse", "flat"):
            keys = ["third", "pair"]
        elif name == "stale":
            keys = ["third", "pair", "safe", "delay"]
        else:
            keys = ["third", "pair", "safe"]
        for key in keys:
            scores.setdefault(key, {})[name] = np.zeros(len(h))
    for tr, te in zip(train, test, strict=True):
        if not te.any():
            continue
        for name, x in models.items():
            keys = [key for key, v in scores.items() if name in v]
            if not keys:
                continue
            f = normalize(x, tr)
            a, b = f[tr], f[te]
            for key in keys:
                scores[key][name][te] = expit(b @ logistic(a, y[key][tr], penalty=80))
    return held, scores


def calls(frame, age, t, y, lag, key, v, names, rows):
    r = t["r"]
    cuts = {
        "third": [0.1, 0.2, 0.4],
        "pair": [0.25, 0.5],
        "delay": [0.05, 0.1, 0.2],
        "safe": [0.15, 0.3],
        "late_safe": [0.05, 0.1, 0.2],
    }
    for cut in cuts[key]:
        for method in ("project", "static"):
            p = v[method]
            order = np.lexsort((t["hero"], -p, t["origin"], r))
            cand = order[p[order] >= cut]
            q = cand[np.unique(r[cand], return_index=True)[1]]
            if not len(q):
                continue
            hits = q[y[q]]
            late = hits[lag[hits] - age > 64]
            if key in ("third", "delay"):
                correct = {strategy: (who[hits] == t["other"][hits]).sum() for strategy, who in names.items()}
            else:
                correct = {}
            rows.append(
                dict(
                    task="call",
                    split="strict",
                    age=age,
                    label=key,
                    model=method,
                    cut=cut,
                    n=len(q),
                    events=len(hits),
                    late=len(late),
                    rate=y[q].mean(),
                    forecast=p[q].mean(),
                    lead=np.mean((lag[hits] - age) / 64) if len(hits) else np.nan,
                    wrong=len(q) - len(hits),
                    **{"actor_" + k: v for k, v in correct.items()},
                )
            )
            if method == "project" and ((key == "third" and cut == 0.2) or (key == "safe" and cut == 0.15)):
                for tag, ids in (("hit", late), ("miss", q[~y[q]])):
                    if not len(ids):
                        continue
                    examples = ids[np.argsort(-p[ids])[:3]]
                    for i in examples:
                        row = frame.iloc[i]
                        print(
                            "example",
                            age,
                            key,
                            tag,
                            row["map"],
                            row["series"],
                            row["demo"],
                            row["round"],
                            round(row["seconds"] + age / 64, 3),
                            "prob",
                            round(p[i], 3),
                            round(v["static"][i], 3),
                            "proposed",
                            names["project"][i],
                            "r,tick,killer,focus,other,third,pair,trade,loss",
                            *(t[k][i] for k in ("r", "origin", "hero", "b", "other", "third", "pair", "trade", "loss")),
                            flush=True,
                        )


def survival(frame, t, flags, models, z, age, rows):
    # Exploratory conditional diagnostic, not a forecast that a trade occurs.
    q = t["trade"] < 999
    cf = flags["crossfire"][q]
    delay = t["trade"][q] - age
    loss = t["loss"][q] < 999
    h = t["h"][q]
    train = z["train"]["strict"][:, h]
    test = z["test"]["strict"][:, h]
    traded = frame.iloc[q].reset_index(drop=True)
    predictions = {}
    for key in ("static", "project", "reverse"):
        x = models[key][q]
        p = np.zeros(len(h))
        for fit, te in zip(train, test, strict=True):
            if te.any():
                f = normalize(x, fit)
                p[te] = expit(f[te] @ logistic(f[fit], loss[fit], penalty=80))
        predictions[key] = p
    for label, take in dict(
        all=np.ones(len(h), bool), early=delay <= 32, middle=(delay > 32) & (delay <= 64), later=delay > 64
    ).items():
        for flag in (False, True):
            obs = take & (cf == flag)
            if not obs.any():
                continue
            rows.append(
                dict(
                    task="survival",
                    age=age,
                    split="strict",
                    scope=label,
                    model="cross" if flag else "no_cross",
                    n=obs.sum(),
                    events=loss[obs].sum(),
                    rate=loss[obs].mean(),
                    forecast=predictions["project"][obs].mean(),
                    expected=predictions["static"][obs].mean(),
                    lead=delay[obs].mean() / 64,
                )
            )
    for ref in ("static", "reverse"):
        u, v = predictions[ref], predictions["project"]
        delta = (u - loss) ** 2 - (v - loss) ** 2
        rows.append(
            dict(
                task="survival_score",
                split="strict",
                scope="trade",
                age=age,
                ref=ref,
                model="project",
                n=len(v),
                events=loss.sum(),
                score=np.mean((v - loss) ** 2),
                base=np.mean((u - loss) ** 2),
                gain=delta.mean(),
                **stats(traded, delta),
            )
        )
    if age == 0:
        picks = np.flatnonzero(q)[cf & loss]
        for k in picks[:4]:
            f = frame.iloc[k]
            print(
                "traded loss",
                f["demo"],
                f["round"],
                f["seconds"],
                *(t[key][k] for key in ("r", "origin", "hero", "b", "other", "third", "pair", "trade", "loss")),
                flush=True,
            )


def actor_score(frame, w, z, age, models, who, y, mass, rows):
    # Learn which intervening opponent conditional on Third, then integrate
    # with a common held occurrence probability for all clocks.
    valid = who["ok"]
    live = valid.any(1)
    h = w["h"]
    train = z["train"]["strict"][:, h]
    test = z["test"]["strict"][:, h]
    outcome = w["other"]
    spec = dict(yes=y, ok=valid, outcome=outcome)
    assert valid[np.flatnonzero(y), outcome[y]].all()
    prob = {}
    for key, x in models.items():
        mix = np.zeros_like(valid, dtype=float)
        for fit, te in zip(train, test, strict=True):
            active = te & live
            if active.any():
                mix[active] = identity(x, fit, active, spec)
        np.testing.assert_allclose(mix.sum(1), live.astype(float), atol=1.0e-7)
        prob[key] = mix
    truth = y[:, None] & (np.arange(10) == outcome[:, None])
    p = mass * live
    predicted = prob["project"].argmax(1)
    who["fit"] = predicted
    for ref in ("static", "reverse"):
        for label, sel in (("all", np.ones(len(y), bool)), ("events", y)):

            def score(m, label=label, sel=sel):
                if label == "events":
                    return ((prob[m] - truth) ** 2).sum(1)[sel]
                return ((p[:, None] * prob[m] - truth) ** 2).sum(1) + (p - y) ** 2

            a, b = score(ref), score("project")
            rows.append(
                dict(
                    task="actor",
                    age=age,
                    split="strict",
                    scope=label,
                    model="project",
                    ref=ref,
                    n=sel.sum(),
                    events=y.sum(),
                    actor_fit=(predicted[y] == outcome[y]).sum(),
                    actor_base=(prob[ref].argmax(1)[y] == outcome[y]).sum(),
                    score=b.mean(),
                    base=a.mean(),
                    gain=(a - b).mean(),
                    **stats(frame.iloc[sel], a - b),
                )
            )


def evaluate(z, t, sel, models, flags, names, age, rows, actor, valid):
    frame = t["frame"].iloc[sel].reset_index(drop=True)
    w = {k: t[k][sel] for k in ("r", "origin", "hero", "b", "other", "third", "pair", "trade", "loss", "safe", "h")}
    third, pair, safe = (w[k] for k in ("third", "pair", "safe"))
    y = dict(
        third=third < pair,
        pair=pair < third,
        safe=safe < 999,
        delay=(third < pair) & (third > age + 64),
        late_safe=(safe < 999) & (safe > age + 64),
    )
    lag = dict(third=third, pair=pair, safe=safe, delay=third, late_safe=safe)
    blocked = (third < pair) & (third < 999)
    for tag, scope in dict(
        all=np.ones(len(third), bool), **flags, third_first=blocked, pair_first=pair < third
    ).items():
        q = scope
        survived = (w["trade"] < 999) & (w["loss"] > 128)
        assert np.array_equal(y["safe"], survived)
        rows.append(
            dict(
                task="cohort",
                scope=tag,
                age=age,
                n=q.sum(),
                third=y["third"][q].sum(),
                pair=y["pair"][q].sum(),
                late=y["delay"][q].sum(),
                ties=((third == pair) & (third < 999))[q].sum(),
                trade=(w["trade"][q] < 999).sum(),
                safe=survived[q].sum(),
                dead=(w["loss"][q] < 999).sum(),
            )
        )
    survival(frame, w, flags, models, z, age, rows)
    for split in ("strict", "maps", "teams", "extra"):
        held, scores = fit(z, w["h"], models, y, split)
        if split == "strict":
            learned = {"ok": valid}
            actor_score(frame, w, z, age, actor, learned, y["third"], scores["third"]["project"], rows)
            names["fit"] = learned["fit"]
        for key, bank in scores.items():
            for ref, old in bank.items():
                if ref == "project":
                    continue
                scopes = {"all": held}
                if split == "strict" and ref == "static" and key in ("third", "pair", "safe"):
                    scopes.update(flags)
                for tag, q in scopes.items():
                    if not q.any():
                        continue
                    truth = y[key][q]
                    new = bank["project"][q]
                    diff = (old[q] - truth) ** 2 - (new - truth) ** 2
                    bins = np.searchsorted([0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7], new)
                    rows.append(
                        dict(
                            task="score",
                            age=age,
                            split=split,
                            scope=tag,
                            label=key,
                            ref=ref,
                            model="project",
                            n=q.sum(),
                            events=truth.sum(),
                            forecast=new.mean(),
                            rate=truth.mean(),
                            ece=np.abs(np.bincount(bins, weights=new - truth)).sum() / len(new),
                            score=np.mean((new - truth) ** 2),
                            base=np.mean((old[q] - truth) ** 2),
                            gain=diff.mean(),
                            **stats(frame.iloc[q], diff),
                        )
                    )
                    if tag == "all" and key == "third":
                        print("score", split, age, ref, round(rows[-1]["score"], 6), round(diff.mean(), 6), flush=True)
            if split == "strict":
                assert held.all()
                calls(frame, age, w, y[key], lag[key], key, bank, names, rows)


def main():
    z, t = data()
    forecast_data(z, t)
    labels(t)
    g = frames(z, z["grid"])
    rows = []
    for age in (0, 32):
        sel = cohort(z, t, age)
        models, flags, names, actor, valid = features(z, t, g, sel, age)
        if age == 0:
            base = models["project"]
            original = sel
        else:
            assert (original | ~sel).all()
            models["stale"] = base[sel[original]]
        print("eligible", age, sel.sum(), flush=True)
        evaluate(z, t, sel, models, flags, names, age, rows, actor, valid)
    pd.DataFrame(rows).to_csv(OUT / "orchidcue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
