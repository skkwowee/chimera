"""Wollastonite. Can an available teammate reach the duel in time?

Development Jadeite readings, including repeated clocks. Evaluate every
other living slot on both sides at query. The injured player's teammates
target the original shooter. The shooter's teammates target the victim.
Their shots or damage through query are allowed as predictors. Future
events are labels only. Test distance, direction, sight, motion and
active-gun delay. Freeze posture, smoke and recent flash signals along
straight paths at current velocity, stopping at blocked eye paths. Rotate
timers or lines among living non-duelists on that side as controls.
All sight estimates are spectator proxies, not perception.

Each ally gets a held forecast for its own firearm hit on the original
shooter. Rank examines unique first helpers in 64 ticks among two or more
eligible. Closest uses the helper's distance to the shooter. Rank
accuracy is conditional on a unique hit, although scoring each player
uses all opportunities. Union combines their forecasts as 1 - product
of misses. This approximation assumes independence.
Any is any helper gun damage, Before needs that hit strictly before death
of the wounded player, After needs death strictly earlier. Trade requires
the attacker kill the victim and then a helper kill the attacker within
96 ticks and by +128. Costs use binary Brier. Early and Later partition
damage through +64 at +32. Round ends censor later events.

Round prices compare direct forecasts with a training logistic model of
the original death and cover state integrated over held probabilities.
No forecast receives realized future states as inputs. Inference is
exploratory. Fixed-score series intervals omit refitting and selection.
First uses one reading per round in Jadeite sample order. Six of
961 rounds start with a later clock than the minimum tick. The per-slot
First rows also take only the lowest eligible slot at that reading.
Alert and overall rank take one qualifying reading per round in the
same order. All scores retain repeated clocks and multiple candidates
(3,967 readings at 3,540 distinct round, tick and duel combinations).
Two reproducibility runs share one in-memory opportunity build and
weapon scan.
"""

import filecmp
import os
import time
from pathlib import Path

import arfvedsonitevalue16 as ar
import bustamitevalue16 as bu
import crocidolitevalue16 as c
import hedenbergitevalue16 as h
import jadeitevalue16 as j
import johannsenitevalue16 as jo
import numpy as np
import pandas as pd
from sight16 import clear

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-wollastonitevalue.csv"
REPORT = c.OUT / "wollastonitevalue.csv"
H = np.array([0, 8, 16, 24, 32, 48, 64])
MODES = ("near", "current", "motion", "fixed", "line", "wrong", "reverse", "ready")


def labels(z, y):
    n = len(z["r"])
    slots = np.arange(10)
    v, a = z["v"], z["j"]
    own = v[:, None] // 5 == slots // 5
    live = (z["pos"][:, :, 5] > 0) & (v[:, None] != slots) & (a[:, None] != slots)
    helpers = live & own
    rivals = live & ~own
    with np.load(c.OUT / "popfire-local.npz") as f:
        ix, events = c.window(f["events"], z["r"], z["tick"] - 33, 161)
    _, tick, src, dst, gun, kind, hp = events.T
    t = tick - z["tick"][ix]
    hit = (kind == 0) & (gun == 1) & (hp > 0)

    def first(ok):
        m = ok & (t > 0)
        result = np.full(n, 999)
        np.minimum.at(result, ix[m], t[m])
        return result

    def recent(ok):
        take = ok & (t <= 0) & (src >= 0)
        last = np.full((n, 10), -999)
        np.maximum.at(last, (ix[take], src[take]), t[take])
        return np.exp(last / 16)

    outgoing = recent((kind == 2) & (gun == 1))
    step = recent(kind == 3)

    def named(flag):
        m = flag & (src >= 0) & (t > 0)
        val = np.full((n, 10), 999)
        np.minimum.at(val, (ix[m], src[m]), t[m])
        return val

    dead = first((kind == 1) & (dst == v[ix]))
    direct = first((kind == 1) & (src == a[ix]) & (dst == v[ix]) & (gun == 1))
    kills = named((kind == 1) & (dst == a[ix]) & (gun == 1))
    harm = named(hit & (dst == a[ix]))
    back = named(hit & (dst == v[ix]))
    harm = np.where(helpers, harm, 999)
    against = np.where(rivals, back, 999).min(1)
    earliest = harm.min(1)
    killer = np.where(helpers, kills, 999).min(1)
    held = earliest <= 64
    np.testing.assert_array_equal(harm[np.arange(n), z["b"]] <= 64, y["named"])
    np.testing.assert_array_equal(held, y["ally"])
    np.testing.assert_array_equal(dead <= 64, y["dead"])
    y.update(
        any=held,
        before=held & (earliest < dead),
        after=held & (earliest > dead),
        survive=held & (dead > 64),
        trade=(direct < killer) & (killer <= 128) & (killer - direct <= 96),
        early=earliest <= 32,
        later=held & (earliest > 32),
        hostile=against <= 64,
        extended=earliest <= 128,
        both=held & (dead <= 64),
    )
    return dict(
        live=live,
        helper=helpers,
        rival=rivals,
        goal=np.where(own, a[:, None], v[:, None]),
        recent=outgoing,
        steps=step,
        hit=harm,
        first=earliest,
        kill=killer,
        dead=dead,
    )


def projections(frame, z, cues):
    n = len(frame)
    r, b = np.nonzero(cues["live"])
    target = cues["goal"][r, b]
    center = z["pos"]
    src = center[r, b]
    dst = center[r, target]
    dx = (center[:, :, :3] - z["old"][:, :, :3]) / 8
    cloud = h.clouds(frame)
    flash = ((src[:, 14] > 8 / 64) & (src[:, 14] != z["old"][r, b, 14])) | (
        (src[:, 14] > 16 / 64) & (src[:, 14] != z["lag"][r, b, 14])
    )
    bank = {key: np.zeros((n, 10, len(H)), "f") for key in ("trail", "reverse")}
    for name in frame["map"].unique():
        ix = np.flatnonzero(frame["map"].to_numpy()[r] == name)
        rr = r[ix]
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = h.rtcore_scene.EmbreeScene()
        mesh = h.TriangleMesh(scene, tri)

        def project(p, v, scene=scene):
            eye = h.eye(p)
            end = (eye[:, None] + v[:, None] * H[None, 1:, None]).reshape(-1, 3)
            free = clear(scene, np.repeat(eye, len(H) - 1, axis=0), end).reshape(len(p), -1)
            steps = np.maximum.accumulate(np.c_[np.ones(len(p), bool), np.logical_and.accumulate(free, 1)] * H, axis=1)
            q = np.repeat(p[:, None], len(H), axis=1)
            q[:, :, :3] += steps[:, :, None] * v[:, None]
            return q.reshape(-1, q.shape[-1])

        for key, sign in (("trail", 1), ("reverse", -1)):
            u = project(src[ix], sign * dx[rr, b[ix]])
            v = project(dst[ix], sign * dx[rr, target[ix]])
            torso = v[:, :3].copy()
            torso[:, 2] += 45 - 14 * v[:, 11]
            smoked = h.obscured(cloud, np.repeat(rr, len(H)), h.eye(u), torso)
            view = h.cast(scene, u, v).mean(1) * ~smoked
            bank[key][rr, b[ix]] = view.reshape(len(rr), len(H)) * ~flash[ix, None]
        del mesh, scene, tri
    return bank


def context(z, cues, bank, stats, items):
    n = len(z["r"])
    r = np.arange(n)[:, None]
    b = cues["goal"]
    now = z["pos"]
    old = z["old"]
    opponent = now[r, b]
    d = c.norm(h.eye(now) - h.eye(opponent))
    near = np.exp(-d / 750)
    err = j.e.angles(now, opponent, h.face(now))
    prior = j.e.angles(now, opponent, h.face(old))
    align = np.exp(-err / 12)
    sharp = np.exp(-err / 4)
    speed = c.norm(now[:, :, :3] - old[:, :, :3]) / 30
    axis = c.unit(opponent[:, :, :3] - now[:, :, :3])
    advance = ((now[:, :, :3] - old[:, :, :3]) * axis).sum(2) / 30
    armed = bu.loadout(z, stats, items)
    loaded = armed[:, :, 4] > 0
    delay = np.maximum(
        np.nan_to_num(stats[:, :, 3] / 2 - 64 * stats[:, :, 0]), 64 * np.nan_to_num(stats[:, :, 4] - stats[:, :, 0])
    )
    wait = np.where(loaded, delay.clip(0, 128), 999)
    order = c.rotate(cues["live"])
    trail = bank["trail"]
    fixed = np.broadcast_to(trail[:, :, :1], trail.shape)
    current = trail[:, :, 0]
    common = np.stack(
        [
            near,
            near**2,
            align,
            sharp,
            near * align,
            speed,
            advance,
            np.exp(-prior / 12),
            cues["steps"],
            cues["recent"],
            now[:, :, 5] / 100,
        ],
        2,
    )
    first = np.stack([current, current * align, current * near, current * sharp], 2)
    geometry = np.concatenate([common, first], 2)

    def added(view, lag, gun):
        eligible = view * (lag[:, :, None] <= H) * (H > 0)
        eta = np.exp(-lag / 16)
        peak = eligible.max(2)
        span = eligible[:, :, 1:].mean(2)
        soon = eligible[:, :, 1:4].max(2)
        return np.stack(
            [
                peak,
                span,
                soon,
                peak * near,
                peak * align,
                span * align,
                soon * sharp,
                eta,
                eta * near,
                eta * align,
                eta * current,
                eta * peak,
                eta * peak * align,
                gun,
            ],
            2,
        )

    options = {
        "near": common,
        "current": geometry,
        "motion": np.concatenate([geometry, added(trail, np.zeros_like(wait), np.ones_like(wait))], 2),
        "fixed": np.concatenate([geometry, added(fixed, wait, loaded)], 2),
        "line": np.concatenate([geometry, added(trail[r, order], wait, loaded)], 2),
        "wrong": np.concatenate([geometry, added(trail, wait[r, order], loaded[r, order])], 2),
        "reverse": np.concatenate([geometry, added(bank["reverse"], wait, loaded)], 2),
        "ready": np.concatenate([geometry, added(trail, wait, loaded)], 2),
    }
    cues.update(distance=d, wait=wait, sight=current, align=align)
    return options


def slots(z, cues, options, y, cv):
    r, b = np.nonzero(cues["helper"])
    hit = cues["hit"][r, b]
    named = dict(
        any=hit <= 64,
        before=(hit <= 64) & (hit < cues["dead"][r]),
        early=hit <= 32,
        later=(hit > 32) & (hit <= 64),
        extended=hit <= 128,
    )
    truth = np.column_stack(list(named.values()))
    matrices = {k: arr[r, b] for k, arr in options.items()}
    x, keys = bu.shared(matrices, np.zeros((len(r), 0)))
    out = ar.fit(x, keys, truth, cv, r)
    all_ = dict()
    for index, task in enumerate(named):
        all_[task] = {}
        for key, q in out.items():
            val = np.zeros_like(cues["distance"], float)
            val[r, b] = q[:, index]
            all_[task][key] = val
    return all_, named, r, b


def team_features(z, cues, options, stock, pressure):
    pair = bu.geometry(z, pressure)
    selected = np.arange(10) == z["b"][:, None]

    def pool(mask, features):
        x = features * mask[:, :, None]
        active = np.maximum(x.max(1), 0)
        total = x.sum(1)
        return np.column_stack([active, total / 3])

    base = np.c_[stock, pair]
    raw = {"stock": stock, "base": base}
    for tag, features in options.items():
        alliance = pool(cues["helper"], features)
        raw[tag] = np.c_[base, alliance]
        if tag in ("ready", "current"):
            opposite = pool(cues["rival"], features)
            raw["two_" + tag] = np.c_[base, alliance, opposite]
            raw["one_" + tag] = np.c_[base, features[selected]]
    return raw


def score(x, keys, y, player, cv, stock):
    tasks = (
        "any",
        "early",
        "later",
        "extended",
        "before",
        "after",
        "trade",
        "survive",
        "hostile",
        "dead",
        "both",
        "win",
    )
    direct = ar.fit(x, keys, np.column_stack([y[k] for k in tasks]), cv, np.arange(len(x)))
    raw = {task: {k: arr[:, i] for k, arr in direct.items()} for i, task in enumerate(tasks)}
    for task, probs in player.items():
        for key, p in probs.items():
            raw[task]["union_" + key] = 1 - np.prod(1 - p, axis=1)
            raw[task]["max_" + key] = p.max(1)
    states = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]])
    code = y["dead"].astype(int) + 2 * y["any"]
    conditional = jo.table(cv, stock, code, y["win"], states)
    for key in keys:
        d, u = raw["dead"][key], raw["any"][key]
        both = raw["both"][key].clip(np.maximum(0, d + u - 1), np.minimum(d, u))
        mass = np.column_stack([1 - d - u + both, d - both, u - both, both])
        raw["win"]["price_" + key] = (conditional * mass).sum(1)
    raw["win"]["direct"] = jo.table(cv, stock, np.zeros(len(x), int), y["win"], np.empty((1, 0)))[:, 0]
    return raw


def ranks(rows, frame, z, s, cues, player):
    hit = cues["hit"]
    target = hit.argmin(1)
    top = hit.min(1)
    unique = (hit == top[:, None]).sum(1) == 1
    has = cues["helper"].sum(1) >= 2
    chance = 1 / cues["helper"].sum(1)
    problem = (top <= 64) & unique & has & cues["unique"]
    nearest = np.where(cues["helper"], cues["distance"], np.inf).argmin(1)
    preds = {k: q.argmax(1) for k, q in player["any"].items()}
    preds["closest"] = nearest
    preds["selected"] = z["b"]
    for name, mask in dict(
        all=problem,
        early=problem & (top <= 32),
        late=problem & (top > 32),
        live=problem & (top < cues["dead"]),
        distinct=problem & (nearest != target),
    ).items():
        ix = np.flatnonzero(mask)
        if len(ix) < 10:
            continue
        if name == "all":
            ix = ix[np.unique(z["r"][ix], return_index=True)[1]]
        match = np.column_stack([p[ix] == target[ix] for p in preds.values()]).astype(float)
        benefit = match[:, [list(preds).index("ready")]] - match
        ci = c.intervals(frame.iloc[ix], np.ones(len(ix)), benefit)
        for i, k in enumerate(preds):
            rows.append(
                dict(
                    split=s,
                    scope=name,
                    task="rank",
                    model="ready",
                    ref=k,
                    n=len(ix),
                    score=match[:, list(preds).index("ready")].mean(),
                    base=match[:, i].mean(),
                    gain=benefit[:, i].mean(),
                    series_low=ci["series_low"][i],
                    series_high=ci["series_high"][i],
                    chance=chance[ix].mean(),
                    lead=np.median(top[ix]) / 64,
                )
            )


def analyze(rows, z, frame, cues, y, player, targets, r, b, raw, s):
    ri = np.arange(len(frame))
    for task, truth in targets.items():
        p = {tag: q[r, b] for tag, q in player[task].items()}
        c.assess(rows, dict(r=z["r"][r]), frame.iloc[r], s, "per_" + task, truth, p, ["ready"])
    p = {tag: q[ri, z["b"]] for tag, q in player["any"].items()}
    c.assess(rows, z, frame, s, "selected", y["named"], p, ["ready"])
    for task in ("any", "early", "later", "before", "after", "extended", "survive", "trade", "hostile", "dead", "win"):
        pred = raw[task]
        main = ["ready", "union_ready", "two_ready"] if task in ("any", "before") else ["ready"]
        if task == "win":
            main = ["price_two_ready", "direct"]
        elif task == "hostile":
            main = ["two_ready"]
        small = {
            k: q
            for k, q in pred.items()
            if k in MODES
            or k in main
            or k
            in (
                "base",
                "two_current",
                "two_ready",
                "one_ready",
                "stock",
                "union_ready",
                "union_motion",
                "max_ready",
                "price_current",
                "price_ready",
                "price_two_current",
                "price_base",
                "price_stock",
            )
        }
        c.assess(rows, z, frame, s, task, y[task], small, main)
    ranks(rows, frame, z, s, cues, player)
    if s != "strict":
        return
    closest = np.where(cues["helper"], cues["distance"], np.inf).argmin(1)
    aimed = player["any"]["ready"].argmax(1)
    for key in ("current", "motion", "ready", "one_ready", "two_ready", "union_ready", "max_ready"):
        for cut in (0.3, 0.4, 0.5, 0.6):
            p = raw["any"][key]
            ix = np.flatnonzero(p >= cut)
            ix = ix[np.unique(z["r"][ix], return_index=True)[1]]
            if len(ix) < 10:
                continue
            good = y["any"][ix]
            ci = c.intervals(frame.iloc[ix], np.ones(len(ix)), good[:, None])
            rows.append(
                dict(
                    split="alert",
                    scope="first",
                    task="any",
                    model=key,
                    n=len(ix),
                    cut=cut,
                    positive=good.sum(),
                    observed=good.mean(),
                    forecast=p[ix].mean(),
                    miss=(~good).sum(),
                    before=y["before"][ix].sum(),
                    trade=y["trade"][ix].sum(),
                    lead=np.median(cues["first"][ix[good]]) / 64 if good.any() else None,
                    series_low=ci["series_low"][0],
                    series_high=ci["series_high"][0],
                )
            )
    for key, condition in dict(
        far=closest != aimed, wait=cues["wait"][ri, closest] > 8, live=y["before"], trade=y["trade"]
    ).items():
        for good in (True, False):
            mask = condition & ((cues["hit"][ri, aimed] <= 64) == good)
            if not mask.any():
                continue
            q = player["any"]["ready"]
            i = np.flatnonzero(mask)[q[ri, aimed][mask].argmax()]
            f = frame.iloc[i]
            actors = [closest[i], aimed[i]]
            print(
                "case",
                key,
                good,
                f.pair,
                f["map"],
                f["round"],
                z["tick"][i],
                "a v",
                z["j"][i],
                z["v"][i],
                "closest best",
                actors,
                "distance",
                cues["distance"][i, actors].round(),
                "wait",
                cues["wait"][i, actors].round(),
                "p",
                q[i, actors].round(3),
                "hits",
                cues["hit"][i, actors],
                "died",
                cues["dead"][i],
                "win",
                y["win"][i],
            )


def evaluate(world, frame, z, x, cols, y, stats, items, dest):
    start = time.monotonic()
    pressure, _, _ = jo.outcomes(z, y)
    cues = labels(z, y)
    ids = np.column_stack([z[k] for k in ("r", "tick", "age", "v", "j")])
    cues["unique"] = np.zeros(len(frame), bool)
    cues["unique"][np.unique(ids, axis=0, return_index=True)[1]] = True
    bank = projections(frame, z, cues)
    options = context(z, cues, bank, stats, items)
    stock = np.c_[x[:, :13], jo.power(z, x[:, :13])[:, -2:]]
    tables = team_features(z, cues, options, stock, pressure)
    mat, keys = bu.shared(tables, np.empty((len(frame), 0)))
    assert np.isfinite(mat).all()
    print(
        "built",
        mat.shape,
        cues["unique"].sum(),
        cues["helper"].sum(),
        y["any"].sum(),
        y["before"].sum(),
        y["trade"].sum(),
        round(time.monotonic() - start, 1),
    )
    rows = []
    for s, cv in ar.groups(world, dict(r=z["r"], frame=frame)):
        player, targets, r, b = slots(z, cues, options, y, cv)
        raw = score(mat, keys, y, player, cv, stock)
        analyze(rows, z, frame, cues, y, player, targets, r, b, raw, s)
        print(
            s,
            round(time.monotonic() - start, 1),
            {k: round(np.mean((p - y["any"]) ** 2), 6) for k, p in raw["any"].items()},
        )
    out = pd.DataFrame(rows)
    assert not out.duplicated(["split", "scope", "task", "model", "ref", "cut"]).any()
    out.to_csv(dest, index=False, float_format="%.9f")
    print("time", round(time.monotonic() - start, 1), len(out))


def study(world, frame, z, x, cols, y, stats, items):
    for dest in (FILE, REPORT):
        evaluate(
            world,
            frame.copy(),
            {k: v.copy() for k, v in z.items()},
            x.copy(),
            cols,
            y.copy(),
            stats.copy(),
            items.copy(),
            dest,
        )
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = j.sample()
    study(*pack, *j.weapons(pack[1], pack[2]))


if __name__ == "__main__":
    main()
