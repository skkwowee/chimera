"""Tanzanite. Predict a delayed response at the flash itself.

Development spectator clocks. A unique 5v5 preplant pop, a fresh enemy
flash marker and no recorded gun discharge on either team from -64..0.
No +32 quiet, health, flash state, survival or plant check. Use every
eligible pop, even if the same round supplies other overlapping windows.
Subset First keeps one eligible pop per round, the earliest one.
All models receive only information through the detonation at time zero.

Primary fixed before fitting. Name the receiving side's first gun user
in ticks 64..128 if no one on that side fired during ticks 1..63.
An earlier shot, absent shot or tied first place scores none. Opponents
may shoot first. Global also requires neither side to fire before +64.
Hit requires the named late shooter to damage an enemy with any gun
by +128. Clean requires hit before opposing firearm damage and survival
to +320 or round end. These three additional targets are subsets of Late.
A flash field does not establish what was perceived or for how long.

Compare strict six-state Brier, branch vs direct on the same Spodumene
advance design, here called Short. Branch estimates five competing
early shooters plus a null outcome.
Only in training, model each of the four late outcomes among episodes
where this team remained quiet through +63. At test time the held early
forecast's null mass multiplies each conditional law. Direct fits the
same targets with earlier events as failures. The conditional law alone
is a diagnostic. A tie before +64 splits the early mass equally and is
a failure on all four delayed targets.

Controls include current pose without projection, reversed motion,
teammate-shuffled marker assignment, and orientation 0.5 seconds ago.
Long shifts both teams by up to 1.25s. Wide adds each moving alone.
Order predicts the first player at any time through +128 and then the
timing given identity. Flat uses a training-fold rate at the second step.
Mixed averages Order and Short. Exploratory swaps give Direct just the
Short event mass (Mass) or its relative player weights (Rank). Temper
moves a quarter of the player weights to uniform, keeping Late mass.
Longer projections keep moving at recent horizontal velocity, clipped
to a free torso segment. They ignore falls, crouch changes and players
blocking each other. The initial smoke proxy stays fixed. Fixed and
projected angles refer to possible lines only. Any return of the crosshair
is descriptive. Matched contrasts use overlap weighting on distance,
heading, rival alignment and exposure. Reports compares fresh values
above 1.1s to a zero field on players with no marker at -1, excluding
mild values. Personal and matched Hit concern the candidate and their
chosen threat. Matched Hit may occur at any time through +128. Aid
means an ally damages that threat before it damages the candidate.
All matched labels keep early deaths. No intent or causality is inferred.
Intervals resample whole series, predictions fixed. Strict training
excludes the same map, event and either team. Teams allows the same map.
Maps holds one map out. Gains reduce Brier. Budget thresholds match a
retrospective number of rounds. Fixed alerts use a single threshold and
the first qualifying pop per round, ties resolved by probability.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from dioptasecue16 import strata
from exactbridge16 import partners
from fusehunt16 import fit
from garnetcue16 import stats
from history16 import OUT, development
from irokocue16 import logistic
from onyxcue16 import alerts
from peonycue16 import slot
from poprisk16 import deaths
from recoverfield16 import rays
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from spodumenecue16 import features
from startcover16 import clouds, obscured

TASKS = ["late", "global", "hit", "clean"]


def data():
    d = development()[0]
    with np.load(OUT / "popgrid-local.npz") as g, np.load(OUT / "popfire-targets-local.npz") as e:
        for k in ["r", "tick", "who"]:
            np.testing.assert_array_equal(g[k], e[k])
        np.testing.assert_array_equal(g["offsets"][:5], [-64, -32, -16, -1, 0])
        r, t, w = g["r"], g["tick"], g["who"]
        x = g["x"][:, :5]
        opp = np.arange(10) // 5 != w[:, None] // 5
        fresh = opp & (x[:, 3, :, 14] == 0) & (x[:, 4, :, 14] > 0)
        raw = np.load(OUT / "popfire-local.npz")["events"]
        key, tick, _, _, gun, kind, _ = raw.T
        ss = np.sort((key.astype(np.int64) * 10**7 + tick)[(kind == 2) & (gun == 1)])
        z = r.astype(np.int64) * 10**7 + t
        quiet = np.searchsorted(ss, z - 64) == np.searchsorted(ss, z + 1)
        keep = quiet & fresh.any(1) & g["present"][:, [1, 2, 3, 4]].all((1, 2))
        clock = g["clock"][keep]
        r, t, w, x, opp, fresh = [v[keep] for v in (r, t, w, x, opp, fresh)]
        prior = e["prior"][keep]
        when = e["when"][keep]
        emit = e["emit"][keep, :, 0]
        xyz = g["xyz"][keep]
    assert not prior[:, :, 0].any()
    a = np.arange(len(r))
    i = 5 * (1 - w[:, None] // 5) + np.arange(5)
    j = 5 * (w[:, None] // 5) + np.arange(5)

    def own(v):
        return v[a[:, None], i]

    death = own(deaths(r, t))
    shot = own(emit)
    first = shot.min(1)
    global_time = emit.min(1)
    which = shot == first[:, None]
    early = (first[:, None] < 64) * which / which.sum(1)[:, None]
    sole = (which.sum(1) == 1) & (first <= 128)
    late = which & sole[:, None] & (shot >= 64)
    dealt = own(when.min(2))
    opposing = own(when.min(1))
    hit = late & (dealt < 129)
    clean = hit & (death > 320) & (dealt < opposing.min(1)[:, None])
    y = np.stack([late, late & (global_time[:, None] >= 64), hit, clean], axis=2)
    assert not (early.any(1) & y.any((1, 2))).any()
    frame = d.iloc[r].reset_index(drop=True).assign(seconds=clock)
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, group = np.unique(demo, return_index=True, return_inverse=True)
    arena = frame["map"].to_numpy()[ix]
    plans = dict(
        strict=list(partners(d, r[ix], 0, "both", True)),
        teams=list(partners(d, r[ix], 0, "both", False)),
        maps=[(arena != nm, arena == nm) for nm in np.unique(arena)],
    )
    print(
        "sample",
        len(r),
        len(np.unique(r)),
        "early",
        early.sum(),
        "events",
        y.sum((0, 1)),
        "onmarked",
        (y * own(fresh)[:, :, None]).sum((0, 1)),
        flush=True,
    )
    # Reuse the fixed +32 feature transformations by passing the observed
    # -16 and zero poses in place of the two later samples. In particular
    # the Current velocity uses exactly [-16,0], not the +32 landmark.
    aligned = x[:, :5][:, [0, 1, 2, 3, 4, 2, 4]]
    return dict(
        frame=frame,
        plans=plans,
        group=group,
        a=a,
        r=r,
        tick=t,
        who=w,
        i=i,
        j=j,
        opp=opp,
        fresh=fresh,
        xyz=xyz,
        x=aligned,
        prior=prior,
        early=early,
        y=y,
        shot=shot,
        death=death,
        dealt=dealt,
        incoming=opposing,
        delay=first,
        global_time=global_time,
        when=when,
        win=frame.win.to_numpy(bool) == (w >= 5),
    )


def long_view(z, models):
    # Estimate future visibility without assuming that either side remains
    # stationary. Fold in a second sight check where the receiver holds.
    x, a, i, j, opp = [z[k] for k in ("x", "a", "i", "j", "opp")]
    frame = z["frame"]
    now = x[:, 4]
    velocity = (x[:, 4, :, :2] - x[:, 2, :, :2]) * 4
    velocity *= np.minimum(1, 250 / np.linalg.norm(velocity, axis=2).clip(min=1))[:, :, None]
    shifts = dict(long=velocity, back=-velocity, hold=velocity * ~opp[:, :, None], follow=velocity * opp[:, :, None])
    end = {k: now.copy() for k in shifts}
    visible = {k: np.zeros((len(x), 5, 5), bool) for k in shifts}
    smoke = clouds(frame)
    for name, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r = np.repeat(ix, 25)
        s = np.tile(np.repeat(np.arange(5), 5), len(ix))
        h = np.tile(np.arange(5), 5 * len(ix))
        u, v = i[r, s], j[r, h]
        base = now[ix, :, :3].copy()
        base[:, :, 2] += 45 - 14 * now[ix, :, 11]
        for k, move in shifts.items():
            p = end[k]
            # Pull back to the last quarter of the projected path where
            # there is still a free line from the initial torso.
            last = np.zeros((len(ix), 10))
            for dt in (0.25, 0.5, 0.75, 1, 1.25):
                goal = base.copy()
                goal[:, :, :2] += dt * move[ix]
                free = clear(scene, base.reshape(-1, 3), goal.reshape(-1, 3)).reshape(-1, 10)
                last = np.where(free, dt, last)
            p[ix, :, :2] += move[ix] * last[:, :, None]
            eye = p[r, u, :3].copy()
            eye[:, 2] += 64 - 18 * p[r, u, 11]
            torso = p[r, v, :3].copy()
            torso[:, 2] += 45 - 14 * p[r, v, 11]
            head = p[r, v, :3].copy()
            head[:, 2] += 64 - 18 * p[r, v, 11]
            visible[k][ix] = (
                (clear(scene, eye, torso) | clear(scene, eye, head)) & ~obscured(smoke, r, eye, torso)
            ).reshape(-1, 5, 5)
        del scene, mesh, tri

    def layer(*args):
        return np.stack(args, 2)

    def pair(m):
        return m[a[:, None, None], i[:, :, None], j[:, None, :]]

    def measures(k):
        p = end[k]
        aim = degrees(p)
        dot = np.exp(-pair(aim) / 18)
        rev = np.exp(-pair(aim.transpose(0, 2, 1)) / 18)
        reach = np.exp(-np.linalg.norm(p[a[:, None], i, :3][:, :, None] - p[a[:, None], j, :3][:, None], axis=3) / 750)
        line = visible[k]
        return layer(
            line.sum(2),
            reach.max(2),
            (dot * line).max(2),
            (reach * dot).max(2),
            (rev * line).max(2),
            (reach * rev).max(2),
        )

    pulse = {k: measures(k) for k in end}
    both = np.concatenate([pulse["long"], pulse["hold"], pulse["follow"]], 2)
    z["potential"] = visible

    def join(*parts):
        return np.concatenate(parts, 2)

    def actor(v):
        return v[a[:, None], i]

    # Is the most recent orientation informative, or the angle checked
    # immediately before the flash? Hold both players' locations fixed.
    old = now.copy()
    old[:, :, 3:5] = x[:, 1, :, 3:5]
    angle = pair(degrees(old))
    aim = z["geo"]["current"][3]
    near = np.exp(-z["geo"]["current"][2] / 750)
    alert = actor(now[:, :, 14])
    gaze = near * np.exp(-aim / 18)
    ghost = near * np.exp(-angle / 18)
    change = (ghost - gaze).max(2)
    back = layer(ghost.max(2), change, (ghost * visible["long"]).max(2), change * (alert > 1.1), change * (alert == 0))
    shared = models["advance"]
    return dict(
        current=models["current"],
        short=shared,
        reverse=models["reverse"],
        long=join(shared, pulse["long"]),
        back=join(shared, pulse["back"]),
        wide=join(shared, both),
        old=join(shared, both, back),
        wrong=join(shared, both, np.roll(back, 1, axis=1)),
        markers=join(models["markers"], shared[:, :, -7:]),
    )


def fit_all(z, models):
    # Each fit sees only its own training groups, including conditional
    # scaling. Testing never uses actual early fire or opposing action.
    y = z["y"]
    n = len(y)
    early = z["early"]
    g = z["group"]
    rows = np.repeat(np.arange(n), 5)
    cond = early.sum(1) == 0
    target = y.reshape(n * 5, -1)
    bank = {}
    for split, plans in z["plans"].items():
        store = {}
        for k, x in models.items():
            if split != "strict" and k not in {"short", "wide", "current"}:
                continue
            features = x.reshape(n * 5, -1)
            full = np.zeros(y.shape)
            branch = np.zeros_like(full)
            future = np.zeros_like(full)
            prior = np.zeros_like(early)
            direct = k in {"short", "wide"}
            for train, test in plans:
                tr, te = train[g], test[g]
                assert tr.any() and te.any() and not (tr & te).any() and not prior[te].any()
                data = np.c_[early.ravel(), target] if direct else early.reshape(-1, 1)
                result = fit(features, data, rows, tr, te).reshape(te.sum(), 5, -1)
                prior[te] = result[:, :, 0]
                if direct:
                    full[te] = result[:, :, 1:]
                later = fit(features, target, rows, tr & cond, te).reshape(te.sum(), 5, -1)
                future[te] = later
                branch[te] = later * (1 - result[:, :, 0].sum(1))[:, None, None]
            assert (branch > 0).all() and (branch.sum(1) < 1).all()
            if direct:
                store["direct_" + k] = full
                store["conditional_" + k] = future
            store[k] = branch
            store["early_" + k] = prior
        bank[split] = store
        print(split, "done", flush=True)
    return bank


def pool(z, models, bank):
    # Different factorizations, scored as secondary analyses on locked
    # folds. Forecast the player first, then P(late | eventual shooter).
    n = len(z["a"])
    y = z["y"].reshape(5 * n, -1)
    group = z["group"]
    rows = np.repeat(np.arange(n), 5)
    first = (z["early"] == 1) | z["y"][:, :, 0]
    assert (first.sum(1) <= 1).all()
    actor = first.ravel()

    def conditional(x, ix, test, target):
        train = x[ix]
        response = target[ix]
        assert 0 < response.sum() < ix.sum()
        mean = train.mean(0)
        sd = train.std(0).clip(min=0.05)

        def scaled(h):
            return np.ascontiguousarray(np.c_[np.ones(len(h)), ((h - mean) / sd).clip(-5, 5)], float)

        return expit(scaled(x[test]) @ logistic(scaled(train), response, penalty=50))

    for split, plans in z["plans"].items():
        store = bank[split]
        x = models["short"].reshape(5 * n, -1)
        prob = np.zeros_like(z["y"], dtype=float)
        flat = np.zeros_like(prob)
        for tr, te in plans:
            train, test = tr[group], te[group]
            choose = fit(x, actor[:, None], rows, train, test)
            active = train[rows] & actor
            check = test[rows]
            p = np.ones((check.sum(), len(TASKS)))
            for j in range(len(TASKS)):
                idx = active if j == 0 else active & (y[:, 2] if j == 3 else y[:, 0])
                cond = conditional(x, idx, check, y[:, j])
                p[:, j] = cond if j == 0 else cond * p[:, 2 if j == 3 else 0]
            prob[test] = (p * choose).reshape(-1, 5, len(TASKS))
            flat[test] = (y[active].mean(0)[None] * choose).reshape(-1, 5, len(TASKS))
        store["order"] = prob
        store["flat"] = flat
        store["mixed"] = (prob + store["short"]) / 2
        short = store["short"]
        base = store["direct_short"]
        rel = short.sum(1, keepdims=True) / base.sum(1, keepdims=True)
        store["mass"] = base * rel
        store["rank"] = short / rel
        store["temper"] = 0.75 * short + 0.25 * short.mean(1, keepdims=True)
        print("order", split, flush=True)


def scores(z, bank):
    rows = []
    q = z["a"]
    n = len(q)
    initial = np.r_[True, np.diff(z["r"]) != 0]
    assert initial.sum() == len(np.unique(z["r"]))
    fresh = z["fresh"][q[:, None], z["i"]]
    first = z["y"][:, :, 0]
    dark = ~z["geo"]["current"][0].any((1, 2))
    brief = ~z["geo"]["advance"][0].any((1, 2))
    new = (z["potential"]["long"] & ~z["geo"]["advance"][0]).any((1, 2))
    subsets = dict(all=np.ones(n, bool), first=initial, hidden=dark & brief, opens=dark & new)
    common = [
        ("short", "direct_short"),
        ("short", "conditional_short"),
        ("short", "current"),
        ("short", "reverse"),
        ("short", "markers"),
        ("long", "short"),
        ("long", "back"),
        ("wide", "short"),
        ("wide", "current"),
        ("wide", "direct_wide"),
        ("wide", "direct_short"),
        ("old", "wide"),
        ("old", "wrong"),
        ("order", "short"),
        ("order", "flat"),
        ("mixed", "short"),
        ("mixed", "direct_short"),
        ("mass", "direct_short"),
        ("rank", "direct_short"),
        ("temper", "short"),
    ]
    for split, store in bank.items():

        def err(p, y):
            return np.square(y - p).sum(1) + np.square(p.sum(1) - y.sum(1))

        for key, other in common:
            if key not in store or other not in store:
                continue
            p, v = store[key], store[other]
            y = z["y"]
            role = err(p / p.sum(1, keepdims=True), y)
            prior = err(v / v.sum(1, keepdims=True), y)
            hit = p.argmax(1)
            old = v.argmax(1)
            for subset, m in subsets.items():
                if subset != "all" and (key, other) not in (("short", "direct_short"), ("wide", "short")):
                    continue
                e, h = err(p, y)[m], err(v, y)[m]
                for j, task in enumerate(TASKS):
                    if subset != "all" and j != 0:
                        continue
                    good = m & y[:, :, j].any(1)
                    current = y[q, hit[:, j], j]
                    prev = y[q, old[:, j], j]
                    diff = h[:, j] - e[:, j]
                    rows.append(
                        dict(
                            test=task,
                            split=split,
                            model=key,
                            ref=other,
                            subset=subset,
                            n=m.sum(),
                            events=good.sum(),
                            rate=good.sum() / m.sum(),
                            expected=p[m, :, j].sum(1).mean(),
                            err=e[:, j].mean(),
                            prev=h[:, j].mean(),
                            gain=diff.mean(),
                            named=current[m].sum(),
                            prior_named=prev[m].sum(),
                            role_gain=(prior - role)[good, j].mean(),
                            **stats(z["frame"][m], diff),
                        )
                    )
            if (key, other) not in (("short", "direct_short"), ("wide", "short"), ("short", "markers")):
                continue
            for task, m in [("marked", fresh), ("other", ~fresh)]:
                outcome = (first * m).sum(1)
                pred = (p[:, :, 0] * m).sum(1)
                sea = (v[:, :, 0] * m).sum(1)
                loss = np.square(outcome - pred)
                before = np.square(outcome - sea)
                rows.append(
                    dict(
                        test=task,
                        split=split,
                        model=key,
                        ref=other,
                        subset="roles",
                        n=n,
                        events=outcome.sum(),
                        rate=outcome.mean(),
                        expected=pred.mean(),
                        err=loss.mean(),
                        prev=before.mean(),
                        gain=(before - loss).mean(),
                        **stats(z["frame"], before - loss),
                    )
                )
    return rows


def show(z, k, s, key, prob, reference):
    f = z["frame"].iloc[k]
    slots = z["i"][k]
    play = slots[s]
    opp = z["when"][k, play].argmin()
    real = np.where(z["shot"][k] == z["delay"][k])[0]
    print(
        key,
        f.demo,
        f["round"],
        "tick",
        z["tick"][k],
        "r",
        z["r"][k],
        "throw",
        slot(z["who"][k]),
        "name",
        slot(play),
        "score",
        round(prob, 4),
        "direct",
        round(reference, 4),
        "actual",
        [slot(slots[h]) for h in real] if z["delay"][k] < 129 else None,
        "fire",
        z["delay"][k],
        "global",
        z["global_time"][k],
        "enemy",
        slot(opp) if z["dealt"][k, s] <= 128 else None,
        "dmg",
        z["dealt"][k, s],
        "die",
        z["death"][k, s],
        "won",
        z["win"][k],
        "flash",
        np.round(z["x"][k, 4, slots, 14], 2),
        "rays",
        z["geo"]["current"][0][k, s].astype(int),
        z["geo"]["advance"][0][k, s].astype(int),
        z["potential"]["long"][k, s].astype(int),
    )


def calls(z, store):
    rows = []
    q = z["a"]
    fresh = z["fresh"][q[:, None], z["i"]]
    for method in ["current", "short", "direct_short", "wide", "mixed", "order", "temper"]:
        p = store[method]
        for j, task in enumerate(TASKS):
            names = p[:, :, j].argmax(1)
            score = p[q, names, j]
            result = z["y"][q, names, j]
            mx = np.zeros(z["r"].max() + 1)
            np.maximum.at(mx, z["r"], score)
            budget = np.partition(mx, -100)[-100]
            for level in [0.1, 0.2, 0.3, 0.5, budget]:
                ix = alerts(z, 0, score >= level, score)
                if len(ix) < 5:
                    continue
                chosen = names[ix]
                correct = result[ix]
                count = len(ix)
                quick = z["delay"][ix] < 64
                wrong = z["y"][ix, :, j].any(1) & ~correct
                score0 = score[ix]
                late = z["y"][ix, chosen, 0]
                delta = correct - score0
                yield_row = dict(
                    test=task,
                    split="strict",
                    model=method,
                    subset="budget" if level == budget else "alert",
                    level=level,
                    n=count,
                    events=correct.sum(),
                    rate=correct.mean(),
                    expected=score0.mean(),
                    gain=delta.mean(),
                    too_early=quick.sum(),
                    wrong=wrong.sum(),
                    other=count - correct.sum() - quick.sum() - wrong.sum(),
                    marked=(correct & fresh[ix, chosen]).sum(),
                    zero_marker=(correct & (z["x"][ix, 4, z["i"][ix, chosen], 14] == 0)).sum(),
                    shot=late.sum(),
                    global_lead=z["y"][ix, chosen, 1].sum(),
                    dealt=z["y"][ix, chosen, 2].sum(),
                    clean=z["y"][ix, chosen, 3].sum(),
                    median_lead=np.median(z["delay"][ix[correct]]) / 64 if correct.any() else np.nan,
                    **stats(z["frame"].iloc[ix], delta),
                )
                rows.append(yield_row)
                if j == 0 and method in ("short", "wide") and level == budget:
                    old = store["direct_short"][q, names, 0]
                    order = ix[np.argsort(-(score[ix] - old[ix]))]
                    clean = z["y"][q, names, 3]
                    for tag, take in [
                        ("marked", clean & fresh[q, names]),
                        ("partner", clean & ~fresh[q, names]),
                        ("hit", z["y"][q, names, 2]),
                        ("backup", result & ~fresh[q, names]),
                        ("early", z["delay"] < 64),
                        ("wrong", z["y"][:, :, 0].any(1) & ~result),
                        ("absent", z["delay"] > 128),
                    ]:
                        for k in order[take[order]][:1]:
                            show(z, k, names[k], method + "_" + tag, score[k], old[k])
    return rows


def matched(z, store):
    # Outcomes only. Do not drop rounds on account of what happens
    # during the first second. A missing or terminal pose cannot establish
    # a new live engagement. Use the smoke state at +64 for this label.
    with np.load(OUT / "popgrid-local.npz") as g:
        m = np.searchsorted(g["r"] * 10**7 + g["tick"], z["r"] * 10**7 + z["tick"])
        np.testing.assert_array_equal(g["tick"][m], z["tick"])
        np.testing.assert_array_equal(g["r"][m], z["r"])
        assert g["offsets"][7] == 64
        future = g["x"][m, 7]
        present = g["present"][m, 7]
    active = present.any(1)
    wall, smoke = rays(
        z["frame"][active].reset_index(drop=True), future[active], z["frame"].seconds.to_numpy()[active] + 1
    )
    line = np.zeros((len(active), 10, 10), bool)
    line[active] = wall & ~smoke
    current = z["geo"]["current"]
    x = z["x"][:, 4]
    f = np.repeat(z["a"], 5)
    local = np.tile(np.arange(5), len(x))
    i = z["i"][f, local]
    # One threat, selected with no knowledge of motion after the pop.
    near, aim, rev = current[2:5]
    rank = np.exp(-near / 750) * (1 + 0.5 * np.exp(-aim / 18) + 0.5 * np.exp(-rev / 18))
    jlocal = rank[f, local].argmax(1)
    j = z["j"][f, jlocal]
    pair = f, local, jlocal
    held = x.copy()
    held[:, :, 3:5] = future[:, :, 3:5]
    after = degrees(held)[f, i, j]
    exposed = line[f, i, j]
    cross = z["potential"]["long"][pair]
    early = z["geo"]["advance"][0][pair]
    new = z["fresh"][f, i]
    strong = x[f, i, 14] > 1.1
    live = (future[f, i, 5] > 0) & (future[f, j, 5] > 0) & present[f, i] & present[f, j]
    fire = z["y"][f, local, 0]
    count = z["shot"][f, local]
    target = z["when"][f, i, j] < 129
    open_end = exposed & live
    turned = ((aim[pair] - after) >= 15) & live
    first_response = z["early"][f, local] > 0
    group = dict(frame=z["frame"].iloc[f].reset_index(drop=True))
    ally = z["i"][f]
    rescue = np.where(ally != i[:, None], z["when"][f[:, None], ally, j[:, None]], 129).min(1)
    any_first = first_response | fire
    useful = z["dealt"][f, local] <= 128
    tasks = dict(
        first=any_first,
        blank=any_first & ~useful,
        successful=any_first & useful,
        aid=rescue < z["when"][f, j, i],
        win=z["win"][f],
        open=open_end,
        corrected=turned,
        early=first_response,
        late=fire,
        hit=target,
        personal=(count >= 64) & (count < 129),
        enemy=z["when"][f, j, i] < 129,
        lost=z["death"][f, local] <= 320,
        global_late=z["y"][f, local, 1],
        clean=z["y"][f, local, 3],
        residual=fire - store["short"][f, local, 0],
    )
    d = np.digitize(near[pair], [400, 700, 1000])
    face = aim[pair]
    base = np.c_[d, np.digitize(face, [15, 45]), rev[pair] < 20, strong]
    possible = (near[pair] < 1350) & (face < 90) & ~current[0][pair] & (x[f, i, 8] > 0) & (x[f, i, 9] == 0)
    rows = []
    for key, keep, take, cell in [
        ("early", possible, early, base),
        ("later", possible & ~early, cross, base),
        ("back", possible & ~early, z["potential"]["back"][pair], base),
        ("holder", possible & ~early, z["potential"]["hold"][pair], base),
        ("reports", possible & (z["x"][f, 3, i, 14] == 0) & (strong | ~new), strong, np.c_[base[:, :3], early, cross]),
    ]:
        use = np.flatnonzero(keep)
        vals = strata(group, use, cell[use], tasks, [(key, take)])
        rows.extend(vals)
    return rows


def main():
    z = data()
    models = long_view(z, features(z))
    bank = fit_all(z, models)
    pool(z, models, bank)
    strict = bank["strict"]
    rows = scores(z, bank) + calls(z, strict) + matched(z, strict)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "tanzanitecue.csv", index=False, float_format="%.10f")
    print(
        table.loc[
            (table.test == "late") & (table.subset == "all") & (table.split == "strict"),
            ["model", "ref", "n", "events", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
