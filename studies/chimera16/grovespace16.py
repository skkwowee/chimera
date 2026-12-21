"""Forecast site approach after an observed gun kill, development only.

The cutoff is the first opposing firearm kill in a sampled preplant
window, which can occur after other round deaths. All 5,812 fordrole
clocks enter training. The primary holder score uses the 4,215 clocks
with a live mobile C4 carrier and no active planted bomb. Freeze the
focus at the radar site nearest the carrier by approximate navigation
distance. Elsewhere use the site of highest current T proximity. Routes
fall back to straight distance on failed navigation queries.

Measure progress as route distance saved over five seconds. Bound the
absolute change by 320 units and by 3D displacement plus 32. Each player
alive at cutoff contributes progress if still alive, otherwise zero.
Divide by the original live count on that side. Label yield at -64 or
below, advance at 64 or above and hold otherwise. A short round gets a
separate label. Ten-state indices are 3*T+CT with 0/1/2 for each side
and 9 if the round ends early. Thus progress can reflect rotation from
far away, and need not mean literal capture or control. Added occupancy
checks ask if more players are within 500 units at five seconds.
Near and far split the holder sample at 1,200 initial route units.
Treat that choice and any resulting differences as exploratory.

Position uses cutoff counts, resources, smoke-cleared geometry, distance,
speed and emissions. Motion adds the last one and two seconds of site
progress. Other substitutes that history at the second site. Chain
integrates hypothetical progress given the next gun kill over held
fordrole hazard probabilities. Five branches are no unique kill through
three seconds, early T, early CT, late T, late CT with late 64-192 ticks.
Static uses current geometry in that hazard's place. Flip swaps sides.
Known and oracle rows deliberately use later labels for diagnostics.

All win probabilities refer to T. Direct reproduces the deltarole full
threat baseline. Threat_first, threat_joint integrate the corresponding
conditional T values using the held first kill, then the joint forecast.
Product substitutes the marginal movement, and swapped exchanges team
progress labels. Current, prefix and first use a smaller position model.

Away diagnostics are retrospective. Compare surviving teammates outside
both the original fixed pair and the next killer and victim. Measure
approach from +3 to +5 seconds, compared with the two seconds before the
cutoff. For each side separately, match next-kill wins to losses within
strata of initial killing side, early or late kill, forecast advance
probability and prior approach. Shooter restricts to a next kill by or
against the original killer. Condition on the round lasting five seconds.
Intervals resample series at fixed held predictions and matching weights.
All splits overlap and no comparisons identify causal effects.
"""

import argparse

import numpy as np
import pandas as pd
from estuaryrole16 import core
from gaplivecache16 import DemoParser, sources
from history16 import OUT, development, load_forecasts
from inletrole16 import fit, intercept, norm, routes, softmax_fit
from scipy.special import expit
from tidetail16 import intervals
from volleyfirst16 import folds

ROOT = OUT / "grovespace_local"
GRID = OUT / "grovespace-local.npz"
TIMES = np.array([0, 64, 192, 320])
SPLITS = ("strict", "maps", "teams", "extra")


def parse(shard):
    d = development()[0]
    t = core()
    r = t["r"]
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    ROOT.mkdir(exist_ok=True)
    todo = {name: path for path, name in sources() if np.any(names == name)}
    assert len(todo) == len(set(names))
    for m, name in enumerate(sorted(todo)):
        if shard is not None and m % 3 != shard:
            continue
        key = name.replace("/", "_")
        out = ROOT / (key + ".npz")
        ids = np.flatnonzero(names == name)
        row = d.iloc[r[ids]]
        if not out.exists():
            with np.load(OUT / "smokecenters_local" / (key + ".npz")) as f:
                start, end = f["rounds"][row["round"].to_numpy() - 1].T
            ticks = t["tick"][ids]
            np.testing.assert_array_equal(end - ticks, t["remaining"][ids])
            times = np.minimum(ticks[:, None] + TIMES, end[:, None])
            parser = DemoParser(str(todo[name]))
            fields = ["X", "Y", "Z", "health"]
            req = np.unique(np.r_[start, times.ravel(), times.ravel() - 1])
            data = parser.parse_ticks(["team_num", *fields], ticks=req.tolist())
            data = data[data.team_num.isin([2, 3])].set_index(["tick", "steamid"])
            miss = ~np.isin(times, data.index.levels[0])
            assert not miss[:, 0].any()
            times[miss] -= 1
            x = np.zeros((len(ids), len(TIMES), 10, 4), "f")
            for group in row.groupby("round").indices.values():
                init = data.loc[start[group[0]]]
                roster = [v for team in [2, 3] for v in sorted(init.index[(init.team_num == team) & (init.health > 0)])]
                assert len(roster) == 10
                key_index = pd.MultiIndex.from_product([times[group].ravel(), roster])
                values = data.reindex(key_index)[fields].fillna(0).to_numpy(dtype="f")
                x[group] = values.reshape(len(group), len(TIMES), 10, 4)
            np.testing.assert_allclose(x[:, 0], t["x"][ids, -1][:, :, [0, 1, 2, 5]], atol=1e-4)
            temp = out.with_suffix(".new.npz")
            np.savez_compressed(temp, r=r[ids], x=x, miss=miss)
            temp.replace(out)
        with np.load(out) as f:
            np.testing.assert_array_equal(f["r"], r[ids])
        print(m, name, flush=True)


def read():
    with np.load(GRID) as f:
        return dict(f)


def change(start, end, before, after):
    # Bound spurious jumps from moving across a large navigation cell.
    reach = np.linalg.norm(before - after, axis=2) + 32
    return np.clip(start - end, -reach[:, None], reach[:, None]).clip(-320, 320)


def grid():
    d = development()[0]
    t = core()
    r = t["r"]
    n = len(r)
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    x = np.empty((n, 4, 10, 4), "f")
    miss = np.empty((n, 4), bool)
    for name in sorted(set(names)):
        ix = np.flatnonzero(names == name)
        with np.load(ROOT / (name.replace("/", "_") + ".npz")) as f:
            np.testing.assert_array_equal(r[ix], f["r"])
            x[ix] = f["x"]
            miss[ix] = f["miss"]
    now = t["x"][:, -1]
    alive = now[:, :, 5] > 0
    assert not ((x[:, 1:, :, 3] > 0) & (x[:, :-1, :, 3] <= 0)).any()
    row = np.arange(n)
    nearby = t["dist"][:, 0]
    c4 = now[:, :, 15] > 0
    planted = now[:, :, 13].max(1) > 0
    held = c4.any(1) & ~planted
    # The focus stays fixed at the site closest to the holder at the cutoff.
    # Backfill by current T occupancy when there is no mobile holder.
    pressure = (np.exp(-nearby[:, :, :5] / 650) * alive[:, None, :5]).sum(2)
    focus = np.where(held, (nearby * c4[:, None]).sum(2).argmin(1), pressure.argmax(1))
    meta = d.iloc[r].reset_index(drop=True)
    prev = t["x"][:, [0, 1], :, :3]
    past, pnav = routes(meta, prev)
    current, cnav = routes(meta, x[:, :2, :, :3])
    next_, nnav = routes(meta, x[:, 2:, :, :3])
    np.testing.assert_allclose(current[:, 0], nearby)
    dist = np.concatenate([past, current, next_], axis=1)
    nav = np.concatenate([pnav, cnav, nnav], axis=1)
    # Historical progress at one and two seconds. No later positions.
    momentum = np.stack([change(past[:, k], nearby, prev[:, k], x[:, 0, :, :3]) for k in range(2)], 1)
    advance = np.stack([change(nearby, dist[:, k + 2], x[:, 0, :, :3], x[:, k, :, :3]) for k in [1, 2, 3]], 1)
    stay = x[:, 1:, :, 3] > 0
    delta = advance * stay[:, :, None]
    count = alive.reshape(n, 2, 5).sum(2)
    team = delta.reshape(n, 3, 2, 2, 5).sum(4) / count[:, None, None]
    motion = team[row, :, focus]
    bucket = (motion >= 64).astype(int) - (motion <= -64).astype(int) + 1
    short = t["remaining"][:, None] < TIMES[1:]
    state = np.where(short, 9, bucket[:, :, 0] * 3 + bucket[:, :, 1])
    with np.load(OUT / "fordrole-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        delay = f["kill"]
        shooter = f["shooter"]
        victim = f["victim"]
        branch = np.where(delay < 999, 1 + 2 * (delay >= 64) + (shooter >= 5), 0)
        blind = f["blind"]
    print(
        "held",
        held.sum(),
        "short",
        short.sum(0),
        "missing",
        miss.sum(0),
        "fallback",
        ((~nav[:, 2]) & alive[:, None]).sum(),
        flush=True,
    )
    for key in (state[:, 2], state[held, 2], branch):
        print(np.bincount(key), flush=True)
    np.savez_compressed(
        GRID,
        r=r,
        x=x,
        miss=miss,
        nav=nav,
        dist=dist,
        focus=focus,
        held=held,
        momentum=momentum,
        progress=delta,
        motion=motion,
        state=state,
        branch=branch,
        delay=delay,
        shooter=shooter,
        victim=victim,
        blind=blind,
    )


def features(d, h, t, z):
    from inletrole16 import common

    r = t["r"]
    n = len(r)
    ii = np.arange(n)
    now = t["x"][:, -1]
    hp = now[:, :, 5]
    live = hp > 0
    mask = live.reshape(n, 2, 5)
    count = mask.sum(2)
    arena = pd.get_dummies(d["map"]).to_numpy(float)
    with np.load(OUT / "pressgrid-local.npz") as f:
        raw, _ = common(h[:, -1], d.seconds.to_numpy(), f["dist"][:, :, -1, :, 0], f["carrier"], arena)
    base, width = common(now, t["clock"], t["dist"][:, 0], now[:, :, 15] > 0, arena[r])
    focus = z["focus"]
    distance = t["dist"][ii, 0, focus]
    other = t["dist"][ii, 0, 1 - focus]
    proximity = np.exp(-distance / 650)
    carry = now[:, :, 15] > 0
    killer = t["s"]
    helper = t["ally"]
    occupants = distance < 500

    def mean(v):
        return (v.reshape(n, 2, 5) * mask).sum(2) / count

    def team(v):
        return (v.reshape(n, 2, 5) * mask).max(2)

    def holder(v):
        return (v * carry).sum(1)

    # Allow different movement baselines for being close and standing on site.
    condition = np.column_stack(
        [
            t["clock"],
            base[:, :6],
            base[:, 12:16],
            now[:, :, 13].max(1),
            z["held"],
            killer < 5,
            helper < 5,
            team(proximity),
            mean(proximity),
            mean(occupants),
            mean(np.minimum(distance, 2400)),
            team(np.exp(-other / 650)),
            mean(np.exp(-other / 650)),
            mean(distance <= 90),
            holder(proximity),
            holder(np.minimum(distance, 2400)),
            proximity[ii, killer],
            proximity[ii, helper],
            mean(hp),
            mean(now[:, :, 7]),
        ]
    )

    # Per-side motion and pressure already visible by the cutoff.
    def trend(site):
        lead = z["momentum"][ii, :, site]
        a = lead[:, 0]
        b = lead[:, 1]
        near = np.exp(-t["dist"][ii, 0, site] / 650)
        return np.column_stack(
            [
                mean(a),
                mean(b),
                mean(a - b),
                mean(b * near),
                mean(np.abs(a)),
                mean(a > 80),
                mean(a < -80),
                team(b),
                team(-b),
                holder(a),
                holder(b),
                a[ii, killer],
                a[ii, helper],
            ]
        )

    attack = (t["wall"] & ~t["smoke"]) & live[:, :, None] & live[:, None]
    attack &= np.arange(10)[None, :, None] // 5 != np.arange(10)[None, None, :] // 5
    exposed = attack.any(1)
    movement = np.linalg.norm(now[:, :, :3] - t["x"][:, 1, :, :3], axis=2)
    cues = t["cues"].sum(1)
    threats = np.column_stack(
        [
            mean(exposed),
            mean(now[:, :, 14] > 0),
            mean(cues[:, :, 0] > 0),
            mean(cues[:, :, 1] > 0),
            mean(movement),
            mean(movement < 50),
            mean(movement * proximity),
            mean(exposed * proximity),
            holder(movement),
            z["blind"],
        ]
    )
    return raw, base, condition, threats, trend(focus), trend(1 - focus)


def branch_scores(split, r):
    with np.load(OUT / f"fordrole-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)

        def compress(key):
            p = f["q_" + key]
            v = p.sum(3).reshape(len(r), 2, 2, 5).sum(3).reshape(len(r), 4)
            return np.c_[1 - v.sum(1), v]

        hazard = compress("hazard")
        static = compress("static")
    return hazard, static


def path(split):
    return OUT / f"grovespace-{split}-local.npz"


def build(split):
    import time

    from deltarole16 import path as prior_path

    d, h = development()[:2]
    t = core()
    z = read()
    r = t["r"]
    np.testing.assert_array_equal(z["r"], r)
    n = len(r)
    result = d.win.to_numpy(float)
    won = result[r]
    raw, base, condition, threats, trend, away = features(d, h, t, z)
    from deltarole16 import inputs

    _, _, _, action, _, cues, forward, _, _, lateral = inputs(d, h, t)
    generic, match = action[:2]
    sign = np.where(t["s"] < 5, 1.0, -1.0)
    use0, groups = folds(d, np.arange(len(d)), len(load_forecasts()[0]), split)
    use = use0[r]
    locate = np.cumsum(use) - 1
    seen = np.zeros(n, int)
    hazard, static = branch_scores(split, r[use])
    with np.load(prior_path(split)) as f:
        np.testing.assert_array_equal(f["r"], r[use])
        side = t["s"][use] < 5
        out = {k: np.where(side, f["p_" + k], 1 - f["p_" + k]) for k in ("direct", "terminal")}
    branch = z["branch"]
    space = z["state"][:, 2]
    # Increasing index in each side dimension means advancing.
    layout = np.zeros((10, 2))
    layout[:9] = np.column_stack([np.repeat([-1, 0, 1], 3), np.tile([-1, 0, 1], 3)])
    move = np.c_[np.eye(10) * 1.4, layout * 3, (layout[:, 0] - layout[:, 1]) * 2]
    marks = np.c_[np.eye(5) * 1.75, [0, 4, -4, 4, -4]]
    start = time.perf_counter()
    for step, (left, right) in enumerate(groups):
        a, b = left[r], right[r]
        if not b.any():
            continue
        assert not np.any(a & b)
        seen[b] += 1
        ids = locate[b]

        def put(name, p, ids=ids):
            out.setdefault(name, np.zeros((use.sum(), *p.shape[1:])))[ids] = p

        def std(v, a=a):
            return norm(v, a).clip(-5, 5)

        state = std(condition) * 0.56
        observed = np.c_[state, std(threats) * 0.4]
        motion = np.c_[observed, std(trend) * 0.54]
        wrong = np.c_[observed, std(away) * 0.54]
        # The next casualty branch controls the hypothetical five-second outcome.
        q = hazard[ids]
        reverse = q[:, [0, 2, 1, 4, 3]]
        cases = np.hstack([np.repeat(motion[b], 5, axis=0), np.tile(marks, (b.sum(), 1))])
        conditional = softmax_fit(np.c_[motion[a], marks[branch[a]]], space[a], cases).reshape(-1, 5, 10)
        mixture = conditional * q[:, :, None]
        put("q_position", softmax_fit(observed[a], space[a], observed[b]))
        put("q_other", softmax_fit(wrong[a], space[a], wrong[b]))
        independent = softmax_fit(motion[a], space[a], motion[b])
        put("q_motion", independent)
        put("q_known", conditional[np.arange(len(ids)), branch[b]])
        put("q_chain", mixture.sum(1))
        put("q_static", (conditional * static[ids, :, None]).sum(1))
        put("q_flip", (conditional * reverse[:, :, None]).sum(1))
        put("conditional", conditional)
        put("hazard", q)
        # Transfer a regular-clock value baseline from the same outer group.
        train = raw[left]
        m = train.mean(0)
        scale = train.std(0).clip(0.05)
        coef = fit(intercept((train - m) / scale), result[left], 120)
        prior = intercept(((base - m) / scale).clip(-8, 8)) @ coef
        landmark = intercept(np.c_[prior, 0.40 * std(base), 0.38 * observed])
        direct = np.c_[landmark, 0.30 * std(trend)]
        for key, v in (("current", landmark), ("prefix", direct)):
            coef = fit(v[a], won[a], 100, prior[a])
            put(key, expit(v[b] @ coef + prior[b]))

        def value(cov, y, direct=direct, a=a, b=b, prior=prior):
            x = np.c_[direct[a], cov[y[a]]]
            beta = fit(x, won[a], 100, prior[a])
            logits = direct[b] @ beta[: direct.shape[1]] + prior[b]
            return expit(logits[:, None] + cov @ beta[direct.shape[1] :])

        f = value(marks, branch)
        v = value(move, space)
        put("first", (f * q).sum(1))
        put("space", (v * independent).sum(1))
        put("integrated", (v * mixture.sum(1)).sum(1))
        code = np.c_[np.repeat(marks, 10, axis=0), np.tile(move, (5, 1))]
        price = value(code, branch * 10 + space).reshape(-1, 5, 10)
        put("joint", (price * mixture).sum((1, 2)))
        put("product", (price * q[:, :, None] * independent[:, None]).sum((1, 2)))
        put("swapped", (price * mixture[:, :, [0, 3, 6, 1, 4, 7, 2, 5, 8, 9]]).sum((1, 2)))
        put("joint_price", price)
        put("oracle", price[np.arange(len(ids)), branch[b], space[b]])
        put("first_oracle", f[np.arange(len(ids)), branch[b]])
        # Rebuild the direct individual-contact comparator in T coordinates.
        # Multiplying the entire matrix by side preserves the free bias term.
        carry = sign[:, None]
        body = (
            np.c_[
                np.ones(n),
                prior * sign,
                sign,
                0.45 * std(base) * carry,
                0.36 * std(generic),
                0.28 * std(match),
                0.14 * std(cues),
                0.10 * std(lateral),
                0.16 * std(forward),
            ]
            * carry
        )
        beta = fit(body[a], won[a], 100, prior[a])
        np.testing.assert_allclose(expit(body[b] @ beta + prior[b]), out["direct"][ids], atol=1e-7)
        full = value(marks, branch, direct=body)
        put("threat_first", (full * q).sum(1))
        put("threat_flip", (full * reverse).sum(1))
        put("threat_static", (full * static[ids]).sum(1))
        combined = value(code, branch * 10 + space, direct=body).reshape(-1, 5, 10)
        put("threat_joint", (combined * mixture).sum((1, 2)))
        put("threat_swap", (combined * mixture[:, :, [0, 3, 6, 1, 4, 7, 2, 5, 8, 9]]).sum((1, 2)))
        put("threat_price", full)
        if step % 10 == 0:
            print(split, step, time.perf_counter() - start, flush=True)
    np.testing.assert_array_equal(seen, use.astype(int))
    for key, p in out.items():
        assert np.isfinite(p).all()
        if key.startswith("q_"):
            np.testing.assert_allclose(p.sum(1), 1)
    np.savez_compressed(path(split), r=r[use], **out)


def summarize(split, d, t, z):
    with np.load(path(split)) as f:
        p = dict(f)
    r = p.pop("r")
    idx = np.searchsorted(t["r"], r)
    np.testing.assert_array_equal(t["r"][idx], r)
    frame = d.iloc[r].reset_index(drop=True)
    n = len(r)
    outcome = frame.win.to_numpy(float)
    target = z["state"][idx, 2]
    state = np.eye(10)[target]
    y = z["branch"][idx]
    held = z["held"][idx]
    scopes = dict(all=r >= 0, holder=held, blocked=held & z["blind"][idx])
    carrier_dist = (z["dist"][idx, 2, z["focus"][idx]] * t["x"][idx, -1, :, 15]).sum(1)
    # Exploratory distance breakdown. The same threshold is used on all splits.
    scopes.update(near=held & (carrier_dist < 1200), far=held & (carrier_dist >= 1200))
    checks = []
    rows = []
    prices = [
        ("current", "prefix"),
        ("prefix", "first"),
        ("prefix", "space"),
        ("prefix", "integrated"),
        ("first", "joint"),
        ("product", "joint"),
        ("swapped", "joint"),
        ("direct", "first"),
        ("direct", "threat_first"),
        ("terminal", "threat_first"),
        ("threat_static", "threat_first"),
        ("threat_flip", "threat_first"),
        ("threat_first", "threat_joint"),
        ("threat_swap", "threat_joint"),
        ("first_oracle", "oracle"),
    ]
    for pair in prices:
        checks.append(("win", *pair))
    qlist = [
        ("position", "motion"),
        ("other", "motion"),
        ("motion", "chain"),
        ("static", "chain"),
        ("flip", "chain"),
        ("position", "chain"),
        ("motion", "known"),
    ]
    bank = {"win": {name: (p[name] - outcome) ** 2 for name in {label for pair in prices for label in pair}}}
    events = dict(
        take_t=np.array([6, 7, 8]),
        take_ct=np.array([2, 5, 8]),
        both=np.array([8]),
        t_over_ct=np.array([3, 6, 7]),
        ct_over_t=np.array([1, 2, 5]),
    )
    for task in ["formation", "logloss", *events]:
        losses = {}
        for name, v in p.items():
            if not name.startswith("q_"):
                continue
            if task == "formation":
                loss = ((v - state) ** 2).sum(1)
            elif task == "logloss":
                loss = -np.log(v[np.arange(n), target].clip(min=1e-12))
            else:
                loss = (v[:, events[task]].sum(1) - np.isin(target, events[task])) ** 2
            losses[name[2:]] = loss
        bank[task] = losses
        checks.extend((task, a, b) for a, b in qlist)
    for scope, mask in scopes.items():
        weights = np.ones(mask.sum()) / mask.sum()
        before = np.column_stack([bank[k][a][mask] for k, a, b in checks])
        after = np.column_stack([bank[k][b][mask] for k, a, b in checks])
        stats = intervals(frame.iloc[mask], weights, before - after)
        stats.update(base=weights @ before, score=weights @ after, gain=weights @ (before - after))
        for j, (task, a, b) in enumerate(checks):
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task=task,
                    ref=a,
                    model=b,
                    n=mask.sum(),
                    **{key: v[j] for key, v in stats.items()},
                )
            )
    if split != "strict":
        return rows
    assert np.all(idx == np.arange(n))
    k = t["s"]
    post = z["motion"][:, 2]
    for side in [0, 1]:
        for branch in range(5):
            sel = held & (k // 5 == side) & (y == branch)
            full = sel & (target < 9)
            rows.append(
                dict(
                    split=split,
                    scope=("t_first", "ct_first")[side],
                    task="observed",
                    model=("no_unique", "t_early", "ct_early", "t_late", "ct_late")[branch],
                    n=sel.sum(),
                    full=full.sum(),
                    t_units=post[full, 0].mean(),
                    ct_units=post[full, 1].mean(),
                    t_win=outcome[sel].mean(),
                    forecast=p["threat_first"][sel].mean(),
                )
            )
    focus = z["focus"]

    def occupancy(col):
        close = z["dist"][np.arange(n), col + 2, focus] <= 500
        return (close & (z["x"][:, col, :, 3] > 0)).reshape(n, 2, 5).sum(2)

    gain = occupancy(3) > occupancy(0)
    for task, codes in events.items():
        correct = np.isin(target, codes)
        for model in ("position", "other", "motion", "chain", "flip"):
            prob = p["q_" + model][:, codes].sum(1)
            ordered = np.argsort(-prob, kind="stable")
            ordered = ordered[held[ordered]]
            for label, ix in [
                ("top100", ordered[:100]),
                ("top500", ordered[:500]),
                ("above60", ordered[prob[ordered] >= 0.60]),
            ]:
                if len(ix):
                    rows.append(
                        dict(
                            split=split,
                            scope=label,
                            task=task,
                            model=model,
                            n=len(ix),
                            positive=correct[ix].sum(),
                            reached_t=(gain[ix, 0] & (target[ix] != 9)).sum(),
                            reached_ct=(gain[ix, 1] & (target[ix] != 9)).sum(),
                            rate=correct[ix].mean(),
                            forecast=prob[ix].mean(),
                            t_win=outcome[ix].mean(),
                        )
                    )
    rows += bystanders(frame, t, z, p, events)
    return rows


def bystanders(frame, t, z, p, events):
    # Realized participants and five-second survivors define a retrospective
    # check only. None of these selectors enter forecasting.
    now = t["x"][:, -1]
    near = z["focus"]
    r = np.arange(len(near))
    remaining = t["remaining"]
    branch = z["branch"]
    side = t["s"] // 5
    linked = (t["s"] == z["shooter"]) | (t["s"] == z["victim"])
    next_side = z["shooter"] // 5
    people = np.column_stack([t["s"], t["ally"], z["shooter"], z["victim"]])
    bystander = ~(people[:, :, None] == np.arange(10)).any(1)
    x = z["x"]
    alive = x[:, 3, :, 3] > 0
    assert not np.any(alive & (now[:, :, 5] == 0))
    later = change(z["dist"][:, 4], z["dist"][:, 5], x[:, 2, :, :3], x[:, 3, :, :3])[r, near]
    previous = z["momentum"][r, 0, near]
    code = pd.factorize(frame.series)[0]
    g = code.max() + 1
    draws = np.random.default_rng(2026).multinomial(g, np.full(g, 1 / g), size=5000)
    rows = []
    for perspective, table in enumerate(["take_t", "take_ct"]):
        keep = bystander & alive & (np.arange(10)[None, :] // 5 == perspective)
        count = keep.sum(1)
        before = (previous * keep).sum(1) / count.clip(min=1)
        after = (later * keep).sum(1) / count.clip(min=1)
        won = next_side == perspective
        # Match on cutoff forecast of site approach, earlier movement by the
        # same players, original shooting side and intervention timing bin.
        outlook = p["q_motion"][:, events[table]].sum(1)
        strata = (side * 2 + (branch >= 3)) * 6 + np.minimum((outlook * 6).astype(int), 5)
        strata = strata * 3 + np.digitize(before, [-40, 40])
        base = z["held"] & (remaining >= 320) & (count > 0) & (branch > 0)
        for scope, sel in [("all", base), ("shooter", base & linked), ("other", base & ~linked)]:
            hit = sel & won
            loss = sel & ~won
            freq = np.bincount(strata[hit], minlength=72)
            miss = np.bincount(strata[loss], minlength=72)
            support = np.minimum(freq, miss)
            high = hit * support[strata] / freq[strata].clip(min=1)
            low = loss * support[strata] / miss[strata].clip(min=1)

            def evaluate(w, v, code=code, g=g, draws=draws):
                denominator = draws @ np.bincount(code, w, minlength=g)
                numerator = draws @ np.bincount(code, w * v, minlength=g)
                return w @ v / w.sum(), np.divide(
                    numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0
                )

            for task, val in (("prior", before), ("response", after), ("change", after - before)):
                a, left = evaluate(high, val)
                b, right = evaluate(low, val)
                lo, hi = np.nanquantile(left - right, [0.025, 0.975])
                rows.append(
                    dict(
                        split="strict",
                        scope="away_" + scope,
                        task=task,
                        model=("t", "ct")[perspective],
                        n=sel.sum(),
                        positive=hit.sum(),
                        matched=support.sum(),
                        base=b,
                        score=a,
                        gain=a - b,
                        series_low=lo,
                        series_high=hi,
                    )
                )
    return rows


def score():
    d = development()[0]
    z = read()
    t = core()
    df = pd.DataFrame([row for split in SPLITS for row in summarize(split, d, t, z)])
    df.to_csv(OUT / "grovespace.csv", index=False, float_format="%.10f")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--parse", type=int)
    cli.add_argument("--grid", action="store_true")
    cli.add_argument("--split", choices=SPLITS)
    cli.add_argument("--score", action="store_true")
    args = cli.parse_args()
    if args.parse is not None:
        parse(args.parse)
    elif args.grid:
        grid()
    elif args.split:
        build(args.split)
    elif args.score:
        score()
    else:
        parse(None)
        grid()
        for split in SPLITS:
            build(split)
        score()


if __name__ == "__main__":
    main()
