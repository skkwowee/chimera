"""Development only. Can a spectator identify who trades the opening kill?

One observation per round at the first death, if a unique opposing firearm
kill 1-192 ticks after the latest eligible preplant 5v5 flash. A trade is a
live teammate of the victim killing that exact killer by gun at +1..128.
Keep intervening deaths and short rounds. A stricter summary requires the
return to be the next untied death. The killer and victim are observed
inputs. All pose, shot and damage evidence precedes the opening kill.
A fresh duration report is an engine marker. Players' perception, intent
and the causal effect of a trade on round outcome are not identified.

Scores use the five mutually exclusive alternatives of four possible
helpers or no trade. Gains are reductions in Brier loss. Event is the
binary term, role fixes the control event mass and reallocates it, id
scores conditional identity among realized trades only. Intervals are
percentiles from resampling series, holding fits fixed. Named alerts
require probability at least .20. Before_shot counts correct calls with
at least half a second to the helper's first recorded gunshot at or after
the kill, even if that helper was already engaged before the opening.
Frozen keeps current cues and readiness but rewinds the geometry only.
Before_nominal_end counts trades before the displayed duration from
a fresh zero-to-positive report would elapse. It does not imply a kill
while fully blinded. Active clip without reload is a readiness proxy.
The latest pop can precede a plant that occurs before the kill. Only
the matched comparison additionally requires preplant opening kills.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from fusehunt16 import fit
from fuserisk16 import sets
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from recoverfield16 import rays


def openings(z, e):
    r, tick = z["r"], z["tick"]
    assert (np.diff(e[:, 0]) >= 0).all()
    assert (z["x"][:, 4, :, 5] > 0).all()
    rows = []
    skipped = []
    for key, g in pd.Series(r).groupby(r).indices.items():
        lo, hi = np.searchsorted(e[:, 0], [key, key + 1])
        _, t, actor, target, gun, kind, dmg = e[lo:hi].T
        deaths = np.flatnonzero(kind == 1)
        assert np.all(np.diff(t) >= 0)
        if not len(deaths):
            continue
        ix = deaths[0]
        anchor = t[ix]
        pops = g[(tick[g] < anchor) & (tick[g] >= anchor - 192)]
        if not len(pops):
            continue
        pop = pops[tick[pops].argmax()]
        killer, victim = actor[ix], target[ix]
        tie = (t[deaths] == anchor).sum() != 1
        eligible = gun[ix] and killer >= 0 and victim >= 0 and killer // 5 != victim // 5
        skipped.append((key, tie, not eligible))
        if tie or not eligible:
            continue
        assert anchor > tick[pop] and (tick[g] < anchor).all()
        candidates = victim // 5 * 5 + np.arange(5)
        candidates = candidates[candidates != victim]
        age = anchor - tick[pop]
        # Last observed sample STRICTLY before the opening kill. Earlier
        # complete samples are the only possible fallback on missing frames.
        offsets = z["offsets"]
        ok = z["present"][pop].all(1) & (offsets < age)
        frame = np.flatnonzero(ok)[-1]
        assert frame >= 4 and (z["x"][pop, frame, :, 5] > 0).all()
        # Return event. Time and role labels remain separate from inputs.
        lag = t - anchor
        trade = -1
        same_tick = False
        strict = False
        wait = 999
        returned = np.flatnonzero((kind == 1) & (target == killer) & (lag > 0) & (lag <= 128))
        if len(returned):
            assert len(returned) == 1
            event = returned[0]
            a = actor[event]
            alive = not ((t[deaths] < t[event]) & (target[deaths] == a)).any()
            if gun[event] and a in candidates and alive:
                trade = a
                wait = lag[event]
                same_tick = (t[deaths] == t[event]).sum() > 1
                strict = not same_tick and deaths[1] == event
        # Observed first shot since the kill, including simultaneous fire as
        # zero lead. It enters only the retrospective timing summaries.
        shot = (gun == 1) & (kind == 2) & (lag >= 0)
        discharge = np.array([lag[shot & (actor == a)].min(initial=999) for a in candidates])
        near = (lag >= -32) & (lag < 0) & (gun == 1)
        shots = near & (kind == 2)
        hurt = near & (kind == 0) & (dmg > 0) & (target >= 0) & (actor >= 0) & (target // 5 != actor // 5)

        def had(condition, cols=actor, candidates=candidates):
            return np.isin(candidates, cols[condition])

        fire = had(shots)
        other = had(hurt)
        incoming = had(hurt, target)
        tagged = had(hurt & (target == killer))
        threatened = had(hurt & (actor == killer), target)
        clean = ~(fire | other | incoming)
        # No gun exchange between either opening participant and anyone
        # in the half second before detonation. This is a stricter subset.
        start = tick[pop]
        ongoing = (t >= start - 32) & (t < start) & (gun == 1) & ((kind == 0) | (kind == 2))
        open_fight = (ongoing & (np.isin(actor, [killer, victim]) | np.isin(target, [killer, victim]))).any()
        rows.append(
            dict(
                r=key,
                pop=pop,
                first=pop == g[0],
                one=len(pops) == 1,
                tick=anchor,
                killer=killer,
                victim=victim,
                age=age,
                frame=frame,
                stale=age - offsets[frame],
                candidates=candidates,
                trade=trade,
                wait=wait,
                discharge=discharge,
                strict=strict,
                tied=same_tick,
                fire=fire,
                other=other,
                incoming=incoming,
                clean=clean,
                tagged=tagged,
                threatened=threatened,
                open_fight=open_fight,
            )
        )
    result = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
    assert np.unique(result["r"]).size == len(rows)
    return result, np.array(skipped)


def prepare(d, z, o, field):
    p = o["pop"]
    r = o["r"]
    row = np.arange(len(p))
    k = o["killer"]
    v = o["victim"]
    j = o["candidates"]
    latest = z["x"][p, o["frame"]]
    frozen = z["x"][p, 4]
    time = z["clock"][p] + z["offsets"][o["frame"]] / 64
    # Wall/smoke and view angles are static replay approximations.
    vis, smoke = rays(d.iloc[r].reset_index(drop=True), latest, time)
    open_now = vis & ~smoke
    original = field["wall"][p] & ~field["smoke"][p]
    assert (open_now[o["frame"] == 4] == original[o["frame"] == 4]).all()
    fresh = (z["x"][p, 3, :, 14] == 0) & (frozen[:, :, 14] > 0)
    span = frozen[:, :, 14] * fresh
    h = row[:, None]
    foe = k[:, None]
    who = z["who"][p]
    grid_j = (v // 5)[:, None] * 5 + np.arange(5)

    def stack(*vals):
        return np.stack(np.broadcast_arrays(*vals), axis=2).astype(float)

    def add(*vals):
        return np.concatenate(vals, axis=2)

    base = stack(
        (v // 5)[:, None],
        (who // 5 == v // 5)[:, None],
        (who == k)[:, None],
        j == who[:, None],
        o["age"][:, None] / 192,
        o["stale"][:, None] / 64,
        frozen[h, j, 5] / 100,
        frozen[h, j, 7] / 5000,
        frozen[h, foe, 5] / 100,
        frozen[h, foe, 7] / 5000,
        frozen[h, grid_j, 5].sum(1, keepdims=True) / 500,
    )

    def support(x, wall, foe, permute=False):
        # Preserve each candidate's location. In the swapped version cyclically
        # reassign only teammate orientations, keeping the killer's aim fixed.
        angle = degrees(x)
        at = x[h, j, :3]
        ally_gap = np.linalg.norm(at - x[h, v[:, None], :3], axis=2)
        target_gap = np.linalg.norm(at - x[h, foe, :3], axis=2)
        contact = wall[h, j, foe]
        if permute:
            alt = x.copy()
            alt[h, j, 3:5] = x[h, np.roll(j, 1, 1), 3:5]
            theta = degrees(alt)[h, j, foe]
        else:
            theta = angle[h, j, foe]
        aim = np.exp(-theta / 20)
        aimed = np.exp(-angle[h, foe, j] / 20)
        a = np.exp(-ally_gap / 650)
        b = np.exp(-target_gap / 750)
        distance = stack(a, b)
        facing = stack(aim, aimed, aim * b, contact, contact * aim)
        return distance, facing, dict(near=ally_gap, foe=target_gap, theta=theta, contact=contact)

    distance, facing, diag = support(latest, open_now, foe)
    old, earlier, _ = support(frozen, original, foe)
    _, swap, _ = support(latest, open_now, foe, True)
    _, decoy, _ = support(latest, open_now, (foe // 5) * 5 + (foe + 1) % 5)
    clip = (latest[h, j, 8] > 0) & (latest[h, j, 9] == 0)
    usable = clip & (latest[h, j, 14] == 0)
    # Find the most recent eligible detonation with a new report matching
    # the last observed positive value. A duration may repeat, onset may
    # be censored, and a reported second need not equal actual blindness.
    reports = z["x"][:, 4, :, 14]
    onset = (reports > 0) & (reports != z["x"][:, 3, :, 14])
    residual = np.zeros_like(span)
    unknown = np.zeros(span.shape, bool)
    for a, ix in enumerate(p):
        candidates = np.flatnonzero((z["r"] == r[a]) & (z["tick"] <= z["tick"][ix]))
        match = onset[candidates] & (reports[candidates] == latest[a, :, 14])
        mark = np.where(match, z["tick"][candidates, None], -1).max(0)
        unknown[a] = (latest[a, :, 14] > 0) & (mark < 0)
        residual[a] = np.where(mark >= 0, np.maximum(latest[a, :, 14] - (o["tick"][a] - mark) / 64, 0), 0)
    clock_status = stack(residual[h, j], residual[h, foe], unknown[h, j], unknown[h, foe])
    reported = latest[:, :, 14]
    raw_status = stack(reported[h, j], reported[h, foe], unknown[h, j], unknown[h, foe])
    impaired = residual[h, j] > 0.5
    # Clip and no reload are proxies only. Positive duration may be stale.
    status = stack(clip, latest[h, j, 9] > 0, latest[h, j, 14] > 0, span[h, j], span[h, v[:, None]], span[h, foe])
    cues = stack(o["fire"], o["other"], o["incoming"], o["tagged"], o["threatened"])
    # Prior movement relative to the victim and shooter. The previous
    # sample may precede the pop. Do not interpolate missing positions.
    before = z["x"][p, o["frame"] - 1]
    offsets = z["offsets"]
    duration = offsets[o["frame"]] - offsets[o["frame"] - 1]
    good = (duration >= 16) & (before[:, :, 5] > 0).all(1)

    def drift(index):
        delta = latest[h, index, :3] - latest[h, j, :3]
        steps = latest[h, j, :3] - before[h, j, :3]
        projected = (delta * steps).sum(2) / np.linalg.norm(delta, axis=2).clip(1)
        return np.where(good[:, None], projected / duration[:, None] * 64 / 250, 0).clip(-1, 1)

    prior = np.where(good[:, None, None], before, latest)
    convergence = np.exp(-diag["theta"] / 20) - np.exp(-degrees(prior)[h, j, foe] / 20)
    trajectory = stack(drift(v[:, None]), drift(foe), convergence)
    scene = add(base, distance, facing)
    ready = add(scene, status)
    models = dict(
        state=base,
        distance=add(base, distance),
        scene=scene,
        ready=ready,
        full=add(ready, cues),
        motion=add(ready, cues, trajectory),
        clock=add(ready, cues, clock_status),
        raw=add(ready, cues, raw_status),
        only_helpers=add(ready, cues, clock_status[:, :, [0, 2]]),
        only_shooter=add(ready, cues, clock_status[:, :, [1, 3]]),
        known_clock=add(ready, cues, clock_status[:, :, :2]),
        wrong_clock=add(ready, cues, np.roll(clock_status, 1, axis=1)),
        peer_motion=add(ready, cues, np.roll(trajectory, 1, axis=1)),
        frozen=add(base, old, earlier, status, cues),
        swap=add(base, distance, swap, status, cues),
        decoy=add(base, distance, decoy, status, cues),
        wrong_status=add(scene, np.roll(status, 1, axis=1), cues),
        wrong_cues=add(ready, np.roll(cues, 1, axis=1)),
    )
    diag.update(
        clip=clip,
        impaired=impaired,
        uncertain=unknown[h, j],
        available=clip & ~impaired,
        no_report_now=latest[h, j, 14] == 0,
        usable=usable,
        marked=fresh[h, j],
        victim=fresh[row, v],
        killer=fresh[row, k],
        no_report=(frozen[:, :, 14] == 0).all(1),
        no_new=~fresh.any(1),
        long=span[row, v] >= 1.5,
        support=(diag["near"] < 500) & usable,
        clean=o["clean"],
        killed_by_thrower=who == k,
        win=d.win.to_numpy()[r] == (v < 5),
        thrower=who[:, None] == j,
        reported_ticks=64 * span[h, j],
        same_team=v // 5 == who // 5,
    )
    return models, diag


def score(d, n, o, models, g):
    r = o["r"]
    trader = o["trade"] >= 0
    roles = o["candidates"] == o["trade"][:, None]
    assert (roles.sum(1) == trader).all()
    true = np.c_[roles, ~trader]
    group = np.repeat(np.arange(len(r)), 4)
    rows = []
    for split in ("teams", "maps", "extra"):
        held = (r >= n) if split == "extra" else (r < n)
        p = {key: np.full((len(r), 5), np.nan) for key in models}
        for a, b in sets(d, n, r, split):
            for key, x in models.items():
                assert np.isnan(p[key][b]).all()
                prob = fit(x.reshape(len(group), -1), roles.reshape(-1, 1), group, a, b).reshape(-1, 4)
                p[key][b] = np.c_[prob, 1 - prob.sum(1)]
        for v in p.values():
            assert np.isfinite(v[held]).all() and (v[held] >= 0).all()
        for scope, mask in dict(
            all=held,
            recipient=g["victim"],
            no_new=g["no_new"],
            clean=o["clean"].all(1),
            later=o["age"] > 32,
            involved=~o["clean"].all(1),
            stale16=o["stale"] <= 16,
        ).items():
            ix = held & mask
            compare = setup(d, r[ix])
            y = trader[ix]
            for model, control in [
                ("distance", "state"),
                ("scene", "distance"),
                ("ready", "scene"),
                ("full", "ready"),
                ("full", "distance"),
                ("full", "frozen"),
                ("full", "swap"),
                ("full", "decoy"),
                ("clock", "full"),
                ("clock", "raw"),
                ("clock", "only_helpers"),
                ("clock", "only_shooter"),
                ("known_clock", "full"),
                ("clock", "wrong_clock"),
                ("motion", "full"),
                ("motion", "peer_motion"),
                ("full", "wrong_status"),
                ("full", "wrong_cues"),
            ]:
                if scope != "all" and (model, control) not in [
                    ("full", "distance"),
                    ("full", "frozen"),
                    ("full", "swap"),
                ]:
                    continue
                prob = p[model][ix]
                ref = p[control][ix]
                name = prob[:, :4].argmax(1)
                correct = roles[ix][np.arange(len(name)), name]
                call = prob[:, :4].max(1) >= 0.2
                total = 1 - prob[:, 4]
                # Attribute identity only by restoring the control's event
                # probability, retaining this model's conditional trader mix.
                fixed = np.c_[prob[:, :4] * ((1 - ref[:, 4]) / total)[:, None], ref[:, 4]]

                def joint(v, truth=true[ix]):
                    return ((v - truth) ** 2).sum(1)

                def event(v, target=y):
                    return (1 - v[:, 4] - target) ** 2

                row = dict(
                    split=split,
                    scope=scope,
                    model=model,
                    control=control,
                    n=ix.sum(),
                    trades=y.sum(),
                    expected=total.sum(),
                    brier=joint(prob).mean(),
                    binary=event(prob).mean(),
                    correct=correct.sum(),
                    calls=call.sum(),
                    hits=(call & correct).sum(),
                    half_second=(call & correct & (o["wait"][ix] >= 32)).sum(),
                    full_second=(call & correct & (o["wait"][ix] >= 64)).sum(),
                    before_shot=(
                        call
                        & correct
                        & (o["discharge"][ix][np.arange(len(name)), name] >= 32)
                        & (o["discharge"][ix][np.arange(len(name)), name] <= o["wait"][ix])
                    ).sum(),
                    before_shot_win=(
                        call
                        & correct
                        & (o["discharge"][ix][np.arange(len(name)), name] >= 32)
                        & (o["discharge"][ix][np.arange(len(name)), name] <= o["wait"][ix])
                        & g["win"][ix]
                    ).sum(),
                    called_no_trade=(call & ~y).sum(),
                    expected_calls=prob[:, :4].max(1)[call].sum(),
                    **compare(joint(ref) - joint(prob)),
                )
                for label, change in [("event", event(ref) - event(prob)), ("role", joint(ref) - joint(fixed))]:
                    row.update({label + "_" + k: v for k, v in compare(change).items() if k != "improved"})
                if scope == "all":
                    # Proper conditional identity diagnostic on realized
                    # trades only. This is not a callable subset.
                    got = roles[ix][y]

                    def cond(v, got=got, mask=y):
                        mass = v[mask, :4]
                        return ((mass / mass.sum(1, keepdims=True) - got) ** 2).sum(1)

                    row.update(
                        {"id_" + k: v for k, v in setup(d, r[ix][y])(cond(ref) - cond(prob)).items() if k != "improved"}
                    )
                rows.append(row)
    return rows


def difference(d, r, population, outcome):
    # Reweight whole series. Skip undefined bootstrap contrasts when a rare
    # group vanishes. Report no interval for entirely absent groups.
    s = pd.factorize(d.series.iloc[r])[0]
    m = s.max() + 1
    counts = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=6000)

    def rate(p):
        total = counts @ np.bincount(s, weights=p)
        return (counts @ np.bincount(s, weights=p * outcome)) / np.where(total > 0, total, np.nan)

    if not population.any() or population.all():
        return {}
    diff = outcome[population].mean() - outcome[~population].mean()
    low, high = np.nanquantile(rate(population) - rate(~population), [0.025, 0.975])
    return dict(gap=diff, gap_low=low, gap_high=high)


def describe(d, n, o, g, skipped):
    r = o["r"]
    target = o["trade"] >= 0
    success = o["candidates"] == o["trade"][:, None]
    win = g["win"]
    rows = []
    near = g["near"].argmin(1)
    ix = np.arange(len(r))
    for split, held in (("core", r < n), ("extra", r >= n)):
        screen = skipped[(skipped[:, 0] >= n) == (split == "extra")]
        assert held.sum() == (~(screen[:, 1] | screen[:, 2]).astype(bool)).sum()
        for name, mask in dict(
            all=held,
            one_pop=o["one"],
            first_pop=o["first"],
            no_open_fight=~o["open_fight"],
            under_one_sec=o["age"] <= 64,
            later=o["age"] > 64,
            victim_report=g["victim"],
            victim_long=g["long"],
            victim_no_new=~g["victim"],
            nobody_new=g["no_new"],
            nobody_positive=g["no_report"],
            all_quiet=o["clean"].all(1),
            fresh_help=g["marked"].any(1),
            thrower_team_lost=g["same_team"],
            thrower_team_killed=~g["same_team"],
            by_thrower=g["killed_by_thrower"],
            both_marked=g["victim"] & g["killer"],
            nearest_fresh=g["marked"][ix, near],
            nearest_no_new=~g["marked"][ix, near],
            nearby_clip=g["support"].any(1),
            no_nearby_clip=~g["support"].any(1),
            visible=g["contact"].any(1),
            hidden=~g["contact"].any(1),
        ).items():
            q = held & mask
            traded = q & target
            y = target[q]
            labels = success[q]
            branch = dict(
                split=split,
                scope=name,
                model="audit",
                n=q.sum(),
                trades=y.sum(),
                strict=o["strict"][q].sum(),
                tied_return=o["tied"][q].sum(),
                median_stale=np.median(o["stale"][q]),
                before_nominal_end=(labels & (o["age"][q, None] + o["wait"][q, None] < g["reported_ticks"][q])).sum(),
                second_before_nominal_end=(
                    labels & (o["age"][q, None] + o["wait"][q, None] + 64 < g["reported_ticks"][q])
                ).sum(),
                first_shot_half=(labels & (o["discharge"][q] >= 32) & (o["discharge"][q] <= o["wait"][q, None])).sum(),
                no_shot_found=(labels & (o["discharge"][q] > o["wait"][q, None])).sum(),
                first_shot_same=(labels & (o["discharge"][q] == 0)).sum(),
                median_reply=np.median(o["wait"][traded]) if traded.any() else np.nan,
                within_32=(o["wait"][q] <= 32).sum(),
                within_64=(o["wait"][q] <= 64).sum(),
                victim_side_wins=win[q].sum(),
                win_traded=win[traded].sum(),
                win_not=win[q & ~target].sum(),
                **difference(d, r[q], y, win[q]),
            )
            if name == "all":
                branch.update(before_screen=len(screen), ties=screen[:, 1].sum(), non_gun_or_invalid=screen[:, 2].sum())
            for k in ["clip", "usable", "marked", "thrower", "clean", "contact", "impaired", "uncertain"]:
                branch["possible_" + k] = g[k][q].sum()
                branch["trader_" + k] = (labels & g[k][q]).sum()
            for k in ["near", "foe", "theta"]:
                val = g[k][q]
                tie = val == val.min(1, keepdims=True)
                branch["best_" + k] = (labels * tie / tie.sum(1, keepdims=True)).sum()
            for method in ["clip", "usable", "available", "contact", "no_report_now"]:
                # Prefer the nearest passing helper, with nearest fallback
                # if none pass. No outcome enters the ranking.
                passed = g[method][q]
                val = np.where(passed | ~passed.any(1, keepdims=True), g["near"][q], np.inf)
                tie = val == val.min(1, keepdims=True)
                branch["prefer_" + method] = (labels * tie / tie.sum(1, keepdims=True)).sum()
            rows.append(branch)
    return rows


def controls(d, h, n, o, g, e):
    """Use complete development opening logs to build secondary controls.

    No eligible pop is not proof of no flash. The grid drops ambiguous
    detonations. Restrict comparisons to preplant kills after a recorded
    all-live opening gear state. Match without replacement in each study.
    """
    end = np.full(len(d), 2**31 - 1)
    with np.load(OUT / "fuseclock-local.npz") as z:
        end[z["r"]] = z["tick"]
    start = np.zeros(len(d), int)
    for (series, demo), u in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz")["rounds"]
        start[u] = bounds[d.iloc[u]["round"].to_numpy() - 1, 0]
    # Independent vectorization cross-checks opening and trade labels.
    deaths = e[e[:, 5] == 1]
    r, ix, count = np.unique(deaths[:, 0], return_index=True, return_counts=True)
    t, i, j, gun = deaths[ix, 1:5].T
    keep = (gun > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    keep &= (count == 1) | (deaths[(ix + 1).clip(max=len(deaths) - 1), 1] != t)
    r, t, i, j, ix = [v[keep] for v in [r, t, i, j, ix]]
    back = np.zeros(len(r), bool)
    for a, u in enumerate(ix):
        z = deaths[u + 1 : u + 10]
        z = z[(z[:, 0] == r[a]) & (z[:, 1] <= t[a] + 128)]
        key = z[(z[:, 3] == i[a]) & (z[:, 4] == 1)]
        if len(key):
            when, k = key[0, 1:3]
            back[a] = k >= 0 and k != j[a] and k // 5 == j[a] // 5 and not (z[z[:, 1] < when, 3] == k).any()
    idx = np.searchsorted(r, o["r"])
    for v, check in [(r, o["r"]), (t, o["tick"]), (i, o["killer"]), (j, o["victim"]), (back, o["trade"] >= 0)]:
        np.testing.assert_array_equal(v[idx], check)
    side = j // 5
    treated = np.isin(r, o["r"])
    elapsed = (t - start[r]) / 64
    eligible = (t < end[r]) & (d.seconds.to_numpy()[r] < elapsed) & (h[r, -1, :, 5] > 0).all(1)
    win = d.win.to_numpy()[r] == (j < 5)
    series = d.series.to_numpy()[r]
    demo = d.demo.to_numpy()[r]
    gear = h[r, -1, :, 7].reshape(-1, 2, 5).mean(2)
    q = np.arange(len(r))
    advantage = gear[q, side] - gear[q, 1 - side]
    # For the association of trades with wins within flash rounds, also
    # balance support and opening-kill time relative to the detonation.
    support = np.zeros(len(r))
    support[idx] = g["near"].min(1)
    age = np.zeros(len(r))
    age[idx] = o["age"] / 64
    rows = []
    for split, a in (("core", r < n), ("extra", r >= n)):
        sample = eligible & a
        for name, left, right, y in [
            ("pop_vs_absent", treated, ~treated, back),
            ("trade_vs_none", treated & back, treated & ~back, win),
        ]:
            # Same series and victim side. Calipers before any outcomes.
            u = np.flatnonzero(sample & left)
            v = np.flatnonzero(sample & right)

            def diff(values, u=u, v=v):
                return abs(values[u, None] - values[v])

            possible = (
                (series[u, None] == series[v])
                & (side[u, None] == side[v])
                & (diff(elapsed) <= 30)
                & (diff(advantage) <= 1500)
            )
            cost = diff(gear).sum(2) / 2000 + diff(elapsed) / 15 + (demo[u, None] != demo[v]) * 2
            if name == "trade_vs_none":
                cost += diff(support) / 500 + diff(age)
            aa, bb = np.where(possible)
            taken = set()
            pairs = []
            for k in np.argsort(cost[aa, bb], kind="stable"):
                x0, x1 = u[aa[k]], v[bb[k]]
                if x0 in taken or x1 in taken:
                    continue
                taken.update([x0, x1])
                pairs.append((x0, x1))
            l, b = np.array(pairs).T
            delta = setup(d, r[l])(y[l].astype(float) - y[b])
            rows.append(
                dict(
                    split=split,
                    scope=name,
                    model="paired",
                    n=len(l),
                    available=len(u),
                    treatment_events=y[l].sum(),
                    comparison_events=y[b].sum(),
                    gap=delta["gain"],
                    gap_low=delta["low"],
                    gap_high=delta["high"],
                    same_demo=(demo[l] == demo[b]).sum(),
                    gear_gap=(advantage[l] - advantage[b]).mean(),
                    seconds_gap=(elapsed[l] - elapsed[b]).mean(),
                    near_gap=(support[l] - support[b]).mean() if name == "trade_vs_none" else np.nan,
                )
            )
    return rows


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "popgrid-local.npz") as z:
        grid = dict(z)
    with np.load(OUT / "popfield-local.npz") as z:
        field = dict(z)
    with np.load(OUT / "popfire-local.npz") as z:
        events = z["events"]
    for key in ("r", "tick"):
        np.testing.assert_array_equal(grid[key], field[key])
    o, skipped = openings(grid, events)
    models, g = prepare(d, grid, o, field)
    rows = describe(d, n, o, g, skipped)
    rows.extend(controls(d, h, n, o, g, events))
    rows.extend(score(d, n, o, models, g))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "poptrade.csv", index=False, float_format="%.8g")
    print(out.query("scope=='all' and model=='audit'").dropna(axis=1).round(5).to_string(index=False))
    print(
        out.query("scope=='all' and model=='full'")[
            ["split", "control", "gain", "low", "high", "event_gain", "role_gain", "correct", "calls", "hits"]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
