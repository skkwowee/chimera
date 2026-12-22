"""Jasmine. Can a quiet player join a teammate's burst safely?

Development 5v5 preplant Iris pauses, exactly one recent friendly
shooter A and four potential helpers B. Forecast at +16 and +32 ticks
while round active, all ten alive and none of the four have discharged
a gun since the pause. Keep original deadline +192 ticks or round end,
including short rounds. Fixed primary is +32 Full vs Status on Success.
No later filters on candidates or alerts.

Success requires B to be the unique earliest additional firearm shooter,
deal opposing firearm HP after or on that shot and survive with A to
deadline. Join requires just unique first shot before A dies. Opponents
may differ. Only retrospective Link additionally requires any common
rival damaged by A in -31..192 and B in +1..192, also requiring Success.

Take 1,436 development side-pauses with exactly one friendly firearm
shooter in the previous half second. Through each update require the
four other friendlies still without a shot and a continuing 5v5 round.
Bayview contributes quarter-second position, yaw and HP landmarks. No
intervening future frames are used. Raw deaths and pose availability
agree on the eligible rows. Initial screen, gear, flash and gun
readiness from Iris remain frozen. Estimated sound updates interpolate
poses only between available landmarks, set anonymous step/shot bits at
1100/2000 units in 125ms bins and remove any matching in-range friendly
emission. They cannot establish perception or attention. Assume shared
friendly telemetry. No hidden opponent state enters predictions.

Next requires B fire uniquely first among potential helpers by the
original +192 tick horizon. Cover adds joint survival to Join. Hit adds
gun damage before A dies to Join. Clean requires Success before any B
gun injury. Danger means Next and B dies. Loss means A or B dies. Lead
adds friendly positive alive margin at deadline to Success. Ahead tests
the margin alone. Trade means B shoots A's killer dead after A suffers
a gun death. Won refers to round victory. Wait and Late add one second
to B's first shot after update to Join and Success respectively. A may
keep firing. No claims about the intention to help or causal effects.

Frozen refits the initial Iris ray inputs on the same eligible cohort.
State adds friendly injuries, A burst and A's movements. Status adds
current acoustic estimates. Full adds B's movement and static sightline
changes relative to A's initial shot direction. Freeze a line from A's
last 8Hz sampled pose strictly before the latest initial firing tick.
Cast to ten units before the first wall (clipped to 10..1800), and
probe access from B to points at 50% and 95% of that distance. Test
height 60 units. Estimate alignment by exp(-abs(yaw error)/22) when
the line to the point is clear, zero otherwise. Static probes ignore
smoke, flash and penetration. No claim of actually seeing a rival.

Motion and Line add only the respective B block to Status. Twist rotates
A's aim by 90 degrees. Prior uses previous B motion and line changes.
Project carries B's previous motion and turn forward. Other rotates both
updated B blocks among the four teammates. Team and All add mean helper
motion to Status and Full. Mute, Peer and Stale remove, reassign or shift
the updated pulses in Full. Small is exploratory after the first fits,
adding only change in maximum alignment, a rise >.2 and an opening of
either point after both were blocked. Aligned means that >.2 rise.
Wrong rotates A's line. Init uses the previous time window. Assume uses
the projection. Shuffle takes another B. Turn and Slide change only
orientation or position. Stop means at least 150 units/sec before the
pause, under 60 over the final quarter-second. All displacement speeds
are chord averages and can include collisions and reversals.

Ridge penalty 25 except intercept. Chain multiplies logistic forecasts
of Next and the target given Next, both trained only on the fit fold,
penalty 8. Scale Next downward when the four candidates would otherwise
sum above one. Strict holds out teams, tournament and map. Teams permits
shared maps, Maps holds out only maps. Overlapping tests. Series intervals
are pointwise and hold fits fixed. Gain is Brier reduction on Score.
Pick compares top capture among all qualifying pauses. Calls use earliest
threshold per round across both sides, ties by score then row. Gain is
observed minus predicted. Lead is median seconds to shot on hits. Long
counts hits with one second or more. Death and damage can precede a shot.

Response and Rule gains are observed minus Status forecast. Rule takes
the first qualifying pause per round, ties by Small Join. Earlier and
Quiet divide Aligned by presence or absence of an initial step or gun
pulse on B. Pulse requires an estimate during the update interval.
Paired contrasts select one aligned and one non-aligned helper per same
side-pause with matching initial readiness and screen status. Minimize
distance-to-A, HP and initial movement differences. Tight also requires
distance differences <=400 and half-second path chord differences <=60.
Rate is observed difference, Base is predicted difference under Status
and gain their difference. Subsets are observational diagnostics only.

Sequence (age=0 in CSV denotes both landmarks) takes the earliest
qualifying rule across +16/+32, then greatest held Status Join to
break ties. Other counts +16 prompts. Prior restricts Aligned to
a potential initial sound on B, Peer takes a different teammate's
pulse. Blind requires no estimated initial rival screen on B.
Comparisons across these selected groups are descriptive only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, norm
from defuseaudit16 import round_limits
from elderberryview16 import wrap
from foxgloveview16 import matrix
from history16 import OUT, development
from irisview16 import design, history, outcomes, sample
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene


def updates(d, h, t):
    r = t["r"]
    fields = np.zeros((len(d), 2, 10, 5), "f")
    found = np.zeros(len(d), bool)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "bayview_local" / f"{series}_{demo}.npz") as f:
            rows = f["r"]
            assert np.isin(rows, ix).all()
            fields[rows] = f["x"][:, :2]
            found[rows] = True
    assert found[r].all()
    at = h[r, -1][:, :, [0, 1, 2, 3, 5]]
    np.testing.assert_allclose(at, t["rawpose"][r, -1][:, :, [0, 1, 2, 3, 5]], atol=0.01)
    data = np.concatenate([at[:, None], fields[r]], axis=1)
    usable = {}
    end = round_limits(d)[r]
    lag = t["shots"][:, 1:].min(1)
    for u in [16, 32]:
        eligible = (t["death"] > u) & (lag > u) & (end > u)
        live = (data[:, 1 : u // 16 + 1, :, 4] > 0).all((1, 2))
        usable[u] = eligible & live
        print("age,eligible,missing", u, eligible.sum(), (eligible & ~live).sum())
    t.update(usable=usable, data=data)


def pulses(d, t):
    # Estimate anonymous in-range activity by interpolating only up
    # to each respective update. Friendly matches suppressed.
    raw = np.load(OUT / "popfire-local.npz")["events"]
    anchor = np.zeros(len(d), int)
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        anchor[ix] = ix.min()
    r = t["r"]
    low, high = np.searchsorted(raw[:, 0], [anchor[r], anchor[r] + 1])
    flags = np.zeros((len(r), 5, 2, 8), bool)
    shoot = np.zeros((len(r), 4))
    for k, (a, b) in enumerate(zip(low, high, strict=True)):
        _, tick, src, _, gun, kind, _ = raw[a:b].T
        dt = tick - t["tick"][k]
        shot = (kind == 2) & (gun == 1)
        ok = (dt >= -31) & (dt <= 32) & (src >= 0) & (shot | (kind == 3))
        age = dt[ok]
        slot = src[ok]
        mode = shot[ok].astype(int)
        end = (age + 7) // 8
        # Past coordinates at -32,-24,-16,-8,0. After pause, use
        # linear interpolation between 0,+16,+32.
        old = t["rawpose"][r[k], 12:17, :, :3]
        v = t["data"][k, :, :, :3]
        grid = np.concatenate((old, np.stack([(v[0] + v[1]) / 2, v[1], (v[1] + v[2]) / 2, v[2]])))
        frac = (end * 8 - age)[:, None, None] / 8
        xyz = grid[end + 4] * (1 - frac) + grid[end + 3] * frac
        delta = xyz[:, t["team"][k]] - xyz[np.arange(len(age)), slot, None]
        near = norm(delta) <= np.where(mode == 1, 2000, 1100)[:, None]
        z, u = np.where(near)
        by_side = np.zeros((2, 5, 2, 8), bool)
        ally = slot // 5 == t["side"][k]
        by_side[ally[z].astype(int), u, mode[z], end[z] + 3] = True
        flags[k] = by_side[0] & ~by_side[1]
        emitted = (slot == t["j"][k]) & (mode == 1) & (age > 0)
        np.add.at(shoot[k], end[emitted] - 1, 1)
    t.update(cues=flags, burst=shoot)


def aim(x):
    theta = np.deg2rad(x[..., 3])
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1)


def probes(d, t):
    e, b = t["e"], t["b"]
    moment = 15 - t["age"][e] // 8
    origin = t["pose"][e, 0, moment].astype(float)
    base = t["pose"][e, b, -1, :4].astype(float)
    starts = origin[:, :3].copy()
    starts[:, 2] += 60
    allpos = {"base": base}
    for age in [16, 32]:
        here = t["data"][e, age // 16, t["slot"], :4].astype(float)
        before = t["pose"][e, b, 16 - age // 8, :4]
        forward = base + (base - before)
        allpos["now" + str(age)] = here
        allpos["yaw" + str(age)] = np.c_[base[:, :3], here[:, 3]]
        allpos["slide" + str(age)] = np.c_[here[:, :3], base[:, 3]]
        allpos["old" + str(age)] = before
        allpos["extrap" + str(age)] = forward
    # Aim point is the surface just before the first static obstruction
    # or 1800 units along friendly A's frozen pre-shot aim. Update only B.
    out = {}
    for arena, idx in d.iloc[t["r"][e]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for rot in [0, 90]:
            a = origin[idx].copy()
            a[:, 3] += rot
            start = starts[idx]
            heading = aim(a)
            phi = np.deg2rad(a[:, 4])
            unit = np.c_[heading * np.cos(phi[:, None]), -np.sin(phi)]
            length = scene.run(
                np.ascontiguousarray(start, dtype=np.float32),
                np.ascontiguousarray(unit, dtype=np.float32),
                query="DISTANCE",
            )
            length = np.clip(length - 10, 10, 1800)
            for key, pos in allpos.items():
                p = pos[idx]
                eye = p[:, :3] + [0, 0, 60]
                diff = eye[:, :2] - start[:, :2]
                along = (heading * diff).sum(1)
                perp = heading[:, 0] * diff[:, 1] - heading[:, 1] * diff[:, 0]
                close = np.exp(-abs(perp) / 260)
                on = (along > 0) & (along < length)
                features = [perp / 800, abs(perp) / 800, close, on * close]
                for frac in [0.5, 0.95]:
                    center = start + unit * (frac * length)[:, None]
                    ok = clear(scene, eye, center)
                    delta = center - eye
                    yaw = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
                    alignment = np.exp(-abs(wrap(p[:, 3] - yaw)) / 22)
                    features.extend([ok, ok * alignment, ok * np.exp(-norm(delta) / 700)])
                out.setdefault((key, rot), np.zeros((len(e), len(features))))[idx] = np.column_stack(features)
        del mesh, scene
    for q in out.values():
        assert np.isfinite(q).all()
    return out


def inputs(t, age, initial, probe):
    e, b = t["e"], t["b"]
    n = age // 16
    start = t["pose"][:, :, -1]
    prev = t["pose"][:, :, 16 - age // 8]
    current = t["data"][np.arange(len(t["r"]))[:, None], n, t["team"]]
    earlier = t["data"][np.arange(len(t["r"]))[:, None], n - 1, t["team"]]
    hp = start[:, :, 5] - current[:, :, 4]
    # Stage state includes A response, B damage and estimated sounds but
    # no new B movement. Frozen is refit on this same update risk set.
    shots = t["burst"][:, : 2 * n]
    stats = np.c_[
        shots.sum(1) / 4,
        shots.any(1),
        shots[:, -1] > 0,
        (shots > 0).sum(1) / 4,
        hp[:, 0] / 100,
        hp.sum(1) / 100,
        (hp > 0).sum(1),
        hp[:, 0] > 0,
    ]
    state = np.c_[stats[e], hp[e, b] / 100, hp[e, b] > 0, current[e, b, 4] < 30]

    def gait(old, new):
        v = new[:, :, :2] - old[:, :, :2]
        speed = norm(v) * 64 / age
        yaw = wrap(new[:, :, 3] - old[:, :, 3])
        return np.stack(
            [speed / 200, speed < 50, speed >= 150, abs(yaw) / 45, abs(yaw) > 15, (v * aim(new)).sum(2) / 100], axis=2
        )

    oldmove = gait(prev, start)
    motion = gait(start, current)

    def travel(u, v, w):
        old_speed = oldmove[e, b, 0] * 200
        speed = norm(v[:, :2] - w[:, :2]) * 4
        score = np.c_[u, old_speed / 250 - u[:, 0] * 0.8, (old_speed >= 150) & (speed < 60), speed / 250]
        return score

    before = t["pose"][e, b, 16 - age // 8]
    forecast = 2 * start[e, b] - before
    predicted = 2 * start - prev
    current_move = travel(motion[e, b], current[e, b], earlier[e, b])
    late = travel(oldmove[e, b], start[e, b], t["pose"][e, b, -3])
    projected = travel(gait(start, predicted)[e, b], forecast, (forecast + start[e, b]) / 2 if n == 2 else start[e, b])
    team = np.c_[motion[e, 0], motion[e, 1:, 0].mean(1), motion[e, 1:, 3].mean(1)]
    # Status deliberately does not pool B motion.
    a_move = team[:, :6]

    def pulse(slice_):
        raw = t["cues"][:, :, :, slice_]
        count = raw.sum(-1)
        return np.c_[count[e, b], count[e, b] > 0, count[e, 0], count[e].mean(1)]

    fresh = pulse(slice(4, 4 + 2 * n))
    old = pulse(slice(4 - 2 * n, 4))
    peer = np.arange(len(e)).reshape(-1, 4)[:, [1, 2, 3, 0]].ravel()

    def cross(begin, end):
        drift = end - begin
        crossed = (end[:, 0] * begin[:, 0] < 0) & (abs(end[:, 0]) < 0.2)
        return np.c_[
            end, drift[:, 1:3], crossed, (begin[:, 4] == 0) & (end[:, 4] > 0), (begin[:, 7] == 0) & (end[:, 7] > 0)
        ]

    frozen = probe["base", 0]
    new = probe["now" + str(age), 0]
    turn = probe["now" + str(age), 90]
    ray = cross(frozen, new)
    stale = cross(probe["old" + str(age), 0], frozen)
    twist = cross(probe["base", 90], turn)
    extrap = cross(frozen, probe["extrap" + str(age), 0])

    def delta(x, z):
        def score(u):
            return np.maximum(u[:, 5], u[:, 8])

        gain = score(z) - score(x)
        opened = ((z[:, 4] + z[:, 7]) > 0) & ((x[:, 4] + x[:, 7]) == 0)
        return np.c_[gain > 0.2, opened, gain]

    small = delta(frozen, new)
    init = delta(probe["old" + str(age), 0], frozen)
    wrong = delta(probe["base", 90], turn)
    turn_only = delta(frozen, probe["yaw" + str(age), 0])
    slide = delta(frozen, probe["slide" + str(age), 0])
    assume = delta(frozen, probe["extrap" + str(age), 0])
    blocks = dict(
        small=small,
        init=init,
        wrong=wrong,
        turn=turn_only,
        slide=slide,
        shuffle=small[peer],
        assume=assume,
        base=initial,
        state=state,
        a=a_move,
        team=team[:, 6:],
        cue=fresh,
        old=old,
        peer=fresh[peer],
        travel=current_move,
        ray=ray,
        twist=twist,
        prior=np.c_[late, stale],
        project=np.c_[projected, extrap],
        other=np.c_[current_move, ray][peer],
    )
    basic = "base state a"
    status = basic + " cue"
    real = " travel ray"
    specs = dict(
        frozen="base",
        state=basic,
        status=status,
        team=status + " team",
        motion=status + " travel",
        line=status + " ray",
        full=status + real,
        all=status + real + " team",
        twist=status + " travel twist",
        project=status + " project",
        prior=status + " prior",
        other=status + " other",
        mute=basic + real,
        stale=basic + " old" + real,
        peer=basic + " peer" + real,
    )
    for k in ["small", "init", "wrong", "turn", "slide", "assume", "shuffle"]:
        specs[k] = status + " " + k
    current_access = (new[:, 4] > 0) | (new[:, 7] > 0)
    original = (frozen[:, 4] > 0) | (frozen[:, 7] > 0)
    turn_up = (np.maximum(new[:, 5], new[:, 8]) - np.maximum(frozen[:, 5], frozen[:, 8])) > 0.2
    flags = dict(
        wrong=wrong[:, 0] > 0,
        init=init[:, 0] > 0,
        yaw=turn_only[:, 0] > 0,
        slide=slide[:, 0] > 0,
        opening=current_access & ~original,
        aligned=turn_up,
        blocked=~current_access & ~original,
        stop=current_move[:, 7] > 0,
        still=shots[e].sum(1) == 0,
        unhurt=hp[e].sum(1) == 0,
        pulse=fresh[:, 1] > 0,
        step=fresh[:, 0] > 0,
        close=t["near"] < 700,
        ready=t["armed"],
    )
    return *matrix(blocks, specs), flags


def sequential(d, r, x, specs, y, pred):
    from exactbridge16 import partners
    from gentianview16 import logistic

    for name in ["full", "status", "frozen", "twist"]:
        q = x[:, specs[name]]
        keys = ["next", "join", "success", "cover", "danger", "wait"]
        raw = {k: np.zeros(len(r)) for k in keys}
        for tr, te in partners(d, r, 0, "both", True):
            a, b = q[tr], q[te]
            sel = y["next"][tr]
            for key, s in raw.items():
                truth = y[key][tr].astype(float)
                s[te] = logistic(a, truth, b) if key == "next" else logistic(a[sel], truth[sel], b)
        v = raw["next"]
        v /= np.maximum(1, v.reshape(-1, 4).sum(1)).repeat(4)
        pred["chain_" + name] = {key: p if key == "next" else p * v for key, p in raw.items()}


def evaluate(d, t, r, age, y, x, specs, pred, split, flags, idx, rows):
    strict = split == "strict"
    checks = [
        ("full", "status"),
        ("full", "frozen"),
        ("full", "other"),
        ("full", "project"),
        ("full", "twist"),
        ("full", "motion"),
        ("full", "line"),
    ]
    checks.extend(
        [
            ("small", "status"),
            ("small", "wrong"),
            ("small", "init"),
            ("small", "shuffle"),
            ("small", "assume"),
            ("small", "turn"),
            ("small", "slide"),
        ]
    )
    if strict:
        sequential(d, r, x, specs, y, pred)
        checks.extend(
            [
                ("full", "prior"),
                ("full", "mute"),
                ("full", "peer"),
                ("full", "stale"),
                ("all", "team"),
                ("motion", "status"),
                ("status", "state"),
                ("state", "frozen"),
                ("chain_full", "chain_status"),
                ("chain_full", "chain_frozen"),
                ("chain_full", "chain_twist"),
                ("chain_full", "full"),
            ]
        )
    boot = bootstrap(d, r)
    for name, ref in checks:
        for key, truth in y.items():
            if key not in pred[name] or key not in pred[ref]:
                continue
            if key not in ("success", "join", "next", "cover", "danger", "wait", "loss") and (
                not strict or ref not in ("status", "frozen")
            ):
                continue
            q = pred[name][key]
            v = pred[ref][key]
            loss = (truth - q) ** 2
            alt = (truth - v) ** 2
            rows.append(
                dict(
                    age=age,
                    test="score",
                    split=split,
                    target=key,
                    model=name,
                    ref=ref,
                    n=len(truth),
                    hits=truth.sum(),
                    rate=truth.mean(),
                    pred=q.mean(),
                    brier=loss.mean(),
                    base=alt.mean(),
                    **boot(alt - loss),
                )
            )
    if not strict:
        return
    # Fixed response diagnostics. A group with no evidence for success
    # can still have a sharp increase in the chance of B firing.
    for scope in [
        "opening",
        "aligned",
        "init",
        "wrong",
        "slide",
        "yaw",
        "stop",
        "blocked",
        "pulse",
        "unhurt",
        "step",
        "still",
        "close",
    ]:
        mask = flags[scope][idx]
        ci = bootstrap(d, r[mask])
        for key in ("success", "join", "next", "danger", "loss"):
            truth = y[key][mask]
            base = pred["status"][key][mask]
            q = pred["full"][key][mask]
            rows.append(
                dict(
                    age=age,
                    test="response",
                    split=split,
                    target=key,
                    model="full",
                    ref="status",
                    scope=scope,
                    n=len(truth),
                    hits=truth.sum(),
                    rate=truth.mean(),
                    pred=q.mean(),
                    base=base.mean(),
                    **ci(truth - base),
                )
            )
    seq = t["seq"][t["e"][idx]]
    tick = t["tick"][t["e"][idx]] + age
    shot = t["shot"][idx] - age
    deal = t["lead"][idx] - age
    assert (shot > 0).all()
    for key, cuts in dict(
        join=[0.15, 0.25, 0.4], success=[0.05, 0.1, 0.15], cover=[0.1, 0.2], wait=[0.075, 0.15]
    ).items():
        for name in ["full", "status", "chain_full", "chain_status"]:
            score = pred[name][key]
            for cut in cuts:
                ids = first(seq, tick, score, score >= cut)
                if len(ids) < 12:
                    continue
                truth = y[key][ids]
                hit = ids[truth]
                lag = shot[hit]
                rows.append(
                    dict(
                        age=age,
                        test="calls",
                        split=split,
                        model=name,
                        target=key,
                        cut=cut,
                        n=len(ids),
                        hits=len(hit),
                        rate=truth.mean(),
                        pred=score[ids].mean(),
                        rounds=len(np.unique(seq)),
                        possible=len(np.unique(seq[y[key]])),
                        lead=np.median(lag) / 64 if len(lag) else np.nan,
                        long=(lag >= 64).sum(),
                        damage=np.median(deal[hit]) / 64 if len(hit) and key == "success" else np.nan,
                        **{k: y[k][ids].sum() for k in ["join", "cover", "success", "link", "danger", "loss", "won"]},
                        **bootstrap(d, r[ids])(truth - score[ids]),
                    )
                )
                if key == "join" and name == "chain_full" and cut == 0.15 and age == 32:
                    for condition in [
                        y["success"][ids] & (shot[ids] >= 64),
                        y["success"][ids],
                        y["danger"][ids],
                        ~truth,
                    ]:
                        choices = ids[condition]
                        if len(choices):
                            j = choices[(score[choices] - pred["chain_status"][key][choices]).argmax()]
                            z = idx[j]
                            print(
                                "r A B opening aim stop status full shot damage death",
                                r[j],
                                t["j"][t["e"][z]],
                                t["slot"][z],
                                *[int(flags[k][z]) for k in ("opening", "aligned", "stop")],
                                round(pred["chain_status"][key][j], 4),
                                round(score[j], 4),
                                shot[j],
                                deal[j],
                                t["dead"][z] - age,
                            )
    allids = np.arange(len(r)).reshape(-1, 4)
    for key in ["next", "join", "success", "cover"]:

        def best(q, allids=allids):
            return allids[np.arange(len(allids)), q[allids].argmax(1)]

        for name in ["full", "chain_full"]:
            a = best(pred[name][key])
            for ref in ["near", "status", "chain_status", "frozen"]:
                b = best(-t["near"][idx] if ref == "near" else pred[ref][key])
                chosen = y[key][a]
                baseline = y[key][b]
                rows.append(
                    dict(
                        age=age,
                        test="pick",
                        split=split,
                        target=key,
                        model=name,
                        ref=ref,
                        n=len(a),
                        hits=chosen.sum(),
                        other=baseline.sum(),
                        possible=y[key].sum(),
                        rate=chosen.mean(),
                        pred=baseline.mean(),
                        **bootstrap(d, r[a])(chosen.astype(float) - baseline),
                    )
                )
    audit(d, t, age, idx, flags, y, pred, rows)
    return pred


def labels(y, t, age, idx):
    take = [
        "next",
        "join",
        "success",
        "danger",
        "cover",
        "hit",
        "trade",
        "clean",
        "won",
        "link",
        "loss",
        "ahead",
        "lead",
    ]
    out = {k: y[k][idx] for k in take}
    long = t["shot"][idx] >= age + 64
    out["late"] = out["success"] & long
    out["wait"] = out["join"] & long
    return out


def audit(d, t, age, idx, flags, y, pred, rows):
    e = t["e"][idx]
    r = t["r"][e]
    shot = t["shot"][idx] - age
    seq = t["seq"][e]
    tick = t["tick"][e] + age
    active = flags["aligned"][idx]
    cue = flags["pulse"][idx] | flags["step"][idx]
    # Split by cues already available at the original clock.
    prior = t["step"][idx] | t["gun"][idx]
    scopes = dict(
        active=active,
        earlier=active & prior,
        quiet=active & ~prior,
        pulse=active & cue,
        wrong=flags["wrong"][idx],
        old=flags["init"][idx],
        opening=flags["opening"][idx],
    )
    for name, mask in scopes.items():
        place = first(seq, tick, pred["small"]["join"], mask)
        if len(place) < 10:
            continue
        for key in ("join", "success"):
            truth = y[key][place]
            score = pred["small"][key][place]
            ref = pred["status"][key][place]
            lag = shot[place][truth]
            rows.append(
                dict(
                    age=age,
                    test="rule",
                    split="strict",
                    model="small",
                    ref="status",
                    scope=name,
                    target=key,
                    n=len(place),
                    hits=truth.sum(),
                    rate=truth.mean(),
                    pred=score.mean(),
                    base=ref.mean(),
                    lead=np.median(lag) / 64 if len(lag) else np.nan,
                    long=(lag >= 64).sum(),
                    danger=y["danger"][place].sum(),
                    link=y["link"][place].sum(),
                    won=y["won"][place].sum(),
                    **bootstrap(d, r[place])(truth - ref),
                )
            )
        if name == "active":
            for case in [y["success"] & (shot >= 64), y["danger"], ~y["join"]]:
                choices = place[case[place]]
                if len(choices):
                    j = choices[pred["small"]["join"][choices].argmax()]
                    z = idx[j]
                    print(
                        "aligned",
                        age,
                        r[j],
                        t["j"][e[j]],
                        t["slot"][z],
                        round(pred["status"]["join"][j], 4),
                        round(pred["small"]["join"][j], 4),
                        shot[j],
                        t["lead"][z] - age,
                        t["dead"][z] - age,
                        "prior cue",
                        prior[j],
                    )
    # Within-side comparison. Choose one eligible pair of helpers per
    # pause with similar frozen distance and previous activity.
    grid = np.arange(len(idx)).reshape(-1, 4)
    a, b = grid[:, :, None], grid[:, None, :]

    def match(key):
        v = t[key][idx]
        return v[a] == v[b]

    def dist(key):
        v = t[key][idx]
        return abs(v[a] - v[b])

    base = active[a] & ~active[b] & match("armed") & match("seen")
    price = dist("near") / 400 + dist("speed") / 60 + dist("hp") / 40
    for name, mask in [("matched", base), ("tight", base & (dist("near") <= 400) & (dist("speed") <= 60))]:
        k = np.flatnonzero(mask.any((1, 2)))
        if len(k) < 10:
            continue
        q = np.where(mask, price, np.inf)[k].reshape(len(k), 16).argmin(1)
        left = grid[k, q // 4]
        right = grid[k, q % 4]
        ci = bootstrap(d, r[left])
        for key in ["join", "success", "danger", "loss"]:
            ref = pred["status"][key][left] - pred["status"][key][right]
            z = y[key][left].astype(float) - y[key][right]
            rows.append(
                dict(
                    age=age,
                    test="paired",
                    split="strict",
                    target=key,
                    model="small",
                    ref="status",
                    scope=name,
                    n=len(k),
                    hits=y[key][left].sum(),
                    other=y[key][right].sum(),
                    rate=z.mean(),
                    base=ref.mean(),
                    **ci(z - ref),
                )
            )


def sequence(d, t, records, rows):
    # One replay prompt across both update times. No lookahead in trigger.
    q = np.concatenate([v[0] for v in records])
    age = np.concatenate([v[1] for v in records])
    score = np.concatenate([v[2] for v in records])
    aligned, wrong, old = np.concatenate([v[3] for v in records]).T
    r = t["r"][t["e"][q]]
    tick = t["tick"][t["e"][q]] + age
    seq = t["seq"][t["e"][q]]
    cue = t["step"][q] | t["gun"][q]
    peer = cue.reshape(-1, 4)[:, [1, 2, 3, 0]].ravel()
    unseen = ~t["seen"][q]
    scopes = dict(
        any=aligned,
        prior=aligned & cue,
        blind=aligned & cue & unseen,
        peer=aligned & peer,
        wrong=wrong & cue,
        old=old & cue,
        gun=aligned & t["gun"][q],
        step=aligned & t["step"][q],
    )
    for scope, mask in scopes.items():
        k = first(seq, tick, score[:, 0], mask)
        if len(k) < 10:
            continue
        lag = t["shot"][q[k]] - age[k]
        for j, key in enumerate(["join", "success"]):
            y = score[k, j + 2].astype(bool)
            ref = score[k, j]
            rows.append(
                dict(
                    age=0,
                    test="sequence",
                    split="strict",
                    scope=scope,
                    model="rule",
                    ref="status",
                    target=key,
                    n=len(k),
                    hits=y.sum(),
                    rate=y.mean(),
                    base=ref.mean(),
                    rounds=len(np.unique(seq)),
                    lead=np.median(lag[y]) / 64 if y.any() else np.nan,
                    long=(lag[y] >= 64).sum(),
                    danger=score[k, 4].sum(),
                    link=score[k, 5].sum(),
                    other=(age[k] == 16).sum(),
                    **bootstrap(d, r[k])(y - ref),
                )
            )


def main():
    d, h = development()[:2]
    t = sample(d, h)
    history(d, t)
    y = outcomes(t)
    updates(d, h, t)
    pulses(d, t)
    features, forms = design(d, h, t)
    initial = features[:, forms["ray"]]
    probe = probes(d, t)
    rows = []
    records = []
    for age in [16, 32]:
        x, specs, flags = inputs(t, age, initial, probe)
        eligible = t["usable"][age][t["e"]]
        print(age, x.shape, len(specs), {k: int(q[eligible].sum()) for k, q in flags.items()})

        idx = np.flatnonzero(eligible)
        label = labels(y, t, age, idx)
        r = t["r"][t["e"][idx]]
        for split, pred in forecast(d, dict(r=r), x[idx], specs, label):
            evaluate(d, t, r, age, label, x[idx], specs, pred, split, flags, idx, rows)
            if split == "strict":
                p = pred["status"]
                records.append(
                    (
                        idx,
                        np.full(len(idx), age),
                        np.c_[p["join"], p["success"], label["join"], label["success"], label["danger"], label["link"]],
                        np.c_[flags["aligned"], flags["wrong"], flags["init"]][idx],
                    )
                )
    sequence(d, t, records, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "jasmineview.csv", index=False, float_format="%.8f")
    print(
        table.query("test=='score' and split=='strict' and target=='success'")[
            ["age", "model", "ref", "hits", "brier", "gain", "low", "high"]
        ].to_string(index=False)
    )
    print(
        table.query("test=='calls' and model=='chain_full'")[
            ["age", "target", "cut", "n", "hits", "pred", "rate", "lead", "long", "success", "danger"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
