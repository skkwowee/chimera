"""Personal weapon readiness at potential step cues in development replays.

Forecast at ordinary preplant pauses for all quiet living observers per
bayview16 (preceding second without own shots, HP decline or a sampled
opponent in estimated view). Keep early casualties and round endings.
Cue is an anonymous in-range step estimate during the past half-second
in a 125ms bin without a corresponding friendly step. Silent means no
such estimate. Use self and assumed friendly telemetry only. These data
cannot establish awareness, heard sounds, intent or effects of advice.

Estimate wait on a clip-positive non-reloading gun proxy as the greater
available primary or deployment offset in 64Hz ticks, capped at 128.
Ready requires wait <=1. Timer means wait >17. Blocked means timer or no
loaded gun proxy. This coarse held-item test can include a Zeus. Draw
uses unloaded-to-loaded endpoints 0.5s apart. Separately, switch rows
audit available active names sampled every 8 ticks on the prior half
second (estuaryview16 cache excludes 17 near round end, exact item
groups exclude Zeus, no such selection enters any model). Switched
ends loaded after any observed name change. Estimate there is median
wait. Earlier switches were detected >=16 ticks ago. Settled means
unchanged, loaded and ready. Active began with a firearm. Before counts
opposing firearm hits earlier than wait minus one tick. Too_soon counts
own gunfire in that period. Switches might precede or follow the step.

Base includes own movement, aim, weapon, cues, deceleration, team gear,
nearby support and clock. Static extends with 27 map rays at head height.
Past adds points newly cleared during the past quarter second. Project
extrapolates 125ms velocity forward another 250ms, horizontal only and
capped at 70 units. Require an unobstructed center segment and compare
the same targets from both poses. Ignore player collisions, elevation
changes, smoke, stance, pitch and nav feasibility. A front opening
requires a newly clear point 700 or 1300 units ahead within five degrees
of gaze. Back reverses velocity. Joint adds interactions with blocked,
timer and cue. Peer and previous substitute the next living ally's cue
(self fallback) or earlier half second only in cue interactions.
Only_state zeroes this interaction. Recentjoint uses past openings.
Cover asks if a nearby loaded ally faces a point 700 units ahead within
35 degrees. Reverse uses the opposite bearing. Neither checks a wall.

Early and fire count incoming damage and own shots over 32 ticks.
Contact means a strict first direction of opposing firearm HP damage
over 96 ticks or to round end. First is outgoing, exposed is incoming,
ties count as neither. Win is the observer's side. Ally means any other
teammate damaged an opponent by gun within 96 ticks. Alerts take first
qualifying cue per observer-round. Now and last use projectjoint and
recentjoint percentage thresholds. Delayed requires >=32 ticks to first
contact. Lead on alerts is median seconds among successes. Gain on
alerts, switch and rule rows is mean first minus exposed (net).

Run means >=140 units/s over the last eighth second, stopped <60.
Braking requires running earlier in the half then stopped. Slow and
continue describe a separate +16 tick landmark for prior runners still
alive and without own fire, HP loss or exchange through +16. Compare
displacement below 60 units/s versus >=140, preserving original outcome
deadline. These retrospective strata are never used for prediction.
Match uses greedy nearest unused runners in different rounds, same
demo and side, within 750 units and 40 seconds, with similar movement,
gear, time, view and geometry. Require same front flag unless testing
front. Slot also holds roster index and 12-round block fixed. Step
contrasts compare cue vs no cue. All others require cues. Lead in match
is own early fire. Exact contrasts switched versus settled. Stop compares
slow versus continuing. Role, opponents and round context can confound.

Assist fits on observer to living ally pairs at cue clocks. Actual adds
ally yaw alignment with the point 700 ahead. Compare old ally yaw, wrong
cyclic ally yaw, reversed yaw, and reversed point and yaw (behind).
Same requires any damage by the ally against an opponent who exchanged
damage with the observer by 96 ticks. After requires an ally first hit
strictly after the same opponent first hit the observer. These labels
use earliest hit per ordered pair. Fire here spans 96 ticks. Paired
contrasts compare nearby (<=750) ready allies aligned vs others within
the same clock, equal observer weight. No inferred communication.

Refits exclude both test teams, tournament and map. Brier and assist
gains are reference minus model squared loss. Other contrasts are first
minus comparison. Pointwise series bootstrap intervals hold forecasts
and matches fixed. Many hypotheses tested. Both reserved sets closed.
"""

import numpy as np
import pandas as pd
from bayview16 import fit, future, wrap
from forkangle16 import Angles
from history16 import OUT, development
from rotateroute16 import bootstrap
from sight16 import clear


def features(d, r, i, p):
    """Forward and reverse projections require no knowledge of enemy locations."""
    cache = OUT / "fordview-local.npz"
    if cache.exists():
        with np.load(cache) as file:
            np.testing.assert_array_equal(r, file["r"])
            np.testing.assert_array_equal(i, file["i"])
            return file["features"]
    q = np.zeros((len(r), 4, 7))
    offsets = np.array([-90, -45, -15, -5, 0, 5, 15, 45, 90])
    for name, ii in d.groupby("map").indices.items():
        k = np.flatnonzero(np.isin(r, ii))
        scene = Angles(name, None).scene
        for s in np.array_split(k, max(1, len(k) // 5000)):
            if not len(s):
                continue
            pos = p[s, -1, :3] + [0, 0, 58]
            yaw = np.deg2rad(p[s, -1, 3, None] + offsets)
            unit = np.stack((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)), 2)
            fan = unit[:, :, None] * np.array([300, 700, 1300])[None, None, :, None]

            def vis(a, b, scene=scene):
                return clear(
                    scene, np.broadcast_to(a[:, None, None, :], b.shape).reshape(-1, 3), b.reshape(-1, 3)
                ).reshape(b.shape[:-1])

            def block(v):
                center = v[:, 3:6, 1:]
                left = v[:, :3]
                right = v[:, 6:]
                return np.c_[
                    center.any((1, 2)),
                    center.mean((1, 2)),
                    v[:, 4, 0],
                    v.mean((1, 2)),
                    (left | right).any((1, 2)),
                    np.abs(left.mean((1, 2)) - right.mean((1, 2))),
                    v[:, :, 2].any(1),
                ]

            q[s, 0] = block(vis(pos, pos[:, None, None] + fan))
            v = p[s, -1, :3] - p[s, -2, :3]
            for j, delta in enumerate((2 * v, -2 * v, p[s, -3, :3] - p[s, -1, :3]), 1):
                delta[:, 2] = 0
                delta *= np.minimum(1, 70 / np.linalg.norm(delta, axis=1).clip(min=0.01))[:, None]
                alt = pos + delta
                valid = (np.linalg.norm(delta, axis=1) >= 3) & clear(scene, pos, alt)
                if j == 3:
                    a, b = alt, pos
                else:
                    a, b = pos, alt
                pts = b[:, None, None] + fan
                gain = vis(b, pts) & ~vis(a, pts) & valid[:, None, None]
                q[s, j] = block(gain)
        print(name, len(k), flush=True)
        del scene
    np.savez_compressed(cache, r=r, i=i, features=q)
    return q


def context():
    d, h = development()[:2]
    z = np.load(OUT / "bayview-local.npz")
    k = z["quiet"]
    t = {key: z[key][k] for key in ("r", "i", "now", "fresh", "past")}
    r, i = t["r"], t["i"]
    p = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r, -5:, i]
    np.testing.assert_allclose(p[:, -1, :3], h[r, -1, i, :3], atol=0.01)
    q = features(d, r, i, p)
    return d, h, t, p, q


def build(d, h, t, p, q):
    r, i = t["r"], t["i"]
    with np.load(OUT / "reticleraw-local.npz") as f:
        loc = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][loc], r)
        u = f["x"][loc, -1, i]
    held = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -2:, i]
    arm = (held[:, :, 0] >= 4) & (held[:, :, 1] > 0) & (held[:, :, 2] == 0)
    loaded = arm[:, -1]
    acquired = loaded & ~arm[:, 0]
    timer = np.fmax(u[:, 3] * 0.5 - u[:, 0] * 64, (u[:, 4] - u[:, 0]) * 64)
    assert np.isfinite(timer[loaded]).all()
    wait = np.where(loaded, timer.clip(0, 128), 0)
    shut = loaded & (wait > 17)
    blocked = shut | ~loaded
    ready = loaded & (wait <= 1)
    cue = t["now"]
    old = t["past"]
    speed = np.linalg.norm(np.diff(p[:, :, :2], axis=1), axis=2) * 8
    runner = speed[:, -1] >= 140
    braking = (speed[:, :-1].max(1) >= 140) & (speed[:, -1] < 60)
    yaw = np.deg2rad(p[:, -1, 3])
    along = (p[:, -1, 0] - p[:, -2, 0]) * np.cos(yaw) + (p[:, -1, 1] - p[:, -2, 1]) * np.sin(yaw)
    ally = 5 * (i[:, None] // 5) + np.arange(5)
    own = h[r[:, None], -1, ally]
    gap = np.linalg.norm(own[:, :, :3] - p[:, -1, None, :3], axis=2)
    near = ((gap <= 600) & (own[:, :, 5] > 0) & (ally != i[:, None])).sum(1)
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r[:, None], -1, ally]
    target = p[:, -1, :2] + 700 * np.column_stack((np.cos(yaw), np.sin(yaw)))
    rel = target[:, None] - own[:, :, :2]
    facing = abs(wrap(np.rad2deg(np.arctan2(rel[:, :, 1], rel[:, :, 0])) - own[:, :, 3]))
    support = (
        (gap <= 750)
        & (ally != i[:, None])
        & (own[:, :, 5] > 0)
        & (hand[:, :, 0] >= 4)
        & (hand[:, :, 1] > 0)
        & (hand[:, :, 2] == 0)
    )
    cover = (support & (facing <= 35)).any(1)
    wrong = (support & (facing >= 145)).any(1)
    t.update(cover=cover, knife=held[:, -1, 0] == 1, utility=held[:, -1, 0] == 2)
    gear = own[:, :, 7] / 5000
    clock = d.seconds.to_numpy()[r] / 100
    motion = np.c_[
        speed / 250,
        runner,
        braking,
        along / 30,
        abs(wrap(p[:, -1, 3] - p[:, -3, 3])) / 90,
        abs(p[:, -1, 4]) / 45,
        np.nan_to_num(u[:, 9:12]).clip(0, 2),
    ]
    budget = np.c_[
        near,
        (own[:, :, 5] > 0).sum(1) / 5,
        own[:, :, 5].sum(1) / 500,
        gear.mean(1),
        gear.max(1),
        gear.min(1),
        h[r, -1, i, 5:7] / 100,
        h[r, -1, i, 7] / 5000,
    ]
    base = np.c_[
        np.ones(len(i)),
        i < 5,
        clock,
        clock**2,
        cue,
        old,
        t["fresh"],
        budget,
        motion,
        np.eye(6)[held[:, -1, 0]],
        loaded,
        arm[:, 0],
        acquired,
        held[:, -1, 1].clip(0, 30) / 30,
        held[:, -1, 2] > 0,
        wait / 64,
        ready,
        shut,
        blocked,
        runner * blocked,
        braking * blocked,
        blocked * cue,
        cue * runner,
    ]
    t.update(
        wait=wait,
        ready=ready,
        shut=shut,
        blocked=blocked,
        loaded=loaded,
        acquired=acquired,
        runner=runner,
        braking=braking,
        stop=speed[:, -1] < 60,
        near=near > 0,
        front=q[:, 1, 0] > 0,
        edge=q[:, 1, 4] > 0,
        recent=q[:, 3, 0] > 0,
        reverse=q[:, 2, 0] > 0,
        speed=speed[:, -1],
        along=along,
    )
    blocks = dict(base=base, static=q[:, 0], recent=q[:, 3])
    variants = dict(base=["base"], static=["base", "static"])
    prior = ["base", "static", "recent"]
    variants["past"] = prior
    for key, j in [("project", 1), ("back", 2)]:
        z = q[:, j]
        blocks[key] = z
        variants[key] = prior + [key]
        blocks[key + "joint"] = np.c_[
            z[:, [0, 3, 4]] * blocked[:, None], z[:, [0, 3, 4]] * cue[:, None], z[:, [0, 3, 4]] * shut[:, None]
        ]
        variants[key + "joint"] = prior + [key, key + "joint"]
    for name, value in [("cover", cover), ("reverse", wrong)]:
        blocks[name] = np.c_[support.sum(1), value, value * blocked, value * cue, value * runner, value * t["front"]]
        variants[name] = variants["projectjoint"] + [name]
    from gapfresh16 import rotate

    z = np.load(OUT / "bayview-local.npz")
    peer = rotate(h[:, -1, :, 5] > 0)[r, i]
    pulse = np.zeros((len(d), 10), bool)
    pulse[z["r"], z["i"]] = z["now"]
    f = q[:, 1, [0, 3, 4]]
    for name, signal in [("previous", old), ("peer", pulse[r, peer]), ("only_state", np.zeros(len(r), bool))]:
        blocks[name] = np.c_[f * blocked[:, None], f * signal[:, None], f * shut[:, None]]
        variants[name] = variants["project"] + [name]
    g = q[:, 3, [0, 3, 4]]
    blocks["earlier"] = np.c_[g * blocked[:, None], g * cue[:, None], g * shut[:, None]]
    variants["recentjoint"] = prior + ["earlier"]
    index = {}
    start = 0
    for name, v in blocks.items():
        index[name] = np.arange(start, start + v.shape[1])
        start += v.shape[1]
    return np.column_stack(list(blocks.values())), {
        key: np.concatenate([index[j] for j in items]) for key, items in variants.items()
    }


def labels(d, h, t):
    r, i = t["r"], t["i"]
    g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    g = np.where(g == 0, 999, g)
    inc = g[np.arange(len(i)), :, i].min(1)
    out = g[np.arange(len(i)), i].min(1)
    fire = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r, i]
    fire = np.where(fire == 0, 999, fire)
    first = (out < inc) & (out <= 96)
    exposed = (inc < out) & (inc <= 96)
    y = dict(
        early=inc <= 32,
        exposed=exposed,
        first=first,
        contact=first | exposed,
        win=(d.win.to_numpy()[r] == (i < 5)),
        fire=fire <= 32,
        ally=np.any((g.min(2) <= 96) & (np.arange(10) // 5 == i[:, None] // 5) & (np.arange(10) != i[:, None]), axis=1),
    )
    f, valid = future(d, h)
    idx = np.flatnonzero(~h[:, -1, :, 13].any(1))
    loc = np.searchsorted(idx, r)
    np.testing.assert_array_equal(idx[loc], r)
    nxt = f[loc, 0, i]
    speed = np.linalg.norm(nxt[:, :2] - h[r, -1, i, :2], axis=1) * 4
    t.update(
        inc=inc,
        out=out,
        fire=fire,
        follow=valid[loc, 0] & (nxt[:, 4] == h[r, -1, i, 5]) & (fire > 16) & (inc > 16) & (out > 16),
        brake=speed < 60,
        run=speed >= 140,
    )
    return y


def audit(d, t, y, p, rows):
    r = t["r"]
    for name, mask in dict(
        all=r >= 0,
        cue=t["now"],
        quiet=~t["now"],
        ready=t["ready"] & t["now"],
        blocked=t["blocked"] & t["now"],
        timer=t["shut"] & t["now"],
        cue_run=t["now"] & t["runner"],
    ).items():
        ci = bootstrap(d, r[mask])
        for j, (key, label) in enumerate(y.items()):
            loss = {k: (z[mask, j] - label[mask]) ** 2 for k, z in p.items()}
            for a, b in [
                ("static", "base"),
                ("past", "static"),
                ("project", "past"),
                ("project", "back"),
                ("projectjoint", "project"),
                ("projectjoint", "past"),
                ("projectjoint", "recentjoint"),
                ("projectjoint", "peer"),
                ("projectjoint", "previous"),
                ("projectjoint", "only_state"),
                ("projectjoint", "backjoint"),
                ("cover", "projectjoint"),
                ("cover", "reverse"),
            ]:
                rows.append(
                    dict(
                        score="brier",
                        scope=name,
                        task=key,
                        model=a,
                        ref=b,
                        n=mask.sum(),
                        rate=label[mask].mean(),
                        estimate=p[a][mask, j].mean(),
                        loss=loss[a].mean(),
                        baseline=loss[b].mean(),
                        **ci(loss[b] - loss[a]),
                    )
                )


def rules(d, t, y, p, rows):
    r = t["r"]
    net = y["first"].astype(int) - y["exposed"]
    m = t["now"]
    for key, group in dict(cue=m, silent=~m).items():
        for arm, state in dict(
            all=r >= 0,
            ready=t["ready"],
            timer=t["shut"],
            other=~t["loaded"],
            blocked=t["blocked"],
            draw=t["acquired"],
            utility=t["utility"],
            knife=t["knife"],
        ).items():
            for label, event in dict(
                all=r >= 0,
                stopped=t["stop"],
                braking=t["braking"],
                run=t["runner"],
                open=t["runner"] & t["front"],
                closed=t["runner"] & ~t["front"],
                reverse=t["runner"] & t["reverse"],
                recent=t["runner"] & t["recent"],
                just_flank=t["runner"] & ~t["front"] & t["edge"],
                just_closed=t["runner"] & ~t["front"] & ~t["edge"],
                continue_=t["runner"] & t["follow"] & t["run"],
                slow=t["runner"] & t["follow"] & t["brake"],
                open_continue=t["runner"] & t["front"] & t["follow"] & t["run"],
                open_slow=t["runner"] & t["front"] & t["follow"] & t["brake"],
            ).items():
                use = event & group & state
                if use.sum() < 25:
                    continue
                rows.append(
                    dict(
                        score="rule",
                        scope=key,
                        task=arm,
                        model=label,
                        n=use.sum(),
                        early=y["early"][use].sum(),
                        first=y["first"][use].sum(),
                        exposed=y["exposed"][use].sum(),
                        fire=y["fire"][use].sum(),
                        before=((t["inc"] < t["wait"] - 1) & use).sum(),
                        too_soon=((t["fire"] < t["wait"] - 1) & use).sum(),
                        rate=y["contact"][use].mean(),
                        estimate=p["project"][use, 3].mean(),
                        baseline=p["past"][use, 3].mean(),
                        win=y["win"][use].mean(),
                        **bootstrap(d, r[use])(net[use]),
                    )
                )


def balance(d, h, t, q, y, rows):
    """Descriptive within-map, within-side matches on the same series."""
    from scipy.spatial import cKDTree

    r, i = t["r"], t["i"]
    side = i // 5
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    key = demos * 2 + side
    groups = pd.Series(key).groupby(key).indices
    round_id = d["round"].to_numpy()[r]
    pos = h[r, -1, i, :3]
    yaw = np.deg2rad(h[r, -1, i, 3])
    time = d.seconds.to_numpy()[r]
    gear = h[r, -1, i, 7]
    metric = np.c_[
        pos / 500,
        time / 40,
        t["speed"] / 80,
        t["along"] / 32,
        np.sin(yaw) / 1.5,
        np.cos(yaw) / 1.5,
        gear / 3000,
        t["near"] * 0.5,
        t["recent"] * 0.5,
        q[:, 0, 3],
    ]
    cue = t["now"]
    run = t["runner"]
    ready = t["ready"]
    draw = t["acquired"] & ~ready
    blocked = t["blocked"]
    front = t["front"]
    slow = t["brake"] & t["follow"]
    fast = t["run"] & t["follow"]
    net = y["first"].astype(float) - y["exposed"]
    treatments = dict(
        draw=(draw, ready),
        exact=(t["switch"], t["settled"]),
        exact_slot=(t["switch"], t["settled"]),
        timer_slot=(t["shut"], ready),
        ready_open_slot=(ready & front, ready & ~front),
        timer=(t["shut"], ready),
        blocked=(blocked, ready),
        utility=(t["utility"], ready),
        knife=(t["knife"], ready),
        ready_front=(front & ready, ~front & ready),
        blocked_front=(front & blocked, ~front & blocked),
        ready_stop=(ready & slow, ready & fast),
        blocked_stop=(blocked & slow, blocked & fast),
        ready_step=(ready & cue, ready & ~cue),
        blocked_step=(blocked & cue, blocked & ~cue),
    )
    for name, (a, b) in treatments.items():
        use = run if name.endswith("step") else run & cue
        # Same projected opening status unless testing opening itself.
        x = metric if name.endswith("front") or name == "ready_open_slot" else np.c_[metric, 5 * front]
        if name.endswith("slot"):
            x = np.c_[x, 5 * i, 5 * ((round_id - 1) // 12)]
        matches = []
        for idx in groups.values():
            u = idx[(use & a)[idx]]
            v = idx[(use & b)[idx]]
            if not len(u) or not len(v):
                continue
            dist, ix = cKDTree(x[v]).query(x[u], k=np.arange(1, min(20, len(v)) + 1), distance_upper_bound=3)
            m, n = np.nonzero(np.isfinite(dist))
            left = u[m]
            right = v[ix[m, n]]
            ok = (
                (round_id[left] != round_id[right])
                & (abs(time[left] - time[right]) <= 40)
                & (np.linalg.norm(pos[left] - pos[right], axis=1) <= 750)
            )
            seen = set()
            for j in np.argsort(dist[m, n], kind="stable"):
                lo, hi = left[j], right[j]
                if ok[j] and lo not in seen and hi not in seen:
                    matches.append((lo, hi))
                    seen.update([lo, hi])
        if len(matches) < 15:
            continue
        left, right = np.asarray(matches).T
        ci = bootstrap(d, r[left])
        for label, val in dict(
            net=net, contact=y["contact"], win=y["win"], ally=y["ally"], early=y["early"], lead=y["fire"], close=front
        ).items():
            if name.endswith("stop") and label == "ally":
                continue
            val = val.astype(float)
            rows.append(
                dict(
                    score="match",
                    scope=name,
                    task=label,
                    n=len(left),
                    rate=val[left].mean(),
                    other=val[right].mean(),
                    separation=np.linalg.norm(pos[left] - pos[right], axis=1).mean(),
                    **ci(val[left] - val[right]),
                )
            )


def warnings(d, t, y, p, rows):
    r, i = t["r"], t["i"]
    cue = t["now"]
    rnd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 10 + i
    order = np.argsort(d.seconds.to_numpy()[r], kind="stable")
    for key, flag in dict(
        approach=t["runner"] & t["front"],
        now15=p["projectjoint"][:, 3] >= 0.15,
        last15=p["recentjoint"][:, 3] >= 0.15,
        now20=p["projectjoint"][:, 3] >= 0.20,
        last20=p["recentjoint"][:, 3] >= 0.20,
        now25=p["projectjoint"][:, 3] >= 0.25,
        last25=p["recentjoint"][:, 3] >= 0.25,
        ready=t["runner"] & t["front"] & t["ready"],
        blocked=t["runner"] & t["front"] & t["blocked"],
        recent=t["runner"] & t["recent"] & t["ready"],
        closing=t["runner"] & t["reverse"] & t["ready"],
        no_cover=t["runner"] & t["front"] & ~t["cover"] & t["ready"],
        covered=t["runner"] & t["front"] & t["cover"] & t["ready"],
        danger=t["blocked"] & t["runner"] & ~t["cover"],
        backup=t["blocked"] & t["runner"] & t["cover"],
    ).items():
        k = order[(cue & flag)[order]]
        if not len(k):
            continue
        m = k[np.unique(rnd[k], return_index=True)[1]]
        lag = np.minimum(t["inc"][m], t["out"][m])
        ok = y["contact"][m]
        rows.append(
            dict(
                score="alert",
                scope=key,
                n=len(m),
                early=y["early"][m].sum(),
                fire=y["fire"][m].sum(),
                rate=ok.mean(),
                miss=(~ok).sum(),
                first=y["first"][m].sum(),
                exposed=y["exposed"][m].sum(),
                other=y["ally"][m].mean(),
                win=y["win"][m].mean(),
                lead=np.median(lag[ok]) / 64 if ok.any() else np.nan,
                estimate=p["recentjoint" if key.startswith("last") else "projectjoint"][m, 3].mean(),
                delayed=(ok & (lag >= 32)).sum(),
                **bootstrap(d, r[m])(y["first"][m].astype(float) - y["exposed"][m]),
            )
        )
    for name, k in dict(
        draw=t["shut"] & t["acquired"] & (t["inc"] < t["wait"] - 8),
        firing=t["ready"] & t["front"] & y["first"],
        incoming=t["ready"] & t["front"] & y["exposed"],
    ).items():
        ix = np.flatnonzero(cue & t["runner"] & k)
        if len(ix):
            j = ix[0]
            print(
                name,
                r[j],
                i[j],
                d["map"].to_numpy()[r[j]],
                d.seconds.to_numpy()[r[j]],
                t["wait"][j],
                t["speed"][j],
                t["inc"][j],
                t["fire"][j],
                t["out"][j],
                t["front"][j],
            )


def support(d, h, t, y, rows):
    """All directed observer-to-allied-player assignments after step estimates."""
    eligible = np.flatnonzero(t["now"])
    r, i = t["r"][eligible], t["i"][eligible]
    j = 5 * (i // 5)[:, None] + (i[:, None] + np.arange(1, 5)) % 5
    a, b = np.where(h[r[:, None], -1, j, 5] > 0)
    j = j[a, b]
    k = eligible[a]
    r, i = t["r"][k], t["i"][k]
    start = np.flatnonzero(np.r_[True, np.diff(k) != 0])
    count = np.diff(np.r_[start, len(k)])
    ids = np.repeat(np.arange(len(count)), count)
    wrong = np.arange(len(k)) + 1
    wrong[start + count - 1] = start
    assert np.all(k == k[wrong])
    own = h[r, -1, i]
    mate = h[r, -1, j]
    old = h[r, -2, j]
    z = np.load(OUT / "bayview-local.npz")
    look = np.full((len(d), 10), -1)
    look[z["r"], z["i"]] = np.arange(len(z["r"]))
    peer = look[r, j]
    assert (peer >= 0).all()
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, j]
    loaded = (hand[:, 0] >= 4) & (hand[:, 1] > 0) & (hand[:, 2] == 0)
    with np.load(OUT / "reticleraw-local.npz") as f:
        u = f["x"][np.searchsorted(f["r"], r), -1, j]
    delay = np.fmax(u[:, 3] / 2 - u[:, 0] * 64, (u[:, 4] - u[:, 0]) * 64)
    hot = loaded & (delay <= 1)
    gap = np.linalg.norm(own[:, :3] - mate[:, :3], axis=1)
    near = np.exp(-gap / 500)
    ya = np.deg2rad(own[:, 3])
    head = 700 * np.column_stack((np.cos(ya), np.sin(ya)))
    drive = own[:, :2] - mate[:, :2]
    along = drive + head

    def bearing(delta, yaw):
        return abs(wrap(np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0])) - yaw))

    def angle(v):
        return np.c_[np.exp(-v / 15), v <= 35, v <= 10, np.cos(np.deg2rad(v))]

    def assist(error):
        return np.column_stack((angle(error), near * (error < 35), hot * (error < 35), t["blocked"][k] * (error < 35)))

    aim = bearing(along, mate[:, 3])
    obs = (gap <= 750) & hot & (aim <= 35)
    state = np.c_[
        np.ones(len(i)),
        i < 5,
        count[ids] / 4,
        d.seconds.to_numpy()[r] / 100,
        near,
        gap / 2500,
        loaded,
        hot,
        hand[:, 1].clip(0, 30) / 30,
        hand[:, 2] > 0,
        mate[:, 5] / 100,
        mate[:, 6] / 100,
        mate[:, 7] / 5000,
        np.linalg.norm(mate[:, :2] - old[:, :2], axis=1) / 125,
        abs(wrap(mate[:, 3] - old[:, 3])) / 90,
        z["quiet"][peer],
        z["now"][peer],
        z["fresh"][peer],
        z["past"][peer],
        t["runner"][k],
        t["front"][k],
        t["blocked"][k],
        t["ready"][k],
        angle(bearing(drive, mate[:, 3])),
        angle(abs(wrap(own[:, 3] - mate[:, 3]))),
        angle(bearing(-drive, own[:, 3])),
    ]
    blocks = dict(
        actual=assist(aim),
        old=assist(bearing(along, old[:, 3])),
        wrong=assist(bearing(along, mate[wrong, 3])),
        behind=assist(bearing(drive - head, mate[:, 3] + 180)),
        reverse=assist(180 - aim),
    )
    forms = dict(state=np.arange(state.shape[1]))
    for name, ex in blocks.items():
        forms[name] = np.r_[forms["state"], np.arange(state.shape[1], state.shape[1] + ex.shape[1])]
        state = np.column_stack((state, ex))
    g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    dealt = g[r, j, :, 0]
    duel = (dealt > 0) & (dealt <= 96)
    incoming = g[r, :, i, 0]
    outgoing = g[r, i, :, 0]
    exposed = (incoming > 0) & (incoming <= 96)
    same = (exposed | ((outgoing > 0) & (outgoing <= 96))) & duel
    assist_after = exposed & duel & (dealt > incoming)
    fire = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r, j]
    answers = dict(fire=(fire > 0) & (fire <= 96), dealt=duel.any(1), same=same.any(1), after=assist_after.any(1))
    pred = fit(d, r, state / 3, np.column_stack(list(answers.values())), forms)
    for group, mask in dict(
        all=r >= 0, blocked=t["blocked"][k], run=t["runner"][k], near=gap <= 750, quiet=z["quiet"][peer]
    ).items():
        ci = bootstrap(d, r[mask])
        for col, (name, truth) in enumerate(answers.items()):
            loss = {key: (val[mask, col] - truth[mask]) ** 2 for key, val in pred.items()}
            for ref in ["state", "old", "wrong", "behind", "reverse"]:
                rows.append(
                    dict(
                        score="assist",
                        scope=group,
                        task=name,
                        model="actual",
                        ref=ref,
                        n=mask.sum(),
                        rate=truth[mask].mean(),
                        estimate=pred["actual"][mask, col].mean(),
                        loss=loss["actual"].mean(),
                        baseline=loss[ref].mean(),
                        **ci(loss[ref] - loss["actual"]),
                    )
                )
    for group, mask in dict(all=r >= 0, blocked=t["blocked"][k], run=t["runner"][k], quiet=z["quiet"][peer]).items():
        ok = mask & hot & (gap <= 750)
        part = ok & obs
        no = ok & ~obs
        for key, truth in answers.items():
            total = np.add.reduceat(part, start)
            alt = np.add.reduceat(no, start)
            both = (total > 0) & (alt > 0)
            left = np.add.reduceat(part & truth, start) / total.clip(min=1)
            right = np.add.reduceat(no & truth, start) / alt.clip(min=1)
            rows.append(
                dict(
                    score="paired",
                    scope=group,
                    task=key,
                    model="aimed",
                    ref="other",
                    n=both.sum(),
                    rate=left[both].mean(),
                    other=right[both].mean(),
                    **bootstrap(d, r[start[both]])((left - right)[both]),
                )
            )
    for ex, mask in dict(
        backup=t["blocked"][k] & obs & assist_after.any(1),
        early=t["blocked"][k] & obs & same.any(1) & ~assist_after.any(1),
    ).items():
        if mask.any():
            n = np.flatnonzero(mask)[0]
            print(
                ex,
                r[n],
                i[n],
                j[n],
                aim[n],
                gap[n],
                t["wait"][k[n]],
                dealt[n, same[n]],
                incoming[n, same[n]],
                outgoing[n, same[n]],
            )


def verify_switch(d, t, y, rows):
    """Audit exact active-item history when the earlier archive covers it."""
    from estuaryview16 import FAMILY, ROOT, signals

    k = np.flatnonzero(t["now"])
    r, i = t["r"][k], t["i"][k]
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    keep = []
    history = []
    for name in np.unique(names):
        j = np.flatnonzero(names == name)
        with np.load(ROOT / (name.replace("/", "_") + ".npz")) as f:
            saved = f["r"]
            j = j[np.isin(r[j], saved)]
            raw = f["x"][np.searchsorted(saved, r[j]), :5, i[j]]
            assert np.isfinite(raw[:, :, 8]).all()
            family = np.array([FAMILY.get(item, 0) for item in f["items"]])
            history.append(np.concatenate([raw, family[raw[:, :, 8].astype(int)][:, :, None]], axis=2))
            keep.append(j)
    ix = k[np.concatenate(keep)]
    a = np.concatenate(history)
    meta = signals(a)[1]
    hold = meta["hold"]
    loaded = meta["loaded"]
    wait = meta["wait"]
    np.testing.assert_allclose(wait[loaded], t["wait"][ix][loaded])
    t["checked"] = np.zeros(len(t["r"]), bool)
    t["checked"][ix] = True
    t["switch"] = np.zeros_like(t["checked"])
    t["switch"][ix] = hold
    t["settled"] = np.zeros_like(t["checked"])
    t["settled"][ix] = loaded & (wait <= 1) & ~meta["changed"]
    for key, v in dict(
        checked=ix >= 0,
        switched=hold,
        earlier=hold & (meta["lag"] >= 16),
        later=hold & (meta["lag"] < 16),
        active=hold & meta["prior"],
        unarmed=hold & ~meta["prior"],
        recent=t["acquired"][ix],
        no_change=~hold & loaded,
        waiting=loaded & ~hold & (wait > 17),
        settled=t["settled"][ix],
    ).items():
        for scope, mask in dict(
            all=ix >= 0,
            run=t["runner"][ix],
            open=t["runner"][ix] & t["front"][ix],
            brake=t["runner"][ix] & t["follow"][ix] & t["brake"][ix],
            continue_run=t["runner"][ix] & t["follow"][ix] & t["run"][ix],
        ).items():
            u = ix[v & mask]
            if len(u) < 10:
                continue
            rows.append(
                dict(
                    score="switch",
                    scope=scope,
                    model=key,
                    n=len(u),
                    swaps=t["switch"][u].sum(),
                    estimate=np.median(t["wait"][u]),
                    before=(t["inc"][u] < t["wait"][u] - 1).sum(),
                    too_soon=(t["fire"][u] < t["wait"][u] - 1).sum(),
                    fire=y["fire"][u].sum(),
                    rate=y["contact"][u].mean(),
                    first=y["first"][u].sum(),
                    exposed=y["exposed"][u].sum(),
                    early=y["early"][u].sum(),
                    win=y["win"][u].mean(),
                    **bootstrap(d, t["r"][u])(y["first"][u].astype(float) - y["exposed"][u]),
                )
            )


def main():
    d, h, t, p, q = context()
    x, models = build(d, h, t, p, q)
    y = labels(d, h, t)
    assert np.isfinite(x).all()
    pred = fit(d, t["r"], x / 3, np.column_stack(list(y.values())), models)
    rows = []
    audit(d, t, y, pred, rows)
    rules(d, t, y, pred, rows)
    verify_switch(d, t, y, rows)
    balance(d, h, t, q, y, rows)
    warnings(d, t, y, pred, rows)
    support(d, h, t, y, rows)
    pd.DataFrame(rows).to_csv(OUT / "fordview.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
