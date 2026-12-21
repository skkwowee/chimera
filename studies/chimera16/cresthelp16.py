"""Before contact, can a blocked ally step into a supporting angle?

A retrospective landmark one second before each development snapshot.
The sampled rounds necessarily continue at least one second, so the
rates do not transport directly to all live clocks. For each rival E
choose nearest opponent A 0.5 s before the landmark. Require
both alive at landmark (only those alive are ranked) and a recent cue. H is any other live ally of
A nearby but without a static eye-to-body line to E at either sample.
No one is required to survive after the landmark. Cues are potential
sight in either direction at the first sample, A/E firearm damage,
nearby E firearm discharge (1200 units), or last E step message with
A within its radius. Event bins are 63 to 32 ticks before forecast.
A nearby discharge is not a sound receipt. Position at a step uses
linear interpolation of listener poses bracketing the cue window.

The primary endpoint is a living helper at +1 s whose eye position
would expose E's frozen body at the landmark, regardless of E's actual
survival. It captures movement and stance. Also check actual possible
sight, temporally linked damage, casualties and eventual round result.
All future measures are labels. Link weighting repeats clocks. No adjustment for multiple exploratory comparisons.

At edges identified by eight radial probes each at 70 and 160 units,
fit logistic regressions excluding both teams, map and tournament.
Base includes probe fractions, distances, health, equipment, team
context, current aim, speed, sight, smoke, flash and recent cues.
Motion adds change in aim and closing direction. Recent adds static
line probes 0.25, 0.5 and 1 s ahead using 0.5 s displacement. Earlier
uses heading from -1.5 to -1 s, wrong cycles headings between helpers
of the same A-E dyad (singletons unchanged), back reverses heading.
Detail adds 125 ms helper movement to recent, fine projects this motion
as well. Donor and stale replace these last projections with cyclic or
pre-cue headings. Matched requires movement in all three cases.
Swaps preserve speed and vertical displacement for moving donors.
Rival adds 125 ms enemy motion, joint projects both trajectories.
Static eye travel is checked against the mesh, not player collisions.
Fallback on missing 125 ms poses is half-second displacement.

Open and line refer to the helper's static ray to frozen and actual E
at +1 s, respectively. See adds view, smoke and flash to line. Hit
requires H beating E in their directed gun damage race by 5 s. Net
counts a positive side casualty balance by 5 s, death any H death.
Quiet excludes H firing and direct A/E or H/E gun damage in the prior
second. Neither openings nor apparent cue responses establish intent.
Positive gain favors model over control. Intervals resample clusters
with forecasts held fixed. Available angles are spectator estimates.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from focalcover16 import cast, estimate, norm
from history16 import OUT, development
from sight16 import TriangleMesh, clear, rtcore_scene


def timings(d):
    log = np.load(OUT / "popfire-local.npz")["events"]
    death = np.full((len(d), 10), 321, np.int16)
    hurt = np.full((len(d), 10, 10), 321, np.int16)
    hits = np.zeros((len(d), 2, 10, 10), bool)
    shots = np.zeros((len(d), 2, 10), bool)
    seconds = d.seconds.to_numpy(int)
    for (s, name), ix in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{s}_{name}.npz")["rounds"]
        for rnd, part in d.iloc[ix].groupby("round").indices.items():
            u = ix[part]
            lo, hi = np.searchsorted(log[:, 0], [u.min(), u.min() + 1])
            ev = log[lo:hi]
            cut = bounds[rnd - 1, 0] + 64 * seconds[u] - 64
            lag = ev[:, 1] - cut[:, None]
            row, idx = np.where((lag >= -63) & (lag <= 320))
            t = lag[row, idx]
            _, _, i, j, gun, kind, dmg = ev[idx].T
            rr = u[row]
            b = (t + 63) // 32
            hit = (kind == 0) & (gun == 1) & (dmg > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
            m = hit & (t <= 0)
            hits[rr[m], b[m], i[m], j[m]] = True
            m = (kind == 2) & (gun == 1) & (i >= 0) & (t <= 0)
            shots[rr[m], b[m], i[m]] = True
            m = hit & (t > 0)
            np.minimum.at(hurt, (rr[m], i[m], j[m]), t[m])
            m = (kind == 1) & (j >= 0) & (t > 0)
            np.minimum.at(death, (rr[m], j[m]), t[m])
    return shots, hits, hurt, death


def cohort(h, shots, hits, see, rays):
    live = h[:, -3, :, 5] > 0
    team = np.arange(10) // 5
    dist = norm(h[:, -4, :, None, :3] - h[:, -4, None, :, :3])
    opp = live[:, None, :] & (team[:, None] != team)
    nearest = np.where(opp, dist, np.inf).argmin(-1)
    rr, ee = np.where(live & opp.any(2))
    aa = nearest[rr, ee]
    with np.load(OUT / "demosound-local.npz") as z:
        sound = z["events"][:, -4, :, 1]

    def step(r, e, p):
        st = sound[r, e]
        f = st[:, 1, None] / 32
        pos = (1 - f) * h[r, -4, p, :3] + f * h[r, -5, p, :3]
        return (st[:, 0] > 0) & (norm(pos - st[:, 3:6]) <= st[:, 2])

    obs = see[rr, -4, aa, ee] | see[rr, -4, ee, aa]
    dmg = hits[rr, 0, aa, ee] | hits[rr, 0, ee, aa]
    shot = shots[rr, 0, ee] & (dist[rr, ee, aa] <= 1200)
    foot = step(rr, ee, aa)
    ix, k = np.where(
        opp[rr, ee] & (np.arange(10) != aa[:, None]) & (dist[rr, ee] <= 1600) & (obs | dmg | shot | foot)[:, None]
    )
    r, e, a = rr[ix], ee[ix], aa[ix]
    use = ~(rays[r, -4, k, e] | rays[r, -3, k, e])
    r, e, a, k, ix = [v[use] for v in (r, e, a, k, ix)]
    obs, dmg, shot, foot = [v[ix] for v in (obs, dmg, shot, foot)]
    sub = dict(
        all=np.ones(len(r), bool),
        sight=obs,
        injury=dmg,
        shot=shot,
        step=foot,
        step_helper=step(r, e, k),
        only_step=foot & ~(shot | obs | dmg),
        only_shot=shot & ~(foot | obs | dmg),
    )
    sub["quiet"] = ~(hits[r, :, a, e] | hits[r, :, e, a] | hits[r, :, k, e] | hits[r, :, e, k] | shots[r, :, k]).any(1)
    group = 10 * r + e
    n = np.arange(len(r))
    first = pd.Series(n).groupby(group).transform("min").to_numpy()
    other = np.where(group == np.roll(group, -1), n + 1, first)
    assert (group == group[other]).all()
    sub["multiple"] = other != n
    print({key: v.sum() for key, v in sub.items()}, flush=True)
    return r, e, a, k, other, sub


def geometry(d, h, r, e, a, k, other, sub):
    src = h[r, -3, k]
    tgt = h[r, -3, e]
    after = h[r, -1, k]
    now = src[:, :3] - h[r, -4, k, :3]
    before = h[r, -5, k, :3] - h[r, -6, k, :3]

    # Equalize horizontal speed and preserve own climb when swapping
    # directions. A stationary donor supplies a zero horizontal offset.
    def align(direction, speed=now):
        out = speed.copy()
        out[:, :2] = direction[:, :2] * (norm(speed[:, :2]) / norm(direction[:, :2]).clip(min=1))[:, None]
        return out

    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, 7, k]
    latest = np.where(fine[:, 5, None] > 0, (src[:, :3] - fine[:, :3]) * 4, now)
    motion = dict(recent=now, earlier=align(before), wrong=align(now[other]), back=align(-now), latest=latest)
    sub["missing_eighth"] = fine[:, 5] <= 0
    motion["donor"] = align(latest[other], latest)
    motion["stale"] = align(before, latest)
    sub["matched"] = (
        sub["multiple"] & (norm(latest[:, :2]) > 10) & (norm(latest[other, :2]) > 10) & (norm(before[:, :2]) > 10)
    )
    rival = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, 7, e]
    enemy = np.where(rival[:, 5, None] > 0, (tgt[:, :3] - rival[:, :3]) * 4, tgt[:, :3] - h[r, -4, e, :3])
    sub["paired"] = sub["multiple"] & (norm(now[:, :2]) > 10) & (norm(now[other, :2]) > 10) & (norm(before[:, :2]) > 10)
    path = {name: np.zeros((len(r), 3), bool) for name in motion}
    path["joint"] = np.zeros((len(r), 3), bool)
    around = np.zeros((len(r), 2), float)
    reached = np.zeros(len(r), bool)
    for name, ix in d.iloc[r].groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        start = src[ix]
        target = tgt[ix]
        assert not cast(scene, start, target).any()
        reached[ix] = cast(scene, after[ix], target).any(1) & (after[ix, 5] > 0)
        eye = start[:, :3].copy()
        eye[:, 2] += 64 - 18 * start[:, 11]

        def probe(shift, scene=scene, start=start, target=target, eye=eye):
            use = norm(shift) > 0
            use[use] = clear(scene, eye[use], (eye + shift)[use])
            move = start.copy()
            move[:, :3] += shift
            return use & cast(scene, move, target).any(1)

        for n, scale in enumerate([70, 160]):
            for alpha in np.arange(8) * np.pi / 4:
                vec = np.array([np.cos(alpha), np.sin(alpha), 0.0], dtype="f")
                around[ix, n] += probe(np.tile(vec * scale, (len(ix), 1))) / 8
        for key, v in motion.items():
            for col, scale in enumerate([0.5, 1, 2]):
                path[key][ix, col] = probe(v[ix] * scale)
        tx = target[:, :3].copy()
        tx[:, 2] += 64 - 18 * target[:, 11]
        for col, scale in enumerate([0.5, 1, 2]):
            shift = enemy[ix] * scale
            use = norm(shift) > 0
            use[use] = clear(scene, tx[use], (tx + shift)[use])
            destination = target.copy()
            destination[:, :3] += shift * use[:, None]
            vector = latest[ix] * scale
            free = norm(vector) > 0
            free[free] = clear(scene, eye[free], (eye + vector)[free])
            loc = start.copy()
            loc[:, :3] += vector * free[:, None]
            path["joint"][ix, col] = cast(scene, loc, destination).any(1)
        del probe, mesh, scene, tri
    print("opened", reached.sum(), flush=True)
    for key, arr in path.items():
        q = arr.any(1)
        print(key, q.sum(), reached[q].mean(), sub["paired"].sum(), (q & sub["paired"]).sum(), flush=True)
    motion["enemy"] = enemy
    return reached, around, motion, path


def design(d, h):
    shots, hits, hurt, death = timings(d)
    np.testing.assert_array_equal(shots, np.load(OUT / "fireclock-local.npz")["counts"][:, :2] > 0)
    with np.load(OUT / "pastview-local.npz") as z:
        see = z["possible"]
        flash = z["flash"]
        smoke = z["smoke"]
    rays = np.load(OUT / "sightpast-local.npy", mmap_mode="r").any(-1)
    r, e, a, k, other, sub = cohort(h, shots, hits, see, rays)
    reached, around, motion, path = geometry(d, h, r, e, a, k, other, sub)
    side = np.arange(10) // 5 == a[:, None] // 5
    live = h[r, -3, :, 5] > 0
    team = np.where(side, 1, -1)
    assert (live[np.arange(len(r)), k] & live[np.arange(len(r)), e] & live[np.arange(len(r)), a]).all()
    ally = h[r, -3, a]
    target = h[r, -3, e]
    src = h[r, -3, k]

    def cosine(u, v):
        return (u * v).sum(1) / (norm(u) * norm(v)).clip(min=1)

    def dist(u, v):
        return norm(v[:, :3] - u[:, :3])

    bearing = target[:, :3] - src[:, :3]
    to_ally = ally[:, :3] - src[:, :3]
    flank = cosine(-bearing, ally[:, :3] - target[:, :3])
    aim = degrees(h[:, -3])
    pre = degrees(h[:, -4])
    base = np.column_stack(
        [
            a < 5,
            d.seconds.to_numpy()[r] - 1,
            src[:, 13],
            (live * team).sum(1),
            live.sum(1),
            (h[r, -3, :, 5] * team).sum(1),
            (h[r, -3, :, 7] * team * live).sum(1),
            src[:, 5],
            target[:, 5],
            ally[:, 5],
            src[:, 7],
            target[:, 7],
            src[:, 11],
            dist(ally, target),
            dist(src, target),
            dist(src, ally),
            flank,
            np.abs(bearing[:, 2]),
            aim[r, k, e],
            aim[r, e, k],
            aim[r, a, e],
            aim[r, e, a],
            norm(motion["recent"]),
            norm(ally[:, :3] - h[r, -4, a, :3]),
            norm(target[:, :3] - h[r, -4, e, :3]),
            see[r, -3, a, e],
            see[r, -3, e, a],
            rays[r, -3, e, k],
            rays[r, -5, k, e],
            smoke[r, -3, k, e],
            flash[r, -3, k] > 0,
            flash[r, -3, e] > 0,
            shots[r, 1, a],
            shots[r, 1, e],
            shots[r, 1, k],
            hits[r, 1, a, e],
            hits[r, 1, e, a],
            sub["sight"],
            sub["injury"],
            sub["shot"],
            sub["step"],
            sub["step_helper"],
            around,
            around.max(1) > 0,
        ]
    )
    turn = pre[r, k, e] - aim[r, k, e]
    movement = np.c_[turn, cosine(motion["recent"], bearing), cosine(motion["recent"], to_ally)]
    forms = dict(base=base, motion=np.c_[base, movement])
    for key in ("recent", "earlier", "wrong", "back"):
        v = path[key]
        forms[key] = np.c_[forms["motion"], v, v.any(1)]
    full = forms["recent"]
    v = motion["latest"]
    forms["detail"] = np.c_[full, norm(v), cosine(v, bearing), cosine(v, to_ally)]
    forms["fine"] = np.c_[forms["detail"], path["latest"], path["latest"].any(1)]
    for key in ("donor", "stale"):
        forms[key] = np.c_[forms["detail"], path[key], path[key].any(1)]
    forms["rival"] = np.c_[forms["fine"], norm(motion["enemy"]), cosine(motion["enemy"], -bearing)]
    forms["joint"] = np.c_[forms["rival"], path["joint"], path["joint"].any(1)]
    interaction = np.c_[path["recent"].any(1), movement]
    cues = np.c_[sub["step_helper"], sub["shot"], sub["sight"] | sub["injury"]]
    forms["interact"] = np.c_[full, (interaction[:, :, None] * cues[:, None, :]).reshape(len(r), -1)]
    # The only subsequent state in the design function is for labels.
    dead = (death[r] <= 320) & live
    opening = see[r, -1, k, e] & (h[r, -1, k, 5] > 0) & (h[r, -1, e, 5] > 0)
    net = -(dead * team).sum(1)
    hit = hurt[r, k, e] < hurt[r, e, k]
    truth = dict(
        open=reached, line=rays[r, -1, k, e], see=opening, hit=hit, net=net > 0, win=(d.win.to_numpy()[r] == (a < 5))
    )
    extra = dict(
        both=opening & see[r, -1, a, e],
        hit_before_ally_loss=hit & (hurt[r, k, e] < death[r, a]),
        delayed=hit & (hurt[r, k, e] >= 64),
        death=death[r, k] <= 320,
        negative=net < 0,
    )
    sub["latest"] = path["latest"].any(1)
    sub["project"] = path["recent"].any(1)
    sub["other_only"] = path["wrong"].any(1) & ~sub["project"] & sub["paired"]
    sub["self_only"] = ~path["wrong"].any(1) & sub["project"] & sub["paired"]
    sub["near_edge"] = around.max(1) > 0
    sub["quiet_project"] = sub["quiet"] & sub["project"]
    sub["quiet_paired"] = sub["quiet"] & sub["paired"]
    sub["step_ally_only"] = sub["only_step"] & ~sub["step_helper"]
    return r, e, a, k, other, sub, path, forms, truth, extra


def radius_test(d, h, r, e, k, sub, path, truth):
    """Local linear contrasts around reported radius, positive = inside higher.
    No assumption of a true audibility discontinuity. Wildly different
    source distances are excluded. Series intervals use a first-order
    cluster bootstrap of the two fitted intercepts. Offsets are placebos.
    """
    with np.load(OUT / "demosound-local.npz") as z:
        st = z["events"][r, -4, e, 1]
    assert np.all(st[sub["only_step"], 2] == 1100)
    f = st[:, 1, None] / 32
    pos = (1 - f) * h[r, -4, k, :3] + f * h[r, -5, k, :3]
    gap = norm(pos - st[:, 3:6]) - st[:, 2]

    def metrics(lo, hi):
        start = h[r, lo, k]
        end = h[r, hi, k]
        fixed = st[:, 3:5] - start[:, :2]
        bearing = np.rad2deg(np.arctan2(fixed[:, 1], fixed[:, 0]))

        def error(yaw):
            return abs((yaw - bearing + 180) % 360 - 180)

        turn = error(start[:, 3]) - error(end[:, 3])
        advance = ((end[:, :2] - start[:, :2]) * fixed).sum(1) / norm(fixed).clip(min=1)
        return turn, advance

    turn, advance = metrics(-4, -3)
    old, old_move = metrics(-6, -5)
    outputs = dict(
        turn=turn,
        before=old,
        turn_shift=turn - old,
        advance_change=advance - old_move,
        project_change=path["recent"].any(1).astype(float) - path["earlier"].any(1),
        open=truth["open"],
        hit=truth["hit"],
    )
    y = np.column_stack(list(outputs.values())).astype(float)
    rows = []
    for offset in [0, -200, 200]:
        for width in [100, 200]:
            x = gap - offset
            ix = sub["only_step"] & (np.abs(x) <= width)
            xi = x[ix] / width
            inside = xi <= 0
            g = pd.factorize(d.series.to_numpy()[r[ix]])[0]
            n = g.max() + 1
            X = np.c_[np.ones(len(xi)), inside, xi, inside * xi]
            pinv = np.linalg.pinv(X)
            coef = pinv @ y[ix]
            dist = np.zeros((n, y.shape[1]))
            np.add.at(dist, g, (y[ix] - X @ coef) * pinv[1, :, None])
            samples = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=10000) @ dist + coef[1]
            lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
            for t, key in enumerate(outputs):
                rows.append(
                    dict(
                        section="radius",
                        scope="only_step",
                        offset=offset,
                        bandwidth=width,
                        outcome=key,
                        n=ix.sum(),
                        inside_n=inside.sum(),
                        inside=y[ix][inside, t].mean(),
                        outside=y[ix][~inside, t].mean(),
                        jump=coef[1, t],
                        series_low=lo[t],
                        series_high=hi[t],
                    )
                )
    return rows


def report(d, h, r, e, a, k, other, sub, path, forms, truth, extra):
    frame = d.iloc[r].reset_index(drop=True)
    rows = radius_test(d, h, r, e, k, sub, path, truth)

    def summary(scope, v, **extra_fields):
        f = frame[v]
        if not v.any() and scope != "missing_eighth":
            return
        rows.append(
            dict(
                section="counts",
                scope=scope,
                n=int(v.sum()),
                rounds=f.groupby(["series", "demo", "round"]).ngroups,
                series=f.series.nunique(),
                **{label: int(y[v].sum()) for label, y in {**truth, **extra}.items()},
                **extra_fields,
            )
        )

    for scope, v in sub.items():
        summary(scope, v)
    # Same physical position, speed and firing situation. Vary the
    # directional history only. Compare availability of a projected line
    # and how often that projection proves correct at the endpoint.
    paths = {name: v.any(1) for name, v in path.items()}
    linked = paths["recent"]
    for scope in (
        "all",
        "only_step",
        "only_shot",
        "sight",
        "injury",
        "step_ally_only",
        "step_helper",
        "quiet",
        "near_edge",
    ):
        m = sub["paired"] & sub[scope]
        if m.sum() < 100:
            continue
        w = np.full(m.sum(), 1 / m.sum())
        for control in ("earlier", "wrong", "back"):
            left = linked[m].astype(float)
            right = paths[control][m].astype(float)
            y = truth["open"][m]
            delta = left - right
            changes = compare(frame[m], delta, w)
            true_delta = compare(frame[m], delta * y, w)
            rows.append(
                dict(
                    section="angles",
                    scope=scope,
                    control=control,
                    n=m.sum(),
                    projected=int(left.sum()),
                    alternative=int(right.sum()),
                    project_only=int((delta > 0).sum()),
                    control_only=int((delta < 0).sum()),
                    project_only_open=int(((delta > 0) & y).sum()),
                    control_only_open=int(((delta < 0) & y).sum()),
                    projection_change=delta.mean(),
                    projection_low=changes["series_low"],
                    projection_high=changes["series_high"],
                    correct_change=(delta * y).mean(),
                    correct_low=true_delta["series_low"],
                    correct_high=true_delta["series_high"],
                )
            )
    # Only train at potential edges found by a uniform radial search
    # independent of observed travel direction. This conditional test
    # removes the obvious separating power of fully enclosed corridors.
    mask = sub["near_edge"]
    y = {key: z[mask] for key, z in truth.items()}
    x = {key: z[mask] for key, z in forms.items()}
    p = estimate(d, r[mask], x, y)
    f = frame[mask].reset_index(drop=True)
    for scope in ("all", "matched", "only_step", "quiet", "step_helper"):
        m = sub[scope][mask]
        for key, val in y.items():
            for ref, name in [
                ("base", "motion"),
                ("motion", "recent"),
                ("wrong", "recent"),
                ("earlier", "recent"),
                ("back", "recent"),
                ("recent", "interact"),
                ("recent", "fine"),
                ("detail", "fine"),
                ("donor", "fine"),
                ("stale", "fine"),
                ("rival", "joint"),
            ]:
                old = (p[ref][key][m] - val[m]) ** 2
                new = (p[name][key][m] - val[m]) ** 2
                delta = old - new
                ci = compare(f[m], delta, np.full(m.sum(), 1 / m.sum()))
                rows.append(
                    dict(
                        section="edge_model",
                        scope=scope,
                        outcome=key,
                        n=m.sum(),
                        control=ref,
                        model=name,
                        observed=val[m].mean(),
                        forecast=p[name][key][m].mean(),
                        brier=new.mean(),
                        gain=delta.mean(),
                        **ci,
                    )
                )
    # Earliest opportunity per round. Multiple candidates at the first
    # qualifying clock are resolved by the model score, then slot order.
    index = np.flatnonzero(mask)
    for key, thresholds in [("open", [0.3, 0.5]), ("hit", [0.25, 0.4])]:
        for name in ("motion", "recent", "donor", "joint", "fine"):
            score = p[name][key]
            for threshold in thresholds:
                order = np.lexsort((k[mask], e[mask], -score, f.seconds.to_numpy()))
                eligible = order[score[order] >= threshold]
                selected = f.iloc[eligible].drop_duplicates(["series", "demo", "round"]).index.to_numpy()
                if not len(selected):
                    continue
                u = index[selected]
                v = np.zeros(len(r), bool)
                v[u] = True
                summary(
                    "alarm",
                    v,
                    outcome=key,
                    model=name,
                    threshold=threshold,
                    forecast=score[selected].mean(),
                    observed=y[key][selected].mean(),
                    false_alarms=(~y[key][selected]).sum(),
                )
                if name == "fine" and key == "open" and threshold == 0.5:
                    for good in [True, False]:
                        match = u[truth["open"][u] == good]
                        if len(match):
                            j = match[0]
                            print(
                                "example",
                                frame.iloc[j].to_dict(),
                                "minus 1s",
                                e[j],
                                a[j],
                                k[j],
                                score[selected][u == j],
                                {label: bool(z[j]) for label, z in {**truth, **extra}.items()},
                            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "cresthelp.csv", index=False, float_format="%.9f")
    print(
        out.loc[
            (out.section == "edge_model") & (out.scope == "all") & (out.control == "motion"),
            ["outcome", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


def main():
    d, h = development()[:2]
    report(d, h, *design(d, h))


if __name__ == "__main__":
    main()
