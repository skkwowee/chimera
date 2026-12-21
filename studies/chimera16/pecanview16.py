"""Pecan. Development-only smoke, step and first contact forecasts.

Fixed primary is score, all, harm, actual over team. Iroko preplant pauses,
all ten alive, focal 100 HP without gun discharge since freeze. Require no
HP decline or discharge in the prior second and no potential rival view at
0, .5 and 1s ago accounting for smoke, flash, scope and static walls. Such
selection can retain otherwise exposed players inside smoke. Friendly and
public state assumed. No hidden enemy coordinates, IDs, actual ownership
or smoke ages enter the forecasts. Anonymous step pulses use 125ms bins
within demo radius without a matching friendly pulse. Absent streams are
zero. Pulse means a report in the last second. No perception is established.

Harm requires opposing firearm HP in either direction 64..320 ticks after
the pause. No personal gunshot, opposing HP of any kind either way, kill
or death in ticks 1..63. Early is failure of this lead test. Contact omits
the test. Risk adds own firearm discharge as success with the same lead.
Incoming or outgoing require the indicated direction strictly first. Lost
or Frag are death or killing before death with clean lead. Won is eventual
round victory. Earlier activity and short ends without the requested event
remain failures. Multiple pauses and players per round are correlated.

Replay active clouds through each sample, capping missing expiries at 23s.
Approximate centered ellipsoid radii 144,144,100 raised 60 above detonation,
ignoring bloom, fade, holes and exact shape. Require static clear eye ray
to center, no positive flash remainder and alive. Inside means estimated
eye immersion, encoded as a bit without center. Outside, keep nearest
center within a conservative cone (cos .8, scoped .94), range 2000 and
no intervening estimated cloud. Seeing that center is a replay proxy.
Core and Outer scale all radii by .75 and 1.25 for immersion sensitivity.
Nearest, approach and alignment use game units and observed viewpoints.
Projection extrapolates last half second, without knowing future pose.

Personal is Iroko personal. Team adds counts of immersed or reporting
allies and proximity. Static adds own current status, range and alignment.
Actual adds movement, Friend substitutes nearest living teammate, Old
uses a second earlier. Single omits Team's ally cloud counts. Present adds
both personal bits to Team, Inside just immersion, Flag external presence.
Duration tracks recent reports with center proximity, Stale shifts back one
second, Mate uses nearest teammate. Joint tests alignment and motion in
shared smoke reports. Wrong rotates the shared flags. Role interacts state
and visible smoke. Pulse interacts geometry with step activity, Delayed
uses the earlier half, Recent latest, Peerstep nearest player's latest.

Cloud means external, Smoke includes Inside. Near means external within
450. Blind and Hear both require Inside plus step. No actual blindness is
inferred. Entered and Holding use previous sample. Lift adds recent
immersion length and motion flags. Push projects relative to a remembered
cloud center where possible, with no assurance of matching the current
cloud. Back reverses movement and Prior uses earlier motion. Crosspulse
and Crosspeer combine Lift with anonymous step traits. Zone adds proximity
to immersed allies, Wrongzone cycles reports and Oldzone uses earlier
reports with present locations. Onlyzone drops own immersion bit from Zone.
Adjacent is outside within 600 units of an immersed ally, Area includes
all immersed. Messages excludes two demos lacking any steps for scoring.

Ridge refits exclude both test teams, event and map. Positive gain favors
the named model by Brier reduction. Pointwise series intervals hold fits
fixed. Omit extrema remove individual maps from scoring only. Context
reports observed minus Team with Actual forecasts in revised. Depth uses
reference predictions in revised. First and Call choose earliest qualifying
pause per round then highest score, lowest slot. Gain there is observed
minus predicted. False includes Early. Lead and first give seconds to event
and first activity among hits. Second2 counts hits after at least 2s.
Entry uses earliest immersed player per side-round then lowest slot.
Matched compares one inside to one outside at earliest eligible team clock
per side-round, minimizing distance/600 + 0.5s motion gap/80 + equipment
gap/3000. Matched restriction uses <=600, <=40, <=1500 and same pulse
flag. Raw gain is rate difference. Others subtract the predicted difference.
No causal interpretation. Tests beyond the primary are exploratory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit
from forkangle16 import Angles
from history16 import DEST, OUT, development
from irokoview16 import build
from northview16 import first_call, norm
from pairpaths16 import graph
from rotateroute16 import bootstrap
from sight16 import clear


def clouds(d, rows):
    # Replay only events that already occurred at each observation.
    result = []
    for (series, demo), group in d.iloc[rows].groupby(["series", "demo"]).indices.items():
        ix = rows[group]
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as f:
            bounds = f["rounds"]
            table = {name: f[name] for name in ["start", "end"]}
        for rnd, pos in d.iloc[ix].groupby("round").indices.items():
            start, end = bounds[rnd - 1]
            events = sorted(
                (tick, kind, key, x, y, z)
                for kind in table
                for tick, key, x, y, z in table[kind]
                if start <= tick <= end
            )
            events.reverse()
            ri = ix[pos]
            ticks = start + d.seconds.to_numpy()[ri, None] * 64 - np.arange(8, -1, -1) * 32
            assert ticks.min() >= start and ticks.max() <= end
            active = {}
            for p in np.argsort(ticks.ravel()):
                k, b = divmod(p, 9)
                current = ticks[k, b]
                while events and events[-1][0] <= current:
                    tick, kind, key, x, y, z = events.pop()
                    if kind == "start":
                        active[key] = (tick, x, y, z + 60)
                    else:
                        active.pop(key, None)
                for tick, x, y, z in active.values():
                    if current - tick < 23 * 64:
                        result.append((ri[k], b, x, y, z))
    return np.asarray(result)


def smoke(d, h, t):
    name = OUT / "pecanview-sizes-local.npz"
    rows = np.unique(t["r"])
    if name.exists():
        with np.load(name) as f:
            np.testing.assert_array_equal(f["rows"], rows)
            return f["q"], f["sensitivity"]
    q = np.zeros((len(d), 9, 10, 6), "f")
    sensitivity = np.zeros((len(d), 9, 10, 2), bool)
    data = clouds(d, rows)
    flash = np.load(OUT / "pastview-local.npz")["flash"]
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")
    for level, ix in d.groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{level}.json")
        geo = Angles(level, tree)
        tab = data[np.isin(data[:, 0], ix)]
        r, b = np.repeat(tab[:, :2], 10, axis=0).astype(int).T
        j = np.tile(np.arange(10), len(tab))
        cloud = np.repeat(tab[:, 2:], 10, axis=0)
        p = h[r, b - 9, j]
        eye = p[:, :3].copy()
        eye[:, 2] += 64 - 18 * p[:, 11]
        offset = cloud - eye
        dist = norm(offset)
        clearline = clear(geo.scene, eye, cloud)
        yaw, pitch = np.deg2rad(p[:, 3:5]).T
        ray = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        cos = (ray * offset).sum(1) / dist.clip(min=1)
        scoped = scope[r, b - 9, j, 2] > 0
        immersed = (norm(offset / [144, 144, 100]) <= 1) & clearline
        # Reject deeper centers hidden behind another active cloud.
        valid = (flash[r, b, j] <= 0) & (p[:, 5] > 0)
        inside = immersed & valid
        for col, rad in enumerate([0.75, 1.25]):
            use = valid & clearline & (norm(offset / [144, 144, 100]) <= rad)
            sensitivity[r[use], b[use], j[use], col] = True
        code = r * 90 + b * 10 + j
        crowded = np.bincount(code, immersed, minlength=len(d) * 90)[code] > 0
        blocked = crowded.copy()
        # Same snapshot and slot entries, contiguous after sorting.
        order = np.argsort(code, kind="stable")
        for n in range(1, int(np.bincount(code).max())):
            for delta in (n, -n):
                peer = np.roll(order, delta)
                use = order[code[order] == code[peer]]
                other = peer[code[order] == code[peer]]
                a = offset[use] / [144, 144, 100]
                c = offset[other] / [144, 144, 100]
                coef = ((a * c).sum(1) / (a * a).sum(1).clip(min=1e-8)).clip(0, 1)
                blocked[use] |= norm(a * coef[:, None] - c) <= 1
        ok = valid & clearline & ~blocked & (cos > np.where(scoped, 0.94, 0.8)) & (dist < 2000)
        indices = np.flatnonzero(ok)
        idx = indices[np.argsort(dist[ok], kind="stable")]
        choose = idx[np.unique(code[idx], return_index=True)[1]]
        q[r[inside], b[inside], j[inside], 0] = 1
        q[r[choose], b[choose], j[choose], 1] = 1
        q[r[choose], b[choose], j[choose], 2:5] = cloud[choose]
        q[r[choose], b[choose], j[choose], 5] = np.bincount(code[ok], minlength=len(d) * 90)[code[choose]]
        del geo
    assert not (q[..., 0] * q[..., 1]).any()
    np.savez_compressed(name, q=q, rows=rows, sensitivity=sensitivity)
    return q, sensitivity


def design(h, t, x, forms, q):
    r, j = t["r"], t["j"]
    n = len(r)
    mates = (j[:, None] // 5) * 5 + (j[:, None] + np.arange(1, 5)) % 5
    peer = t["i"]
    assert (peer >= 0).all()
    pulse = (t["bins"] + t["old_bins"]) > 0

    def approach(slot, off):
        seen = q[r, off, slot]
        inside = seen[:, 0] > 0
        visible = seen[:, 1] > 0
        cloud = seen[:, 2:5]
        p = h[r, off, slot]
        body = p[:, :3].copy()
        body[:, 2] += 64 - 18 * p[:, 11]
        delta = cloud - body
        dist = norm(delta)
        yaw, pitch = np.deg2rad(p[:, 3:5]).T
        ray = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        cosine = (ray * delta).sum(1) / dist.clip(min=1)
        near = np.exp(-dist / 600)
        toward = dist * np.sqrt((1 - cosine**2).clip(min=0)) < 144
        lateral = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros(n)], 1)
        side = (lateral * delta).sum(1)
        v = p[:, :3] - h[r, off - 1, slot, :3]
        speed = norm(v)
        change = dist - norm(delta - v)
        cross = (side * (lateral * v).sum(1)) > 0
        fixed = np.c_[
            inside,
            visible,
            seen[:, 5],
            visible * near,
            visible & toward,
            visible & (dist <= 450),
            visible * (cosine - 0.8) * 5,
        ]
        shift = np.c_[
            visible * change / 100,
            visible * (change > 35),
            visible * (change < -35),
            visible * speed / 125,
            visible * cross,
            visible * toward * change / 100,
            visible * near * change / 100,
            inside * speed / 125,
        ]
        return fixed, shift

    def history(slot, off):
        frame = q[r, :, slot][:, off - 6 :][:, :7]
        now = frame[:, -1]
        inside = frame[:, :, 0] > 0
        visible = frame[:, :, 1] > 0
        same = (norm(frame[:, :, 2:5] - now[:, None, 2:5]) < 40) & visible & visible[:, [-1]]
        active = visible | inside
        return np.c_[
            same.sum(1) / 7,
            same[:, 0],
            (same.sum(1) >= 4),
            visible[:, -1] & ~active[:, :-1].any(1),
            active[:, -2] & ~active[:, -1],
            active[:, :-1].any(1) & ~active[:, -1],
            inside[:, 0:-1].any(1),
            visible.sum(1) / 7,
            inside[:, -2] & ~inside[:, -1],
            ~inside[:, -2] & inside[:, -1],
        ]

    ally = q[r[:, None], -1, mates]
    ally_old = q[r[:, None], -3, mates]
    active = ally[:, :, :2].any(2)
    near = norm(h[r[:, None], -1, mates, :3] - h[r, -1, j, None, :3]) < 800
    group = np.c_[
        ally[:, :, 0].sum(1),
        ally[:, :, 1].sum(1),
        active.any(1),
        (active & near).sum(1),
        ally_old[:, :, 1].sum(1),
        ally_old[:, :, 0].sum(1),
    ]
    fixed, move = approach(j, -1)
    prior, earlier = approach(j, -3)
    friend, other = approach(peer, -1)
    screen = q[r, -1, j]
    shade = screen[:, 1] > 0
    same = (norm(ally[:, :, 2:5] - screen[:, None, 2:5]) < 40) & shade[:, None] & (ally[:, :, 1] > 0)
    velocity = h[r[:, None], -1, mates, :3] - h[r[:, None], -2, mates, :3]
    delta = screen[:, None, 2:5] - h[r[:, None], -1, mates, :3]
    toward = (norm(delta) - norm(delta - velocity)) / 100

    def shared(match):
        status = np.c_[
            match.sum(1), match.any(1), (match & near).sum(1), (match * toward).sum(1), (match * (toward > 0.35)).sum(1)
        ]
        return np.c_[status, status * move[:, 1, None]]

    contact = np.column_stack([fixed, move])
    obs = history(j, -1)
    c = contact[:, [0, 1, 3, 4, 6, 7, 8, 9]]
    role = np.c_[j < 5, t["seconds"] < 25, t["gap"] < 600, t["armed"], pulse]

    def context(f):
        return (f[:, [0, 1, 3, 4, 5], None] * role[:, None]).reshape(len(j), -1)

    block = dict(
        role=context(fixed),
        role_old=context(prior),
        ally=group,
        fixed=fixed,
        move=move,
        friend=np.c_[friend, other],
        old=np.c_[prior, earlier],
        duration=obs,
        stale=history(j, -3),
        mate=history(peer, -1),
        joint=shared(same),
        wrong=shared(np.roll(same, 1, 1)),
        pulse=c * pulse[:, None],
        delayed=c * (t["old_bins"] > 0)[:, None],
        recent=c * (t["bins"] > 0)[:, None],
        peerstep=c * (t["ally_bins"] > 0)[:, None],
    )
    t.update(
        pulse=pulse,
        smoke=shade | fixed[:, 0].astype(bool),
        cloud=shade,
        inside=fixed[:, 0] > 0,
        moving=move[:, 1] > 0,
        crossing=(move[:, 1] > 0) & (fixed[:, 4] > 0),
        loss=obs[:, 4] > 0,
        leave=obs[:, 8] > 0,
        shared=same.any(1),
        fresh=obs[:, 3] > 0,
        held=obs[:, 2] > 0,
        aim=fixed[:, 4] > 0,
        nearby=fixed[:, 5] > 0,
        closing=move[:, 0] * 100,
        report=active.any(1),
        duration_count=np.rint(obs[:, 0] * 7).astype(int),
    )
    base = x[:, forms["personal"]]
    idx = {}
    k = base.shape[1]
    for name, v in block.items():
        idx[name] = np.arange(k, k + v.shape[1])
        k += v.shape[1]
    personal = np.arange(base.shape[1])
    team = np.r_[personal, idx["ally"]]
    static = np.r_[team, idx["fixed"]]
    actual = np.r_[static, idx["move"]]
    sets = dict(
        personal=personal,
        team=team,
        static=static,
        actual=actual,
        friend=np.r_[team, idx["friend"]],
        old=np.r_[team, idx["old"]],
    )
    for name in ["duration", "stale", "mate", "joint", "wrong", "pulse", "delayed", "recent", "peerstep"]:
        sets[name] = np.r_[actual, idx[name]]
    sets.update(
        present=np.r_[team, idx["fixed"][:2]],
        inside=np.r_[team, idx["fixed"][0]],
        flag=np.r_[team, idx["fixed"][1]],
        single=np.r_[personal, idx["fixed"], idx["move"]],
        role=np.r_[actual, idx["role"]],
        role_old=np.r_[actual, idx["role_old"]],
    )
    matrix = np.c_[base, np.column_stack(list(block.values())) / 2]
    assert np.isfinite(matrix).all()
    return matrix, sets


def score(d, t, y, p, rows):
    r = t["r"]
    for scope, mask in dict(
        all=r >= 0,
        smoke=t["smoke"],
        pulse=t["pulse"],
        joint=t["smoke"] & t["pulse"],
        moving=t["moving"],
        first=t["history_only"],
    ).items():
        ci = bootstrap(d, r[mask])
        for k, (key, truth) in enumerate(y.items()):
            obs = truth[mask]
            err = {name: (v[mask, k] - obs) ** 2 for name, v in p.items()}
            for name, ref in [
                ("actual", "team"),
                ("actual", "friend"),
                ("actual", "old"),
                ("static", "team"),
                ("actual", "static"),
                ("team", "personal"),
                ("duration", "actual"),
                ("duration", "mate"),
                ("duration", "stale"),
                ("joint", "actual"),
                ("joint", "wrong"),
                ("pulse", "actual"),
                ("delayed", "recent"),
                ("recent", "peerstep"),
            ]:
                if scope != "all" and (
                    key not in ["harm", "lost", "early", "won"] or (key != "harm" and name != "actual")
                ):
                    continue
                if key not in ["harm", "incoming", "lost", "won", "early"] and name != "actual":
                    continue
                a, b = err[name], err[ref]
                rows.append(
                    dict(
                        test="score",
                        scope=scope,
                        task=key,
                        name=name,
                        ref=ref,
                        n=mask.sum(),
                        events=obs.sum(),
                        rate=obs.mean(),
                        estimate=p[name][mask, k].mean(),
                        brier=a.mean(),
                        base=b.mean(),
                        **ci(b - a),
                    )
                )


def details(d, t, u, y, p, rows):
    r, j = t["r"], t["j"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    side = seq * 2 + j // 5
    s = t["smoke"]
    pulse = t["pulse"]
    flags = dict(
        all=r >= 0,
        smoke=s,
        cloud=t["cloud"],
        inside=t["inside"],
        near=t["nearby"],
        far=t["cloud"] & ~t["nearby"],
        aim=t["aim"],
        closing=t["moving"],
        cross=t["crossing"],
        loss=t["loss"],
        leave=t["leave"],
        fresh=t["fresh"],
        held=t["held"],
        shared=t["shared"],
        alone=t["cloud"] & ~t["shared"],
        report=t["report"] & ~s,
        silent=s & ~pulse,
        joint=s & pulse,
        blind=t["inside"] & pulse,
        nearhear=t["nearby"] & pulse,
        farhear=t["cloud"] & ~t["nearby"] & pulse,
        step=pulse & ~s,
        open=(~pulse) & ~s,
        t_side=s & (j < 5),
        ct_side=s & (j >= 5),
    )
    for tag, mask in flags.items():
        ci = bootstrap(d, r[mask])
        for k, (key, a) in enumerate(y.items()):
            if key not in ["harm", "early", "won", "lost", "incoming", "outgoing"]:
                continue
            b = a[mask]
            forecast = p["team"][mask, k]
            alternative = p["actual"][mask, k]
            rows.append(
                dict(
                    test="context",
                    scope=tag,
                    task=key,
                    name="team",
                    n=len(b),
                    events=b.sum(),
                    rate=b.mean(),
                    estimate=forecast.mean(),
                    revised=alternative.mean(),
                    **ci(b - forecast),
                )
            )
    first = first_call(t, side, s, np.zeros(len(r)))
    earliest = first_call(t, seq, s, np.zeros(len(r)))
    maps = d["map"].to_numpy()[r]
    for scope, mask in dict(
        all=r >= 0,
        smoke=s,
        first=np.isin(np.arange(len(r)), first),
        earliest=np.isin(np.arange(len(r)), earliest),
        joint=s & pulse,
        inside=t["inside"],
        near=t["nearby"],
        far=t["cloud"] & ~t["nearby"],
        cloud=t["cloud"],
        t=s & (j < 5),
        ct=s & (j >= 5),
        low=s & (t["seconds"] < 25),
        later=s & (t["seconds"] >= 25),
        five=s & (np.bincount(r * 2 + j // 5)[r * 2 + j // 5] == 5),
    ).items():
        if mask.sum() < 10:
            continue
        ci = bootstrap(d, r[mask])
        for k, (key, a) in enumerate(y.items()):
            if key not in ["harm", "won", "lost"]:
                continue
            b = a[mask]
            risk = {name: (b - v[mask, k]) ** 2 for name, v in p.items()}
            for name, ref in [
                ("actual", "team"),
                ("actual", "personal"),
                ("actual", "present"),
                ("present", "team"),
                ("inside", "team"),
                ("flag", "team"),
                ("single", "personal"),
                ("single", "actual"),
                ("actual", "single"),
                ("role", "actual"),
                ("role", "role_old"),
            ]:
                if scope not in ["all", "smoke", "joint"] and (ref not in ["team", "personal"] or name != "actual"):
                    continue
                if name == "actual" and ref == "single":
                    continue
                diff = risk[ref] - risk[name]
                skip = np.array([diff[maps[mask] != value].mean() for value in np.unique(maps[mask])])
                rows.append(
                    dict(
                        test="sensitivity",
                        scope=scope,
                        task=key,
                        name=name,
                        ref=ref,
                        n=len(b),
                        events=b.sum(),
                        rate=b.mean(),
                        estimate=p[name][mask, k].mean(),
                        brier=risk[name].mean(),
                        base=risk[ref].mean(),
                        omit_min=skip.min(),
                        omit_max=skip.max(),
                        **ci(diff),
                    )
                )
    for scope, mask in flags.items():
        if scope not in ("all", "smoke", "joint", "inside", "near", "nearhear", "blind", "cloud"):
            continue
        for name in ["actual", "personal", "team", "single", "role"]:
            if scope not in ("all", "smoke", "joint") and name != "actual":
                continue
            for k, key in enumerate(["harm", "risk"]):
                prob = p[name][:, k]
                for cut in [0, 0.10, 0.15, 0.20, 0.25, 0.30]:
                    ix = first_call(t, seq, mask & (prob >= cut), prob)
                    if len(ix) < 12:
                        continue
                    a = y[key][ix]
                    success = ix[a]
                    lead = (np.minimum(u["lag"], u["outgoing"]) if key == "harm" else u["first"])[success]
                    rows.append(
                        dict(
                            test="call",
                            scope=scope,
                            task=key,
                            name=name,
                            n=len(ix),
                            events=a.sum(),
                            rate=a.mean(),
                            estimate=prob[ix].mean(),
                            cut=cut,
                            rounds=len(np.unique(seq[mask])),
                            available=len(np.unique(seq[mask & y[key]])),
                            false=(~a).sum(),
                            early=y["early"][ix].sum(),
                            lost=y["lost"][ix].sum(),
                            frag=y["frag"][ix].sum(),
                            won=y["won"][ix].mean(),
                            incoming=y["incoming"][ix].sum(),
                            outgoing=y["outgoing"][ix].sum(),
                            lead=np.median(lead) / 64 if len(lead) else np.nan,
                            second2=(lead >= 128).sum(),
                            first=np.median(u["allfirst"][success]) / 64 if len(lead) else np.nan,
                            **bootstrap(d, r[ix])(a - prob[ix]),
                        )
                    )
                    if key == "harm" and name == "actual" and scope == "joint" and cut == 0.20:
                        for ok in [a & (u["allfirst"][ix] >= 128), ~a & (u["allfirst"][ix] > 320), ~a & y["early"][ix]]:
                            if ok.any():
                                i = ix[ok][0]
                                print(
                                    "example",
                                    r[i],
                                    j[i],
                                    t["inside"][i],
                                    t["nearby"][i],
                                    t["closing"][i],
                                    t["bins"][i],
                                    t["old_bins"][i],
                                    prob[i],
                                    u["lag"][i],
                                    u["outgoing"][i],
                                    u["allfirst"][i],
                                    u["death"][i],
                                )


def alternative(h, t, x, sets, q, sizes):
    r, j = t["r"], t["j"]
    inside = t["inside"]
    me = q[r, :, j]
    known = me[:, :, 1] > 0
    row = np.arange(len(j))
    latest = 8 - known[:, ::-1].argmax(1)
    prior = known.any(1) & inside
    cloud = me[row, latest, 2:5]
    eye = h[r, -1, j, :3].copy()
    eye[:, 2] += 64 - h[r, -1, j, 11] * 18
    velocity = h[r, -1, j, :3] - h[r, -2, j, :3]
    speed = norm(velocity)
    prev = h[r, -2, j, :3] - h[r, -3, j, :3]

    def projection(v):
        delta = (cloud - eye) / [144, 144, 100]
        nextpos = delta - v / [144, 144, 100]
        distance = norm(delta)
        closing = distance - norm(nextpos)
        return np.c_[distance.clip(max=2), closing, closing < -0.1, norm(nextpos) > 1] * prior[:, None]

    active = me[:, :, 0] > 0
    elapsed = np.cumprod(active[:, ::-1], axis=1).sum(1)
    earlier = active[:, -2]
    core = sizes[r, -1, j, 0]
    outer = sizes[r, -1, j, 1]
    assert (core <= inside).all() and (inside <= outer).all()
    waiting = inside & (speed < 15)
    fast = inside & (speed > 70)
    entered = inside & ~earlier
    holding = inside & earlier
    allies = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    oldpulse = t["old_bins"] > 0
    pulse = t["bins"] > 0
    influence = q[r[:, None], -1, allies, 0]
    gaps = norm(h[r[:, None], -1, allies, :3] - h[r, -1, j, None, :3])

    def range_features(occupied):
        decay = occupied * np.exp(-gaps / 600)
        return np.c_[(occupied * (gaps < 600)).sum(1), decay.max(1), decay.sum(1)]

    zone = range_features(influence)
    t["adjacent"] = ~inside & (zone[:, 0] > 0)
    t["far_ally"] = ~inside & (zone[:, 0] == 0) & (influence.sum(1) > 0)
    linked = influence.sum(1)
    local = (norm(h[r[:, None], -1, allies, :3] - eye[:, None]) < 500).sum(1)
    lifted = np.c_[holding, entered, fast, waiting, prior, inside * (local > 0), inside * (linked > 0), elapsed / 5]
    f = np.c_[oldpulse, pulse, t["bins"], t["old_bins"], t["loud"]]
    fresh = np.c_[f * inside[:, None], t["pulse"][:, None] * lifted]
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        lookup = np.full((len(h), 10), -1)
        lookup[f["r"], f["j"]] = np.arange(len(f["r"]))
        idx = lookup[r, t["i"]]
        assert (idx >= 0).all()
        b = f["bits"][idx]
        t["ally_old_bins"] = b[:, 1].sum(1)
        np.testing.assert_array_equal(b[:, 0].sum(1), t["ally_bins"])
    peer = np.c_[t["ally_old_bins"] > 0, t["ally_bins"] > 0, t["ally_bins"], t["ally_old_bins"], t["loud"]]
    w = np.c_[peer * inside[:, None], ((t["ally_bins"] + t["ally_old_bins"]) > 0)[:, None] * lifted]
    t.update(
        core=core,
        outer=outer,
        waiting=waiting,
        fast=fast,
        entered=entered,
        holding=holding,
        solitary=inside & (local == 0),
        exiting=prior & (projection(velocity)[:, 3] > 0),
        known=prior,
        depth=elapsed,
        pace=speed,
        friend=inside & (linked > 0),
    )
    blocks = dict(
        zone=zone,
        wrongzone=range_features(np.roll(influence, 1, axis=1)),
        oldzone=range_features(q[r[:, None], -3, allies, 0]),
        core=core[:, None],
        outer=outer[:, None],
        ago=active[:, [-3]],
        lift=lifted,
        push=projection(velocity),
        back=projection(-velocity),
        prior=projection(prev),
        crosspulse=fresh,
        crosspeer=w,
    )
    idx = {}
    k = x.shape[1]
    for name, v in blocks.items():
        idx[name] = np.arange(k, k + v.shape[1])
        k += v.shape[1]
    for key in ["core", "outer", "ago"]:
        sets[key] = np.r_[sets["team"], idx[key]]
    sets["onlyzone"] = np.r_[sets["team"], idx["zone"]]
    for key in ["zone", "wrongzone", "oldzone"]:
        sets[key] = np.r_[sets["inside"], idx[key]]
    sets["lift"] = np.r_[sets["inside"], idx["lift"]]
    for key in ["push", "back", "prior", "crosspulse", "crosspeer"]:
        sets[key] = np.r_[sets["lift"], idx[key]]
    return np.c_[x, np.column_stack(list(blocks.values())) / 2]


def immersion(d, t, u, y, p, rows):
    r = t["r"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    inside = t["inside"]
    same = inside & t["pulse"]
    lag = np.minimum(u["lag"], u["outgoing"])
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()
    events = np.load(OUT / "popfire-local.npz")["events"]
    has = np.isin(demo[r], demo[events[events[:, 5] == 3, 0]])
    for tag, mask in dict(
        adjacent=t["adjacent"],
        far_ally=t["far_ally"],
        area=t["adjacent"] | inside,
        all=r >= 0,
        inside=inside,
        hear=same,
        core=t["core"],
        outer=t["outer"],
        without=~t["pulse"] & inside,
        messages=inside & has,
        leaving=t["exiting"],
        together=t["friend"],
        known=t["known"],
        fast=t["fast"],
        still=t["waiting"],
        entered=t["entered"],
        holding=t["holding"],
        alone=t["solitary"],
        side_t=inside & (t["j"] < 5),
        side_ct=inside & (t["j"] >= 5),
        holding_hear=t["holding"] & t["pulse"],
        entered_hear=t["entered"] & t["pulse"],
    ).items():
        if mask.sum() < 12:
            continue
        ci = bootstrap(d, r[mask])
        for k, (key, a) in enumerate(y.items()):
            if key not in ["harm", "lost", "won", "risk"]:
                continue
            truth = a[mask]
            risk = {name: (value[mask, k] - truth) ** 2 for name, value in p.items()}
            for name, ref in [
                ("zone", "inside"),
                ("zone", "wrongzone"),
                ("zone", "oldzone"),
                ("zone", "onlyzone"),
                ("onlyzone", "team"),
                ("inside", "team"),
                ("core", "team"),
                ("outer", "team"),
                ("inside", "ago"),
                ("lift", "inside"),
                ("push", "lift"),
                ("push", "back"),
                ("push", "prior"),
                ("crosspulse", "lift"),
                ("crosspulse", "crosspeer"),
            ]:
                if tag in ["adjacent", "far_ally", "area"]:
                    if name not in ["zone", "onlyzone"]:
                        continue
                elif tag not in ["all", "inside", "hear"] and (ref != "team" or name not in [tag, "inside"]):
                    continue
                if key != "harm" and name not in ["inside", "core", "outer", "lift", "zone"]:
                    continue
                rows.append(
                    dict(
                        test="depth",
                        scope=tag,
                        task=key,
                        name=name,
                        ref=ref,
                        n=len(truth),
                        events=truth.sum(),
                        rate=truth.mean(),
                        estimate=p[name][mask, k].mean(),
                        revised=p[ref][mask, k].mean(),
                        brier=risk[name].mean(),
                        base=risk[ref].mean(),
                        **ci(risk[ref] - risk[name]),
                    )
                )
        if tag == "all":
            continue
        score = p["inside"][:, 0]
        for cut in [0, 0.15, 0.20, 0.25]:
            ix = first_call(t, seq, mask & (score >= cut), score)
            if len(ix) < 15:
                continue
            a = y["harm"][ix]
            hit = ix[a]
            rows.append(
                dict(
                    test="first",
                    scope=tag,
                    task="harm",
                    name="inside",
                    n=len(ix),
                    events=a.sum(),
                    rate=a.mean(),
                    estimate=score[ix].mean(),
                    cut=cut,
                    rounds=len(np.unique(seq[mask])),
                    available=len(np.unique(seq[mask & y["harm"]])),
                    lost=y["lost"][ix].sum(),
                    frag=y["frag"][ix].sum(),
                    won=y["won"][ix].mean(),
                    incoming=y["incoming"][ix].sum(),
                    outgoing=y["outgoing"][ix].sum(),
                    false=(~a).sum(),
                    early=y["early"][ix].sum(),
                    second2=(lag[hit] >= 128).sum(),
                    first=np.median(u["allfirst"][hit]) / 64 if a.any() else np.nan,
                    lead=np.median(lag[hit]) / 64 if a.any() else np.nan,
                    **bootstrap(d, r[ix])(a - score[ix]),
                )
            )
            if tag == "hear" and cut == 0.2:
                for pick in [
                    a & y["incoming"][ix] & (u["allfirst"][ix] >= 128),
                    a & y["outgoing"][ix],
                    ~a & (u["allfirst"][ix] > 320),
                    y["early"][ix],
                ]:
                    if not pick.any():
                        continue
                    k = ix[pick][0]
                    print(
                        "inside",
                        r[k],
                        t["j"][k],
                        t["core"][k],
                        t["pace"][k],
                        t["depth"][k],
                        t["old_bins"][k],
                        t["bins"][k],
                        score[k],
                        u["allfirst"][k],
                        u["fire"][k],
                        u["lag"][k],
                        u["outgoing"][k],
                        u["death"][k],
                        y["won"][k],
                    )


def pairs(d, h, t, y, p, rows):
    r, j = t["r"], t["j"]
    side = r * 2 + j // 5
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 2 + j // 5
    index = np.full((len(d), 10), -1)
    index[r, j] = np.arange(len(r))
    k = np.flatnonzero(t["inside"])
    ally = j[k, None] // 5 * 5 + np.arange(5)
    a = index[r[k, None], ally]
    x, b = np.where((a >= 0) & ~t["inside"][a])
    first = k[x]
    second = a[x, b]
    assert (side[first] == side[second]).all()
    coord = h[r, -1, j, :3]
    gap = norm(coord[first] - coord[second])
    motion = abs(t["pace"][first] - t["pace"][second])
    pulse = t["pulse"][first] == t["pulse"][second]
    gear = abs(h[r[first], -1, j[first], 7] - h[r[second], -1, j[second], 7])
    close = (gap <= 600) & pulse & (motion <= 40) & (gear <= 1500)
    for tag, test in dict(
        all=gap >= 0,
        near=gap <= 600,
        same=pulse,
        matched=close,
        silent=close & ~t["pulse"][first],
        step=close & t["pulse"][first],
    ).items():
        if test.sum() < 10:
            continue
        distance = gap / 600 + motion / 80 + gear / 3000
        ids = np.flatnonzero(test)
        order = ids[np.lexsort((j[second[ids]], j[first[ids]], distance[ids], r[first[ids]]))]
        keep = order[np.unique(seq[first[order]], return_index=True)[1]]
        i = first[keep]
        a = second[keep]
        if len(i) < 10:
            continue
        ci = bootstrap(d, r[i])
        for col, (task, truth) in enumerate(y.items()):
            if task not in ["harm", "risk", "lost", "incoming", "outgoing", "early"]:
                continue
            diff = truth[i].astype(float) - truth[a]
            for name in ["raw", "team", "inside", "zone"]:
                shift = p[name][i, col] - p[name][a, col] if name != "raw" else np.zeros(len(i))
                rows.append(
                    dict(
                        test="matched",
                        scope=tag,
                        name=name,
                        task=task,
                        n=len(i),
                        events=truth[i].sum(),
                        rate=truth[i].mean(),
                        outside=truth[a].mean(),
                        estimate=shift.mean(),
                        spacing=gap[keep].mean(),
                        **ci(diff - shift),
                    )
                )
    chosen = first_call(t, seq, t["inside"], np.zeros(len(r)))
    for tag, ids in dict(
        first=chosen,
        core=chosen[t["core"][chosen]],
        without=chosen[~t["pulse"][chosen]],
        pulse=chosen[t["pulse"][chosen]],
    ).items():
        ci = bootstrap(d, r[ids])
        for col, (task, truth) in enumerate(y.items()):
            if task not in ["harm", "risk", "lost", "won"]:
                continue
            for ref in ["team", "personal", "ago"]:
                a = p["inside"][ids, col]
                b = p[ref][ids, col]
                e = truth[ids]
                delta = (e - b) ** 2 - (e - a) ** 2
                rows.append(
                    dict(
                        test="entry",
                        scope=tag,
                        task=task,
                        name="inside",
                        ref=ref,
                        n=len(e),
                        events=e.sum(),
                        rate=e.mean(),
                        estimate=a.mean(),
                        base=((e - b) ** 2).mean(),
                        brier=((e - a) ** 2).mean(),
                        **ci(delta),
                    )
                )


def main():
    d, h = development()[:2]
    t, u, x, f, y = build(d, h)
    r = t["r"]
    q, sizes = smoke(d, h, t)
    x, sets = design(h, t, x, f, q)
    x = alternative(h, t, x, sets, q, sizes)
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    first = first_call(t, seq, r >= 0, np.zeros(len(r)))
    t["history_only"] = np.isin(np.arange(len(r)), first)
    y.update(
        early=u["allfirst"] < 64,
        contact=np.minimum(u["lag"], u["outgoing"]) <= 320,
        surprise=(u["lag"] < u["fire"]) & (u["lag"] <= 320) & (u["allfirst"] >= 64),
    )
    target = np.column_stack(list(y.values()))
    pred = fit(d, r, x, target, sets)
    rows = []
    score(d, t, y, pred, rows)
    details(d, t, u, y, pred, rows)
    immersion(d, t, u, y, pred, rows)
    pairs(d, h, t, y, pred, rows)
    pd.DataFrame(rows).to_csv(OUT / "pecanview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
