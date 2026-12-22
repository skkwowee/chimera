"""Pectolite. Who acquires an unshared lane after a wound?

Development only, both sides. Read 16 ticks after a fresh gun injury.
Use Wollastonite forward cases with an estimated opposing screen for the
wounded player and none for any living teammate. Every other living
teammate is a candidate, no future survival required. The selected rival
is the contact closest to the wounded player's horizontal aim. It need
not be the attacker. The only directional contact feature is an anonymous
five-degree bearing. Actual matching is reserved for spectator labels.

Estimate helper screens every eight ticks until tick 64 after injury.
Line means the selected rival appears at any such sample. Fast is by
tick 32. Ended means no line and helper death, rival death or round end
by the deadline. Shot is a helper discharge. Ordered requires the first
post-read shot strictly after first measured line. Hit is helper gun
damage to the selected rival and timely requires this before the injured
player falls. Sequence requires Ordered and the first hit on or after
that shot. Trade requires this helper gun-killing the selected rival
after it gun-kills the wounded player. Survival is the wounded player's
to the deadline or earlier round end. Wins are per helper with repeated
team outcomes. Plus and minus are signed yaw changes over five degrees in
the next 16 ticks, neither if the pose is unavailable. These are
associations, with no evidence of actual perception or communication.

Motion controls equipment, friendly activity and screens, public counts,
spacing, motion and gaze relative to nine candidate points along the
wounded player's bearing. Geometry uses current and velocity-projected
helper access to these points with static and smoke checks. Extrapolate
16 ticks from the preceding eight, cap at 64 units and reject blocked
motion. Static keeps only current ray access. Reverse flips that
displacement. New_open means at least one initially blocked range
becomes accessible. Only_new also requires no open range initially. No opponent range, state or
identity enters the models. These projections are approximate.
Scorodite renders anonymous step and gun estimates through the reading
using 1100 and 2000 unit limits, suppressing bins with another friendly
source. Sum bearings per eight-tick bin and round to 30 degrees relative
to current yaw. Sound occlusion and actual audibility are unknown.
Pulse adds occupancy for all four bins through reading. Audio adds
directions for the latest occupied bin per channel in the two bins
strictly since the injury, keeping the same occupancy controls. Compare
gun and step separately, the preceding two bins through injury, a
90-degree rotated bearing, and the nearest other helper's reports
(fallback to the wounded player). Controls retain the actual geometry.

Primary test is Audio versus Pulse for Line. Strict excludes tournament,
both teams and map. Teams permits map. Maps excludes only map. Positive
gain means Brier reduction. Paired 5000 series resamples with forecasts
fixed. First keeps all helpers on the first eligible wound per round.
Quiet excludes helper gunfire and injury in the latest 32 ticks and
any camera contact at injury or eight ticks later. Choice ranks one
helper per wound. Calls choose one earliest reading per round with
highest score then lowest slot on ties. Lead in seconds on hits.
Examples use absolute ticks and one-based slots. Secondary comparisons
exploratory. This is offline analysis with overlapping cases.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bustamiteview16 import (
    OUT,
    assemble,
    body,
    bootstrap,
    camera,
    direction,
    first,
    fit,
    folds,
    initial,
    link,
    load,
    norm,
    rays,
    read,
    reports,
    window,
    wrap,
)
from refugeline16 import eye
from scoroditeview16 import listen
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from wollastoniteview16 import RANGES

FILE = OUT / "pectoliteview.csv"
HORIZONS = np.arange(8, 49, 8)


def frames(d, z, b, t, ix, u, j):
    """Use only focal-to-rival rays for future labels."""
    r = t["r"][ix]
    tick = t["now"][ix]
    poses = b["x"][t["ix"][ix, None], np.searchsorted(b["off"], 16 + HORIZONS)]
    future = poses.reshape(-1, 10, 15)
    meta = d.iloc[np.repeat(r, len(HORIZONS))].reset_index(drop=True)
    meta["seconds"] = ((tick[:, None] + HORIZONS - z["start"][r, None]) / 64).ravel()
    bank = clouds(meta)
    target = t["subject"][ix][u]
    valid = future[:, :, 5] > 0
    shown = np.zeros((len(future), 10, 10), bool)
    a = np.arange(len(j))
    moment = u[:, None] * len(HORIZONS) + np.arange(len(HORIZONS))
    for name, sub in d.iloc[r[u]].groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        good = valid[moment[sub], j[sub, None]] & valid[moment[sub], target[sub, None]]
        l, k = np.where(good)
        row = moment[sub[l], k]
        mate = j[sub[l]]
        rival = target[sub[l]]
        p = eye(future[row, mate])
        q = body(future[row, rival])
        ok = clear(scene, p, q) | clear(scene, p, eye(future[row, rival]))
        shown[row, mate, rival] = ok & ~obscured(bank, row, p, q)
        del mesh, scene, tri
    view = camera(future, shown)[moment, j[:, None], target[:, None]]
    known = t["later_screen"][ix[u], j, target]
    np.testing.assert_array_equal(view[:, 1], known)
    onset = np.where(view, HORIZONS[None, :], 999).min(1)
    return onset, future[moment[a, 1], j]


def outcomes(d, z, t, ix, u, j, actor, line, post):
    rid = ix[u]
    r, i, now, who = [t[k][rid] for k in ("r", "i", "now", "subject")]
    row, e = window(z["raw"], r, now - 32, 80)
    _, tick, s, v, g, kind, hp = e.T
    dt = tick - now[row]
    eligible = (s == j[row]) & (g == 1)
    contact = eligible & (v == who[row])
    fired = eligible & (kind == 2)
    injury = (g == 1) & (kind == 0) & (hp > 0) & (s >= 0) & (v == j[row]) & (s // 5 != j[row] // 5)

    def onset(flag):
        out = np.full(len(r), 999)
        flag = flag & (dt > 0)
        np.minimum.at(out, row[flag], dt[flag])
        return out

    def count(flag):
        return np.bincount(row[flag], minlength=len(r))

    hit = onset(contact & (kind == 0) & (hp > 0))
    kill = onset(contact & (kind == 1))
    shot = onset(fired)
    fall = z["fall"][r, i] - now
    loss = z["fall"][r, j] - now
    gone = z["fall"][r, who] - now
    ordered = (shot <= 48) & (shot > line)
    acquired = line <= 48
    ended = (~acquired) & (np.minimum.reduce([loss, gone, z["end"][r] - now]) <= 48)
    turn = wrap(post[:, 3] - actor[:, 3])
    measured = post[:, 5] > 0
    truth = dict(
        line=acquired,
        fast=line <= 16,
        ended=ended,
        shot=shot <= 48,
        ordered=ordered,
        hit=hit <= 48,
        sequence=ordered & (hit <= 48) & (hit >= shot),
        timely=(hit <= 48) & (hit < fall),
        trade=(kill <= 48) & (kill > fall) & (z["by"][r, i] == who),
        survive=fall > 48,
        win=d.win.to_numpy()[r] != i // 5,
        plus=measured & (turn > 5),
        minus=measured & (turn < -5),
    )
    past = dt <= 0
    recent = past & (dt > -16)
    activity = np.c_[count(fired & past), count(fired & recent), count(injury & past), count(injury & recent)]
    return (
        truth,
        activity,
        dict(
            r=r,
            i=i,
            j=j,
            now=now,
            shot=shot,
            hit=hit,
            line=line,
            fall=fall,
            loss=loss,
            gone=gone,
            turn=turn,
            measured=measured,
            u=u,
        ),
    )


def geometry(d, z, k, head, actor, middle, points):
    """Only friendly movements, current smoke and hypothetical target rays."""
    meta = d.iloc[k["r"]].reset_index(drop=True)
    meta["seconds"] = (k["now"] - z["start"][k["r"]]) / 64
    bank = clouds(meta)
    start = eye(actor)
    chest = body(actor)
    velocity = 2 * (actor[:, :3] - middle[:, :3])
    velocity[:, 2] = 0
    velocity *= np.minimum(1, 64 / norm(velocity).clip(min=1))[:, None]
    visible = np.zeros((len(head), 3, len(RANGES)), bool)
    valid = np.zeros((len(head), len(RANGES)), bool)
    for name, u in meta.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)

        def access(p, scene=scene, u=u):
            a = np.repeat(p, len(RANGES), axis=0)
            v = points[u].reshape(-1, 3)
            good = clear(scene, a, v) & ~obscured(bank, np.repeat(u, len(RANGES)), a, v)
            return good.reshape(len(u), len(RANGES))

        valid[u] = access(head[u])
        for pos, sign in enumerate((0, 1, -1)):
            shift = velocity[u] * sign
            if sign:
                allowed = clear(scene, start[u], start[u] + shift) & clear(scene, chest[u], chest[u] + shift)
                shift[~allowed] = 0
            visible[u, pos] = access(start[u] + shift) & valid[u]
        del mesh, scene, tri
    return valid, visible


def agreement(a, b):
    return np.exp(6 * (np.cos(np.deg2rad(a - b)) - 1))


def bearing(x):
    return np.rad2deg(np.arctan2(x[..., 1], x[..., 0]))


def prepare(rows):
    d, z = load()
    b = read()
    t, _, x, _ = assemble(d, z, link(z, b), 16, rows)
    _, old, mid, cur, _, prior, middle, view = rays(d, b, z, t, initial(b))
    i = t["i"]
    w = np.arange(len(i))
    roster = np.arange(10)[None, :]
    allies = (roster // 5 == i[:, None] // 5) & (roster != i[:, None]) & (cur[:, :, 5] > 0)
    selected = view[w, i].any(1) & ~(allies & view.any(2)).any(1)
    ix = np.flatnonzero(selected)
    u, j = np.where(allies[ix])
    rid = ix[u]
    origin = i[rid]
    old_sight = prior[rid, j].any(1)
    mid_sight = middle[rid, j].any(1)
    actor = cur[rid, j]
    prev = mid[rid, j]
    earlier = old[rid, j]
    victim = cur[rid, origin]
    line, post = frames(d, z, b, t, ix, u, j)
    y, activity, k = outcomes(d, z, t, ix, u, j, actor, line, post)
    anchor, az, el = reports(cur[ix], view[ix], roster == i[ix, None])
    head = anchor[u, origin]
    points = head[:, None] + direction(az[u, origin], el[u, origin])[:, None] * RANGES[None, :, None]
    valid, visible = geometry(d, z, k, head, actor, prev, points)
    diff = points - eye(actor)[:, None]
    distance = norm(diff)
    axis = diff / distance.clip(min=1)[:, :, None]
    lane = bearing(axis)
    yaw = actor[:, 3]
    yaw0 = earlier[:, 3]
    gaze = direction(yaw, -actor[:, 4])
    focus = np.exp(8 * ((axis * gaze[:, None]).sum(2) - 1))
    # Signed features allow a distinct comparison for turn direction.
    speed = actor[:, :2] - prev[:, :2]
    last = prev[:, :2] - earlier[:, :2]
    travel = bearing(speed)
    pace = norm(speed)
    toward = (speed[:, None] * axis[:, :, :2]).sum(2)
    gap = norm(head - eye(actor))
    lane_delta = wrap(lane - yaw[:, None])
    aim = abs(lane_delta).argmin(1)
    side = np.sin(np.deg2rad(lane_delta[np.arange(len(aim)), aim]))
    baseline = np.c_[
        x["both"][rid],
        victim[:, 5],
        view[rid, origin].sum(1),
        actor[:, 5:12],
        actor[:, 14] > 0,
        activity,
        old_sight,
        mid_sight,
        gap.clip(max=2500),
        np.exp(-gap / 500),
        pace,
        norm(last),
        norm(speed - last),
        wrap(yaw - prev[:, 3]),
        wrap(prev[:, 3] - yaw0),
        abs(wrap(yaw - yaw0)),
        side,
        focus.max(1),
        distance.min(1).clip(max=2000),
        toward.max(1),
        toward.min(1),
        agreement(lane, prev[:, 3, None]).max(1),
        agreement(lane, travel[:, None]).max(1) * (pace > 1),
    ]
    static = visible[:, 0]

    def augment(pos):
        access = visible[:, pos]
        opened = access & ~static
        return np.c_[
            baseline,
            valid.sum(1),
            static.sum(1),
            access.sum(1),
            opened.sum(1),
            (static * focus).max(1),
            (access * focus).max(1),
            (opened * focus).max(1),
            (valid * focus).max(1),
            access.any(1),
            opened.any(1),
        ]

    movement = augment(1)
    valid_pair = valid & (distance >= 64)
    feasible = visible[:, 1] & valid_pair
    # Keep the sound renderer independent of the selected contact and labels.
    vectors = listen(b, z["raw"], t["ix"][ix], 16)
    on = norm(vectors) > 1.0e-5
    ears = 5 * (i[ix, None] // 5) + np.arange(5)[None, :]
    orientation = cur[ix[:, None], ears, 3, None, None]
    theta = orientation + 30 * np.rint(wrap(bearing(vectors) - orientation) / 30)
    assert on.shape == theta.shape
    ear = j % 5
    alternate = allies[rid] & (roster != j[:, None])
    near = norm(cur[rid, :, :3] - actor[:, None, :3])
    peer = np.where(alternate.any(1), np.where(alternate, near, np.inf).argmin(1), origin) % 5
    assert (peer != ear).all()
    active = on[u, ear]
    occ = active.reshape(len(u), 8)
    pulse = np.c_[movement, occ]
    angle = theta[u, ear]
    displaced = angle + np.random.default_rng(16).choice([-90.0, 90.0], size=(len(u), 1, 1))

    def sectors(events, angles, ch, at):
        included = events[:, ch, at : at + 2]
        azimuth = angles[:, ch, at : at + 2]
        choose = included.argmax(1)
        active = included.any(1)
        a = azimuth[np.arange(len(choose)), choose]
        support = agreement(lane, a[:, None])
        align = agreement(yaw, a)
        return (
            active[:, None]
            * np.c_[
                align,
                np.sin(np.deg2rad(a - yaw)),
                agreement(prev[:, 3], a),
                agreement(travel, a) * (pace > 1),
                (support * valid_pair).max(1),
                (support * feasible).max(1),
                (support * feasible * focus).max(1),
            ]
        )

    def both(events, angles, start=0):
        return np.c_[pulse, sectors(events, angles, 0, start), sectors(events, angles, 1, start)]

    forms = dict(
        move=baseline,
        static=np.c_[baseline, valid.sum(1), static.sum(1), (static * focus).max(1), (valid * focus).max(1)],
        geometry=movement,
        reverse=augment(2),
        pulse=pulse,
        gun=np.c_[pulse, sectors(active, angle, 1, 0)],
        step=np.c_[pulse, sectors(active, angle, 0, 0)],
        audio=both(active, angle),
        stale=both(active, angle, 2),
        rotate=both(active, displaced),
        wrong=both(on[u, peer], theta[u, peer]),
    )
    assert all(np.isfinite(a).all() for a in forms.values())
    gun = active[:, 1, :2].any(1)
    step = active[:, 0, :2].any(1)
    quiet = ~old_sight & ~mid_sight & ~activity.any(1)
    listen_here = gun | step
    first_wound = first(t["r"][ix], t["now"][ix], np.zeros(len(ix)), np.ones(len(ix), bool))
    masks = dict(
        all=u >= 0,
        first=np.isin(u, first_wound),
        quiet=quiet,
        report=listen_here,
        quiet_report=quiet & listen_here,
        gun=gun,
        step=step,
        silent=~listen_here,
        both=gun & step,
        open=feasible.any(1),
        new_open=(feasible & ~static).any(1),
        only_new=feasible.any(1) & ~(valid_pair & static).any(1),
        static_open=(valid_pair & static).any(1),
        reverse_only=(valid_pair & visible[:, 2] & ~static).any(1) & ~(feasible & ~static).any(1),
        new_gun=(feasible & ~static).any(1) & gun,
        new_step=(feasible & ~static).any(1) & step,
        new_silent=(feasible & ~static).any(1) & ~listen_here,
        blocked=~feasible.any(1),
        choice=alternate.any(1),
        close=gap < 750,
        source=t["source"][rid] == t["subject"][rid],
        ct=j >= 5,
        t=j < 5,
        prior=old_sight | mid_sight,
    )
    k.update(gap=gap, gun=gun, step=step, near=feasible.any(1), quiet=quiet)
    print(
        "unshared",
        len(ix),
        "helpers",
        len(u),
        "lines",
        y["line"].sum(),
        "gun",
        gun.sum(),
        "step",
        step.sum(),
        flush=True,
    )
    return d, k, forms, y, masks


def score(rows, d, k, y, m, p, split):
    r = k["r"]
    labels = list(y)
    truth = np.column_stack(list(y.values()))
    tests = [
        ("audio", "pulse"),
        ("audio", "geometry"),
        ("gun", "pulse"),
        ("step", "pulse"),
        ("audio", "gun"),
        ("audio", "stale"),
        ("audio", "rotate"),
        ("audio", "wrong"),
        ("pulse", "geometry"),
        ("geometry", "move"),
        ("geometry", "reverse"),
        ("geometry", "static"),
    ]
    for scope in (
        "all",
        "first",
        "quiet",
        "quiet_report",
        "new_open",
        "gun",
        "step",
        "report",
        "open",
        "blocked",
        "close",
        "source",
        "ct",
        "t",
    ):
        if split != "strict" and scope != "all":
            continue
        mask = m[scope]
        ci = bootstrap(d, r[mask])
        for model, ref in tests:
            if model not in p or ref not in p:
                continue
            if scope != "all" and (model, ref) not in (("audio", "pulse"), ("geometry", "move"), ("pulse", "geometry")):
                continue
            for j, key in enumerate(labels + ["turn"]):
                if key in ("plus", "minus"):
                    continue
                if scope != "all" and key not in ("line", "ordered", "hit", "turn", "win"):
                    continue
                if key != "line" and model in ("gun", "step") and key not in ("ordered", "turn", "hit"):
                    continue
                cols = slice(j, j + 1) if key != "turn" else slice(-2, None)
                val = truth[mask, cols]
                pred = p[model][mask, cols]
                old = p[ref][mask, cols]
                loss = ((pred - val) ** 2).mean(1)
                base = ((old - val) ** 2).mean(1)
                rows.append(
                    dict(
                        kind="score",
                        scope=scope,
                        split=split,
                        target=key,
                        model=model,
                        ref=ref,
                        score=loss.mean(),
                        base=base.mean(),
                        n=mask.sum(),
                        rounds=len(np.unique(r[mask])),
                        pred=pred.mean(),
                        observed=val.mean(),
                        **ci(base - loss),
                    )
                )


def alerts(rows, d, k, y, m, p):
    r = k["r"]
    u = k["u"]
    for scope, mask in m.items():
        rows.append(
            dict(
                kind="groups",
                scope=scope,
                n=mask.sum(),
                wounds=len(np.unique(u[mask])),
                rounds=len(np.unique(r[mask])),
                **{key: v[mask].sum() for key, v in y.items()},
            )
        )

    # One choice per wound, including all false positives where nobody arrives.
    def choose(q):
        order = np.lexsort((k["j"], -q, u))
        return order[np.unique(u[order], return_index=True)[1]]

    picks = {name: choose(x[:, 0]) for name, x in p.items()}
    picks["nearest"] = choose(-k["gap"])
    for scope in ("all", "choice", "first"):
        subset = m[scope][picks["audio"]]
        if scope == "choice":
            subset = np.bincount(u) > 1
        lead = picks["audio"][subset]
        ci = bootstrap(d, r[lead])
        for name, chosen in picks.items():
            if name == "audio":
                continue
            other = chosen[subset]
            for target in ("line", "ordered", "hit"):
                a = y[target][lead].astype(float)
                b = y[target][other].astype(float)
                rows.append(
                    dict(
                        kind="choice",
                        scope=scope,
                        model="audio",
                        ref=name,
                        target=target,
                        n=len(lead),
                        observed=a.mean(),
                        base=b.mean(),
                        hits=a.sum(),
                        switched=(lead != other).sum(),
                        **ci(a - b),
                    )
                )
    for name in ("move", "geometry", "pulse", "audio"):
        q = p[name][:, 0]
        for cut in (0.05, 0.10, 0.15, 0.20):
            ix = first(r, k["now"], q, q >= cut)
            if not len(ix):
                continue
            hits = ix[y["line"][ix]]
            rows.append(
                dict(
                    kind="call",
                    target="line",
                    model=name,
                    cut=cut,
                    n=len(ix),
                    rounds=len(np.unique(r)),
                    pred=q[ix].mean(),
                    observed=len(hits) / len(ix),
                    hits=len(hits),
                    miss=len(ix) - len(hits),
                    ordered=y["ordered"][ix].sum(),
                    hit=y["hit"][ix].sum(),
                    sequence=y["sequence"][ix].sum(),
                    trade=y["trade"][ix].sum(),
                    lead=np.median(k["line"][hits]) / 64 if len(hits) else np.nan,
                )
            )
            if name not in ("audio", "geometry") or cut != 0.15:
                continue
            for label, ok in dict(hit=y["sequence"], miss=~y["line"]).items():
                sub = ix[ok[ix] & m["quiet_report"][ix]]
                if not len(sub):
                    continue
                ref = "pulse" if name == "audio" else "static"
                j = sub[(q[sub] - p[ref][sub, 0]).argmax()]
                game = d.iloc[r[j]]
                print(
                    "example",
                    name,
                    label,
                    game.pair,
                    game["map"],
                    game["round"],
                    k["now"][j],
                    "CT" if k["i"][j] >= 5 else "T",
                    k["i"][j] % 5 + 1,
                    k["j"][j] % 5 + 1,
                    round(float(q[j]), 4),
                    {key: int(k[key][j]) for key in ("gun", "step", "line", "shot", "hit", "near")},
                    {key: int(y[key][j]) for key in ("ordered", "timely", "trade", "survive", "win")},
                    flush=True,
                )


def main():
    rows = []
    d, k, forms, y, m = prepare(rows)
    group, plan = folds(d, k["r"])
    truth = np.column_stack(list(y.values())).astype(float)
    for split, cv in plan.items():
        forms_now = {
            name: x
            for name, x in forms.items()
            if split == "strict" or name in ("move", "geometry", "pulse", "audio", "gun", "step", "static")
        }
        p = fit(forms_now, truth, group, cv)
        print(split, {key: round(float(np.mean((v[:, 0] - truth[:, 0]) ** 2)), 6) for key, v in p.items()}, flush=True)
        score(rows, d, k, y, m, p, split)
        if split == "strict":
            alerts(rows, d, k, y, m, p)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
