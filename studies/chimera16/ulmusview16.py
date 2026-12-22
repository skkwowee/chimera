"""Ulmus. Plausible lateral moves after an injured ally's sight report.

Fixed primary. At injury +16 ticks, compare lateral vs fixed for late_link
on all Tupelo helper opportunities. Require no own shot, no opposing gun
HP exchange or own death before forecast +64 and gun HP between the helper
and reported opponent during +64..176 or round end. Earlier activity
scores zero. Neither future events nor hidden positions enter forecasts.

At the +16 decision all Yarn helpers are alive, silent from -31,
and have no opposing gun HP contact in +1..16. At impact the injured
player saw a possible opponent closest to their crosshair according to
Zephyr field, wall, flash, scope and smoke estimates. Assume that player
can immediately share this report. The helper had no such estimated
view of this opponent at 0, 8, 16. The victim may now be dead. Hiding
other actors' locations does not verify perception or intent.

Initial reuses Tupelo Forward with motion, sight history, shared friendly
state and potential step / gun proxies. Fix horizontal movement from
the last eight ticks. Fixed tests static access at 0,32,64,96 ticks
from decision to the impact report. Lateral checks +/-48,128,240 units
transverse to the line from helper to report. At the four time steps,
permit offsets up to 48,128,240,240 respectively. Depth instead uses
radial movement. Reverse negates helper motion and Prior uses the
previous increment. These are possible positions only. Three static
rays at different heights along the straight path cannot test actual
traversability, body radius or projectile behavior.

Context adds descriptive changes in the opponent's position when the
victim had visual contact on successive samples. Actual/Flipped compare
observed preimpact motion direction with its opposite. Go/Mirror use
changes since impact and Refreshed uses last observed location.
New interacts lateral access and delayed opening with anonymous
Wakeview cues in +1..16. Step and Gun isolate one channel. Previous and
Stale_gun use -15..0. Swapped and Wrong_gun cycle among living teammates,
falling back to self. Line_gun replaces any lateral access with access
to the stationary report. Approximate range is 1100 units for steps
and 2000 for gunfire. Remove bins with friendly emissions in range.
These proxies miss masked and unrecorded sounds.

Feed uses changes in public roster counts. Mark interacts those with
geometry. Friends adds visible support, HP change, readiness, flash,
and friendly discharge counts to Context. Public combines them and
adds an indicator for no enemy death since impact or at least one
current friendly sighting of the reported contact. Stable requires no
enemy death since impact. First and Unique in public tests use earliest
clock per round and per injury, choosing nearest to victim at impact.

Link means opposing gun HP exchanged with reported rival. Safe requires
helper dealing HP to that rival before gun harm or death and remaining
alive. Loss is Link and death. Lost is any helper death. Open is the
helper firing before gun damage or death. Event is a discharge by the
helper or any opposing firearm HP exchange involving the helper. Late
means Open after a clean second. Other late tasks require Clean plus
their event. Late_alive adds survival to Late_event. Deal requires helper
giving any opposing gun HP before harm, Hurt takes gun HP. Acquire uses
estimated sight in samples +24..64 after injury. Won is round victory.
All other horizons end 192 ticks after injury or earlier round end.
Early endings count as failures if no event occurred.

Development ridge fits exclude held teams, event and map. Soft multiplies
Clean by event probability fitted on training rows with Clean. Joint
factors this into Clean, then Event given Clean, then the task conditional
on both. No held outcome selects forecasts. Positive gain in Fit, Public,
Slice and Chain is lower Brier. Intervals bootstrap series with fixed
forecasts. Windows overlap. Secondary results exploratory.

Call selects first threshold per round and highest probability at ties.
Gain is observed minus predicted and lag median hit delay in seconds.
Second counts hits at least 64 ticks ahead. Early counts Clean failures.
Contact and deal count Late_link and Late_deal. Risk means death rate.

Attribution probes involve retrospective diagnostic slices only. Active
and alive require that reported opponent fired since impact or survives
to decision respectively. Actual and Still show these retrospective
rates. Screen requires no recent helper view, both static rays blocked
and at least one lateral possibility. Public here adds no enemy deaths.
First in these rows chooses earliest per category, maximizing Context
link on ties. Gun/none split by potential gun cue. Gain subtracts Context
forecast from outcome. Estimate uses Gun. Lag and second always refer
to link times here. These differences do not identify causal benefits.

"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit
from cedarview16 import closest
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from tupeloview16 import inputs, select
from zephyrview16 import eye, unit


def norm(x):
    return np.linalg.norm(x, axis=-1)


def visible(t, z):
    # Match observed contact across visible frames only. No lookup
    # of the enemy at times when the reporter lacks estimated sight.
    e, j = t["e"], t["j"]
    with np.load(OUT / "zephyrview-rays-local.npz") as f:
        ep = f["ep"]
        v = f["visible"]
    idx = ep.searchsorted(e)
    np.testing.assert_array_equal(ep[idx], e)
    slot, report, _ = closest(t["pose"][:, 2], v[2, idx, j], j)
    np.testing.assert_array_equal(report, t["report"])
    seen = t["shared"][np.arange(len(j)), j]
    earlier = seen[:, 1]
    # Preimpact shift when victim had sight at -8 and 0.
    move = np.zeros((len(j), 3))
    k = np.flatnonzero(earlier)
    move[k] = report[k, :3] - z["x"][e[k], 3, slot[k], :3]
    move[:, 2] = 0
    # Victim report update when contact persists or is regained.
    last = 4 - seen[:, ::-1].argmax(1)
    np.testing.assert_array_equal(v[last, idx, j, slot], np.ones(len(j), bool))
    current = z["x"][e, 5 + last - 2, slot]
    return move, earlier, current, last


def inspect(d, t, z):
    n = len(t["e"])
    row = np.arange(n)
    i, j = t["i"], t["j"]
    player = t["pose"][row, :, i]
    now = eye(player[:, 4])
    mark = eye(t["report"])
    run = now - eye(player[:, 3])
    lag = eye(player[:, 3]) - eye(player[:, 2])
    run[:, 2] = 0
    lag[:, 2] = 0
    toward = mark - now
    toward[:, 2] = 0
    toward = unit(toward)
    lateral = np.c_[-toward[:, 1], toward[:, 0], np.zeros(n)]
    recent, known, updated, last = visible(t, z)
    course = (lateral * recent).sum(1)
    update = (lateral * (eye(updated) - mark)).sum(1)
    # Directional controls reuse the same report and effort.
    shift = np.array([-48, 48, -128, 128, -240, 240])
    ends = np.concatenate(
        [
            mark[:, None],
            mark[:, None] + lateral[:, None] * shift[None, :, None],
            mark[:, None] + toward[:, None] * shift[None, :, None],
            eye(updated)[:, None],
        ],
        axis=1,
    )
    origin = np.stack(
        [
            now,
            now + run * 4,
            now + run * 8,
            now + run * 12,
            now - run * 4,
            now - run * 8,
            now - run * 12,
            now + lag * 4,
            now + lag * 8,
            now + lag * 12,
        ],
        1,
    )

    # Both bodies must have traversable linear probes at three heights.
    def walk(scene, start, points):
        a = start[:, None] + np.zeros_like(points)
        valid = np.ones(points.shape[:2], bool)
        for depth in [0, 24, 44]:
            delta = np.array([0, 0, depth])
            active = valid & (norm(points - a) > 1)
            valid[active] = clear(scene, a[active] - delta, points[active] - delta)
        return valid

    free = np.zeros(origin.shape[:2], bool)
    paths = np.zeros(ends.shape[:2], bool)
    view = np.zeros((n, origin.shape[1], ends.shape[1]), bool)
    for name, ix in d.iloc[t["r"]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / f"tris/de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        free[ix] = walk(scene, now[ix], origin[ix])
        paths[ix] = walk(scene, mark[ix], ends[ix])
        paths[ix, -1] = True
        # Every tested ray is a hypothetical static map segment.
        ii, m, k = np.where(free[ix, :, None] & paths[ix, None, :])
        use = ix[ii]
        source = origin[use, m]
        dest = ends[use, k]
        view[use, m, k] = clear(scene, source, dest)
        del mesh, scene, tri
    # Coarse visibility forecast, not a hitbox or firearm simulation.
    eligible = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 1, 1]], bool)

    def grid(line, key):
        use = [0, 1 + key * 3, 2 + key * 3, 3 + key * 3]
        sub = view[:, use, line].reshape(n, 4, 3, 2)
        return sub & eligible[None, :, :, None]

    left = grid(slice(1, 7), 0)
    right = grid(slice(7, 13), 0)
    back = grid(slice(1, 7), 1)
    stale = grid(slice(1, 7), 2)

    def offer(a):
        ever = a.any((2, 3))
        return np.c_[ever, a.mean((2, 3)), a.any((1, 2)), a.any((1, 2, 3)), ~ever[:, :2].any(1) & ever[:, 2:].any(1)]

    def point(k):
        access = view[:, :4, k]
        return np.c_[access, access.any(1), ~access[:, :2].any(1) & access[:, 2:].any(1)]

    def chosen(x):
        gate = np.array([-1, 1]) * x[:, None] > 2
        a = left & gate[:, None, None, :]
        return np.c_[a.any((2, 3)), a.mean((2, 3)), a.any((1, 2, 3))]

    ahead = left.any((2, 3))
    center = view[:, :4, 0]
    t.update(
        free=free[:, 2],
        axis=course,
        arc=ahead.any(1),
        line=center.any(1),
        emerging=~ahead[:, :2].any(1) & ahead[:, 2:].any(1),
        soon=ahead[:, :2].any(1),
        seen_prior=known,
        updated=last > 2,
        track=abs(course) > 2,
        reachable=paths[:, 1:7].any(1),
    )
    # Anonymous pulse timing and interaction with approaching the area.
    known_self = t["sound"][row, i]
    ally = t["pose"][:, -1]
    living = (ally[:, :, 5] > 0) & (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != i[:, None])
    ids = (i[:, None] + np.arange(1, 6)) % 5 + (i[:, None] // 5) * 5
    peer = ids[row, living[row[:, None], ids].argmax(1)]
    peer = np.where(living.any(1), peer, i)

    def timed(v):
        return np.c_[v.sum(2), v.any(2), v.any(2) * t["arc"][:, None], v.any(2) * t["emerging"][:, None]]

    fast = eye(updated) - mark
    movement = norm(fast)

    def shock(q):
        return np.c_[q.any(2) * t["arc"][:, None], q.any(2) * t["emerging"][:, None]]

    def action(v, location):
        return np.c_[v * location, v * t["emerging"]]

    gun = known_self[:, 1, 4:6].any(1)
    return dict(
        stale_gun=shock(known_self[:, 1:2, 2:4]),
        wrong_gun=shock(t["sound"][row, peer, 1:2, 4:6]),
        early_gun=shock(known_self[:, 1:2, 4:5]),
        late_gun=shock(known_self[:, 1:2, 5:6]),
        close_gun=action(gun, t["gap"] < 1100),
        line_gun=action(gun, t["line"]),
        new=shock(known_self[:, :, 4:6]),
        previous=shock(known_self[:, :, 2:4]),
        swapped=shock(t["sound"][row, peer, :, 4:6]),
        step=shock(known_self[:, 0:1, 4:6]),
        gun=shock(known_self[:, 1:, 4:6]),
        fixed=np.c_[
            point(0),
            free[:, 1:4],
            norm(run) / 32,
            norm(lag) / 32,
            player[:, 2, 14] > 0,
            (player[:, 2, 14] > 0) & (player[:, 4, 14] <= 0),
        ],
        lateral=offer(left),
        depth=offer(right),
        reverse=offer(back),
        prior=offer(stale),
        raw=np.c_[known, norm(recent) / 32, abs(course) / 32, last - 2, movement / 64, abs(update) / 64],
        actual=chosen(course),
        flipped=chosen(-course),
        refreshed=point(-1),
        go=chosen(update),
        mirror=chosen(-update),
        now=timed(known_self[:, :, 4:6]),
        old=timed(known_self[:, :, 2:4]),
        peer=timed(t["sound"][row, peer, :, 4:6]),
    )


def roster(t):
    # Public counts only. No rival identity or unseen coordinates.
    now = t["pose"][:, 4]
    at = t["pose"][:, 2]
    friends = np.arange(10) // 5 == t["j"][:, None] // 5
    enemy = ~friends
    previous = at[:, :, 5] > 0
    current = now[:, :, 5] > 0
    assert not (current & ~previous).any()
    dropped = previous & ~current
    fallen = (dropped & enemy).sum(1)
    ally = (dropped & friends).sum(1)
    still = friends & current
    row = np.arange(len(at))
    i = t["i"]
    shots = t["shots"][:, :, 4:].sum(2) > 0
    observed = t["shared"][:, :, 4] & still
    contact = observed.any(1)
    hurt = ((now[:, :, 5] < at[:, :, 5]) & friends).sum(1)
    clear = (fallen == 0) | contact
    t.update(roster=fallen == 0, guaranteed=clear, watch=contact)

    def terms(a):
        return np.c_[
            a,
            a * t["arc"],
            a * t["line"],
            a * t["soon"],
            a * t["projected"],
            a * np.exp(-t["gap"] / 600),
            a * (t["aim"] < 15),
        ]

    prep = t["pose"][:, 2, :, 14] > 0
    flash = now[:, :, 14] > 0
    kit = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & ~flash
    info = np.c_[
        fallen,
        ally,
        hurt,
        fallen >= 2,
        ally >= 2,
        (previous & enemy).sum(1),
        (still & shots).sum(1),
        (still & shots & observed).sum(1),
        (still & observed & kit).sum(1),
        (still & prep).sum(1),
        (still & flash).sum(1),
        prep[row, i],
        flash[row, i],
    ]
    return dict(
        feed=np.c_[fallen, ally, fallen >= 2, ally >= 2, (previous & enemy).sum(1)],
        mark=np.c_[terms(fallen > 0), terms(ally > 0)],
        friends=np.c_[hurt, info[:, 5:], terms(contact)],
        public=np.c_[info, terms(fallen > 0), terms(ally > 0), terms(contact), terms(clear)],
        alive=terms(clear & t["gun"]),
        prior_alive=terms(clear & t["old_gun"]),
    )


def design(d, z, t):
    x, forms = inputs(d, t)
    blocks = inspect(d, t, z)
    blocks.update(roster(t))
    keys = {}
    start = x.shape[1]
    for k, a in blocks.items():
        keys[k] = np.arange(start, start + a.shape[1])
        start += a.shape[1]
    specs = {"initial": forms["forward"], "fixed": np.r_[forms["forward"], keys["fixed"]]}
    for key in ["lateral", "depth", "reverse", "prior"]:
        specs[key] = np.r_[specs["fixed"], keys[key]]
    specs["context"] = np.r_[specs["lateral"], keys["raw"]]
    for key in [
        "actual",
        "flipped",
        "refreshed",
        "go",
        "mirror",
        "now",
        "old",
        "peer",
        "new",
        "previous",
        "swapped",
        "step",
        "gun",
        "stale_gun",
        "wrong_gun",
        "early_gun",
        "late_gun",
        "close_gun",
        "line_gun",
    ]:
        specs[key] = np.r_[specs["context"], keys[key]]
    specs["feed"] = np.r_[specs["context"], keys["feed"]]
    specs["mark"] = np.r_[specs["feed"], keys["mark"]]
    specs["friends"] = np.r_[specs["context"], keys["friends"]]
    specs["public"] = np.r_[specs["context"], keys["public"]]
    for key in ["gun", "stale_gun", "wrong_gun", "step"]:
        specs["public_" + key] = np.r_[specs["public"], keys[key]]
    for key in ["alive", "prior_alive"]:
        specs[key] = np.r_[specs["public"], keys[key]]
    return np.c_[x, np.column_stack(list(blocks.values())).astype(float) / 2], specs


def targets(t, y):
    clean = y["clean"]
    alive = ~y["lost"]
    safe = y["named"] & alive
    t["first"] = np.minimum.reduce([t["fire"], t["lag"], t["outgoing"]])
    event = t["first"] < 999
    return dict(
        event=event,
        late_event=clean & event,
        late_alive=clean & event & alive,
        early=~clean,
        late_link=y["late_link"],
        late_safe=clean & safe,
        late=y["late"],
        late_deal=y["late_deal"],
        late_hurt=clean & (t["lag"] < 999),
        acquire=y["acquire"],
        link=y["link"],
        safe=safe,
        loss=y["link"] & ~alive,
        open=y["open"],
        won=y["won"],
        lost=y["lost"],
        clean=clean,
        late_lost=clean & ~alive,
    )


def evaluate(d, t, y, p, out):
    r = t["r"]
    ci = bootstrap(d, r)
    for key, v in y.items():
        err = {m: (q[key] - v) ** 2 for m, q in p.items()}
        for name, ref in [
            ("lateral", "fixed"),
            ("lateral", "depth"),
            ("lateral", "reverse"),
            ("lateral", "prior"),
            ("fixed", "initial"),
            ("actual", "context"),
            ("actual", "flipped"),
            ("go", "mirror"),
            ("refreshed", "context"),
            ("gun", "stale_gun"),
            ("gun", "wrong_gun"),
            ("gun", "close_gun"),
            ("gun", "line_gun"),
            ("early_gun", "late_gun"),
            ("new", "context"),
            ("step", "context"),
            ("gun", "context"),
            ("new", "swapped"),
            ("new", "previous"),
            ("now", "old"),
            ("now", "peer"),
        ]:
            out.append(
                dict(
                    test="fit",
                    task=key,
                    name=name,
                    ref=ref,
                    n=len(r),
                    events=v.sum(),
                    brier=err[name].mean(),
                    base=err[ref].mean(),
                    **ci(err[ref] - err[name]),
                )
            )


def chained(d, t, y, p, x, forms, out):
    from cedarviewlink16 import conditional

    labels = ["late_link", "late_safe", "late", "late_deal", "late_hurt", "late_event", "late_alive"]
    r = t["r"]
    clean = y["clean"]
    act = y["event"]
    assert all(not (y[k] & ~act).any() for k in labels)
    mat = np.column_stack([y[k] for k in labels])
    models = ["fixed", "lateral", "reverse", "prior", "new", "swapped", "previous", "actual", "public"]
    q = conditional(d, r, x, forms, mat, clean, models)
    h = conditional(d, r, x, forms, mat, clean & act, models)
    ci = bootstrap(d, r)
    for code in ["soft", "joint"]:
        for key in models:
            value = p[key]["clean"][:, None] * q[key]
            if code == "joint":
                value = value[:, labels.index("late_event"), None] * h[key]
                value[:, labels.index("late_event")] = p[key]["clean"] * q[key][:, labels.index("late_event")]
            name = code + "_" + key
            p[name] = dict(zip(labels, value.T, strict=True))
    for task in labels:
        err = {k: (v[task] - y[task]) ** 2 for k, v in p.items()}
        for name, ref in [
            ("soft_lateral", "lateral"),
            ("soft_lateral", "soft_fixed"),
            ("soft_lateral", "soft_reverse"),
            ("soft_lateral", "soft_prior"),
            ("soft_new", "soft_lateral"),
            ("soft_new", "soft_swapped"),
            ("soft_actual", "soft_lateral"),
            ("joint_lateral", "soft_lateral"),
            ("joint_lateral", "joint_fixed"),
            ("joint_public", "joint_lateral"),
            ("soft_public", "soft_lateral"),
            ("soft_public", "public"),
            ("joint_public", "public"),
            ("joint_lateral", "lateral"),
            ("joint_new", "joint_lateral"),
        ]:
            if task == "late_event" and name.startswith("joint_"):
                continue
            out.append(
                dict(
                    test="chain",
                    task=task,
                    name=name,
                    ref=ref,
                    n=len(r),
                    events=y[task].sum(),
                    brier=err[name].mean(),
                    base=err[ref].mean(),
                    **ci(err[ref] - err[name]),
                )
            )


def calls(d, t, y, p, out):
    r = t["r"]
    for task, field, levels in [
        ("late_link", "linked", [0.10, 0.15, 0.20]),
        ("late_event", "first", [0.25, 0.35, 0.45, 0.55]),
        ("late_alive", "first", [0.20, 0.30, 0.40]),
        ("late_hurt", "lag", [0.15, 0.20]),
        ("late", "fire", [0.20, 0.25]),
        ("late_safe", "named", [0.08, 0.15]),
        ("acquire", "viewtime", [0.25, 0.35]),
        ("link", "linked", [0.3, 0.4]),
    ]:
        methods = (
            ["fixed", "lateral", "soft_lateral", "joint_lateral", "soft_public", "joint_public"]
            if task.startswith("late")
            else ["fixed", "lateral", "new", "public_gun"]
        )
        for model in methods:
            if model.startswith("joint_") and task == "late_event":
                continue
            score = p[model][task]
            for level in levels:
                choices = np.flatnonzero(score >= level)
                o = choices[np.lexsort((t["i"][choices], -score[choices], t["clock"][choices]))]
                k = o[np.unique(r[o], return_index=True)[1]]
                if len(k) < 20:
                    continue
                success = k[y[task][k]]
                dt = t[field][success]
                if task.startswith("late"):
                    assert (dt >= 64).all()
                out.append(
                    dict(
                        test="call",
                        name=model,
                        task=task,
                        cut=level,
                        n=len(k),
                        events=len(success),
                        false=len(k) - len(success),
                        possible=np.unique(r[y[task]]).size,
                        rounds=np.unique(r).size,
                        rate=len(success) / len(k),
                        estimate=score[k].mean(),
                        lag=np.median(dt) / 64 if len(dt) else np.nan,
                        second=(dt >= 64).sum(),
                        early=(~y["clean"][k]).sum(),
                        won=y["won"][k].mean(),
                        risk=y["lost"][k].mean(),
                        deal=y["late_deal"][k].sum(),
                        contact=y["late_link"][k].sum(),
                        **bootstrap(d, r[k])(y[task][k] - score[k]),
                    )
                )
                if model == "soft_lateral" and task == "late_event" and level == 0.35:
                    for mask in [y["late_link"] & y["late_alive"], y["early"], ~y["event"]]:
                        sub = k[mask[k]]
                        if len(sub):
                            b = sub[score[sub].argmax()]
                            print(
                                "review",
                                r[b],
                                t["e"][b],
                                t["i"][b],
                                t["clock"][b],
                                score[b],
                                t["first"][b],
                                t["linked"][b],
                                t["death"][b],
                                y["won"][b],
                            )


def attribution(d, t, y, p, out):
    # Retrospective only. Identify which reported contacts actually
    # discharged at +1..16 and whether already dead when forecasting.
    with np.load(OUT / "zephyrview-rays-local.npz") as f:
        ix = f["ep"].searchsorted(t["e"])
        shown = f["visible"][2, ix, t["j"]]
    slot, report, _ = closest(t["pose"][:, 2], shown, t["j"])
    np.testing.assert_array_equal(report, t["report"])
    row = np.arange(len(slot))
    active = t["shots"][row, slot, 4:6].sum(1) > 0
    alive = t["pose"][row, 4, slot, 5] > 0
    visible = t["updated"]
    pulse = t["gun"]
    r = t["r"]
    close = t["gap"] < 1400
    blind = t["wall"] & t["blind"]
    path = blind & t["arc"]
    fixed = blind & t["line"]
    assert alive[t["guaranteed"]].all()
    groups = dict(
        public=path & t["roster"],
        certain=path & t["guaranteed"],
        active=active,
        silent=~active,
        alive=alive,
        missing=~alive,
        closer=close,
        reported=visible,
        lapsed=~visible,
        screen=path,
        blocked=blind & ~t["arc"],
        path_open=fixed,
        toward=path & t["emerging"],
        early=path & t["soon"],
        narrow=path & close & alive,
        post=path & close & alive & ~visible,
        shooting=path & alive & active,
        quiet=path & alive & ~active,
    )
    for name, m in groups.items():
        if m.sum() < 20:
            continue
        ci = bootstrap(d, r[m])
        for task in ["acquire", "link", "lost", "late_event", "late_link"]:
            a = y[task][m]
            base = (a - p["context"][task][m]) ** 2
            current = (a - p["gun"][task][m]) ** 2
            out.append(
                dict(
                    test="slice",
                    name="gun",
                    ref="context",
                    scope=name,
                    task=task,
                    n=len(a),
                    events=a.sum(),
                    brier=current.mean(),
                    base=base.mean(),
                    **ci(base - current),
                )
            )
        if name not in [
            "screen",
            "narrow",
            "post",
            "shooting",
            "quiet",
            "path_open",
            "toward",
            "early",
            "public",
            "certain",
        ]:
            continue
        for flag, s in [("gun", m & pulse), ("none", m & ~pulse)]:
            if s.sum() < 20:
                continue
            first = np.flatnonzero(s)
            order = first[np.lexsort((t["i"][first], -p["context"]["link"][first], t["clock"][first]))]
            keep = order[np.unique(r[order], return_index=True)[1]]
            for section, k in [("group", first), ("first", keep)]:
                if len(k) < 15:
                    continue
                wait = t["linked"][k]
                for task in ["acquire", "link", "lost", "won", "safe", "late_event", "late_link"]:
                    good = y[task][k]
                    out.append(
                        dict(
                            test=section,
                            scope=name,
                            task=task,
                            name=flag,
                            n=len(k),
                            events=good.sum(),
                            rate=good.mean(),
                            estimate=p["gun"][task][k].mean(),
                            actual=active[k].mean(),
                            still=alive[k].mean(),
                            lag=np.median(wait[wait < 999]) / 64 if (wait < 999).any() else np.nan,
                            second=((wait >= 64) & (wait < 999)).sum(),
                            **bootstrap(d, r[k])(good - p["context"][task][k]),
                        )
                    )


def check(d, t, y, p, out):
    r = t["r"]
    wall = t["wall"] & t["blind"] & t["arc"]
    order = np.lexsort((t["i"], t["spacing"], t["clock"]))
    first = order[np.unique(r[order], return_index=True)[1]]
    unique = order[np.unique(t["e"][order], return_index=True)[1]]
    gates = {
        "first": np.isin(np.arange(len(r)), first),
        "unique": np.isin(np.arange(len(r)), unique),
        "all": r >= 0,
        "stable": t["roster"],
        "gone": ~t["roster"],
        "certain": t["guaranteed"],
        "uncertain": ~t["guaranteed"],
        "relevant": wall & t["roster"],
        "path": wall,
        "blind": wall & t["roster"] & ~t["watch"],
        "recent": t["roster"] & t["step"],
        "flash": t["pose"][np.arange(len(r)), 2, t["i"], 14] > 0,
    }
    for gate, m in gates.items():
        if m.sum() < 30:
            continue
        ci = bootstrap(d, r[m])
        for task in ["link", "acquire", "late_link", "late_event", "safe", "won", "lost"]:
            a = y[task][m]
            err = {k: (v[task][m] - a) ** 2 for k, v in p.items() if task in v}
            for name, ref in [
                ("feed", "context"),
                ("mark", "feed"),
                ("public", "mark"),
                ("public", "friends"),
                ("public", "fixed"),
                ("public", "context"),
                ("public_gun", "public"),
                ("public_gun", "public_stale_gun"),
                ("public_gun", "public_wrong_gun"),
                ("public_step", "public"),
                ("alive", "prior_alive"),
            ]:
                if gate not in ["all", "first", "unique", "stable", "path", "relevant"] and name not in ["public_gun"]:
                    continue
                if gate not in ["all", "first", "unique"] and task not in ["link", "acquire", "lost", "late_event"]:
                    continue
                out.append(
                    dict(
                        test="public",
                        scope=gate,
                        task=task,
                        name=name,
                        ref=ref,
                        n=len(a),
                        events=a.sum(),
                        base=err[ref].mean(),
                        brier=err[name].mean(),
                        **ci(err[ref] - err[name]),
                    )
                )


def run():
    d = development()[0]
    z = read()
    t, y = select(d, z)
    matrix, sets = design(d, z, t)
    labels = targets(t, y)
    result = fit(d, t["r"], matrix, np.column_stack(list(labels.values())), sets)
    scores = {k: dict(zip(labels, a.T, strict=True)) for k, a in result.items()}
    out = []
    evaluate(d, t, labels, scores, out)
    check(d, t, labels, scores, out)
    chained(d, t, labels, scores, matrix, sets, out)
    calls(d, t, labels, scores, out)
    attribution(d, t, labels, scores, out)
    pd.DataFrame(out).to_csv(OUT / "ulmusview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
