"""Bustamite. Does a persistent contact leave time to break the line?

Read Schefferite's development cohort 16 ticks after each fresh wound.
Require a living wounded player, teammate, rival and an active round at
reading. Later deaths and early round endings count as competing events.
Current and previous camera flags are anonymous, so continuity need not
mean the same enemy. Control friendly movement and fire, repeat injury,
public casualties and kills through reading before testing contact flags.
Time zero is the initial wound. Compare screen snapshots at 0, 8 and 16.

If a rival is estimated on screen at 16, choose the nearest horizontal
angle. Use only a five-degree report of its direction to the chest for
projection. Cast static rays at hypothetical distances to estimate how
much of this sector could be covered after 16 more ticks. Extrapolate the
wounded player's last eight ticks of horizontal displacement at constant
speed, capped at 64 units. Reject shifts blocked at eye or chest. Compare
reversing the motion and extending the preceding eight ticks. These are
ray tests, not navigation, perception or a character physics simulation.
No hidden enemy positions or actual source identity enter forecasts.

At +32, distinguish physical cover from losing a camera contact. Cover
requires the selected rival and player still alive, a clear reverse line
at reading and the reverse line blocked at 32. Reverse line uses head or
chest ray with smoke but no camera or flash requirement. Turned means
loss of screen while that reverse line is still clear. Competition includes
either death or round end. Freeze holds the rival's eye fixed at 16 and
tests actual wounded-player displacement through 32 on static geometry.
At +16 split an initial sight of a still-live wound source into held,
static obstruction, smoke and loss of screen with a clear reverse line.
For an obstructed pair check each player's displacement separately by
freezing the other endpoint at injury. A sufficient displacement does
not establish who caused a break. These are spectator diagnostics.
Later survival masks are scoring-only sensitivity analyses. Rival
motion, smoke, role changes and sampling error can separate these
labels. The geometric checks are spectator diagnostics only.

Early and late are teammate damage to the original attacker through +64,
strictly before and after the wounded player's death, respectively. Joint
is a hit with survival to +64 or round end. Same-tick hits are unordered.
Survival and win forecasts use the full cohort. Cover forecasts are
refit on current contact cases, with no future filtering during training.
Positive gain is reference minus new Brier. Exclude tournament, both teams
and map for Strict. Teams permits map. Maps excludes map only. Paired
series resampling, 5000 draws and fixed forecasts. Calls keep one earliest
qualifying reading per round with highest score on ties. Lead is seconds
to death on hits. Examples use absolute ticks and one-based slots.
Overlapping clocks, exploratory tests and observational associations.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from refugeline16 import eye
from schefferiteview16 import (
    OUT,
    assemble,
    bootstrap,
    camera,
    direction,
    events,
    first,
    folds,
    geometry,
    initial,
    link,
    load,
    logits,
    norm,
    read,
    reports,
    scale,
    window,
    wrap,
)
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

FILE = OUT / "bustamiteview.csv"


def body(x):
    v = x[..., :3].copy()
    v[..., 2] += 45 - 14 * x[..., 11]
    return v


def decomposition(scene, initial_source, current_source, start, finish):
    """Retrospective separation of static ray breaks, excluding smoke."""
    p = eye(initial_source)
    q = eye(current_source)

    def visible(origin, target):
        return clear(scene, origin, eye(target)) | clear(scene, origin, body(target))

    initial = visible(p, start)
    final = visible(q, finish)
    victim = ~visible(p, finish)
    rival = ~visible(q, start)
    return np.c_[initial, final, victim, rival]


def rays(d, b, z, t, cache):
    """One mesh load per map for all current, historical and label rays."""
    r, ix, tick, i = [t[k] for k in ("r", "ix", "tick", "i")]
    n = len(r)
    w = np.arange(n)
    times = np.array([-16, 0, 8, 16, 32])
    slots = np.searchsorted(b["off"], times)
    np.testing.assert_array_equal(b["off"][slots], times)
    x = b["x"][ix[:, None], slots]
    past, old, mid, cur, nxt = [x[:, k] for k in range(5)]
    key = r * 10**7 + tick
    pos = np.searchsorted(cache[0], key)
    np.testing.assert_array_equal(cache[0][pos], key)
    prior = camera(old, cache[1][pos])
    frames = x[:, 2:].reshape(-1, 10, 15)
    meta = d.iloc[np.repeat(r, 3)].reset_index(drop=True)
    meta["seconds"] = ((tick[:, None] + times[None, 2:] - z["start"][r, None]) / 64).ravel()
    live = frames[:, :, 5] > 0
    valid = (
        live[:, :, None] & live[:, None, :] & (np.arange(10)[None, :, None] // 5 != np.arange(10)[None, None, :] // 5)
    )
    face = eye(frames)
    chest = body(frames)
    bank = clouds(meta)
    line = np.zeros_like(valid)
    view = np.zeros_like(valid)
    selected = np.full(n, -1)
    checks = np.zeros((n, 3, 4))
    frozen = np.zeros(n, bool)
    old_open = np.zeros(n, bool)
    breaks = np.zeros((n, 4), bool)
    for name, idx in d.iloc[r].groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        sub = (3 * idx[:, None] + np.arange(3)).ravel()
        a, s, v = np.where(valid[sub])
        loc = sub[a]
        p = face[loc, s]
        q = chest[loc, v]
        ok = clear(scene, p, q) | clear(scene, p, face[loc, v])
        line[loc, s, v] = ok & ~obscured(bank, loc, p, q)
        view[sub] = camera(frames[sub], line[sub])
        now = view[3 * idx + 1]
        u = idx[now[np.arange(len(idx)), i[idx]].any(1)]
        if len(u):
            report = view[3 * u + 1]
            allowed = i[u, None] == np.arange(10)[None, :]
            anchor, az, el = reports(cur[u], report, allowed)
            local = np.arange(len(u))
            ray = direction(az, el)[local, i[u]]
            checks[u] = cast(scene, cur[w[u], i[u]], mid[w[u], i[u]], old[w[u], i[u]], ray)
            # Actual opponent selection below is restricted to outcome labels.
            eye_now = anchor[local, i[u]]
            dx = body(cur[u]) - eye_now[:, None]
            delta = abs(wrap(np.rad2deg(np.arctan2(dx[:, :, 1], dx[:, :, 0])) - cur[u, i[u], 3, None]))
            target = np.where(report[local, i[u]], delta, np.inf).argmin(1)
            selected[u] = target
            origin = eye(cur[u, target])
            own = cur[u, i[u]]
            old_open[u] = clear(scene, origin, eye(own)) | clear(scene, origin, body(own))
            later = nxt[u, i[u]]
            closed = ~(clear(scene, origin, eye(later)) | clear(scene, origin, body(later)))
            frozen[u] = old_open[u] & closed & (later[:, 5] > 0)
        src = t["source"][idx]
        breaks[idx] = decomposition(scene, old[idx, src], cur[idx, src], old[idx, i[idx]], cur[idx, i[idx]])
        del mesh, scene, tri
    mid_screen, screen, later_screen = [view[k::3] for k in range(3)]
    t.update(
        breaks=breaks,
        frozen=frozen,
        old_open=old_open,
        checks=checks,
        subject=selected,
        line=line[1::3],
        later_line=line[2::3],
        later_screen=later_screen,
    )
    np.testing.assert_array_equal(screen[w, i].any(1), selected >= 0)
    return past, old, mid, cur, nxt, prior, mid_screen, screen


def cast(scene, now, mid, old, bearing):
    """Physical protection probes, without enemy range or precise pose."""
    start = eye(now)
    lower = body(now)
    ranges = np.array([128, 192, 256, 384, 512, 768, 1024, 1536, 2048], dtype="f")
    center = start[:, None] + bearing[:, None] * ranges[None, :, None]
    # Approximate origin for a reverse ray from each plausible chest distance.
    source = center.copy()
    source[:, :, 2] += 19

    def outside(p, q):
        return clear(scene, p.reshape(-1, 3), q.reshape(-1, 3)).reshape(p.shape[:-1])

    def tile(v):
        return np.broadcast_to(v[:, None], source.shape)

    ok = outside(tile(start), center) & (outside(source, tile(start)) | outside(source, tile(lower)))
    recent = 2 * (now[:, :3] - mid[:, :3])
    stale = 2 * (mid[:, :3] - old[:, :3])
    output = []
    for shift in (recent, -recent, stale):
        shift = shift.copy()
        shift[:, 2] = 0
        shift *= np.minimum(1, 64 / norm(shift).clip(min=1))[:, None]
        moving = norm(shift) >= 1
        room = moving & clear(scene, start, start + shift) & clear(scene, lower, lower + shift)
        shut = ~(outside(source, tile(start + shift)) | outside(source, tile(lower + shift)))
        stopped = ok & shut & room[:, None]
        mass = ok.sum(1)
        fraction = stopped.sum(1) / mass.clip(min=1)
        output.append(np.c_[room, mass, fraction, fraction >= 0.5])
    return np.stack(output, 1)


def status(z, t, pose, y):
    past, old, mid, cur, nxt, prior, mids, screen = pose
    r, i, now, who, src = [t[k] for k in ("r", "i", "now", "subject", "source")]
    w = np.arange(len(r))
    here = cur[w, i]
    prev = mid[w, i]
    at = old[w, i]
    own_screen = screen[w, i]
    contact = own_screen.any(1)
    original = prior[w, i].any(1)
    middle = mids[w, i].any(1)
    held = original & middle & contact
    retained = contact & t["later_screen"][w, i, who]
    active = nxt[w, i, 5] > 0
    both = contact & active & (nxt[w, who, 5] > 0)
    open_now = contact & t["line"][w, who, i]
    reverse = t["later_line"][w, who, i]
    cover = open_now & both & ~reverse
    turned = both & ~retained & reverse
    death32 = t["loss"] <= 16
    gone = contact & (z["fall"][r, who] <= now + 16)
    clean = t["source_live"] & ~t["immediate"]
    a, e = window(z["raw"], r, now - 32, 48)
    _, moment, s, v, g, k, hp = e.T
    age = moment - now[a]
    opposing = (s >= 0) & (v >= 0) & (s // 5 != v // 5) & (g == 1)
    wound = opposing & (k == 0) & (hp > 0)
    killed = opposing & (k == 1)
    hurt = wound & (v == i[a])
    activity = (k == 2) & (g == 1) & (s == i[a])

    def any_event(flag):
        return np.bincount(a[flag], minlength=len(r)) > 0

    post = (age > -16) & (age <= 0)
    kill = any_event(post & killed & (s == i[a]))
    loss = any_event(post & killed & (v // 5 == i[a] // 5))
    fired = any_event(post & activity)
    pressure = any_event(hurt & (age > 0))
    repeat = any_event(hurt & post)
    urgent = any_event(hurt & post & (age > -8))
    friendly_kill = kill | t["kills"]
    base_x, groups = geometry(t, past, old, cur, prior, screen, 16)
    aligned = t["aligned"]
    base = np.c_[base_x["base"], kill, loss, fired, repeat, urgent, here[:, 14] > 0, here[:, 10] > 0]
    watch = np.c_[base, original, contact]
    detail = np.c_[watch, middle, held, contact & ~middle, middle & ~contact, own_screen.sum(1)]
    inc = here[:, :2] - prev[:, :2]
    old_inc = prev[:, :2] - at[:, :2]
    speed = norm(inc) * 8
    turn = abs(wrap(here[:, 3] - prev[:, 3]))
    _, az, el = reports(cur, screen, i[:, None] == np.arange(10)[None, :])
    axis = direction(az, el)[w, i, :2]
    along = (inc * axis).sum(1) * 8 * contact
    across = np.abs(inc[:, 0] * axis[:, 1] - inc[:, 1] * axis[:, 0]) * 8 * contact
    offset = abs(wrap(here[:, 3] - az[w, i])) * contact
    checks = t["checks"]
    room, mass, fraction, likely = checks[:, 0].T
    move = np.c_[
        detail,
        speed,
        norm(old_inc) * 8,
        norm(inc - old_inc) * 8,
        turn.clip(max=90),
        here[:, 11],
        along,
        across,
        offset,
        offset < 5,
        room,
        mass,
        t["aligned"],
        groups["center"],
        groups["fired"],
    ]

    def add(k):
        return np.c_[move, checks[:, k, 2:]]

    designs = dict(base=base, watch=watch, detail=detail, move=move, project=add(0), reverse=add(1), stale=add(2))
    assert all(np.isfinite(q).all() for q in designs.values())
    outcomes = {k: y[k] for k in ("survive", "early", "late", "joint", "win")}
    outcomes.update(pressure=pressure, next_view=t["later_screen"][w, i].any(1))
    exits = dict(
        cover=cover,
        frozen=t["frozen"],
        turned=turned,
        retained=retained,
        death32=death32,
        gone=gone,
        survive=y["survive"],
        pressure=pressure,
        early=y["early"],
        joint=y["joint"],
        win=y["win"],
    )
    likely = likely > 0
    straight = (room > 0) & (mass > 0)
    masks = dict(
        all=r >= 0,
        first=groups["first"],
        afterkill=t["linked"],
        clean=clean,
        active=t["source_live"],
        no_kill=~friendly_kill,
        no_elimination=~friendly_kill & ~loss,
        quiet=~fired,
        aligned=aligned,
        contact=contact,
        held=held,
        acquired=~original & contact,
        lost=original & ~contact,
        none=~original & ~contact,
        never=~original & ~middle & ~contact,
        brief=~original & middle & ~contact,
        ended=original & middle & ~contact,
        returned=original & ~middle & contact,
        continuous=held,
        source=contact & (who == src),
        different=contact & (who != src),
        pair=both & open_now,
        straight=straight,
        clear=straight & (fraction == 0),
        some=fraction > 0,
        likely=likely,
        reverse_only=(checks[:, 1, 3] > 0) & ~likely,
        static=t["frozen"],
        cover=cover,
        turned=turned,
        stays=retained,
    )
    opened, remains, own_sufficient, other_sufficient = t["breaks"].T
    source_initial = prior[w, i, src] & t["source_live"] & opened
    source_now = screen[w, i, src]
    reverse_open = t["line"][w, src, i]
    lost_all = source_initial & ~contact
    static_break = lost_all & ~remains
    masks.update(
        source_initial=source_initial,
        source_persist=source_initial & source_now & reverse_open,
        source_lost=lost_all,
        static_break=static_break,
        smoke_break=lost_all & remains & ~reverse_open,
        frame_only=lost_all & reverse_open,
        own_only=static_break & own_sufficient & ~other_sufficient,
        opponent_only=static_break & ~own_sufficient & other_sufficient,
        either=static_break & own_sufficient & other_sufficient,
        neither=static_break & ~own_sufficient & ~other_sufficient,
        alive8=t["loss"] > 8,
        alive16=t["loss"] > 16,
    )
    assert np.array_equal(lost_all, static_break | masks["smoke_break"] | masks["frame_only"])
    for label, group in dict(active=t["source_live"], no_kill=~friendly_kill, clean=clean, align=aligned).items():
        for k in ("held", "acquired", "lost", "never", "clear", "likely"):
            masks[label + "_" + k] = group & masks[k]
    t.update(
        contact=contact,
        held=held,
        original=original,
        middle=middle,
        kill=kill,
        fraction=fraction,
        likely=likely,
        health=here[:, 5],
        pressure=pressure,
        speed=speed,
    )
    return designs, masks, outcomes, exits


def fit(x, truth, group, cv):
    p = {k: np.full_like(truth, np.nan) for k in x}
    for a, b in cv:
        tr, te = a[group], b[group]
        assert not (tr & te).any() and np.isnan(p["move"][te]).all()
        for name, design in x.items():
            left, right = scale(design, tr, te)
            p[name][te] = expit(right @ logits(left, truth[tr], steps=14))
    assert all(np.isfinite(v).all() for v in p.values())
    return p


def rates(rows, d, t, y, exits, masks):
    for name, m in masks.items():
        if not m.any():
            continue
        r = t["r"][m]
        outcomes = {k: v[m].sum() for k, v in {**y, **exits}.items()}
        rows.append(
            dict(
                kind="groups",
                scope=name,
                n=m.sum(),
                rounds=len(np.unique(r)),
                **outcomes,
                aligned=t["aligned"][m].sum(),
                source_live=t["source_live"][m].sum(),
                hp=t["health"][m].mean(),
                speed=t["speed"][m].mean(),
                own_kill=t["kill"][m].sum(),
            )
        )
    for left, right in (
        ("held", "lost"),
        ("active_held", "active_lost"),
        ("no_kill_held", "no_kill_lost"),
        ("source_persist", "source_lost"),
        ("static_break", "frame_only"),
        ("own_only", "opponent_only"),
        ("likely", "clear"),
        ("some", "clear"),
        ("clean_likely", "clean_clear"),
    ):
        m = masks[left] | masks[right]
        g, levels = pd.factorize(d.series.iloc[t["r"][m]])
        n = len(levels)
        draws = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)

        def mean(subset, values, g=g, draws=draws):
            mass = np.bincount(g, subset)
            count = np.bincount(g, subset * values)
            denom = draws @ mass
            return count.sum() / mass.sum(), (draws @ count) / np.where(denom > 0, denom, np.nan)

        for key, val in {**y, **exits}.items():
            if key not in ("survive", "early", "joint", "pressure", "win", "cover", "frozen"):
                continue
            if left not in ("likely", "some", "clean_likely") and key in ("cover", "frozen"):
                continue
            a, ab = mean(masks[left][m], val[m])
            b, bb = mean(masks[right][m], val[m])
            lo, hi = np.nanquantile(ab - bb, [0.025, 0.975])
            rows.append(
                dict(
                    kind="contrast",
                    scope=left,
                    ref=right,
                    target=key,
                    series=n,
                    n=masks[left].sum(),
                    comparison=masks[right].sum(),
                    observed=a,
                    base=b,
                    gain=a - b,
                    low=lo,
                    high=hi,
                )
            )


def calls(rows, d, t, y, sub, p, family):
    ix = np.flatnonzero(sub)
    r = t["r"][ix]
    now = t["now"][ix]
    survival = family == "wound"
    target = "survive" if survival else "cover"
    hit = ~y[target][ix] if survival else y[target][ix]
    for name in ("base", "watch", "move", "project") if survival else ("move", "project"):
        prob = p[name][:, list(y).index(target)]
        if survival:
            prob = 1 - prob
        for cut in (0.4, 0.6, 0.75) if survival else (0.15, 0.25, 0.35):
            selected = first(r, now, prob, prob >= cut)
            if not len(selected):
                continue
            yes = selected[hit[selected]]
            rows.append(
                dict(
                    kind="call",
                    family=family,
                    model=name,
                    target="death" if survival else "cover",
                    n=len(selected),
                    rounds=len(np.unique(r)),
                    cut=cut,
                    hits=len(yes),
                    miss=len(selected) - len(yes),
                    pred=prob[selected].mean(),
                    observed=hit[selected].mean(),
                    lead=np.median(t["loss"][ix[yes]]) / 64 if survival and len(yes) else np.nan,
                    win=y["win"][ix[selected]].sum(),
                )
            )
            if name != "project" or cut != (0.6 if survival else 0.25):
                continue
            eligible = t["held"][ix] if survival else t["likely"][ix]
            for label, m in dict(hit=hit, miss=~hit).items():
                candidates = selected[eligible[selected] & m[selected]]
                if not len(candidates):
                    continue
                j = candidates[np.argmax(prob[candidates])]
                k = ix[j]
                game = d.iloc[r[j]]
                print(
                    "example",
                    family,
                    label,
                    game.pair,
                    game["map"],
                    game["round"],
                    now[j],
                    "CT" if t["i"][k] >= 5 else "T",
                    t["i"][k] % 5 + 1,
                    round(prob[j], 4),
                    {
                        key: round(float(t[key][k]), 3)
                        for key in ("health", "fraction", "speed", "held", "aligned", "h")
                    },
                    "loss",
                    t["loss"][k] if t["loss"][k] <= 48 else None,
                    {key: int(v[k]) for key, v in y.items()},
                    flush=True,
                )


def evaluate(rows, d, t, y, truth, p, sub, masks, split, family):
    if split == "strict":
        calls(rows, d, t, y, sub, p, family)
    err = {key: (v - truth) ** 2 for key, v in p.items()}
    print(family, split, {key: round(float(v[:, 0].mean()), 6) for key, v in err.items()}, flush=True)
    tests = [("project", "move"), ("project", "stale"), ("project", "reverse")]
    if family == "wound":
        tests.extend([("watch", "base"), ("detail", "watch"), ("move", "detail"), ("project", "base")])
        scopes = (
            "all",
            "first",
            "contact",
            "active",
            "no_kill",
            "no_elimination",
            "clean",
            "aligned",
            "held",
            "alive8",
            "alive16",
        )
    else:
        scopes = ("contact", "pair", "straight", "clean", "held", "source", "different")
    for name in scopes:
        m = masks[name][sub]
        if split != "strict" and name != scopes[0]:
            continue
        r = t["r"][sub][m]
        meta = dict(scope=name, family=family, split=split, n=m.sum(), rounds=len(np.unique(r)))
        ci = bootstrap(d, r)
        for model, ref in tests:
            if model not in p or ref not in p:
                continue
            if name != scopes[0] and (model, ref) not in (("project", "move"), ("watch", "base"), ("detail", "watch")):
                continue
            for j, key in enumerate(y):
                if name != scopes[0] and key not in ("survive", "pressure", "early", "joint", "cover", "frozen", "win"):
                    continue
                loss = err[model][m, j]
                old = err[ref][m, j]
                rows.append(
                    dict(
                        kind="score",
                        **meta,
                        model=model,
                        ref=ref,
                        target=key,
                        score=loss.mean(),
                        base=old.mean(),
                        pred=p[model][m, j].mean(),
                        observed=truth[m, j].mean(),
                        **ci(old - loss),
                    )
                )


def main():
    d, z = load()
    b = read()
    q = link(z, b)
    rows = []
    t, pet, x, _ = assemble(d, z, q, 16, rows)
    t["base"] = x["both"]
    y = events(z, t, pet, 16)
    pose = rays(d, b, z, t, initial(b))
    designs, masks, outcomes, exits = status(z, t, pose, y)
    rates(rows, d, t, outcomes, exits, masks)
    for family, sub, targets in (("wound", masks["all"], outcomes), ("exit", masks["contact"], exits)):
        truth = np.column_stack(list(targets.values()))[sub].astype(float)
        group, plan = folds(d, t["r"][sub])
        for split, cv in plan.items():
            use = {
                k: v[sub]
                for k, v in designs.items()
                if (family == "wound" and (split == "strict" or k in ("base", "watch", "detail", "move", "project")))
                or (family == "exit" and k in ("move", "project", "reverse", "stale"))
            }
            p = fit(use, truth, group, cv)
            evaluate(rows, d, t, targets, truth, p, sub, masks, split, family)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
