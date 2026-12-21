"""Personal response after a living teammate loses firearm HP. Development only.

At a unique source, fresh opposing firearm injury to j with no prior
such injury over 64 ticks, score every living teammate i of the living
victim. Overlapping events allowed. Predictions assume friendly
telemetry, public roster counts and estimates of local sound and screen
presence, including FOV, scope, smoke and a positive flash mask. No unseen
opponent position or identity enters the model. For anonymous cues use
player_sound steps within 1100 units and firearm reports within 2000,
linearly interpolating from poses no later than the hit. Remove 125ms
bins with a corresponding friendly cue, excluding self as emitter.
Gunfire radius is a heuristic. Hearing, seeing and intent are unknown.

Quiet requires no observer firearm discharge in ticks -31..0. All
outcomes cover +1..192 or round end. First is firing before receiving
opposing gun HP or dying. Caught means taking gun HP before firing,
including no shot. Ties are neither. Safe is First with no gun HP
received or death through horizon. Wait and Late require First with
no discharge, opposing gun HP exchange or death before +32 and +64.
Assist is dealing gun HP to the initial attacker before receiving gun
HP or dying, regardless of victim survival. Cover requires Assist
before j dies. Response requires First before j dies. Initiative means
dealing gun HP before receiving or dying. A shot need not be aimed at
that attacker. Labels remain negative if events never happen.

Screen adds estimated visible presence to personal and team state.
Move adds approach and angles relative to j, Before shifts motion back
half a second, Other substitutes a cyclic live peer, self when alone.
Team pools step and firearm pulses and j's exposure, Shot adds own
firearm pulses, Step also adds own step counts. Old and Prior lag these
by half a second. Wrong and Swap substitute the peer. Static adds clear
map rays to 36 hypothetical positions around j's aim, Mirror turns the
fan 180 degrees. Forward projects i half a second or Reverse goes back,
Backstep projects with mirrored fan. Static probes ignore smoke.
Race refits quiet cases as competing event times, clips and renormalizes
the first six classes. Nonlinear calibration uses three inner folds by
series, Simple omits recalibration and Linear omits nonlinear terms.
Direction conditions on First or Caught after forecasting.

Update uses a second cutoff at +32. Require round continuing, quiet at
injury, i alive and no intervening personal gunfire or opposing gun HP
through +32. Freeze the original horizon. Frozen refits old inputs on
these cases. Status updates gear, HP and public counts. Actual adds
movement relative to the original injury pose. Earlier shifts motion
back 32 ticks. Other substitutes a currently living peer where possible.
Screen_ rows include refreshed potential screen presence in both arms.
Alive and Dead refer to j at the update. Risk after death concerns
counterdamage only. No save or causal effect can be inferred.

All outer ridge fits hold out both teams, event and map. Positive gains
favor model over reference. Pointwise series intervals hold fits fixed.
Calls select earliest threshold crossing per round then highest score,
lowest i then j. Calibration gain is rate minus estimate, lead is median
seconds from respective forecast to outcome on successes. Rank keeps
events with multiple quiet i, fractional tie credit, no future filters.
Rank_round uses first eligible episode only. Direct scores are Step,
front_ uses Forward, race_ only for Quiet, at32_ is Actual only where
live32. Outcome ticks are relative to initial injury, missing 999.
"""

import numpy as np
import pandas as pd
from bayview16 import fit
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap


def telemetry(z, episodes):
    file = OUT / "valeview-events-local.npz"
    if file.exists():
        with np.load(file) as q:
            for k in ("r", "tick", "j"):
                np.testing.assert_array_equal(q[k], z[k][episodes])
            return {k: q[k] for k in q.files if k not in ("r", "tick", "j")}
    raw = np.load(OUT / "popfire-local.npz")["events"]
    n = len(episodes)
    first = np.full((n, 10), 999)
    out = {k: first.copy() for k in ("fire", "lag", "outgoing", "answer", "death", "assist_kill")}
    pulse = np.zeros((n, 10, 2, 8), bool)
    hp = np.zeros((n, 10, 2))
    counts = np.zeros((n, 10, 2), int)
    active = np.arange(10)
    for idx, e in enumerate(episodes):
        r = z["r"][e]
        t = z["tick"][e]
        victim = z["j"][e]
        src = z["i"][e]
        lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
        _, tick, a, b, gun, kind, points = raw[lo:hi].T
        dt = tick - t
        issued = (gun == 1) & (kind == 2) & (a >= 0)
        hit = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (kind == 0) & (gun == 1) & (points > 0)
        dead = (kind == 1) & (b >= 0)
        assert np.any(hit & (dt == 0) & (b == victim) & (a == src))
        future = (dt > 0) & (dt <= 192)
        for k, mask, actor in [
            ("lag", hit, b),
            ("outgoing", hit, a),
            ("fire", issued, a),
            ("death", dead, b),
            ("answer", hit & (b == src), a),
            ("assist_kill", dead & (b == src) & (a >= 0), a),
        ]:
            m = mask & future
            np.minimum.at(out[k][idx], actor[m], dt[m])
        # Measurements through impact inclusive. Friendly-matched bins
        # removed. Source positions discarded after local radius tests.
        now = (dt > -64) & (dt <= 0)
        m = now & issued
        np.add.at(counts[idx], (a[m], -dt[m] // 32), 1)
        m = now & (kind == 0) & (b >= 0)
        np.add.at(hp[idx], (b[m], -dt[m] // 32), points[m])
        ev = now & ((kind == 3) | issued) & (a >= 0)
        age = dt[ev]
        slot = a[ev]
        high = np.searchsorted(z["off"], age)
        low = high - 1
        f = ((age - z["off"][low]) / (z["off"][high] - z["off"][low]))[:, None, None]
        pos = (1 - f) * z["x"][e, low, :, :3] + f * z["x"][e, high, :, :3]
        dist = np.linalg.norm(pos - pos[np.arange(len(slot)), slot, None], axis=-1)
        bins = -age // 8
        channel = issued[ev].astype(int)
        near = (dist <= np.where(channel[:, None] == 1, 2000, 1100)) & (active != slot[:, None])
        code = (active[:, None] * 2 + channel) * 8 + bins
        heard = near.T
        friendly = slot // 5 == active[:, None] // 5
        tally = np.bincount(code[heard], minlength=160)
        ally = np.bincount(code[heard & friendly], minlength=160)
        pulse[idx] = ((tally > 0) & (ally == 0)).reshape(10, 2, 8)
    out.update(counts=counts, hp=hp, pulse=pulse)
    np.savez_compressed(file, **{k: z[k][episodes] for k in ("r", "tick", "j")}, **out)
    return out


def assemble():
    z = read()
    assert (z["off"][[0, 1, 5]] == [-64, -32, 0]).all()
    live = z["x"][:, 5, :, 5] > 0
    s = np.arange(10)
    allies = (s // 5 == z["j"][:, None] // 5) & live & (s != z["j"][:, None])
    episodes = np.flatnonzero(allies.any(1) & live[np.arange(len(live)), z["j"]])
    e0, i = np.where(allies[episodes])
    e = episodes[e0]
    j = z["j"][e]
    a = telemetry(z, episodes)
    t = dict(r=z["r"][e], tick=z["tick"][e], i=i, j=j, e=e, seq=z["r"][e])
    with np.load(OUT / "keelview-audit-local.npz") as w, np.load(OUT / "keelview-field-local.npz") as g:
        m = w["age"] == 0
        assert np.all(w["ok"][m])
        np.testing.assert_array_equal(w["e"][m], episodes)
        np.testing.assert_array_equal(w["shots"][m], a["counts"].transpose(0, 2, 1))
        current = m[w["ok"]]
        for k in ("r", "j", "tick"):
            np.testing.assert_array_equal(g[k][current], z[k][episodes])
        shown = g["presence"][current].transpose(0, 2, 1)
        nearest = w["i"][m]
        pick = np.arange(len(nearest))
        for key, field in [("fire", "ifire"), ("lag", "istruck"), ("answer", "initial_reply"), ("death", "ifall")]:
            np.testing.assert_array_equal(a[key][pick, nearest], w[field][m])
        pulse = a["pulse"][pick, nearest, 0].reshape(len(pick), 2, 4).any(2)
        np.testing.assert_array_equal(pulse, w["steps"][m, 0])
    u = {k: a[k][e0, i] for k in ("fire", "lag", "outgoing", "death", "answer", "assist_kill")}
    u.update(lost=a["lag"][e0, j], ally_dead=a["death"][e0, j], full=z["remaining"][e] >= 192)
    t["nearest"] = nearest[e0] == i
    t["multi"] = allies[e].sum(1) > 1
    return t, u, design(t, z, a, e0, allies[e], shown)


def design(t, z, a, idx, valid, shown):
    e, i, j = t["e"], t["i"], t["j"]
    x = z["x"][e, 5]
    old = z["x"][e, 1]
    prior = z["x"][e, 0]
    n = len(i)
    row = np.arange(n)
    same = (np.arange(10) // 5 == i[:, None] // 5) & (x[:, :, 5] > 0)
    team = same.sum(1)
    opp = (x[:, :, 5] > 0).sum(1) - team
    time = (t["tick"] - z["start"][e]) / 6400

    def norm(a):
        return np.linalg.norm(a, axis=-1)

    def unit(p):
        angle = np.deg2rad(p[:, 3])
        return np.c_[np.cos(angle), np.sin(angle)]

    gap = norm(x[row, j, :3] - x[row, i, :3])
    close = np.exp(-gap / 500)
    form = norm(x[:, :, :3] - x[row, j, None, :3])
    attention = np.exp(-form / 500) * valid

    def kit(k):
        pos = x[row, k]
        return np.c_[
            pos[:, 5:8] / [100, 100, 5000],
            pos[:, 8].clip(0, 30) / 30,
            pos[:, 8] <= 0,
            pos[:, 9:12],
            pos[:, 14] > 0,
            abs(pos[:, 4]) / 40,
        ]

    ammo = x[row, i, 8]
    ready = (ammo > 0) & (x[row, i, 9] == 0) & (x[row, i, 14] <= 0)
    counts = a["counts"][idx]
    seen = shown[idx]
    hp = a["hp"][idx]
    step = a["pulse"][idx, :, 0].reshape(n, 10, 2, 4).sum(3)
    noise = a["pulse"][idx, :, 1].reshape(n, 10, 2, 4).sum(3)

    def total(arr):
        return (same[:, :, None] * arr).sum(1)

    def kin(k, p, b):
        first = p[row, k]
        other = p[row, j]
        head = unit(first)
        goal = unit(other)
        delta = other[:, :2] - first[:, :2]
        direction = delta / norm(delta).clip(min=1)[:, None]
        move = first[:, :2] - b[row, k, :2]
        advance = (direction * move).sum(1) / 125
        align = (head * goal).sum(1)
        facing = (head * direction).sum(1)
        common = np.exp(-norm(delta + 600 * (goal - head)) / 500)
        return np.c_[
            norm(move) / 125,
            advance,
            (head * move).sum(1) / 125,
            (head * unit(b[row, k])).sum(1),
            align,
            facing,
            common,
            close * facing,
            close * align,
            close * advance,
            norm(other[:, :2] - b[row, j, :2]) / 125,
        ]

    order = (i[:, None] + np.arange(1, 6)) % 5 + 5 * (i[:, None] // 5)
    alt = order[row, valid[row[:, None], order].argmax(1)]
    assert np.all((alt == i) == ~t["multi"])
    ishot = counts[row, i]
    quiet = ishot[:, 0] == 0
    watch = seen[row, i, -1]
    t.update(
        gap=gap,
        quiet=quiet,
        seen=watch,
        ready=ready,
        team=team,
        opp=opp,
        armed=ammo > 0,
        steps=step[row, i, 0],
        old_steps=step[row, i, 1],
        ally_steps=step[row, j, 0],
        noise=noise[row, i, 0],
        flash=x[row, i, 14] > 0,
        shots=ishot[:, 0],
        old_shots=ishot[:, 1],
        ally_shots=counts[row, j, 0],
        ally_seen=seen[row, j, -1],
        prior_hit=hp[row, i, 0] > 0,
        hp=x[row, i, 5],
        ally_hp=x[row, j, 5],
    )
    state = np.c_[
        np.ones(n),
        time,
        time**2,
        i < 5,
        team,
        opp,
        time > 0.9,
        opp == 1,
        gap / 1500,
        close,
        close**2,
        t["nearest"],
        gap <= 300,
        gap <= 600,
        attention.sum(1),
        kit(i),
        kit(j),
        ready,
        ready * close,
        ishot.clip(0, 6) / 6,
        ishot > 0,
        hp[row, i] / 100,
        hp[row, j] / 100,
        counts[row, j] > 0,
        total(counts > 0),
        total(hp > 0),
    ]
    screen = np.c_[
        watch,
        seen[row, i, 0],
        seen[row, j],
        total(seen),
        close * watch,
        ready * watch,
        watch * quiet,
        close * seen[row, j, -1],
    ]

    def exposure(count, k, q):
        val = count[row, k, q]
        return np.c_[val / 4, val > 0, val > 1, close * val / 4, val * ready / 4, val * watch / 4, val * quiet / 4]

    blocks = dict(
        base=state,
        screen=screen,
        move=kin(i, x, old),
        before=kin(i, old, prior),
        other=kin(alt, x, old),
        team=np.c_[total(step), total(noise), step[row, j], noise[row, j]],
        shot=exposure(noise, i, 0),
        step=exposure(step, i, 0),
        prior=exposure(step, i, 1),
        swap=exposure(step, alt, 0),
        old=exposure(noise, i, 1),
        wrong=exposure(noise, alt, 0),
    )
    start = 0
    ids = {}
    for k, v in blocks.items():
        ids[k] = np.arange(start, start + v.shape[1])
        start += v.shape[1]
    forms = {"base": ids["base"]}
    for name in ["screen", "move", "before", "other", "team", "shot", "step", "prior", "swap", "old", "wrong"]:
        previous = {
            "screen": "base",
            "move": "screen",
            "other": "screen",
            "before": "screen",
            "team": "move",
            "shot": "team",
            "old": "team",
            "wrong": "team",
        }.get(name, "shot")
        forms[name] = np.r_[forms[previous], ids[name]]
    return np.column_stack(list(blocks.values())), forms


def labels(u):
    fire, hit, dead = u["fire"], u["lag"], u["death"]
    earliest = np.minimum.reduce([fire, hit, dead, u["outgoing"]])
    first = fire < np.minimum(hit, dead)
    caught = hit < fire
    assist = u["answer"] < np.minimum(hit, dead)
    return dict(
        first=first,
        caught=caught,
        safe=first & (hit == 999) & (dead == 999),
        assist=assist,
        wait=first & (earliest >= 32),
        late=first & (earliest >= 64),
        slow=caught & (earliest >= 32),
        snap=first & (fire < 32),
        response=first & (fire < u["ally_dead"]),
        before=first & (fire < u["lost"]),
        cover=assist & (u["answer"] < u["ally_dead"]),
        return_hit=u["answer"] <= 192,
        initiative=u["outgoing"] < np.minimum(hit, dead),
        fatal=caught & (dead <= 192),
        preserve=assist & (dead == 999) & (u["ally_dead"] == 999),
        any_fire=fire <= 192,
        victim_dead=u["ally_dead"] <= 192,
        down=dead <= 192,
        held=first & (u["ally_dead"] == 999),
        both=first & (dead == 999) & (u["ally_dead"] == 999),
    )


def take(t, mask, score):
    k = np.flatnonzero(mask)
    order = k[np.lexsort((t["j"][k], t["i"][k], -score[k], t["tick"][k], t["r"][k]))]
    return order[np.unique(t["r"][order], return_index=True)[1]]


def evaluate(d, t, u, y, p, rows):
    r = t["r"]
    q = t["quiet"]
    maskset = dict(all=r >= 0, quiet=q, hidden=q & ~t["seen"], near=q & (t["gap"] <= 600), multi=q & t["multi"])
    pairs = [
        ("screen", "base"),
        ("move", "screen"),
        ("move", "before"),
        ("move", "other"),
        ("team", "move"),
        ("shot", "team"),
        ("shot", "old"),
        ("shot", "wrong"),
        ("step", "shot"),
        ("step", "prior"),
        ("step", "swap"),
        ("static", "step"),
        ("static", "mirror"),
        ("forward", "static"),
        ("forward", "reverse"),
        ("forward", "backstep"),
    ]
    for name, mask in maskset.items():
        ci = bootstrap(d, r[mask])
        for key in ["first", "safe", "caught", "assist", "wait", "late", "slow", "response", "initiative"]:
            if name != "quiet" and key not in ("first", "caught", "wait"):
                continue
            for model, ref in pairs:
                target = y[key][mask]
                value = p[model][key][mask]
                a = (value - target) ** 2
                b = (p[ref][key][mask] - target) ** 2
                rows.append(
                    dict(
                        scope=name,
                        target=key,
                        model=model,
                        ref=ref,
                        n=len(a),
                        estimate=value.mean(),
                        rate=target.mean(),
                        brier=a.mean(),
                        baseline=b.mean(),
                        **ci(b - a),
                    )
                )


def calls(d, t, u, y, p, rows, tag):
    r = t["r"]
    q = t["quiet"]
    cuts = dict(
        first=[0.4, 0.5, 0.6, 0.7],
        safe=[0.25, 0.35, 0.45],
        caught=[0.1, 0.15, 0.20, 0.25],
        wait=[0.25, 0.30, 0.35, 0.4],
        late=[0.2, 0.25, 0.30],
        assist=[0.1, 0.15, 0.2],
        response=[0.3, 0.4, 0.5],
        slow=[0.1, 0.15],
        initiative=[0.2, 0.25, 0.3],
    )
    for name, mask in dict(
        quiet=q, hidden=q & ~t["seen"], fresh=q & ~t["seen"] & (t["steps"] > 0), alert=q & t["seen"]
    ).items():
        for key, thresholds in cuts.items():
            if key not in p:
                continue
            if name != "quiet" and key not in ("first", "wait", "caught"):
                continue
            possible = len(np.unique(r[mask & y[key]]))
            for cut in thresholds:
                score = p[key]
                k = take(t, mask & (score >= cut), score)
                if len(k) < 25:
                    continue
                good = k[y[key][k]]
                if not len(good):
                    continue
                delay = {"caught": "lag", "assist": "answer", "slow": "lag", "initiative": "outgoing"}.get(key, "fire")
                ci = bootstrap(d, r[k])
                rows.append(
                    dict(
                        scope="call_" + name,
                        target=key,
                        model=tag,
                        ref="calibration",
                        cut=cut,
                        n=len(k),
                        rate=len(good) / len(k),
                        estimate=score[k].mean(),
                        false=len(k) - len(good),
                        observed=len(good),
                        possible=possible,
                        lead=np.median(u[delay][good]) / 64,
                        full=u["full"][good].sum(),
                        near=t["nearest"][k].sum(),
                        unseen=(~t["seen"][k]).sum(),
                        **{a: b[k].sum() for a, b in y.items()},
                        **ci(y[key][k] - score[k]),
                    )
                )


def run():
    d = development()[0]
    t, u, (x, spec) = assemble()
    x = corridor(d, t, x, spec)
    y = labels(u)
    probs = fit(d, t["r"], x, np.column_stack(list(y.values())), spec)
    p = {k: dict(zip(y, v.T, strict=True)) for k, v in probs.items()}
    rows = []
    evaluate(d, t, u, y, p, rows)
    calls(d, t, u, y, p["step"], rows, "step")
    calls(d, t, u, y, p["forward"], rows, "forward")
    rank(d, t, y, p, rows)
    extra = {"front_" + k: v for k, v in p["forward"].items()}
    extra.update(race(d, t, u, y, x, spec, p, rows))
    extra.update(follow(d, t, u, y, x, spec, p, rows))
    pd.DataFrame(rows).to_csv(OUT / "valeview.csv", index=False, float_format="%.9g")
    np.savez_compressed(OUT / "valeview-local.npz", **t, **u, **p["step"], **extra)


def lanes(d, t):
    """Unobserved directions are fixed offsets around a FRIENDLY player's aim."""
    from pathlib import Path

    from sight16 import TriangleMesh, clear, rtcore_scene

    file = OUT / "valeview-rays-local.npz"
    if file.exists():
        with np.load(file) as f:
            for k in ("e", "i", "j"):
                np.testing.assert_array_equal(f[k], t[k])
            return f["data"]
    n = len(t["e"])
    z = read()
    current = z["x"][t["e"], 5, t["i"]]
    prev = z["x"][t["e"], 1, t["i"]]
    ally = z["x"][t["e"], 5, t["j"]]

    def eye(pos):
        ans = pos[:, :3].copy()
        ans[:, 2] += 64 - 18 * pos[:, 11]
        return ans

    def probe(origin, yaw):
        angles = np.deg2rad(yaw[:, None] + np.arange(-60, 61, 15))
        unit = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=-1)
        return (
            origin[:, None, None] + unit[:, :, None] * np.array([250, 500, 900, 1500])[None, None, :, None]
        ).reshape(len(yaw), -1, 3)

    result = np.zeros((n, 5, 8))
    for name, ix in d.iloc[t["r"]].groupby("map").indices.items():
        triangles = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, triangles)
        a = eye(current[ix])
        b = eye(ally[ix])
        old = eye(prev[ix])
        vel = a - old
        vel[:, 2] = 0
        vel *= np.minimum(1, 120 / np.linalg.norm(vel, axis=1).clip(min=1))[:, None]
        for side in (0, 1):
            target = probe(b, ally[ix, 3] + 180 * side)
            view = clear(
                scene, np.broadcast_to(b[:, None], target.shape).reshape(-1, 3), target.reshape(-1, 3)
            ).reshape(len(ix), -1)
            for k, delta in enumerate([0, 1, -1]):
                if side and delta < 0:
                    continue
                start = a + delta * vel
                if delta:
                    moving = np.linalg.norm(vel, axis=1) > 1
                    moving[moving] = clear(scene, a[moving], start[moving])
                    start[~moving] = a[~moving]
                offsets = target - start[:, None]
                rays = clear(
                    scene, np.broadcast_to(start[:, None], target.shape).reshape(-1, 3), target.reshape(-1, 3)
                ).reshape(len(ix), -1)
                angle = np.arctan2(offsets[:, :, 1], offsets[:, :, 0]) - np.deg2rad(current[ix, None, 3])
                aligned = np.cos(angle) > 0.94
                common = view & rays
                result[ix, side * 3 + k] = np.c_[
                    view.mean(1),
                    rays.mean(1),
                    common.mean(1),
                    common.any(1),
                    (common & aligned).mean(1),
                    (common & aligned).any(1),
                    (common & aligned)[:, 16:20].any(1),
                    (rays & aligned).mean(1),
                ]
        del mesh, scene, triangles
    np.savez_compressed(file, e=t["e"], i=t["i"], j=t["j"], data=result)
    return result


def corridor(d, t, x, spec):
    rays = lanes(d, t)
    t.update(shared=rays[:, 0, 2], predicted=rays[:, 1, 2], oriented=rays[:, 0, 4])
    a = rays[:, 0]

    def update(b, base):
        return np.c_[
            b,
            b[:, 2] > base[:, 2],
            b[:, 2] < base[:, 2],
            (b[:, 2] - base[:, 2]) * t["ready"],
            b[:, 4] * (t["steps"] > 0),
        ]

    stage = dict(
        static=a,
        mirror=rays[:, 3],
        forward=update(rays[:, 1], a),
        reverse=update(rays[:, 2], a),
        backstep=update(rays[:, 4], rays[:, 3]),
    )
    for key, values in stage.items():
        base = "step" if key in ("static", "mirror") else ("mirror" if key == "backstep" else "static")
        spec[key] = np.r_[spec[base], x.shape[1] : x.shape[1] + values.shape[1]]
        x = np.column_stack([x, values])
    return x


def rank(d, t, y, p, rows):
    """One prospectively ranked quiet observer per injury opportunity."""
    q = t["quiet"]
    e = t["e"]
    count = np.bincount(e[q], minlength=e.max() + 1)
    m = q & (count[e] >= 2)
    models = dict(nearest=-t["gap"])
    keys = ["base", "screen", "move", "team", "step", "static", "forward", "reverse", "backstep"]
    for what in ("first", "wait", "assist", "caught"):
        for key in keys:
            models[key] = p[key][what]
        for single in [False, True]:
            groups = np.unique(e[m])
            if single:
                at = t["tick"][m]
                idx = np.flatnonzero(m)[np.lexsort((e[m], at, t["r"][m]))]
                groups = e[idx][np.unique(t["r"][idx], return_index=True)[1]]
            mask = m & np.isin(e, groups)
            cases = np.flatnonzero(mask)
            events, ix, g = np.unique(e[cases], return_index=True, return_inverse=True)
            opportunity = np.bincount(g, weights=y[what][cases]) > 0
            chosen = {}
            for key, v in models.items():
                top = np.full(len(events), -np.inf)
                np.maximum.at(top, g, v[cases])
                tied = v[cases] == top[g]
                chosen[key] = np.bincount(g, weights=tied & y[what][cases]) / np.bincount(g, weights=tied)
            ci = bootstrap(d, t["r"][cases[ix]])
            for model, ref in [
                ("forward", "nearest"),
                ("step", "team"),
                ("screen", "base"),
                ("move", "screen"),
                ("forward", "step"),
                ("forward", "static"),
                ("forward", "reverse"),
                ("forward", "backstep"),
            ]:
                wins = chosen[model]
                rows.append(
                    dict(
                        scope="rank_round" if single else "rank",
                        target=what,
                        model=model,
                        ref=ref,
                        n=len(events),
                        possible=opportunity.sum(),
                        observed=wins.sum(),
                        rate=wins.mean(),
                        baseline=chosen[ref].mean(),
                        **ci(wins - chosen[ref]),
                    )
                )


def race(d, t, u, y, x, spec, p, rows):
    """Learn clock and event competition on quiet cases within outer training only."""
    from exactbridge16 import partners

    r = t["r"]
    q = t["quiet"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(demo, return_index=True, return_inverse=True)
    inner = pd.factorize(d.series.to_numpy()[r[ix]])[0] % 3
    blocks = [np.flatnonzero((g == k) & q) for k in range(len(ix))]
    x = np.ascontiguousarray(x[:, spec["forward"]])
    labels = np.column_stack(
        [
            ~(y["first"] | y["caught"]),
            y["caught"] & ~y["slow"],
            y["slow"],
            y["snap"],
            y["wait"] & ~y["late"],
            y["late"],
            y["assist"],
            y["safe"],
            y["initiative"],
            y["response"],
        ]
    ).astype(float)
    np.testing.assert_array_equal(labels[:, :6].sum(1), np.ones(len(r)))
    gram = np.stack([x[k].T @ x[k] for k in blocks])
    rhs = np.stack([x[k].T @ labels[k] for k in blocks])
    ridge = 18 * np.eye(x.shape[1])
    ridge[0, 0] = 0

    def train(use):
        return np.linalg.solve(gram[use].sum(0) + ridge, rhs[use].sum(0))

    def express(a):
        z = a[:, 1:]
        early = a[:, 1] + a[:, 3]
        delayed = a[:, 2] + a[:, 4] + a[:, 5]
        return np.c_[
            np.ones(len(z)),
            z,
            z**2,
            z * early[:, None],
            z * delayed[:, None],
            z * np.maximum(0, a[:, 1:2]),
            np.maximum(0, z - 0.2),
        ]

    def prob(matrix):
        v = np.maximum(matrix, 0)
        classes = v[:, :6] / v[:, :6].sum(1, keepdims=True).clip(min=1.0e-9)
        first = classes[:, 3:].sum(1)
        caught = classes[:, 1:3].sum(1)
        return dict(
            first=first,
            caught=caught,
            wait=classes[:, 4:].sum(1),
            late=classes[:, 5],
            slow=classes[:, 2],
            assist=v[:, 6].clip(0, 1),
            safe=np.minimum(first, v[:, 7]),
            initiative=v[:, 8].clip(0, 1),
            response=np.minimum(first, v[:, 9]),
        )

    results = {name: np.full(labels.shape, np.nan) for name in ["simple", "linear", "race"]}
    for base, test in partners(d, r[ix], 0, "both", True):
        use = np.concatenate([blocks[k] for k in np.flatnonzero(test)])
        z = x[use] @ train(base)
        results["simple"][use] = z
        ref = []
        truth = []
        for j in range(3):
            hold = np.concatenate([blocks[k] for k in np.flatnonzero(base & (inner == j))])
            ref.append(express(x[hold] @ train(base & (inner != j))))
            truth.append(labels[hold])
        a = np.vstack(ref)
        b = np.vstack(truth)
        for name, width in [("linear", 10), ("race", a.shape[1])]:
            v = a[:, :width]
            reg = 0.4 * np.eye(width)
            reg[0, 0] = 0
            beta = np.linalg.solve(v.T @ v + reg, v.T @ b)
            results[name][use] = express(z)[:, :width] @ beta
    for name, matrix in results.items():
        assert np.isfinite(matrix[q]).all() and np.isnan(matrix[~q]).all()
        p[name] = prob(matrix)
    ci = bootstrap(d, r[q])
    pairs = [("race", "forward"), ("race", "simple"), ("race", "linear"), ("race", "step")]
    for model, ref in pairs:
        for key in p[model]:
            prediction = p[model][key][q]
            a = (prediction - y[key][q]) ** 2
            b = (p[ref][key][q] - y[key][q]) ** 2
            rows.append(
                dict(
                    scope="nested",
                    model=model,
                    ref=ref,
                    target=key,
                    n=len(a),
                    estimate=prediction.mean(),
                    rate=y[key][q].mean(),
                    brier=a.mean(),
                    baseline=b.mean(),
                    **ci(b - a),
                )
            )
    active = q & (y["first"] | y["caught"])
    ci = bootstrap(d, r[active])
    for model, ref in pairs + [
        ("forward", "static"),
        ("static", "mirror"),
        ("step", "shot"),
        ("step", "swap"),
        ("step", "prior"),
    ]:

        def fraction(k):
            a = p[k]["first"][active]
            b = p[k]["caught"][active]
            return np.divide(a, a + b, out=np.full(len(a), 0.5), where=(a + b) > 0)

        a = (fraction(model) - y["first"][active]) ** 2
        b = (fraction(ref) - y["first"][active]) ** 2
        rows.append(
            dict(
                scope="direction",
                model=model,
                ref=ref,
                target="first",
                n=len(a),
                rate=y["first"][active].mean(),
                brier=a.mean(),
                baseline=b.mean(),
                **ci(b - a),
            )
        )
    calls(d, t, u, y, p["race"], rows, "race")
    return {"race_" + k: v for k, v in p["race"].items()}


def follow(d, t, u, y, x, spec, p, rows):
    """Rescore a half second later. The end of horizon stays at +192."""
    z = read()
    i, j, r, e = [t[k] for k in ("i", "j", "r", "e")]
    earliest = np.minimum.reduce([u["lag"], u["outgoing"], u["death"], u["fire"]])
    usable = t["quiet"] & (np.minimum.reduce([u["fire"], u["lag"], u["death"]]) > 32) & (z["remaining"][e] > 32)
    assert np.all(earliest[usable] > 32)
    pos = z["x"][e, np.searchsorted(z["off"], 32)]
    now = z["x"][e, 5]
    old = z["x"][e, 1]
    slot = np.arange(10)
    row = np.arange(len(i))
    friend = slot // 5 == j[:, None] // 5
    live = pos[:, :, 5] > 0
    valid = friend & live & (slot != j[:, None])
    assert valid[row, i][usable].all()
    assert np.all((u["ally_dead"][usable] > 32) == live[row[usable], j[usable]])
    order = (i[:, None] + np.arange(1, 6)) % 5 + 5 * (i[:, None] // 5)
    alt = order[row, valid[row[:, None], order].argmax(1)]
    target = now[row, j]
    axis = np.deg2rad(target[:, 3])
    forward = np.c_[np.cos(axis), np.sin(axis)]

    def summary(a, b, k):
        first = a[row, k]
        second = b[row, k]
        offset = target[:, :2] - first[:, :2]
        route = offset / np.linalg.norm(offset, axis=1).clip(min=1)[:, None]
        move = second[:, :2] - first[:, :2]

        def gaze(state):
            rad = np.deg2rad(state[:, 3])
            return np.c_[np.cos(rad), np.sin(rad)]

        head = gaze(second)
        orig = gaze(first)
        delta = head - orig
        seen = (route * head).sum(1)
        align = (forward * head).sum(1)
        speed = np.linalg.norm(move, axis=1) / 125
        advance = (move * route).sum(1) / 125
        approach = (move * forward).sum(1) / 125
        turning = (delta * route).sum(1)
        change = (delta * forward).sum(1)
        point = offset + 600 * forward
        coverage = ((point - move) * head).sum(1) / np.linalg.norm(point - move, axis=1).clip(min=1)
        details = np.c_[
            speed,
            advance,
            approach,
            turning,
            change,
            coverage,
            seen,
            align,
            (orig * head).sum(1),
            speed < 0.1,
            speed > 0.7,
            (move * head).sum(1) / 125,
        ]
        return np.c_[details, details * np.exp(-t["gap"][:, None] / 500)]

    victim_live = live[row, j]
    kit = pos[row, i]
    gear = np.c_[
        kit[:, 5:8] / [100, 100, 5000], kit[:, 8].clip(0, 30) / 30, kit[:, 8] <= 0, kit[:, 9:12], kit[:, 14] > 0
    ]
    state = np.c_[
        gear,
        victim_live,
        pos[row, j, 5] / 100,
        (friend & live).sum(1),
        (~friend & live).sum(1),
        (pos[row, j, 5] < target[:, 5]),
        victim_live * np.exp(-t["gap"] / 500),
    ]
    prior = x[:, spec["forward"]]
    w = prior.shape[1]
    blocks = [state, summary(now, pos, i), summary(old, now, i), summary(now, pos, alt)]
    f = np.column_stack([prior, *blocks])
    forms = dict(frozen=np.arange(w), status=np.arange(w + state.shape[1]))
    start = w + state.shape[1]
    for name, features in zip(("actual", "earlier", "other"), blocks[1:], strict=True):
        forms[name] = np.r_[forms["status"], start : start + features.shape[1]]
        start += features.shape[1]
    keys = ["first", "late", "safe", "caught", "assist", "response", "initiative"]
    pred = fit(d, r[usable], f[usable], np.column_stack([y[k][usable] for k in keys]), forms)
    bank = {}
    for name, values in pred.items():
        fill = np.full((len(i), len(keys)), np.nan)
        fill[usable] = values
        bank[name] = dict(zip(keys, fill.T, strict=True))
    for scope, m in dict(
        full=usable, multi=usable & (valid.sum(1) > 1), alive=usable & victim_live, dead=usable & ~victim_live
    ).items():
        ci = bootstrap(d, r[m])
        for key in keys:
            if scope != "full" and key not in ("first", "late", "assist"):
                continue
            for a, b in [("status", "frozen"), ("actual", "status"), ("actual", "other"), ("actual", "earlier")]:
                va = (bank[a][key][m] - y[key][m]) ** 2
                vb = (bank[b][key][m] - y[key][m]) ** 2
                rows.append(
                    dict(
                        scope="update_" + scope,
                        target=key,
                        model=a,
                        ref=b,
                        n=len(va),
                        rate=y[key][m].mean(),
                        brier=va.mean(),
                        baseline=vb.mean(),
                        **ci(vb - va),
                    )
                )
    screen = refresh(d, t, z, pos)
    seen = screen[row, i]
    screen_block = np.c_[
        seen, screen[row, j], (screen & friend).sum(1), seen * victim_live, seen * (kit[:, 8] > 0), seen * t["seen"]
    ]
    extra_forms = {
        name: np.r_[cols, f.shape[1] : f.shape[1] + screen_block.shape[1]]
        for name, cols in forms.items()
        if name != "frozen"
    }
    stronger = fit(
        d, r[usable], np.c_[f, screen_block][usable], np.column_stack([y[k][usable] for k in keys]), extra_forms
    )
    for scope, m in dict(
        full=usable,
        unseen=usable & ~seen,
        pulse=usable & (t["steps"] > 0),
        silent=usable & (t["steps"] == 0),
        alive=usable & victim_live,
        dead=usable & ~victim_live,
    ).items():
        ci = bootstrap(d, r[m])
        for key in ("first", "assist", "caught"):
            for ref in ("status", "earlier", "other"):
                a = (stronger["actual"][m[usable], keys.index(key)] - y[key][m]) ** 2
                b = (stronger[ref][m[usable], keys.index(key)] - y[key][m]) ** 2
                rows.append(
                    dict(
                        scope="screen_" + scope,
                        target=key,
                        model="actual",
                        ref=ref,
                        n=len(a),
                        rate=y[key][m].mean(),
                        brier=a.mean(),
                        baseline=b.mean(),
                        **ci(b - a),
                    )
                )
    for key, cuts in dict(
        first=[0.4, 0.5, 0.6], late=[0.25, 0.3, 0.35], assist=[0.15, 0.2, 0.25], caught=[0.1, 0.15, 0.2]
    ).items():
        for name in ["frozen", "actual"]:
            score = bank[name][key]
            for cut in cuts:
                k = take(t, usable & (score >= cut), score)
                if len(k) < 25:
                    continue
                good = k[y[key][k]]
                if not len(good):
                    continue
                delay = {"assist": "answer", "caught": "lag"}.get(key, "fire")
                rows.append(
                    dict(
                        scope="call_update",
                        target=key,
                        cut=cut,
                        model=name,
                        ref="calibration",
                        n=len(k),
                        observed=len(good),
                        false=len(k) - len(good),
                        estimate=score[k].mean(),
                        rate=len(good) / len(k),
                        lead=np.median(u[delay][good] - 32) / 64,
                        alive=victim_live[k].sum(),
                        **{a: b[k].sum() for a, b in y.items()},
                        **bootstrap(d, r[k])(y[key][k] - score[k]),
                    )
                )
    return dict(
        live32=usable, seen32=seen, ally_live32=victim_live, **{"at32_" + k: v for k, v in bank["actual"].items()}
    )


def refresh(d, t, z, pos):
    from perception16 import frame
    from recoverfield16 import rays

    path = OUT / "valeview-screen-local.npz"
    ep, ix, inv = np.unique(t["e"], return_index=True, return_inverse=True)
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["e"], ep)
            return f["shown"][inv]
    current = pos[ix]
    meta = d.iloc[t["r"][ix]].reset_index(drop=True)
    clock = (t["tick"][ix] + 32 - z["start"][ep]) / 64
    good = z["remaining"][ep] > 32
    wall, smoke = rays(meta.loc[good].reset_index(drop=True), current[good], clock[good])
    team = np.arange(10) // 5
    wide = frame(current, current[:, :, 10] > 0)[1]
    shown = np.zeros((len(ep), 10), bool)
    shown[good] = (wall & ~smoke & wide[good] & (team[:, None] != team)).any(-1) & (current[good, :, 14] <= 0)
    np.savez_compressed(path, e=ep, shown=shown)
    return shown[inv]


if __name__ == "__main__":
    run()
