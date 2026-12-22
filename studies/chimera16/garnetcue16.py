"""Garnet. Can the wounded player escape an angle before a second loss?

Feldspar development opportunities at impact, +16 and +32 ticks. A
nonfatal fresh preplant opposing firearm hit with a living teammate.
Still in the round and no deaths from impact through decision. Forecast
the next 128 ticks, stopping at round end. Do not condition on future
duration, enemies' later movement, survival or actual support at test.
Forecasts only use friendly poses, gun and step reports, incoming damage
and public counts. No opposing pose, firing event, slot or hit credit
enters the features. The model is for spectator research. Responses are
observed events, offering no evidence of perception or causal rescue.

Primary fixed before scoring. At +16 the victim's all-cause death Brier
on strict held groups, Cover vs Rhythm. Rhythm includes resources, team
state, motion, own firing activity, observed injury timing and severity,
plus allied spacing and fire timing. Cover adds occlusion to uncertain
shooter positions and potential support for that same line. The 40
candidate relative directions and ranges and their two prediction models
match Feldspar. Train conditional regressions on training hit locations.
Integrate linear outputs against the estimated independent bearing and
range marginals before clipping. Hidden enemy state is used only for
targets and in training within each fold.

Forecast endpoints. Quiet requires survival with no further opposing
firearm HP taken. Escape additionally requires at least two consecutive
sampled positions within the next second at which both players still
live and the line has closed. Test both actual positions and moving
only the victim against the attacker's prehit position. Require both
tests to block all four body probes, and a clear prehit probe. Escape
can include breaks that started before decision and continued after it.
No aim or smoke test is applied to those future wall labels. Aid counts
another teammate dealing firearm HP to the original attacker strictly
before the victim's next opposing gun injury or death. Saved counts a
surviving victim whose ally killed the attacker by gun. Self counts a
surviving victim who killed that attacker by gun. Isolated is a victim
death before any such helping gun hit. Late is victim death with at
least one second of lead, keeping earlier deaths as misses. Win is the
victim side's round result.

Base uses initial victim and roster. Stale refits the full Cover
model on these same rows with all inputs frozen at impact. New_hp
adds updated damage history and health to the initial Rhythm features. Context uses updated personal
state, hit count, severity, time since last damage and fraction of HP
left versus size of the last hit. Rhythm adds teammate body, movement
and discharge summaries and an initial-axis weighted current geometry.
Current omits the detailed damage history but retains current HP.
The conditional models add probes from Feldspar cells. Cast to head
and two shoulders, keeping assumed source fixed, using the victim's
latest 16 ticks of motion continued for 32 ticks, capped at 120 units.
Reject a blocked waist segment. No physical navigation or smoke.
Static omits projected terms. Noaid omits conditional support. Prior
uses a displacement from 32 to 16 ticks before injury. Back reverses
recent motion. Early freezes localization only. Mirror swaps estimated
direction probabilities, Flat uses uniform. Price models fit actual
terminal branches on training clocks, then integrate over predicted
death, self, saved, other quiet and other survival at test.

Exploratory checks after inspecting Back. Right rotates by 90 degrees,
Entry reverses Prior. Both includes both recent movement directions,
Pocket takes the lower exposure. For moving victims (>=16 units over
the preceding quarter second), mark an opportunity at weighted visible
body fraction reduction >=.30 against <=.10 in the opposite direction.
Within the following second, the first sampled crossing of 24 units
ahead of or behind the original position assigns direction, including
people who never cross in denominators. This audit tests whether the
association tracks actual backward movement. Early counts an observed
helper hit on the shooter at or after impact through decision. Help and
Alone are predicted alignment and wall clearance >=.45 or <=.05 across
the same inferred cells. Audit residuals subtract Cover from observed.
The audit does not enter the model or prove that someone saved a life.

Alerts stop at the first qualifying clock in a round, separately at
each landmark and threshold. Lead in seconds among hits, to death,
second blocked sample or attacker's death as applicable. One second
counts >=64 ticks. Printed offsets are from injury with 999 absent.
Clocks overlap and refit panels share data. Series resampling holds all
fits fixed. Positive gains favor the named model. Slots are one-based.
"""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from epidotecue16 import angle, dist, eye, norm
from feldsparcue16 import BEARING, REACH, body, build, dataset, given
from history16 import OUT
from peonycue16 import slot
from sight16 import TriangleMesh, clear, rtcore_scene
from varisciteview16 import ridge


@cache
def draws(n):
    return np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=10000).astype(float)


def stats(frame, delta):
    code = pd.factorize(frame.series)[0]
    n = code.max() + 1
    if n < 2:
        return {}
    count = np.bincount(code)
    gain = np.bincount(code, weights=delta)
    w = draws(n)
    den = w @ count
    low, high = np.quantile((w @ gain) / den, [0.025, 0.975])
    return dict(series_n=n, series_up=(gain > 0).sum(), series_low=low, series_high=high)


def annotate(t, data, lines):
    _, c, _, raw = data
    n = len(t["r"])
    age = t["age"]
    keys = ("r", "tick", "i", "j")
    index = pd.MultiIndex.from_arrays([c[k] for k in keys])
    idx = index.get_indexer(pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "k", "v")]))
    assert idx.min() >= 0
    off = lines["off"]
    pre = np.flatnonzero(off == -1).item()
    future = np.flatnonzero((off > age) & (off <= age + 64))
    clear0 = lines["forward"][idx, pre] > 0
    hidden = (lines["valid"] & (lines["forward"] == 0) & (lines["body"] == 0))[idx][:, future]
    lost = hidden[:, 1:] & hidden[:, :-1] & clear0[:, None]
    vanish = np.where(lost, off[future[1:]], 999).min(1)
    begin, end = np.searchsorted(raw[:, 0], [t["r"], t["r"] + 1])
    num = end - begin
    u = np.repeat(np.arange(n), num)
    q = np.arange(len(u)) + (begin - num.cumsum() + num)[u]
    lag = raw[q, 1] - t["tick"][u]
    keep = (lag >= 0) & (lag <= age + 128)
    u, lag = u[keep], lag[keep]
    i, j, gun, kind, amt = raw[q[keep], 2:].T
    v = t["v"][u]
    k = t["k"][u]
    hp = (kind == 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1) & (amt > 0)
    dead = (kind == 1) & (j >= 0)
    help_role = (j == k) & (i >= 0) & (i // 5 == v // 5) & (i != v)

    def first(m):
        step = np.full(n, 999)
        m = m & (lag > age)
        np.minimum.at(step, u[m], lag[m])
        return step

    fatal = first(dead & (j == v))
    next_hp = first(hp & (j == v))
    reply = first(hp & help_role)
    saved = first(dead & help_role & (gun == 1))
    selfkill = first(dead & (i == v) & (j == k) & (gun == 1))
    survived = fatal == 999
    quiet = survived & (next_hp == 999)
    assisted = reply < np.minimum(fatal, next_hp)
    early = hp & help_role & (lag <= age)
    prior_help = np.bincount(u[early], minlength=n) > 0
    # Audit the first 24-unit crossing in the next second while alive.
    # Only the following labels access the victim's subsequent trajectory.
    trajectory = lines["victim"][idx][:, future]
    dx = trajectory[:, :, :2] - t["injured"][:, -1, None, :2]
    motion = t["injured"][:, -1, :2] - t["injured"][:, -2, :2]
    speed = norm(motion)
    progress = (dx * motion[:, None, :]).sum(-1) / speed.clip(min=1)[:, None]
    has = (trajectory[:, :, 2] > 0) & (speed[:, None] >= 16)
    forward = np.where(has & (progress >= 24), off[future], 999).min(1)
    back = np.where(has & (progress <= -24), off[future], 999).min(1)
    t.update(backtrack=back < forward, follow=forward < back, speed=speed)
    outcomes = dict(
        death=~survived,
        quiet=quiet,
        escape=quiet & (vanish < 999),
        aid=assisted,
        saved=survived & (saved < 999),
        self=survived & (selfkill < 999),
        isolated=fatal < reply,
        late=(~survived) & (fatal >= age + 64),
        repeat=(next_hp < 999),
        win=t["win"],
    )
    t.update(outcomes=outcomes, early=prior_help, vanish=vanish, fatal=fatal, again=next_hp, first=reply, helper=saved)
    # Incoming HP only. Use the victim's own injury history, no enemy
    # identity, weapon, location, firing times or damage dealt by victim.
    seen = (kind == 0) & (j == v) & (amt > 0) & (lag <= age)
    now = age - lag[seen]
    which = u[seen]
    times = np.full((n, age + 1), 0)
    np.add.at(times, (which, now), amt[seen])
    last = (times > 0).argmax(1)
    recent = times[np.arange(n), last]
    hp = t["injured"][:, -1, 5]
    t["damage"] = np.c_[
        last / 16,
        np.exp(-last / 5),
        np.exp(-last / 12),
        last <= 3,
        last <= 7,
        (times > 0).sum(1),
        times.sum(1) / 100,
        times.max(1) / 100,
        recent / 100,
        times[:, -1] / 100,
        hp <= recent,
        hp <= 2 * recent,
        (hp <= recent) * np.exp(-last / 6),
        (hp <= 2 * recent) * np.exp(-last / 6),
        hp < 25,
        hp < 50,
        np.minimum(hp / recent.clip(min=1), 4) / 4,
    ]
    print("risk", age, n, {k: int(v.sum()) for k, v in outcomes.items()}, flush=True)


def move(b, c):
    velocity = eye(b) - eye(c)
    velocity[:, 2] = 0
    return velocity * 120 / norm(velocity).clip(min=60)[:, None]


def physical(t):
    a = t["anchor"]
    b = t["injured"][:, -1]
    prev = t["injured"][:, -2]
    origin = eye(a)
    g = t["g"]
    yaw = np.deg2rad(a[:, 3, None] + BEARING)
    direction = np.stack((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)), axis=-1)
    points = (origin[:, None] + direction * REACH[None, :, None]).astype("f")
    h = eye(t["track"][:, -1])
    here = eye(b)
    shift = move(b, prev)
    prior_shift = move(t["injured"][:, 1], t["injured"][:, 0])
    right = np.c_[shift[:, 1], -shift[:, 0], shift[:, 2]].astype("f")
    variants = dict(now=shift * 0, ahead=shift, back=-shift, prior=prior_shift, right=right, entry=-prior_shift)
    seen = {k: np.zeros(points.shape[:2], np.float32) for k in variants}
    opened = np.zeros(points.shape[:2], bool)
    access = np.zeros((len(h), len(REACH)), bool)
    maps = t["frame"]["map"].to_numpy()
    for arena in np.unique(maps):
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)

        def cast(q, targets, scene=scene):
            return clear(scene, np.repeat(q, len(REACH), axis=0), targets.reshape(-1, 3)).reshape(len(q), -1)

        ix = np.where(maps == arena)[0]
        opened[ix] = cast(origin[ix], points[ix])
        actor = np.where(maps[g] == arena)[0]
        access[actor] = cast(h[actor], points[g[actor]])
        waist = b[ix, :3].copy()
        waist[:, 2] += 32
        for name, drift in variants.items():
            if name == "now":
                path = np.ones(len(ix), bool)
            else:
                path = (norm(drift[ix]) > 0.5) & clear(scene, waist, waist + drift[ix])
                seen[name][ix] = seen["now"][ix]
            q = ix[path]
            if len(q) == 0:
                continue
            top = here[q] + drift[q]
            chest = top.copy()
            chest[:, 2] -= 21
            line = points[q]
            # Shoulder offset perpendicular to each cell's bearing.
            side = (
                np.stack((-direction[q, :, 1], direction[q, :, 0], np.zeros_like(direction[q, :, 0])), axis=-1).astype(
                    "f"
                )
                * 11
            )
            head = cast(top, line)
            value = head.astype("f")
            for sign in (-1, 1):
                start = (chest[:, None] + side * sign).reshape(-1, 3)
                value += clear(scene, start, line.reshape(-1, 3)).reshape(len(q), -1)
            seen[name][q] = value / 3
        del mesh, scene, tri
    return points, opened, access, seen


def features(t):
    points, opened, access, seen = physical(t)
    n = t["size"]
    g = t["g"]
    start = t["begin"]
    a = t["anchor"]
    b = t["injured"][:, -1]
    pre = t["injured"][:, 1]
    x = t["track"][:, -1]
    old = t["track"][:, -2]
    diff = points - eye(b)[:, None]
    yaw = angle(diff)
    facing = np.exp(-dist(yaw, b[:, 3, None]) / 14)
    vf = t["vnow"][:, 6, None]
    hp = b[:, 5] / 100
    v = t["victim"]
    base = np.c_[
        np.ones(len(n)),
        n,
        t["other"],
        t["side"],
        n == 1,
        t["other"] == 1,
        n + 1 == t["other"],
        np.sign(n + 1 - t["other"]),
        t["clock"] / 100,
        body(a, pre, v),
    ]
    response = np.c_[base, body(b, a, t["vnow"])] if t["age"] else base
    before = np.c_[base, opened]
    update = np.c_[response, opened, facing.reshape(-1, 10, 4).mean(2), (vf * facing).reshape(-1, 10, 4).max(2)]
    context = np.c_[response, t["damage"]]
    gap = eye(b[g]) - eye(x)
    near = np.exp(-norm(gap) / 600)
    close = np.exp(-dist(angle(gap), x[:, 3]) / 35)
    parallel = np.cos(np.deg2rad(x[:, 3] - b[g, 3]))
    bits = np.c_[near, near * close, parallel * near, near * t["now"][:, 6], body(x, old, t["now"])]
    support = np.c_[np.maximum.reduceat(bits, start, axis=0), np.add.reduceat(bits, start, axis=0) / n[:, None]]
    sub = points[g] - eye(x)[:, None]
    attack = access * np.exp(-dist(angle(sub), x[:, 3, None]) / 18)
    team = np.maximum.reduceat(attack, start, axis=0)
    loud = np.maximum.reduceat(attack * t["now"][:, 6, None], start, axis=0)
    other = np.maximum.reduceat(attack * near[:, None], start, axis=0)
    fresh = seen["now"]
    static = np.stack(
        [
            opened,
            facing,
            facing * vf,
            opened * facing,
            fresh,
            fresh > 0,
            fresh * facing,
            fresh * opened,
            np.exp(-norm(diff) / 800),
            fresh * hp[:, None],
            np.abs(fresh - opened),
        ],
        axis=-1,
    )

    def flight(next_sight):
        lost = opened * (1 - next_sight)
        away = (fresh - next_sight).clip(min=0)
        return np.stack(
            [
                next_sight,
                next_sight > 0,
                lost,
                away,
                (next_sight - fresh).clip(min=0),
                facing * away,
                next_sight * hp[:, None],
                next_sight * opened,
                next_sight * facing,
                away * vf,
            ],
            axis=-1,
        )

    ally = np.stack(
        [team, loud, other, team * fresh, team * facing, team * opened, team * (1 - fresh), loud * fresh], axis=-1
    )
    weighted = np.exp(-np.abs(BEARING) / 10)[None, :] * (0.2 + 0.8 * opened)
    weighted /= weighted.sum(1, keepdims=True)
    focus = np.einsum("nk,nkd->nd", weighted, static)
    ordinary = np.c_[context, support, focus]
    dense = np.c_[support, focus]
    t.update(
        drift=norm(move(b, t["injured"][:, -2])), near=np.maximum.reduceat(near, start), recent=t["vnow"][:, 6] > 0
    )
    pocket = flight(np.minimum(seen["ahead"], seen["back"]))
    return dict(
        base=base,
        context=context,
        current=np.c_[response, dense],
        rhythm=ordinary,
        before=before,
        update=update,
        static=static,
        ahead=flight(seen["ahead"]),
        back=flight(seen["back"]),
        prior=flight(seen["prior"]),
        ally=ally,
        entry=flight(seen["entry"]),
        right=flight(seen["right"]),
        pocket=pocket,
    )


def location(t, f):
    ids = t["group"]
    folds = t["folds"]
    y = np.eye(40)[t["label"]].reshape(-1, 10, 4)
    response = np.c_[y.sum(2), y.sum(1)]
    p = {s: {} for s in folds}
    for name in ("before", "update"):
        out = ridge(f[name], response, t["size"] > 0, ids, folds, 65, True)
        for split, a in out.items():
            weight = a[:, :10, None].clip(0.001, 1) * a[:, None, 10:].clip(0.001, 1)
            weight = weight.reshape(len(a), 40)
            p[split][name] = weight / weight.sum(1, keepdims=True)
    return p


def branches(t, f, y):
    # Realized roles are observed only for training observations. Four
    # outcomes are mutually exclusive. The final category is other survival.
    n = t["size"]
    context = np.c_[
        np.ones(len(n)),
        t["side"],
        n / 4,
        t["other"] / 4,
        n == 1,
        t["other"] == 1,
        n + 1 == t["other"],
        np.sign(n + 1 - t["other"]),
        t["clock"] / 100,
    ]
    role = t["outcomes"]
    idle = role["quiet"] & ~role["saved"] & ~role["self"]
    actual = np.c_[role["death"], role["saved"], role["self"], idle]
    assert (actual.sum(1) <= 1).all()
    branch = np.c_[actual, ~actual.any(1)].argmax(1)
    rows = np.eye(5)[:, :4]
    levels = (context[:, None, None, :] * rows[None, :, :, None]).reshape(len(n), 5, -1)
    means = given(f["rhythm"], levels, branch, y[:, -2, None], n > 0, t["group"], t["folds"], 70, True)
    return means


def fit(t, f):
    n = t["size"]
    group = t["group"]
    folds = t["folds"]
    targets = t["outcomes"]
    stay = targets["quiet"] & ~targets["saved"] & ~targets["self"]
    y = np.column_stack([*targets.values(), stay]).astype(float)
    probs = location(t, f)
    result = {}
    for key in ("base", "context", "current", "rhythm"):
        law = ridge(f[key], y, n > 0, group, folds, 70, True)
        for s, out in law.items():
            result[s, key] = out.clip(0, 1)

    def take(a, b):
        return np.einsum("nk,nkd->nd", a, b).clip(0, 1)

    keys = ["static", "noaid", "cover", "back", "prior", "entry", "right", "pocket", "both"]
    for name in keys:
        parts = [f["static"]]
        if name != "static":
            parts.append(f["ahead"] if name in ("noaid", "cover", "both") else f[name])
        if name == "both":
            parts.append(f["back"])
        if name != "noaid":
            parts.append(f["ally"])
        latent = np.concatenate(parts, axis=-1)
        conditional = given(f["rhythm"], latent, t["label"], y, n > 0, group, folds, 70, True)
        for s, law in conditional.items():
            z = probs[s]["update"]
            result[s, name] = take(z, law)
            if name == "cover":
                result[s, "early"] = take(probs[s]["before"], law)
                result[s, "flat"] = law.mean(1).clip(0, 1)
                shifted = z.reshape(-1, 10, 4)[:, (-np.arange(10)) % 10, :].reshape(-1, 40)
                result[s, "mirror"] = take(shifted, law)
                t["flight_" + s] = np.einsum("nk,nk->n", z, f["ahead"][:, :, 3])
                t["retreat_" + s] = np.einsum("nk,nk->n", z, f["back"][:, :, 3])
                t["hold_" + s] = np.einsum("nk,nk->n", z, f["ally"][:, :, 0])
    if "stale" in f:
        original = f["stale"]
        latent = np.concatenate([original[k] for k in ("static", "ahead", "ally")], axis=-1)
        held = given(original["rhythm"], latent, t["label"], y, n > 0, group, folds, 70, True)
        for s, law in held.items():
            result[s, "stale"] = take(probs[s]["before"], law)
        # How much of the refresh is personal damage timing alone?
        plain = np.c_[original["rhythm"], t["damage"], t["injured"][:, -1, 5] / 100]
        for s, yhat in ridge(plain, y, n > 0, group, folds, 70, True).items():
            result[s, "new_hp"] = yhat.clip(0, 1)
    prices = branches(t, f, y)
    for s in folds:
        for key in ("cover", "rhythm"):
            a = result[s, key].copy()
            lost = a[:, 0]
            survivor = a[:, [4, 5, -1]]
            survivor *= np.minimum(1, (1 - lost) / survivor.sum(1).clip(min=1e-6))[:, None]
            weight = np.c_[lost, survivor, (1 - lost - survivor.sum(1)).clip(min=0)]
            np.testing.assert_allclose(weight.sum(1), 1, atol=1e-6)
            a[:, -2] = take(weight, prices[s])[:, 0]
            result[s, "price_" + key] = a
    return result


def markers():
    with np.load(OUT / "refugeline-local.npz") as f:
        lines = dict(f)
    with np.load(OUT / "refugegrid-local.npz") as f:
        for k in ("off", "tick", "r"):
            np.testing.assert_array_equal(lines[k], f[k])
        x = f["x"]
        lines["victim"] = x[np.arange(len(x)), :, f["j"]][:, :, [0, 1, 5]]
    return lines


def alerts(t, p, task, model, m, out):
    y = t["outcomes"][task]
    thresholds = dict(death=[0.65, 0.80], escape=[0.25, 0.4], saved=[0.1, 0.2], quiet=[0.6, 0.75])
    for cutoff in thresholds[task]:
        ordering = np.lexsort((-p, t["tick"], t["r"]))
        ids = ordering[m[ordering] & (p[ordering] >= cutoff)]
        ids = ids[np.unique(t["r"][ids], return_index=True)[1]]
        if not len(ids):
            continue
        answer = ids[y[ids]]
        tick = t[dict(death="fatal", escape="vanish", saved="helper", quiet="fatal")[task]]
        lag = tick[answer] - t["age"]
        out.append(
            dict(
                age=t["age"],
                split="strict",
                model=model,
                task=task,
                scope="call",
                cut=cutoff,
                n=len(ids),
                events=len(answer),
                expected=p[ids].sum(),
                won=t["win"][ids].sum(),
                lead=np.median(lag) / 64 if len(answer) and task != "quiet" else np.nan,
                second=(lag >= 64).sum() if task != "quiet" else np.nan,
            )
        )


def examples(t, b):
    z = t["outcomes"]
    pref = b["strict", "cover"]
    escape = pref[:, 2]
    delta = b["strict", "back"][:, 2] - escape
    move = t["speed"] >= 16
    for k, take, p in (
        ("help", z["saved"] & z["aid"], pref[:, 4]),
        ("return", z["escape"] & t["backtrack"] & move, delta),
        ("other", ~z["escape"] & z["death"] & move, delta),
        ("miss", ~z["death"] & z["saved"], pref[:, 0]),
    ):
        ids = np.where(take)[0]
        if not len(ids):
            continue
        r = ids[p[ids].argmax()]
        print(
            t["age"],
            k,
            t["frame"].iloc[r]["demo"],
            t["frame"].iloc[r]["round"],
            t["r"][r],
            t["tick"][r],
            slot(t["k"][r]),
            slot(t["v"][r]),
            t["injured"][r, -1, 5],
            "death escape saved",
            np.round(pref[r, [0, 2, 4]], 4),
            "back",
            np.round(b["strict", "back"][r, [0, 2]], 4),
            "aid kill next death cover",
            [int(t[f][r]) for f in ("first", "helper", "again", "fatal", "vanish")],
            "won",
            t["win"][r],
            flush=True,
        )


def audit(t, b, out):
    forward = t["flight_strict"]
    back = t["retreat_strict"]
    support = t["hold_strict"]
    moving = t["speed"] >= 16
    event = t["outcomes"]
    groups = dict(
        early=t["early"],
        no_early=~t["early"],
        alone=support <= 0.05,
        help=support >= 0.45,
        moving=moving,
        ahead_only=moving & (forward >= 0.3) & (back <= 0.1),
        back_only=moving & (forward <= 0.1) & (back >= 0.3),
        both=moving & (forward >= 0.3) & (back >= 0.3),
        neither=moving & (forward <= 0.1) & (back <= 0.1),
    )
    for scope, m in groups.items():
        if not m.any():
            continue
        for j, task in enumerate(event):
            if task not in ("death", "quiet", "escape", "saved", "aid", "win"):
                continue
            y = event[task]
            old = b["strict", "cover"][:, j]
            score = b["strict", "back"][:, j]
            gain = (y - old)[m]
            out.append(
                dict(
                    age=t["age"],
                    split="strict",
                    scope=scope,
                    model="audit",
                    task=task,
                    n=m.sum(),
                    events=y[m].sum(),
                    expected=old[m].sum(),
                    back_expected=score[m].sum(),
                    reversal=t["backtrack"][m].sum(),
                    continue_count=t["follow"][m].sum(),
                    reversed_event=(t["backtrack"] & y)[m].sum(),
                    followed_event=(t["follow"] & y)[m].sum(),
                    residual=gain.mean(),
                    **stats(t["frame"].iloc[m], gain),
                )
            )


def score(t, b, out):
    members = t["size"] > 0
    for split in t["folds"]:
        for j, (task, y) in enumerate(t["outcomes"].items()):
            comparisons = [
                ("cover", "rhythm"),
                ("cover", "static"),
                ("cover", "noaid"),
                ("rhythm", "current"),
                ("back", "cover"),
            ]
            if t["age"] and task in ("death", "escape", "quiet", "aid", "saved", "win"):
                comparisons += [("cover", "stale"), ("cover", "new_hp"), ("new_hp", "stale")]
            if task in ("death", "escape", "quiet", "win"):
                comparisons += [
                    ("cover", "base"),
                    ("cover", "context"),
                    ("cover", "early"),
                    ("both", "cover"),
                    ("pocket", "cover"),
                ]
                if split == "strict":
                    comparisons += [
                        ("cover", "flat"),
                        ("cover", "mirror"),
                        ("cover", "prior"),
                        ("back", "right"),
                        ("back", "entry"),
                        ("back", "static"),
                        ("both", "back"),
                    ]
                if task == "win":
                    comparisons += [("price_cover", "cover"), ("price_rhythm", "rhythm"), ("price_cover", "rhythm")]
            if task in ("death", "quiet", "escape", "saved") and split == "strict":
                for name in ("rhythm", "cover", "back"):
                    alerts(t, b[split, name][:, j], task, name, members, out)
            for name, ref in comparisons:
                estimated = b[split, name][:, j]
                original = b[split, ref][:, j]
                assert np.isfinite(estimated).all() and np.isfinite(original).all()
                old = (y - original) ** 2
                new = (y - estimated) ** 2
                masks = dict(all=members)
                if (
                    split == "strict"
                    and task in ("death", "escape")
                    and (name, ref) in (("cover", "rhythm"), ("back", "cover"))
                ):
                    masks.update(moving=t["speed"] >= 16, quiet=~t["recent"], five=(t["size"] == 4) & (t["other"] == 5))
                for group, m in masks.items():
                    gain = (old - new)[m]
                    out.append(
                        dict(
                            age=t["age"],
                            split=split,
                            scope="score_" + group,
                            task=task,
                            model=name,
                            ref=ref,
                            n=m.sum(),
                            events=y[m].sum(),
                            expected=estimated[m].sum(),
                            old=old[m].mean(),
                            score=new[m].mean(),
                            gain=gain.mean(),
                            **stats(t["frame"].iloc[m], gain),
                        )
                    )
    examples(t, b)
    audit(t, b, out)


def main():
    data = dataset()
    lines = markers()
    rows = []
    for age in (0, 16, 32):
        t = build(data, age)
        annotate(t, data, lines)
        f = features(t)
        idx = pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "k", "v")])
        if not age:
            first = idx
            frozen = {k: f[k] for k in ("rhythm", "static", "ahead", "ally", "before")}
        else:
            lookup = first.get_indexer(idx)
            assert lookup.min() >= 0
            np.testing.assert_array_equal(f["before"], frozen["before"][lookup])
            f["stale"] = {k: x[lookup] for k, x in frozen.items()}
        preds = fit(t, f)
        score(t, preds, rows)
        del f, t, preds
    pd.DataFrame(rows).to_csv(OUT / "garnetcue.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
