"""Kalmia. Will defenders get a defuse started and convert it?

Primary before scoring. Equal blend of Jasmine Finish and a defuse
pathway forecast vs Finish on the same strict development postplant
gun-kill clocks. Train on kill clocks and the separate regular Fuse
postplant landmarks from legal training demos only. Estimate the chance
of a CT defuse flag now or later before round end. Given this event,
predict whether any T remains when the first such flag is observed,
then estimate conversion to CT victory with or without that opposition.
These are observed flag paths, not intention or outcomes of interventions.
Do not condition test clocks on future survival or attempt. The only
deterministic path occurs when already defusing and a T is alive now.

All current HP, inventory, kit, armor and gun status come from the exact
pause. Track postplant routes and linear approach from up to two seconds
before, carrying the plant pose backward when younger. Physical arrival
assumes travel at 225 units/s and 5s or 10s defuses. T interruption uses
current facing and static rays to nine torso points around the planting
player with an approximate smoke obstruction. No claim about actual sight,
audibility, access or the exact bomb location. Death, withdrawal, kit
changes and deliberate saves can invalidate physical timing assumptions.

Clock omits motion and T pressure. Advance adds CT movement and timing,
Pressure adds likely T interruption. Direct predicts the round itself.
Static drops T and CT movement, Turnback reverses approach, Kit rotates current
kits among living defenders without changing totals. Kill omits regular
training rows. All alternatives refit. One first kill per round with ties
by input order. Paired series intervals omit model selection and refit
uncertainty. Panels overlap and contain only development rounds.

Exploratory tests after seeing the primary and first-clock results.
Clash supplements Pressure with clear T vs CT angles, mutual coverage,
and approaching groups near the bomb. Diff transfers half of the
Pressure minus Clock change to Finish. Contact does the same for Clash.
Halfway averages Finish and Pressure only on the first active clock in
each round, retaining Finish thereafter. Its selection is post hoc.
Clash is a replay estimate using positions, not observed perceptions.
Comparisons to Turnback involve a refitted model able to reverse a sign.
Track adds T and CT deaths since plant and in the last two seconds,
HP changes, age since latest casualty and plant-to-current approach.
Regular trains the same Pressure path on periodic observations alone.
Matched_first and Matched_repeat give both scopes the same histogram of
T and CT counts, side making the kill, and 10s age bin. Within a cell
use all clocks of each group and set total cell mass to the smaller
sample count. These retrospective standardizations are scoring checks
only. They cannot establish a causal advantage of first-clock forecasts.
Training regular landmarks and kill clocks overlap by round.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from fuseclock16 import rounds
from gapfresh16 import rotate
from gaprecovery16 import geometry
from gentianvalue16 import ITEM, OUT, design, development, evaluate, first, fit, intercept, read
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

SPLITS = ("strict", "teams", "maps", "extra")


def load():
    d = development()[0]
    z = read()
    with np.load(OUT / "fuseclock-local.npz") as f:
        start = np.full(len(d), np.inf)
        start[f["r"]] = f["tick"]
    with np.load(OUT / "jasminevalue-strict-local.npz") as f:
        j = f["idx"]
        np.testing.assert_array_equal(z["kills"][j], f["kills"])
    ix = j[z["tick"][j] >= start[z["r"][j]]]
    assert len(ix) == 1537
    with np.load(ITEM) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        x = np.concatenate([z["x"][ix, 1], f["fields"][ix, :, 3, None]], axis=2)
    with np.load(OUT / "fusepulse-local.npz") as f:
        r = np.r_[z["r"][ix], f["r"]]
        tick = np.r_[z["tick"][ix], f["tick"]]
        x = np.concatenate([x, f["x"][:, -1]]).astype(float)
    live = x[:, :, 5] > 0
    assert live[:, :5].any(1).all() and live[:, 5:].any(1).all()
    age = (tick - start[r]) / 64
    label = np.zeros(len(r), bool)
    contested = np.zeros(len(r), bool)
    wait = np.full(len(r), -1.0)
    bomb = np.zeros((len(r), 3))
    pos = np.zeros((len(r), 5, 10, 3))
    elapsed = np.zeros((len(r), 10))
    cues = np.zeros((len(r), 10, 3))
    track = np.zeros((len(r), 2, 6))
    seen = np.zeros(len(r), int)
    for key, begin, mark, frame, ev in rounds(d):
        sel = np.flatnonzero(r == key)
        if len(sel) == 0:
            continue
        for t in np.flatnonzero((frame == 0).all((1, 2))):
            if t > 0:
                frame[t] = frame[t - 1]
        active = (frame[:, 5:, 0] > 0) & (frame[:, 5:, 1] > 0)
        attempted = np.flatnonzero(active.any(1))
        for q in sel:
            a = int(tick[q] - begin)
            assert 0 <= a < len(frame) - 1
            seen[q] += 1
            bomb[q] = mark
            np.testing.assert_array_equal(frame[a, :, 0], x[q, :, 5])
            pos[q] = frame[(a - np.array([128, 64, 32, 16, 0])).clip(0), :, 2:5]
            np.testing.assert_allclose(pos[q, -1, live[q]], x[q, live[q], :3], atol=0.05)
            for v in np.flatnonzero(active[a]):
                before = np.flatnonzero(~active[: a + 1, v])
                elapsed[q, 5 + v] = (a - (before[-1] + 1 if len(before) else 0)) / 64
            lo = max(0, a - 63)
            cues[q] = ev[lo : a + 1, :, [4, 6, 1]].any(0)
            # Compare with the plant and recent two seconds, at most to now.
            old = max(a - 128, 0)
            for side, sl in enumerate([slice(0, 5), slice(5, 10)]):
                alive = live[q, sl]
                hp = frame[: a + 1, sl, 0]
                beg = np.linalg.norm(frame[0, sl, 2:5] - mark, axis=1)
                cur = np.linalg.norm(frame[a, sl, 2:5] - mark, axis=1)
                fell = np.where((hp[1:] <= 0) & (hp[:-1] > 0))[0]
                gap = a - 1 - fell.max() if len(fell) else 9999
                track[q, side] = [
                    (hp[0] > 0).sum() - alive.sum(),
                    (hp[old] > 0).sum() - alive.sum(),
                    ((hp[old] - hp[-1]) * alive).sum() / 100,
                    np.exp(-gap / 96),
                    ((beg - cur) * alive).sum() / 500,
                    ((beg - cur) * alive).max() / 500,
                ]
            # Only labels use the upcoming stream.
            b = attempted[attempted >= a]
            if len(b):
                label[q] = True
                contested[q] = (frame[b[0], :5, 0] > 0).any()
                wait[q] = (b[0] - a) / 64
    np.testing.assert_array_equal(seen, 1)
    actual = (live & (x[:, :, 12] > 0)).any(1)
    np.testing.assert_array_equal(actual, wait == 0)
    ct = 1 - d.win.to_numpy(float)[r]
    print(
        "kill and regular landmarks, flags, contested, missed CT wins",
        len(ix),
        len(r) - len(ix),
        label.sum(),
        contested.sum(),
        ct[~label].sum(),
        flush=True,
    )
    line, route, _ = geometry(d, r, pos, bomb)
    frame = d.iloc[r].reset_index(drop=True).copy()
    frame["seconds"] = (tick - np.r_[z["start"][ix], np.zeros(len(r) - len(ix))]) / 64
    with np.load(OUT / "fuseupdate-local.npz") as f:
        np.testing.assert_array_equal(f["tick"], tick[len(ix) :])
        np.testing.assert_array_equal(f["r"], r[len(ix) :])
        frame.loc[len(ix) :, "seconds"] = f["clock"]
    return dict(
        kills=z["kills"][ix],
        ix=ix,
        r=r,
        tick=tick,
        age=age,
        x=x,
        live=live,
        flag=label,
        contested=contested,
        ct=ct,
        actual=actual,
        wait=wait,
        elapsed=elapsed,
        cues=cues,
        bomb=bomb,
        pos=pos,
        line=line,
        route=route,
        frame=frame,
        d=d,
        track=track,
    )


def lanes(z):
    smoke = clouds(z["frame"])
    rays = np.zeros((len(smoke), 5, 9))
    angle = np.arange(8) * np.pi / 4
    offsets = np.r_[[[0, 0, 0]], np.c_[np.cos(angle), np.sin(angle), np.zeros(8)] * 42]
    for m, idx in z["frame"].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        row, j = np.where(z["live"][idx, :5])
        q = idx[row]
        eye = z["x"][q, j, :3].copy()
        eye[:, 2] += 64 - 18 * z["x"][q, j, 11]
        for k, delta in enumerate(offsets):
            target = z["bomb"][q] + delta + [0, 0, 45]
            rays[q, j, k] = clear(scene, eye, target) & ~obscured(smoke, q, eye, target)
        del mesh, scene, tri
    return rays


def features(z):
    x = z["x"]
    live = z["live"]
    n = len(x)
    row = np.arange(n)
    p = z["pos"]
    line = z["line"]
    nav = z["route"]
    rays = lanes(z)
    t = live[:, :5]
    c = live[:, 5:]
    age = z["age"]
    left = 40 - age
    dist = line[:, -1]
    route = nav[:, -1]
    cool = (left - 8).clip(-5, 20)
    use = (x[:, :, 12] > 0) & live
    kit = (x[:, :, 15] > 0) & live
    active = use[:, 5:]
    using = active.any(1)
    v = z["bomb"][:, None, :2] - x[:, :, :2]
    face = np.cos(np.deg2rad(x[:, :, 3]) - np.arctan2(v[..., 1], v[..., 0]))
    direct = np.exp(-dist / 700)
    reach = np.exp(-route / 750)

    # Average the geometric change and a clipped nav change to suppress jumps.
    def progress(k, h):
        l = (line[:, k] - dist) / (250 * h)
        d = (nav[:, k] - route) / (250 * h)
        return (0.65 * l + 0.35 * d.clip(-1, 1)).clip(-1, 1)

    long = progress(0, 2)
    advance = progress(1, 1)
    now = progress(2, 0.5)
    speed = np.linalg.norm(p[:, -1, :, :2] - p[:, 2, :, :2], axis=2).clip(max=130) / 125

    def teams(a):
        return (a * live).reshape(n, 2, 5).sum(2)

    qty = teams(live)
    ct = qty[:, 1]
    ts = qty[:, 0]
    held = teams(kit)
    armed = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    own = z["cues"]
    cost = x[:, :, 7] / 5000
    hp = x[:, :, 5] / 100
    material = np.sqrt(hp.clip(0, 1)) * (0.45 + 0.55 * cost.clip(0, 1))
    pulse = row < len(z["ix"])
    base = np.c_[
        pulse,
        qty,
        ct - ts,
        np.tanh(ct - ts),
        ct == 1,
        ts == 1,
        teams(hp),
        teams(cost),
        teams(material),
        age,
        cool,
        age * ct,
        age * ts,
        age * (ct - ts),
        held[:, 1],
        using,
        z["elapsed"].max(1),
    ]
    peer = rotate(live)
    near = reach[:, :5] * t
    ready = armed[:, :5] & (x[:, :5, 14] <= 0)
    seen = rays.mean(2)
    fitted = seen * ready * (0.2 + 0.8 * np.clip(face[:, :5], 0, 1) ** 3)
    attention = (0.2 + 0.8 * fitted) * near
    angle = np.arctan2(v[:, :5, 1], v[:, :5, 0])
    width = 1 - np.cos(angle[:, :, None] - angle[:, None, :])
    flank = np.max(width * fitted[:, :, None] * fitted[:, None], axis=(1, 2))

    def assemble(status, key):
        tool = status[:, 5:]
        path = route[:, 5:]
        arrival = np.maximum(0, (path - 55) / 225)
        duration = np.where(tool, 5.0, 10.0)
        done = np.where(active, np.maximum(0.05, duration - z["elapsed"][:, 5:]), arrival + duration)
        done = np.where(c, done, 100)
        slack = left[:, None] - done
        feasibility = expit(slack / 1.5) * c
        mass = feasibility.sum(1)
        pick = done.argmin(1)
        fastest = done.min(1)
        limit = left - fastest
        lead = row, pick
        timer = np.c_[
            base,
            teams(direct),
            teams(reach),
            limit.clip(-10, 16),
            expit(-limit / 2),
            limit <= 0,
            mass,
            mass / ct,
            arrival[lead],
            duration[lead],
            tool[lead],
            reach[:, 5:][lead],
            hp[:, 5:][lead],
            using * tool[lead],
            reach[:, 5:][lead] * age,
            (feasibility * reach[:, 5:]).sum(1),
            mass - ts,
        ]
        if key == "clock":
            return timer
        sign = -1 if key == "turnback" else 1
        momentum = (0.6 * now + 0.3 * advance + 0.1 * long) * sign
        if key == "static":
            momentum = np.zeros_like(momentum)
        move = momentum[:, 5:]
        rush = move * feasibility
        project = expit((slack + move) / 1.5) * c
        push = np.exp(-np.maximum(0, path - 280 * move) / 500) * feasibility
        forcing = push * (0.6 + 0.4 * face[:, 5:])
        if key == "static":
            move_block = np.empty((n, 0))
        else:
            move_block = np.c_[
                move[lead],
                (rush).sum(1),
                rush.max(1),
                rush.min(1),
                (advance[:, 5:] * sign * feasibility).sum(1),
                (long[:, 5:] * sign * feasibility).sum(1),
                (move * feasibility * face[:, 5:]).sum(1),
                move[lead] * limit.clip(-3, 10),
                (speed[:, 5:] * feasibility).sum(1),
                project.sum(1),
                push.max(1),
                push.sum(1),
                forcing.sum(1),
            ]
        approach = np.c_[timer, move_block, face[:, 5:][lead], (face[:, 5:] * feasibility).sum(1)]
        if key == "advance":
            return approach
        eta = nav[:, -1, :5] / 225
        intercept_time = np.maximum(0, eta - momentum[:, :5] - 1.5)
        stopper = np.where(seen > 0, 0.33, intercept_time + 0.5)
        contact = expit((fastest[:, None] - stopper) / 1.25) * t
        budget = np.clip(fastest, 0, 15)
        busy = (own[:, :5, 0] * t * near).sum(1)
        exposure = fitted.sum(1)
        threat = np.c_[
            near.max(1),
            attention.sum(1),
            attention.max(1),
            exposure,
            flank,
            fitted.max(1),
            (seen * t).sum(1),
            (contact).sum(1),
            contact.sum(1) * mass,
            contact.max(1),
            armed[:, 5:][lead],
            teams(own[:, :, 0]),
            teams(own[:, :, 1]),
            busy,
            (fitted * own[:, :5, 0]).sum(1),
            exposure * using,
            exposure * budget,
            (hp[:, :5] * near).sum(1),
            (momentum[:, :5] * near).sum(1),
            busy * mass,
            (forcing.sum(1) - attention.sum(1)) * budget,
        ]
        return np.c_[approach, threat]

    result = {key: assemble(kit, key) for key in ["clock", "advance", "pressure", "turnback", "static"]}
    result["kit"] = assemble(kit[row[:, None], peer], "kit")
    # Stronger pressure control with simultaneous T and CT action.
    from competition16 import degrees
    from recoverfield16 import rays as pair_rays

    wall, veil = pair_rays(z["frame"], x, z["frame"].seconds.to_numpy())
    angle = degrees(x)
    active_actor = (x[:, :, 14] <= 0) & armed & live
    trigger = (wall & ~veil) * active_actor[:, :, None] * np.exp(-angle / 15)
    forward = trigger[:, :5, 5:]
    back = trigger[:, 5:, :5].transpose(0, 2, 1)
    fire = own[:, :, 0]
    exposed = (forward * (1 - back)).max(1)
    counter = (back * (1 - forward)).max(2)
    hazard = exposed * (0.25 + 0.75 * reach[:, 5:])
    opportune = counter * (0.25 + 0.75 * near)
    toward = live[:, 5:] & (advance[:, 5:] > 0.25)
    away = live[:, 5:] & (advance[:, 5:] < -0.25)
    engage = np.c_[
        exposed.sum(1),
        counter.sum(1),
        exposed.max(1),
        counter.max(1),
        hazard.sum(1),
        opportune.sum(1),
        (hazard * kit[:, 5:]).sum(1),
        (forward * fire[:, :5, None]).sum((1, 2)),
        (back * fire[:, None, 5:]).sum((1, 2)),
        (exposed * active).sum(1),
        (exposed * advance[:, 5:]).sum(1),
        (forward.sum(1) - forward.max(1)).sum(1),
        (back.sum(2) - back.max(2)).sum(1),
        (exposed * hp[:, 5:]).sum(1),
        (counter * hp[:, :5]).sum(1),
        toward.sum(1),
        away.sum(1),
        (toward & kit[:, 5:]).sum(1),
        (toward * direct[:, 5:]).sum(1),
        (away * direct[:, 5:]).sum(1),
    ]
    result["clash"] = np.c_[result["pressure"], engage]
    result["track"] = np.c_[result["clash"], z["track"].reshape(n, -1)]
    assert all(np.isfinite(x).all() for x in result.values())
    return result


def pathway(m, labels, u, v, ridge=75):
    flag, contest, ct, using = labels
    alive = u & flag
    converted = ct[alive]

    def predict(mask, t):
        if not mask.any() or np.unique(t[mask]).size < 2:
            return np.full(v.sum(), (t[mask].sum() + 1) / (mask.sum() + 2))
        return expit(m[v] @ fit(m[mask], t[mask].astype(float), ridge))

    p = predict(u, flag)
    q = predict(alive, contest)
    p[using[v]] = 1
    q[using[v]] = 1
    # A common slope with two intercepts, letting contested defuses differ.
    design1 = np.c_[m[alive], 4 * contest[alive]]
    b = fit(design1, converted, 50)
    lin = m[v] @ b[:-1]
    win = (1 - q) * expit(lin) + q * expit(lin + 4 * b[-1])
    return 1 - p * win, p, p * q, predict(u, ct)


def panel(z, raw, s):
    r = z["r"]
    kills = z["kills"]
    n = len(kills)
    with np.load(OUT / f"jasminevalue-{s}-local.npz") as f:
        j = np.searchsorted(f["idx"], z["ix"])
        ix = np.flatnonzero((j < len(f["idx"])) & (f["idx"][j.clip(max=len(f["idx"]) - 1)] == z["ix"]))
        np.testing.assert_array_equal(kills[ix], f["kills"][j[ix]])
        finish = f["finish"][j[ix]]
        cross = f["cross"][j[ix]]
    with np.load(OUT / "islegrid-local.npz") as f:
        i = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][i], r)
        tr = f[s + "_train"][:, i]
        te = f[s + "_test"][:, i]
    np.testing.assert_array_equal(ix, np.flatnonzero(te[:, :n].any(0)))
    masks = (z["flag"], z["contested"], z["ct"], z["actual"])
    prob = {name: {} for name in ["win", "attempt", "opposed"]}
    marks = np.zeros(len(ix))
    for u, test in zip(tr, te, strict=True):
        if not test[ix].any():
            continue
        assert not (u & test).any()
        assert not np.intersect1d(r[u], r[test]).size
        v = test & (np.arange(len(r)) < n)
        keep = test[ix]
        marks[keep] += 1
        for key in [*raw, "kill", "regular"]:
            source = "pressure" if key in ["kill", "regular"] else key
            train = u & (np.arange(len(r)) < n) if key == "kill" else u
            if key == "regular":
                train = u & (np.arange(len(r)) >= n)
            m = intercept(design(raw[source], train))
            win, p, q, d = pathway(m, masks, train, v)
            for task, w in [("win", (finish[keep] + win) / 2), ("attempt", p), ("opposed", q)]:
                prob[task].setdefault(key, np.zeros(len(ix)))[keep] = w
            if key == "pressure":
                prob["win"].setdefault("direct", np.zeros(len(ix)))[keep] = (finish[keep] + 1 - d) / 2
                prob["win"].setdefault("solo", np.zeros(len(ix)))[keep] = win
    np.testing.assert_array_equal(marks, 1)
    prob["win"].update(finish=finish, cross=cross)
    win = prob["win"]
    heads = first(r[ix], z["tick"][ix], -ix)
    win["halfway"] = finish.copy()
    win["halfway"][heads] = win["pressure"][heads]
    win["diff"] = (finish + win["pressure"] - win["clock"]).clip(0.001, 0.999)
    win["contact"] = (finish + win["clash"] - win["clock"]).clip(0.001, 0.999)
    return ix, prob


def main():
    z = load()
    raw = features(z)
    rows = []
    for s in SPLITS:
        ix, prob = panel(z, raw, s)
        r = z["r"][ix]
        tick = z["tick"][ix]
        age = z["age"][ix]
        base = np.arange(len(ix))
        scopes = dict(
            post=base,
            first=first(r, tick, -ix),
            early=base[age < 25],
            late=base[age >= 25],
            inactive=base[~z["actual"][ix]],
        )
        for task, y in [("win", 1 - z["ct"]), ("attempt", z["flag"]), ("opposed", z["flag"] & z["contested"])]:
            bank = prob[task]
            for name, g in scopes.items():
                if name not in ["post", "first"] and s != "strict":
                    continue
                tests = [("clock", "pressure"), ("advance", "pressure")]
                if task == "win":
                    tests = [
                        ("finish", "pressure"),
                        ("finish", "clock"),
                        ("finish", "direct"),
                        ("direct", "pressure"),
                        *tests,
                    ]
                if task == "win":
                    tests.extend(
                        [("finish", "clash"), ("pressure", "clash"), ("finish", "diff"), ("finish", "contact")]
                    )
                    if name == "post":
                        tests.append(("finish", "halfway"))
                if name in ["first", "post"]:
                    tests.extend([("regular", "pressure"), ("clash", "track")])
                    if task == "win":
                        tests.append(("finish", "track"))
                if name == "post":
                    tests.extend([(key, "pressure") for key in ["kit", "static", "turnback", "kill"]])
                    if task == "win":
                        tests.extend([("cross", "pressure"), ("finish", "solo")])
                m = len(rows)
                evaluate(
                    rows,
                    s,
                    "kill",
                    name,
                    z["frame"].iloc[ix[g]].reset_index(drop=True),
                    y[ix[g]].astype(float),
                    {k: p[g] for k, p in bank.items()},
                    tests,
                    np.ones(len(g)),
                    task=task,
                )
                if name == "post":
                    row = rows[m]
                    print(
                        s,
                        task,
                        len(g),
                        *(round(row[a], 7) for a in ("base", "score", "gain", "low", "high", "base_ece", "ece")),
                        flush=True,
                    )
        if s == "strict":
            w = prob["win"]
            firstmark = np.isin(base, scopes["first"])
            cell = np.c_[z["live"][ix].reshape(len(ix), 2, 5).sum(2), age // 10, z["kills"][ix, 2] // 5]
            ids = np.unique(cell, axis=0, return_inverse=True)[1]
            mass = np.stack([np.bincount(ids, weights=firstmark == j) for j in (0, 1)])
            common = mass.min(0)
            for label, flag in [("matched_first", 1), ("matched_repeat", 0)]:
                g = np.flatnonzero((firstmark == flag) & (common[ids] > 0))
                weights = common[ids[g]] / mass[flag, ids[g]]
                evaluate(
                    rows,
                    s,
                    "kill",
                    label,
                    z["frame"].iloc[ix[g]].reset_index(drop=True),
                    1 - z["ct"][ix[g]],
                    {key: p[g] for key, p in w.items()},
                    [("finish", "pressure"), ("finish", "clock"), ("clock", "pressure"), ("finish", "track")],
                    weights,
                    task="win",
                )
            first_subset = scopes["first"]
            for b in first_subset[np.argsort(-abs(w["pressure"][first_subset] - w["finish"][first_subset]))[:3]]:
                j = ix[b]
                print(
                    "first example",
                    z["kills"][j],
                    z["frame"]["map"].iat[j],
                    z["frame"]["round"].iat[j],
                    age[b],
                    z["wait"][j],
                    z["contested"][j],
                    1 - z["ct"][j],
                    *(round(w[key][b], 4) for key in ["finish", "clock", "pressure", "direct", "clash", "track"]),
                )
            for b in np.argsort(-abs(w["pressure"] - w["finish"]))[:5]:
                j = ix[b]
                print(
                    "example",
                    z["kills"][j],
                    z["frame"]["map"].iat[j],
                    z["frame"]["round"].iat[j],
                    age[b],
                    z["wait"][j],
                    z["contested"][j],
                    1 - z["ct"][j],
                    *(round(w[key][b], 4) for key in ["finish", "clock", "pressure", "direct", "clash", "diff"]),
                )
    pd.DataFrame(rows).to_csv(OUT / "kalmiavalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
