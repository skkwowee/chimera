"""Do off-duel interactions matter at the end of an injury tick?

Development only. Take each fresh preplant firearm injury with its
shooter and victim both alive. Each player other than those two is
a possible off-duel participant. Mask dead players throughout. Separate
a stricter remote target requiring both participants at least 700 units
from both duelists in 3D at forecast time. Never condition on survival
after the injury. Retain all round endings and repeated events.

Use the first opposing gun death within the off-duel set in the next
192 ticks, not necessarily the first death in the round. Past damage
dealt and firing are source events. Geometry, alignment, smokes and
flash flags estimate opportunities, not actual perception or intentions.
No later poses supply predictors. Lost requires a unique first casualty
on the injured player's side. Ties and no such casualty are negative.
Win uses the same side.

Local uses roster strength, the original fight and immediate support.
Geo adds off-duel spacing, movement and isolation. Recent adds their
shots and damage over ticks -32..0. Angle uses alignment even through
walls. Wall omits orientation from its contact features. Wrong permutes
headings among remaining same-side players. Stale uses their poses and
rays 32 ticks earlier. Dry drops smoke and flash in contact features.
Full combines clear lines with flash proxies, aim and weapon readiness.
A changed flash duration must exceed the elapsed time since a prior pose.

Refits exclude both teams, event and map. Positive gains lower Brier.
Resample series or events with held forecasts fixed. Repeated injuries
can overlap. Mix learns local win odds for each casualty outcome in
training and averages over held casualty forecasts. The two ambiguous
first deaths enter the no-unique-death class in training. Rich repeats
the check on ripplegrid roster, local roles, action and utility inputs.
Alerts select the first eligible threshold crossing per round. Lead is
a correct call at least 64 ticks early. Pair and ordered use a separate
camera rule from current angles, readiness and distance. Exploratory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development
from pressmatch16 import compare
from sight16 import TriangleMesh, clear, rtcore_scene
from sklearn.linear_model import LogisticRegression
from startcover16 import clouds, obscured

CACHE = OUT / "rippleaway-local.npz"
PR = OUT / "rippleaway-pred-local.npz"
ID = np.arange(10)
OPP = ID[None] // 5 != ID[:, None] // 5


def load():
    with np.load(OUT / "refugegrid-local.npz") as f:
        off = f["off"]
        h = np.flatnonzero(off == 0)[0]
        np.testing.assert_array_equal(off[: h + 1], [-64, -32, -16, -8, -1, 0])
        raw = f["x"][:, : h + 1]
        i, j = f["i"], f["j"]
        q = np.arange(len(i))
        valid = (raw[q, h, i, 5] > 0) & (raw[q, h, j, 5] > 0)
        z = {key: f[key][valid] for key in ("r", "tick", "remaining", "start", "i", "j", "dmg")}
        z["x"] = raw[valid]
    assert len(z["r"]) == 10981
    x = z["x"]
    live = x[:, -1, :, 5] > 0
    miss = live[:, None] & (x[..., 5] <= 0)
    x[miss] = np.broadcast_to(x[:, -1:], x.shape)[miss]
    print("missing histories", miss.sum(), flush=True)
    z["live"] = live
    z["away"] = live & (z["i"][:, None] != ID) & (z["j"][:, None] != ID)
    current = x[:, -1, :, :3]
    dist = np.linalg.norm(current[:, :, None] - current[:, None], axis=-1)
    u = np.arange(len(x))
    z["far"] = z["away"] & (np.minimum(dist[u, z["i"]], dist[u, z["j"]]) >= 700)
    return z


def episodes(z):
    with np.load(OUT / "popfire-local.npz") as f:
        assert len(f["done"]) == 83
        data = f["events"]
    data = data[(data[:, 4] == 1) & (data[:, 5] <= 2)]
    assert np.all(np.diff(data[:, 0]) >= 0)
    n = len(z["r"])
    past = np.zeros((n, 10, 3), bool)
    touch = np.zeros(n, bool)
    # Fields are time to first hit, first death, side of casualty,
    # killer and casualty for all off-duel fights and the far subset.
    after = np.full((n, 2, 5), -1, int)
    after[:, :, :2] = 193
    for q, (r, tick, i, j) in enumerate(zip(z["r"], z["tick"], z["i"], z["j"], strict=True)):
        left, right = np.searchsorted(data[:, 0], [r, r + 1])
        _, t, a, b, _, kind, dmg = data[left:right].T
        dt = t - tick
        prior = (dt >= -32) & (dt <= 0)
        use = (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        hit = use & (kind == 0) & (dmg > 0)
        death = use & (kind == 1)
        assert ((dt == 0) & hit & (a == i) & (b == j)).any()
        past[q, a[prior & (a >= 0) & (kind == 2)], 0] = True
        past[q, a[prior & hit], 1] = True
        past[q, b[prior & hit], 2] = True
        future = (dt > 0) & (dt <= 192) & use
        assert not ((future & death) & (dt > z["remaining"][q])).any()
        for h, key in enumerate(("away", "far")):
            active = z[key][q]
            mask = active[a] & active[b]
            if h == 0:
                touch[q] = (prior & hit & mask).any()
            pool = future & mask
            when = dt[pool & death].min(initial=193)
            after[q, h, 0] = dt[pool & hit].min(initial=193)
            after[q, h, 1] = when
            if when > 192:
                continue
            final = pool & death & (dt == when)
            if final.sum() == 1:
                loc = np.flatnonzero(final)[0]
                after[q, h, 2:] = [int(b[loc] // 5 == j // 5), a[loc], b[loc]]
    assert not (after[:, 1, 1] < after[:, 0, 1]).any()
    print(
        "any hit, death, own, ties",
        [
            (
                int((v[:, 0] <= 192).sum()),
                int((v[:, 1] <= 192).sum()),
                int((v[:, 2] == 1).sum()),
                int(((v[:, 2] == -1) & (v[:, 1] <= 192)).sum()),
            )
            for v in after.transpose(1, 0, 2)
        ],
        flush=True,
    )
    return dict(after=after, past=past, touch=touch)


def sight(d, z):
    # Hold the current live roster fixed for the older-pose control.
    n = len(z["r"])
    frame = d.iloc[z["r"]].reset_index(drop=True)
    x = z["x"][:, [1, 5]]
    eligible = OPP & z["live"][:, :, None] & z["live"][:, None, :]
    wall = np.zeros((n, 2, 10, 10), bool)
    screen = np.zeros_like(wall)
    banks = [clouds(frame.assign(seconds=(z["tick"] + lag - z["start"]) / 64)) for lag in (-32, 0)]
    eye = x[..., :3].copy()
    body = eye.copy()
    eye[..., 2] += 64 - 18 * x[..., 11]
    body[..., 2] += 45 - 14 * x[..., 11]
    for name, ids in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        rows, i, j = np.where(eligible[ids])
        q = ids[rows]
        for h, bank in enumerate(banks):
            start = eye[q, h, i]
            end = body[q, h, j]
            ray = clear(scene, start, end) | clear(scene, start, eye[q, h, j])
            wall[q, h, i, j] = ray
            u = np.flatnonzero(ray)
            screen[q[u], h, i[u], j[u]] = obscured(bank, q[u], start[u], end[u])
        del scene, mesh, tri
    return dict(wall=wall, screen=screen)


def prepare(d):
    z = load()
    if CACHE.exists():
        with np.load(CACHE) as f:
            for k in ("r", "i", "j", "tick"):
                np.testing.assert_array_equal(z[k], f[k])
            return z | dict(f)
    rec = {k: z[k] for k in ("r", "i", "j", "tick")}
    rec.update(episodes(z), **sight(d, z))
    np.savez_compressed(CACHE, **rec)
    return z | rec


def norm(a):
    return np.linalg.norm(a, axis=-1)


def changed(x, h):
    # Flash flags can persist on the timeline. Require an observed
    # change since a prior pose with enough reported duration to last.
    if h == 1:
        return (x[:, 1, :, 14] != x[:, 0, :, 14]) & (x[:, 1, :, 14] > 0.5)
    tail = x[:, -1, :, 14]
    return np.logical_or.reduce(
        [(tail != x[:, k, :, 14]) & (tail > lag / 64) for k, lag in enumerate([64, 32, 16, 8, 1])]
    )


def design(z):
    x = z["x"]
    n = len(x)
    q = np.arange(n)
    i, j = z["i"], z["j"]
    own = j // 5
    live, other, far = z["live"], z["away"], z["far"]
    us = own[:, None] == ID // 5
    away = other[:, :, None] & other[:, None, :] & OPP
    distant = far[:, :, None] & far[:, None, :] & OPP
    pair = live & ~other
    # Other players pointing into the focal fight count as local.
    inbound = other[:, :, None] & pair[:, None, :] & OPP
    outward = inbound.transpose(0, 2, 1)

    def total(y):
        return np.c_[(y * us).sum(1), (y * ~us).sum(1)]

    def peak(y):
        return np.c_[(y * us).max(1), (y * ~us).max(1)]

    def strongest(y):
        return peak(y.max(2))

    current = x[:, -1]
    loc = current[:, :, :3]
    movement = loc - x[:, 1, :, :3]
    speed = norm(movement) / 125
    angle = degrees(current)
    head = np.exp(-angle / 25)
    clear = z["wall"][:, 1] & ~z["screen"][:, 1]
    dist = norm(loc[:, :, None] - loc[:, None])
    proximity = np.exp(-dist / 700)
    time = (z["tick"] - z["start"]) / 64
    aim = (0.1 + 0.9 * head) * clear
    strength = np.c_[
        own,
        time / 100,
        np.exp((time - 115) / 20),
        total(live),
        total(current[:, :, 5] * live) / 100,
        total(current[:, :, 7] * live) / 4500,
        total(current[:, :, 6] * live) / 100,
        total((current[:, :, 8] > 0) & (current[:, :, 9] == 0) & live),
    ]
    duel = np.c_[dist[q, i, j] / 1000, proximity[q, i, j], clear[q, i, j], clear[q, j, i], z["dmg"] / 100]
    for source, target in ((i, j), (j, i)):
        dirn = loc[q, target] - loc[q, source]
        rate = (movement[q, source] * dirn).sum(1) / dist[q, i, j].clip(min=1)
        unit = current[q, source]
        duel = np.c_[
            duel,
            unit[:, 5] / 100,
            unit[:, 7] / 4500,
            unit[:, 8] > 0,
            unit[:, 9],
            unit[:, 14] > 0,
            speed[q, source],
            rate / 125,
            head[q, source, target],
        ]
    active = np.c_[strongest(inbound * aim), strongest(outward * aim), strongest(inbound * proximity)]
    local = np.c_[strength, duel, active]
    close = proximity * away
    support = (proximity * (~OPP & ~np.eye(10, dtype=bool)) * live[:, None, :]).max(2)
    geo = np.c_[
        local,
        peak(close.max(2)),
        peak(close.max(2) * (1 - support)),
        total(close.max(2)),
        peak(speed * other),
        total(other * support),
        strongest(distant * proximity),
    ]
    shots = z["past"].astype(float) * other[..., None]
    recent = np.c_[geo, total(shots[:, :, 0]), total(shots[:, :, 1]), total(shots[:, :, 2]), z["touch"]]
    peers = rotate(other)

    def system(h=5, swap=False, dry=False, heading=True, smoke=True, flash=True):
        p = x[:, h].copy()
        old = p[..., :3]
        near = np.exp(-norm(old[:, :, None] - old[:, None]) / 700)
        if swap:
            p[..., 3:5] = p[q[:, None], peers, 3:5]
        a = np.exp(-degrees(p) / 20)
        ready = 0.25 + 0.75 * ((p[..., 8] > 0) & (p[..., 9] == 0))
        g = int(h == 5)
        visible = z["wall"][:, g].copy()
        if not dry and smoke:
            visible &= ~z["screen"][:, g]
        if not dry and flash:
            ready *= np.where(changed(x, h), 0.1, 1)
        orient = a * (0.3 + 0.7 * near) * away
        potential = (0.10 + 0.9 * a if heading else 1.0) * visible * away * ready[:, :, None]
        risk = potential.max(1)
        own_response = potential.max(2)
        # Attacker's best line, pressure without counter-aim, and
        # strongest remote angle. No realized opponent is supplied.
        unmatched = risk * (1 - own_response)
        open_target = risk * (1 - p[..., 5] / 150)
        added = np.c_[peak(risk), peak(unmatched), peak(open_target), strongest(potential * distant)]
        bearing = np.c_[strongest(orient), strongest(orient * distant), strongest(orient * orient.transpose(0, 2, 1))]
        return bearing, added, potential

    a, b, line = system()
    b0, b1, _ = system(h=1)
    w0, w1, _ = system(swap=True)
    g0, g1, _ = system(dry=True)
    wall = system(heading=False)[1]
    ready = np.c_[recent, a, b]
    # Sensitivity at the exact tick to current alignment, stale poses
    # or swapped headings with player positions left intact.
    return dict(
        local=local,
        geo=geo,
        recent=recent,
        angle=np.c_[recent, a],
        wall=np.c_[recent, wall],
        stale=np.c_[recent, b0, b1],
        wrong=np.c_[recent, w0, w1],
        dry=np.c_[recent, g0, g1],
        no_smoke=np.c_[recent, a, system(smoke=False)[1]],
        no_flash=np.c_[recent, a, system(flash=False)[1]],
        full=ready,
    ), line


def labels(d, z):
    after = z["after"]
    return dict(
        drop=after[:, 0, 1] <= 192,
        lost=after[:, 0, 2] == 1,
        remote=after[:, 1, 1] <= 192,
        win=d.win.to_numpy()[z["r"]] == (z["j"] < 5),
    )


def forecast(d, z, y, forms):
    r = z["r"]
    out = {key: np.zeros((len(r), len(y))) for key in forms}
    seen = np.zeros(len(r), bool)
    for fold, (tr, te) in enumerate(partners(d, r, 0, "both", True)):
        assert not seen[te].any()
        seen[te] = True
        for key, array in forms.items():
            x = array[tr]
            mean = x.mean(0)
            sd = x.std(0).clip(min=0.12)
            data = np.ascontiguousarray((x - mean) / sd, dtype=float)
            sample = (array[te] - mean) / sd
            for h, target in enumerate(y.values()):
                model = LogisticRegression(C=0.018, solver="newton-cholesky", tol=5e-6, max_iter=60)
                model.fit(data, target[tr])
                assert model.n_iter_.max() < 60
                out[key][te, h] = model.predict_proba(sample)[:, 1]
        if fold % 10 == 0:
            print(fold, seen.sum(), flush=True)
    assert seen.all()
    np.savez_compressed(PR, r=r, tick=z["tick"], tasks=list(y), **out)
    return out


def branch(d, z, y, forms, out, rich):
    # Fit directional value only on training outcomes. Integrate, once
    # with full geometry and once with the same head from local inputs.
    cat = z["after"][:, 0, 2] + 1
    base = forms["local"]
    truth = y["win"]
    pred = {k: np.zeros(len(cat)) for k in ["mix", "mix_local", "reverse", "direction", "rich", "rich_mix"]}
    for train, test in partners(d, z["r"], 0, "both", True):
        center = base[train].mean(0)
        width = base[train].std(0).clip(min=0.12)
        x = (base - center) / width
        fit = LogisticRegression(C=0.018, solver="newton-cholesky", tol=5e-6, max_iter=60)
        fit.fit(np.c_[x[train], 3 * np.eye(3)[cat[train]]], truth[train])
        guess = np.column_stack(
            [fit.predict_proba(np.c_[x[test], np.tile(row, (test.sum(), 1))])[:, 1] for row in 3 * np.eye(3)]
        )
        for model, kind in [("mix", "full"), ("mix_local", "local")]:
            active = train & (cat > 0)
            state = forms[kind]
            normed = (state - state[active].mean(0)) / state[active].std(0).clip(min=0.12)
            fit.fit(normed[active], y["lost"][active])
            side = fit.predict_proba(normed[test])[:, 1]
            p = out[kind][test, 0]
            mass = np.c_[1 - p, p * (1 - side), p * side]
            pred[model][test] = (guess * mass).sum(1)
            if model == "mix":
                pred["reverse"][test] = (guess[:, [0, 2, 1]] * mass).sum(1)
                pred["direction"][test] = side
                high = (rich - rich[train].mean(0)) / rich[train].std(0).clip(min=0.12)
                fit.fit(high[train], truth[train])
                pred["rich"][test] = fit.predict_proba(high[test])[:, 1]
                fit.fit(np.c_[high[train], 3 * np.eye(3)[cat[train]]], truth[train])
                eq = np.column_stack(
                    [fit.predict_proba(np.c_[high[test], np.tile(row, (test.sum(), 1))])[:, 1] for row in 3 * np.eye(3)]
                )
                pred["rich_mix"][test] = (eq * mass).sum(1)
    return pred


def check(z):
    # Independent consistency check against the primary injury task.
    # Only contemporaneous feature blocks are returned.
    with np.load(OUT / "ripplegrid-local.npz") as f:
        for key in ("r", "tick", "i", "j"):
            np.testing.assert_array_equal(z[key], f[key])
        lag, killer, events = f["lag"], f["killer"], f["hit"]
        for h, key in enumerate(["away", "far"]):
            can = z[key][:, :, None] & z[key][:, None, :]
            damage = np.where(can, events, 193).min((1, 2)).clip(max=193)
            np.testing.assert_array_equal(damage, z["after"][:, h, 0])
            rows = np.flatnonzero(z["after"][:, h, 2] >= 0)
            dt, _, a, b = z["after"][rows, h, 1:].T
            np.testing.assert_array_equal(killer[rows, b], a)
            np.testing.assert_array_equal(lag[rows, b], dt)
            assert (events[rows, a, b] <= dt).all()
        return np.column_stack([f[k] for k in ("state", "local", "action", "utility")])


def scores(d, z, y, out, links, rows):
    r = z["r"]
    q = np.arange(len(r))
    any_fire = (z["past"][:, :, 0] & z["away"]).any(1)
    quiet = ~any_fire & ~z["touch"]
    multiple = (z["away"].reshape(-1, 2, 5).sum(2) >= 2).all(1)
    active = z["wall"][:, 1] & ~z["screen"][:, 1] & z["away"][:, :, None] & z["away"][:, None, :]
    first = np.zeros(len(r), bool)
    first[np.unique(r, return_index=True)[1]] = True
    repeats = np.bincount(r)[r]
    both = z["away"].reshape(-1, 2, 5).any(2).all(1)
    present = z["far"].reshape(-1, 2, 5).any(2).all(1)
    blind = changed(z["x"], 5)
    utility = (z["screen"][:, 1] & z["away"][:, :, None] & z["away"][:, None, :]).any((1, 2)) | (blind & z["away"]).any(
        1
    )
    for scope, m in dict(
        all=q >= 0,
        first=first,
        round_balanced=q >= 0,
        clean=quiet,
        hidden=~active.any((1, 2)),
        unseen_quiet=quiet & ~active.any((1, 2)),
        multiple=multiple,
        both=both,
        remote_possible=present,
        utility=utility,
    ).items():
        frame = d.iloc[r[m]]
        w = 1 / repeats[m] if scope == "round_balanced" else np.ones(m.sum())
        w /= w.sum()
        # Pair every comparison on exactly the same clocks.
        for h, (task, label) in enumerate(y.items()):
            for name, ref in [
                ("full", "local"),
                ("geo", "local"),
                ("recent", "geo"),
                ("full", "recent"),
                ("full", "angle"),
                ("full", "wall"),
                ("full", "wrong"),
                ("full", "stale"),
                ("full", "dry"),
                ("full", "no_smoke"),
                ("full", "no_flash"),
            ]:
                if scope != "all" and (name != "full" or ref not in ("local", "recent", "wrong", "dry")):
                    continue
                if scope == "utility" and ref != "dry":
                    continue
                if scope == "remote_possible" and task != "remote":
                    continue
                prob = out[name][m, h]
                stat = compare(frame, label[m], out[ref][m, h], prob, w)
                rows.append(
                    dict(
                        task=task,
                        scope=scope,
                        model=name,
                        ref=ref,
                        rounds=len(np.unique(r[m])),
                        observed=w @ label[m],
                        expected=w @ prob,
                        positive=label[m].sum(),
                        **stat,
                    )
                )
        if scope in ("all", "round_balanced", "first"):
            for name, ref in [
                ("mix", "local"),
                ("mix", "mix_local"),
                ("mix", "full"),
                ("mix", "reverse"),
                ("rich_mix", "rich"),
            ]:
                prev = links[ref][m] if ref in links else out[ref][m, 3]
                prob = links[name][m]
                stat = compare(frame, y["win"][m], prev, prob, w)
                rows.append(
                    dict(
                        task="win",
                        scope=scope,
                        model=name,
                        ref=ref,
                        rounds=len(np.unique(r[m])),
                        observed=w @ y["win"][m],
                        expected=w @ prob,
                        positive=y["win"][m].sum(),
                        **stat,
                    )
                )


def calls(d, z, y, out, line, rows):
    x = z["x"][:, -1]
    pos = x[:, :, :3]
    dist = norm(pos[:, :, None] - pos[:, None])
    align = np.exp(-degrees(x) / 25)
    ready = (x[..., 8] > 0) & (x[..., 9] == 0)
    shots = (0.35 + 0.65 * ready[:, :, None]) * (0.2 + 0.8 * align)
    score = (line + 0.1 * shots) * (0.3 + 0.7 * np.exp(-dist / 1200))
    r = z["r"]
    for h, key, task, column in [(0, "away", "drop", 0), (1, "far", "remote", 2)]:
        live = z[key]
        pool = live[:, :, None] & live[:, None, :] & OPP
        possible = pool.any((1, 2))
        best = np.where(pool, score, -1).reshape(len(r), 100).argmax(1)
        when, _, killer, lost = z["after"][:, h, 1:].T
        actual = y[task]
        same = (best // 10 == killer) & (best % 10 == lost)
        pair = same | ((best // 10 == lost) & (best % 10 == killer))
        for name in ["recent", "full"]:
            p = out[name][:, column]
            for threshold in (0.5, 0.75):
                take = np.flatnonzero(possible & (p >= threshold))
                if not len(take):
                    continue
                # Earliest qualifying forecast per round. Never choose
                # the highest-scoring clock with knowledge of later states.
                take = take[np.unique(r[take], return_index=True)[1]]
                target = actual[take]
                leak = target & (when[take] >= 64)
                rows.append(
                    dict(
                        task="call_" + task,
                        scope=f"p{threshold:g}",
                        model=name,
                        n=len(take),
                        positive=target.sum(),
                        observed=target.mean(),
                        expected=p[take].mean(),
                        miss=(~target).sum(),
                        lead=leak.sum(),
                        pair=pair[take].sum(),
                        ordered=same[take].sum(),
                    )
                )
                if name != "full" or threshold != 0.5:
                    continue
                for case, keep in dict(early=leak & same[take], miss=~target).items():
                    if not keep.any():
                        continue
                    idx = take[np.where(keep, p[take], -1).argmax()]
                    print(
                        task,
                        case,
                        "row",
                        r[idx],
                        d.iloc[r[idx]][["demo", "round"]].tolist(),
                        "tick",
                        z["tick"][idx],
                        "primary",
                        z["i"][idx],
                        z["j"][idx],
                        "call",
                        best[idx] // 10,
                        best[idx] % 10,
                        "actual",
                        killer[idx],
                        lost[idx],
                        "when",
                        when[idx],
                        "held",
                        round(float(p[idx]), 3),
                        "local",
                        round(float(out["local"][idx, column]), 3),
                        flush=True,
                    )


def main():
    d = development()[0]
    z = prepare(d)
    rich = check(z)
    designs, line = design(z)
    y = labels(d, z)
    raw = forecast(d, z, y, designs)
    links = branch(d, z, y, designs, raw, rich)
    np.savez_compressed(
        OUT / "rippleaway-branch-local.npz",
        **{k: z[k] for k in ("r", "i", "j", "tick")},
        local=raw["local"],
        full=raw["full"],
        **links,
    )
    rows = []
    scores(d, z, y, raw, links, rows)
    calls(d, z, y, raw, line, rows)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "rippleaway.csv", index=False, float_format="%.10g")
    print(
        result[(result.scope == "all") & (result.model.isin(["full", "mix", "rich_mix"]))][
            ["task", "model", "ref", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
