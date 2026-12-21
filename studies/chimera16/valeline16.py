"""Which opposing helpers cover the opening available right now?

Development only. Take all directed I→J choices with any smoke-clear
Umber opening, not just future killers. K is any other living teammate
of J, A any other living teammate of I. Freeze every player except I.
At each candidate shift, K needs a static and smoke-clear ray to I's
shifted body. Ready means gun, ammo, no reload and no current estimated
flash. Alignment is exp(38*(cosine-1)). Wide is at least 60 degrees
between K and J as seen from shifted I. Compare allied A aiming at J
from a separate angle. Positions, orientation and loadout are observed
by the spectator at the pause. No inferred intent or verified visibility.

Member indexes K modulo 5 and records maximum exp(-radius/180) times
static ray, clear ray, ready clear ray, ready alignment, ready wide,
ready wide alignment and ready alignment times positive approach over
the SAME positions at which I has an angle on J. Each statistic may
peak at a different endpoint. Probe pools K, adds readiness counts,
uncovered endpoints, approach, alignment and allied support. Wrong
cycles equipment and orientation only among living non-principal
teammates, preserving bodies and all lines. Lag shifts those variables
back 0.5 s. Alternate admits other I→K Umber openings independent of J.

Race outcomes: I hits J first within 3s, with or without a first K
hit on I in the following 2s; K hits I first within 3s; neither or
ties. Only those two types of firearm damage enter the race. A prior
J hit does not invalidate a forecast. Opening and trade are separate
gun-death outcomes per braidcover16. Unique first death by opposing
gun within 5s must be I killing J, I survives its tick. Then K kills
I by gun within two seconds, surviving that tick. Conditional evaluates
on observed opening choices only. Flow = predicted opening probability
times conditional trade probability, always applied to all choices.
Direct predicts this joint outcome in one fit. Cases may be repeated
within rounds across choices or pauses. Calls use the most likely
flow at the earliest qualifying pause per round. Lead is to trade.

Strict folds exclude both teams, event, series and map. Score each
directed candidate equally, sum four race Brier components. Intervals
resample whole series holding forecasts fixed. Conditional prevalence
is descriptive. Thresholds and exploratory comparisons are pointwise.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from islegrid16 import FILE, I, J
from leanwarn16 import first
from shoalgap16 import estimates
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from tarnroute16 import REV, predict, unit

CACHE = OUT / "valeline-local.npz"


def scan(name, d, h, valid, ready):
    root = Path.home() / ".awpy"
    tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
    scene = rtcore_scene.EmbreeScene()
    mesh = TriangleMesh(scene, tri)
    fog = clouds(d)
    x = h[:, -1]
    pos = x[:, :, :3]
    eye = pos.copy()
    body = pos.copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    body[:, :, 2] += 45 - 14 * x[:, :, 11]
    yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
    face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    u, j = np.where(x[:, :, 5] > 0)
    a = np.arange(8) * np.pi / 4
    dirs = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1).astype("f")
    n = len(d)
    result = np.zeros((n, 50, 6), "f")
    out = np.zeros((3, n, 50, 16), "f")
    member = np.zeros((n, 50, 5, 7), "f")
    yaw, pitch = np.deg2rad(h[:, -2, :, 3:5]).transpose(2, 0, 1)
    lag = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)

    def look(delta, f):
        return np.exp(38 * ((unit(delta) * f).sum(-1).clip(-1, 1) - 1))

    for k, radius in enumerate([48, 112, 224]):
        reach = np.zeros((n, 10, 8), bool)
        v = pos[u, j, None] + dirs * radius + [0, 0, 40]
        a0 = np.ascontiguousarray(v.reshape(-1, 3), dtype="f")
        step = np.broadcast_to([0, 0, -104], a0.shape).copy().astype("f")
        dist = scene.run(a0, step, query="DISTANCE")
        valid_floor = (dist <= 1) & (dist >= 0.12)
        delta = np.where(valid_floor, 40 - dist.clip(max=1) * 104, 0)
        v[:, :, 2] += delta.reshape(-1, 8)
        room = clear(scene, np.repeat(pos[u, j], 8, axis=0) + [0, 0, 40], v.reshape(-1, 3))
        reach[u, j] = (room & valid_floor).reshape(-1, 8)
        dz = np.zeros((n, 10, 8), "f")
        dz[u, j] = delta.reshape(-1, 8)
        r, e, s = np.where(valid[:, :, None] & reach[:, I, :])
        one, two = I[e], J[e]
        shift = dirs[s] * radius
        shift[:, 2] += dz[r, one, s]
        start = eye[r, one] + shift
        end = body[r, two]
        free = clear(scene, start, end)
        r, e, s, one, two, shift, start, end = [arr[free] for arr in [r, e, s, one, two, shift, start, end]]
        blocked = obscured(fog, r, start, end)
        np.add.at(result[:, :, k], (r, e), 0.125)
        keep = ~blocked
        r, e, s, one, two, shift, start, end = [arr[keep] for arr in [r, e, s, one, two, shift, start, end]]
        np.add.at(result[:, :, k + 3], (r, e), 0.125)

        w = np.exp(-radius / 180)
        move = (pos[r, one] - h[r, -2, one, :3]) / 125
        toward = (move * dirs[s]).sum(1).clip(0, 1)

        def roles(
            p,
            target,
            watch,
            record=False,
            e=e,
            w=w,
            toward=toward,
            r=r,
            x=x,
            eye=eye,
            face=face,
            lag=lag,
            ready=ready,
            scene=scene,
            fog=fog,
            look=look,
        ):
            # Cycle only same-side living helpers, never principal orientation.
            ids = (p[:, None] // 5) * 5 + (p[:, None] + np.arange(1, 5)) % 5
            alive = x[r[:, None], ids, 5] > 0
            swap = ids.copy()
            for off in [3, 2, 1]:
                swap = np.where(np.roll(alive, -off, 1), np.roll(ids, -off, 1), swap)
            start = eye[r[:, None], ids]
            dest = np.broadcast_to(target[:, None], start.shape)
            opened = clear(scene, start.reshape(-1, 3), dest.reshape(-1, 3)).reshape(-1, 4) & alive
            static = opened.copy()
            a, b = np.where(opened)
            opened[a, b] &= ~obscured(fog, r[a], start[a, b], dest[a, b])
            wide = (unit(start - dest) * unit(watch - target)[:, None]).sum(2) <= 0.5
            line = dest - start
            flags = []
            for actual, facing, f in [(ids, face, 0), (swap, face, 0), (ids, lag, 1)]:
                held = ready[r[:, None], actual, f] & opened
                aim = look(line, facing[r[:, None], actual])
                aim *= held
                if record and not flags:
                    for c, values in enumerate(
                        [static, opened, held, aim, wide & held, wide * aim, aim * toward[:, None]]
                    ):
                        np.maximum.at(member[:, :, :, c], (r[:, None], e[:, None], ids % 5), w * values)
                flags.append(
                    (opened.any(1), held.any(1), aim.max(1), (wide & held).any(1), (wide * aim).max(1), held.sum(1) / 4)
                )
            return flags

        guards = roles(two, body[r, one] + shift, eye[r, two], True)
        helpers = roles(one, body[r, two], start)
        defense = look(body[r, one] + shift - eye[r, two], face[r, two]) * ready[r, two, 0]
        attack = look(end - start, face[r, one]) * ready[r, one, 0]
        for mode, (g, t) in enumerate(zip(guards, helpers, strict=True)):
            line, held, aim, wide, far, count = g
            for c, value in enumerate(
                [
                    line,
                    held,
                    aim,
                    wide,
                    far,
                    count,
                    ~held,
                    toward * aim,
                    toward * held,
                    defense * far,
                    t[1],
                    t[2],
                    t[4],
                    attack * t[2],
                    t[2] * (1 - aim),
                    aim * (1 - t[2]),
                ]
            ):
                np.maximum.at(out[mode, :, :, c], (r, e), w * value)
    del mesh, scene, tri
    return out, result, member


def prepare():
    d, h = development()[:2]
    with np.load(FILE) as f:
        r, valid = f["r"], f["valid"]
        use = f["base"][:, :, 16].reshape(len(r), 10, 5).max(2) > 0
    weapon = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -2:]
    with np.load(OUT / "pastview-local.npz") as f:
        blind = f["flash"][r, -2:] > 0
    ready = (weapon[:, :, :, 0] >= 4) & (weapon[:, :, :, 1] > 0) & (weapon[:, :, :, 2] == 0) & ~blind
    live = h[r, -1, :, 5] > 0
    np.testing.assert_array_equal(ready[:, 1] & live, use)
    ready = ready[:, ::-1].transpose(0, 2, 1)
    out = np.zeros((3, *valid.shape, 16), "f")
    member = np.zeros((*valid.shape, 5, 7), "f")
    with np.load(OUT / "umberline-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        probe = f["probe"][:, :, :6]
    for name, idx in d.iloc[r].groupby("map").indices.items():
        print(name, len(idx), flush=True)
        out[:, idx], check, member[idx] = scan(name, d.iloc[r[idx]], h[r[idx], -3:], valid[idx], ready[idx])
        np.testing.assert_array_equal(check, probe[idx])
    assert not out[:, ~valid].any()
    assert np.isfinite(out).all()
    data = dict(r=r, valid=valid, probe=out[0], wrong=out[1], lag=out[2])
    if CACHE.exists():
        with np.load(CACHE) as f:
            for k, v in data.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(CACHE, **data)

    assert not member[:, np.arange(50), J % 5].any()
    np.testing.assert_array_equal(member[:, :, :, 1:].max(2), out[0][:, :, [0, 1, 2, 3, 4, 7]])
    dest = OUT / "valeline-member-local.npz"
    if dest.exists():
        with np.load(dest) as f:
            np.testing.assert_array_equal(f["member"], member)
            np.testing.assert_array_equal(f["r"], r)
    else:
        np.savez(dest, r=r, valid=valid, member=member)


def dataset():
    from braidcover16 import labels
    from volleygrid16 import read

    d = development()[0]
    with np.load(OUT / "umberline-local.npz") as f:
        um = f["probe"]
        r = f["r"]
        valid = f["valid"]
    q, e = np.where(um[:, :, 6] > 0)
    i, j = I[e], J[e]
    b = REV[e]
    assert valid[q, e].all()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], r)
        st = f["base"]
        c = f["cue"]
        front = f["front"]
        tr, te = f["strict_train"][:, q], f["strict_test"][:, q]
        tick = f["tick"][q]
        site = f["site"][q, e]
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(r, f["r"])
        probe, lag, swap = [f[name][q, e] for name in ["probe", "lag", "wrong"]]
    with np.load(OUT / "reticleevent-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        hurt = f["hurt"]

    def peers(slot):
        return slot[:, None] // 5 * 5 + (slot[:, None] + np.arange(1, 5)) % 5

    guards = peers(j) * 5 + i[:, None] % 5
    friends = peers(i) * 5 + j[:, None] % 5
    row = q[:, None]

    # K's own fan over I is a direct rival predictor. The crucial
    # difference is moving I to a point with an angle specifically on J.
    def threat(keys):
        s = st[row, keys]
        m = um[row, keys]
        f = front[row, keys]
        ok = valid[row, keys]
        a = s[:, :, 2]
        near = s[:, :, 0]
        danger = near * (0.25 + a) * s[:, :, 16]
        return np.c_[
            ok.sum(1) / 4,
            near.max(1),
            danger.max(1),
            danger.sum(1),
            s[:, :, 9].max(1),
            s[:, :, 13].max(1),
            s[:, :, 15].max(1),
            a.max(1),
            f[:, :, :4].max((1, 2)),
            c[row, keys, 0].max(1),
            m[:, :, 6].max(1),
            m[:, :, 9].max(1),
            m[:, :, 12].max(1),
        ]

    core = np.c_[
        st[q, e, :26],
        c[q, e, :10],
        front[q, e, :4],
        site[:, 4:],
        um[q, e][:, [3, 4, 5, 6, 9, 10, 12]],
        um[q, b][:, [6, 9, 12]],
    ]
    current = np.c_[core, threat(guards), threat(friends)]
    with np.load(OUT / "tarnroute-rays-local.npz") as f:
        current = np.c_[current, f["probe"][q, e, 0], f["probe"][q, b, 0]]
    models = dict(
        pair=core,
        current=current,
        physical=np.c_[current, probe[:, 0]],
        cover=np.c_[current, probe[:, :10]],
        team=np.c_[current, probe],
        wrong=np.c_[current, swap],
        lag=np.c_[current, lag],
    )
    # Alternative guard can face I at a different I endpoint. Compare
    # this to simultaneous coverage specifically where I exposes J.
    fan = um[row, REV[guards]]
    independent = np.c_[
        fan[:, :, 6].max(1), fan[:, :, 8].max(1), fan[:, :, 10].max(1), fan[:, :, 16].max(1), fan[:, :, 6].sum(1)
    ]
    shared = probe[:, [0, 1, 2, 7, 8]]
    models.update(
        alternate=np.c_[current, independent],
        both=np.c_[current, independent, shared],
        wide=np.c_[current, independent, shared, probe[:, [3, 4, 6, 9]]],
    )
    # First K damage following an I hit uses the full two seconds.
    # I has at most 3s to hit J; the other direction can lead in 3s.
    first = hurt[q, e]
    rival = hurt[row, guards].min(1)
    t = np.where(first <= 192, first, 999)
    late = (t < rival) & (rival <= t + 128)
    before = (rival < t) & (rival <= 192)
    label = np.select([late, before, t < rival], [1, 2, 0], default=3)
    assert (t[late] <= 192).all()
    follow = labels(d, read())
    actual = follow["eligible"][q] & (follow["k"][q] == e)
    trade = actual & follow["trade"][q]
    hit = st[q, e, 13:15].max(1) == 0
    masks = dict(
        all=q >= 0,
        hidden=hit,
        possible=probe[:, 0] > 0,
        free=probe[:, 0] == 0,
        ready=probe[:, 1] > 0,
        narrow=(probe[:, 1] > 0) & (probe[:, 3] == 0),
        wide=probe[:, 3] > 0,
        no_guard=probe[:, 1] == 0,
        locked=(probe[:, 6] == 0) & (probe[:, 1] > 0),
        split=(probe[:, 6] > 0) & (probe[:, 1] > 0),
        active=um[q, e, 12] > 0.25,
    )
    frame = d.iloc[r[q]].reset_index(drop=True)
    return (
        frame,
        tr,
        te,
        models,
        label,
        masks,
        tick,
        q,
        i,
        j,
        t,
        rival,
        actual,
        trade,
        follow["lead"][q],
        follow["follow"][q],
    )


def binary(models, tr, te, actual, trade):
    from havenbomb16 import logistic

    result = {k: np.zeros((len(actual), 3)) for k in models}
    classes = np.c_[actual, trade].astype(float)
    for n, (a, b) in enumerate(zip(tr, te, strict=True)):
        cond = actual & a
        for name, x in models.items():
            result[name][b, :2] = logistic(x[a], classes[a], x[b])
            result[name][b, 2] = logistic(x[cond], classes[cond, 1:], x[b]).ravel()
        if n % 20 == 0:
            print(n, flush=True)
    return result


def run():
    frame, tr, te, models, label, masks, tick, q, i, j, t, rival, actual, trade, lead, death = dataset()
    del models["physical"], models["cover"]
    z = binary(models, tr, te, actual, trade)
    y = np.eye(4)[label]
    race = predict({k: models[k] for k in ("pair", "current", "team", "wrong", "lag")}, y, tr, te)
    parts = dict(
        race=(y, race),
        guard_first=((label == 2)[:, None], {k: p[:, 2:3] for k, p in race.items()}),
        return_hit=((label == 1)[:, None], {k: p[:, 1:2] for k, p in race.items()}),
    )
    for key, ix in [("opening", 0), ("direct", 1), ("conditional", 2), ("flow", 3)]:
        truth = (actual if ix == 0 else trade)[:, None]
        values = {k: (p[:, ix : ix + 1] if ix < 3 else (p[:, 0] * p[:, 2])[:, None]) for k, p in z.items()}
        parts[key] = truth, values
    records = []
    for name, m in masks.items():
        nt = m & actual
        interval, n, _ = estimates(frame.loc[nt], trade[nt, None].astype(float))
        records.append(
            dict(
                section="scope",
                scope=name,
                n=m.sum(),
                lead_hit=((label == 0) & m).sum(),
                reply=((label == 1) & m).sum(),
                guard=((label == 2) & m).sum(),
                opens=nt.sum(),
                hits=(m & trade).sum(),
                rate=trade[nt].mean(),
                low=interval[0, 0],
                high=interval[1, 0],
                series=n,
            )
        )
    for target, (truth, values) in parts.items():
        for scope in ("all", "hidden", "possible"):
            active = masks[scope] & (actual if target == "conditional" else True)
            losses = {k: np.square(p[active] - truth[active]).sum(1) for k, p in values.items()}
            pairs = [("pair", "current"), ("current", "team"), ("lag", "team"), ("wrong", "team")]
            if "alternate" in values:
                pairs.extend([("alternate", "both"), ("both", "wide"), ("current", "wide")])
            if target == "flow":
                losses["direct"] = np.square(parts["direct"][1]["team"][active] - truth[active]).sum(1)
                pairs.append(("direct", "team"))
            delta = np.column_stack([losses[a] - losses[b] for a, b in pairs])
            bounds, n, up = estimates(frame.loc[active], delta)
            for k, (a, b) in enumerate(pairs):
                records.append(
                    dict(
                        section="score",
                        target=target,
                        scope=scope,
                        base=a,
                        model=b,
                        n=active.sum(),
                        series=n,
                        rate=truth[active].mean() if target != "race" else None,
                        mean=values[b][active].mean() if target != "race" else None,
                        start=losses[a].mean(),
                        brier=losses[b].mean(),
                        gain=delta[:, k].mean(),
                        up=up[k],
                        low=bounds[0, k],
                        high=bounds[1, k],
                    )
                )
    group = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    for model in ("current", "team", "wrong"):
        p = parts["flow"][1][model][:, 0]
        peak = np.full(q.max() + 1, -1.0)
        np.maximum.at(peak, q, p)
        for cutoff in (0.05, 0.10, 0.15):
            ids = first((p >= cutoff) & (peak[q] == p), group, tick)
            if not len(ids):
                continue
            ok = ids[trade[ids]]
            ci, n, _ = estimates(frame.iloc[ids], trade[ids, None].astype(float))
            records.append(
                dict(
                    section="calls",
                    model=model,
                    threshold=cutoff,
                    n=len(ids),
                    series=n,
                    opens=actual[ids].sum(),
                    hits=len(ok),
                    rate=trade[ids].mean(),
                    mean=p[ids].mean(),
                    low=ci[0, 0],
                    high=ci[1, 0],
                    lead64=(death[ok] >= 64).sum(),
                    before64=(lead[ok] >= 64).sum(),
                )
            )
            if model == "team" and cutoff == 0.1:
                for use in (ok, ids[~trade[ids]]):
                    if len(use):
                        v = use[p[use].argmax()]
                        print(
                            frame.iloc[v][["series", "demo", "round"]].to_dict(),
                            tick[v],
                            i[v],
                            j[v],
                            p[v],
                            actual[v],
                            lead[v],
                            death[v],
                            trade[v],
                        )
    table = pd.DataFrame(records)
    table.to_csv(OUT / "valeline.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            (table.scope == "all") & table.model.eq("team"), ["target", "base", "start", "brier", "gain", "low", "high"]
        ]
        .round(6)
        .to_string(index=False)
    )
    print(
        table.loc[table.section == "calls", ["model", "threshold", "n", "hits", "rate", "mean", "lead64"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    prepare()
    run()
