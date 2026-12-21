"""Nearby firing angles with current smoke occlusion, development only.

Test eight compass points around I at each of 48,112 and 224 units.
Require a floor probe between 64 below and 28 above, one open travel
ray 40 above the floor and a clear shifted eye-to-J torso ray. This
approximates reachability. Floor slope, body width, legal movement,
future motion, actual perception and smoke holes are unknown. Hold
target position and crouch fixed. Use active smoke ellipsoids. Readiness
uses edgeboard loaded, equipped, non-reloading and unflashed flags.

The 17 cached channels, ordered by islegrid I to J, start with three
static fractions (out of eight) and three smoke-filtered fractions.
The rest maximize over the filtered fan with exp(-radius/180) weight.
They measure proximity, alignment of I and J, ready alignment of I and
J, product of ready alignments, positive/negative/earlier positive
approach and the two ready alignments times 1 + signed approach.
Alignment is exp(38*(cosine-1)) towards the other torso. Approach is
the most recent half-second displacement projected on probe direction,
divided by 125, clipped to [-1,1]. Earlier uses the preceding interval.

Select one opposing pair at each preplant pause as in tarnroute16,
with the same features and strict held series/event/two-team/map
partitions. First positive opposing firearm damage within that pair
at 1..31, 32..63, 64..192 ticks or none. Earlier hits by someone else
are allowed. First counts correct alerts at the earliest opposing hit
including ties. Late means ticks 64..192 and scores early contacts as
misses. Calls keep the first threshold crossing per round among pairs
behind static cover. No survival conditioning or future inputs.

Corner is the directed path and first open node baseline. Static adds
unscreened fractions. Smoke adds filtered fractions and nearest opening
weight. Compare matched blocks using two-second-old smoke (prior) or
current centerline screening masking all probes together (whole). Pure
uses only filtered fractions and nearest weights versus clear with no
smoke filtering for equal width. All models retain existing direct
visibility, readiness and smoke inputs. Angle, ready, fan and active
successively add orientation, readiness interactions, advance and joint
responses. Lag and reverse change advance alone. Wrong reassigns all
fan inputs to cyclic living allies. Near has a smoke-clear opening at
48 or 112 behind static cover. Advancing additionally requires weighted
positive approach >.25, without has zero. Screened means any static
probe was removed by current smoke.

Equal weight per pause. Paired series bootstrap intervals condition on
fitted scores. Pointwise exploratory contrasts and thresholds. Positive
gains indicate lower Brier. Joint sums over all four classes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, I, J
from leanwarn16 import first
from shoalgap16 import estimates
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from tarnroute16 import REV, design, predict, unit

CACHE = OUT / "umberline-local.npz"


def scan(name, d, h, valid, ready):
    root = Path.home() / ".awpy"
    tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
    scene = rtcore_scene.EmbreeScene()
    mesh = TriangleMesh(scene, tri)
    fog = clouds(d)
    stale = clouds(d.assign(seconds=d.seconds - 2))
    partial = np.zeros((len(d), 50, 3), "f")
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
    result = np.zeros((n, 50, 17), "f")

    def look(delta, f):
        return np.exp(38 * ((unit(delta) * f).sum(1).clip(-1, 1) - 1))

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
        past = ~obscured(stale, r, start, end)
        np.add.at(partial[:, :, k], (r[past], e[past]), 0.125)
        np.add.at(result[:, :, k], (r, e), 0.125)
        keep = ~blocked
        r, e, s, one, two, shift, start, end = [arr[keep] for arr in [r, e, s, one, two, shift, start, end]]
        np.add.at(result[:, :, k + 3], (r, e), 0.125)
        prior = (h[r, -2, one, :3] - h[r, -3, one, :3]) / 125
        move = (pos[r, one] - h[r, -2, one, :3]) / 125
        toward = (move * dirs[s]).sum(1).clip(-1, 1)
        lag = (prior * dirs[s]).sum(1).clip(-1, 1)
        a1 = look(end - start, face[r, one])
        a2 = look(body[r, one] + shift - eye[r, two], face[r, two])
        w = np.exp(-radius / 180)
        own = ready[r, e, 0] * a1
        foe = ready[r, e, 1] * a2
        for off, value in enumerate(
            [
                np.ones(len(e)),
                a1,
                a2,
                own,
                foe,
                own * foe,
                np.maximum(toward, 0),
                np.maximum(-toward, 0),
                np.maximum(lag, 0),
                own * (1 + toward),
                foe * (1 + toward),
            ]
        ):
            np.maximum.at(result[:, :, 6 + off], (r, e), w * value)
    del mesh, scene, tri
    return result, partial


def prepare():
    d, h = development()[:2]
    with np.load(FILE) as f:
        r, valid = f["r"], f["valid"]
        ready = f["base"][:, :, 16:18]
    out = np.zeros((*valid.shape, 17), "f")
    prior = np.zeros((*valid.shape, 3), "f")
    for name, idx in d.iloc[r].groupby("map").indices.items():
        print(name, len(idx), flush=True)
        out[idx], prior[idx] = scan(name, d.iloc[r[idx]], h[r[idx], -3:], valid[idx], ready[idx])
    assert np.isfinite(out).all() and (out >= 0).all() and not out[~valid].any()
    assert (out[:, :, 3:6] <= out[:, :, :3]).all()
    if CACHE.exists():
        with np.load(CACHE) as f:
            np.testing.assert_array_equal(r, f["r"])
            np.testing.assert_array_equal(valid, f["valid"])
            np.testing.assert_array_equal(out, f["probe"])
    else:
        np.savez(CACHE, r=r, valid=valid, probe=out)
    assert (prior <= out[:, :, :3]).all()
    return prior


def nominate(stale):
    frame, tr, te, X, times, masks, delay, same = design()
    ix = np.arange(len(frame))
    with np.load(CACHE) as f:
        r, valid, probe = f["r"], f["valid"], f["probe"]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"])
        st = f["base"][:, :25]
        pr = f["front"][:, :25]
        rank = 2 * st[:, :, 9:11].max(2) + pr[:, :, :4].max(2) + st[:, :, 0] * (0.25 + st[:, :, 2] + st[:, :, 3])
        k = rank.argmax(1)
        assert valid[ix, k].all()
        tick = f["tick"]
        center = f["base"][:, :, 15]
    with np.load(OUT / "reticleevent-local.npz") as f:
        h = f["hurt"]
        np.testing.assert_array_equal(np.minimum(h[ix, k], h[ix, REV[k]]), delay)
    players = valid.reshape(len(r), 10, 5).any(2)
    peer = rotate(players)
    swap = peer[ix, I[k]] * 5 + peer[ix, J[k]] % 5
    assert valid[ix, swap].all()
    hazard = X["corner"]

    def compact(code):
        a, b = probe[ix, code], probe[ix, REV[code]]
        u = a + b
        mx = np.maximum(a, b)
        shape = np.c_[u[:, :3], mx[:, :3]]
        cloud = np.c_[u[:, 3:6], mx[:, 3:6], u[:, 6], mx[:, 6]]
        yaw = np.c_[u[:, 7:9], mx[:, 7:9]]
        gun = np.c_[u[:, 9:12], mx[:, 9:12]]

        def speed(i):
            scale = a[:, i] + b[:, i]
            return np.c_[scale, mx[:, i], scale * mx[:, 6], scale * mx[:, 10]]

        return dict(
            static=shape,
            smoke=cloud,
            angle=yaw,
            ready=gun,
            advance=speed(12),
            away=speed(13),
            earlier=speed(14),
            active=np.c_[u[:, 15:17], mx[:, 15:17]],
        )

    v = compact(k)
    other = compact(swap)

    def stack(keys, table=v):
        return np.c_[hazard, *[table[key] for key in keys]]

    approach = ["static", "smoke", "angle", "ready"]
    models = dict(
        corner=hazard,
        static=stack(approach[:1]),
        smoke=stack(approach[:2]),
        angle=stack(approach[:3]),
        ready=stack(approach),
        fan=stack([*approach, "advance"]),
        reverse=stack([*approach, "away"]),
        lag=stack([*approach, "earlier"]),
        wrong=stack([*approach, "advance"], other),
        active=stack([*approach, "advance", "active"]),
    )

    def control(values):
        a, b = values[ix, k], values[ix, REV[k]]

        def weight(part):
            return ((part > 0) * np.exp(-np.array([48, 112, 224]) / 180)).max(1)

        u, w = weight(a), weight(b)
        return np.c_[a + b, np.maximum(a, b), u + w, np.maximum(u, w)]

    np.testing.assert_allclose(control(probe[:, :, 3:6]), v["smoke"], atol=1e-6)
    models["pure"] = np.c_[hazard, v["smoke"]]
    models["clear"] = np.c_[hazard, control(probe[:, :, :3])]
    models["prior"] = np.c_[models["static"], control(stale)]
    models["whole"] = np.c_[models["static"], control(probe[:, :, :3] * (1 - center[:, :, None]))]
    screened = (v["static"][:, :3] > v["smoke"][:, :3]).any(1)
    nearby = v["smoke"][:, 7] > 0.50
    blocked = masks["blocked"]
    masks = {g: masks[g] for g in ("all", "blocked", "quiet_blocked", "nuke")}
    masks.update(
        changed=(stale[ix, k] != probe[ix, k, 3:6]).any(1) | (stale[ix, REV[k]] != probe[ix, REV[k], 3:6]).any(1),
        screened=screened,
        flash=st[ix, k, 24:26].any(1),
        near=blocked & nearby,
        far=blocked & ~nearby,
        advancing=blocked & nearby & (v["advance"][:, 1] > 0.25),
        without=blocked & nearby & (v["advance"][:, 1] == 0),
    )
    return frame, tr, te, models, times, masks, delay, same, tick, k


def score(frame, tr, te, models, times, masks, delay, same, tick, k):
    y = np.eye(4)[times]
    z = predict(models, y, tr, te)
    records = []
    contrasts = [
        ("clear", "pure"),
        ("prior", "smoke"),
        ("whole", "smoke"),
        ("pure", "smoke"),
        ("corner", "static"),
        ("static", "smoke"),
        ("smoke", "angle"),
        ("angle", "ready"),
        ("ready", "fan"),
        ("lag", "fan"),
        ("reverse", "fan"),
        ("wrong", "fan"),
        ("corner", "fan"),
        ("fan", "active"),
    ]
    for key, mask in masks.items():
        for label, c in dict(joint=None, immediate=[0], late=[2], any=[0, 1, 2]).items():
            if key not in ("all", "blocked") and label not in ("joint", "any"):
                continue

            def goal(p, m=mask, cols=c):
                return p[m] if cols is None else p[m][:, cols].sum(1, keepdims=True)

            target = goal(y)
            losses = {s: np.square(goal(values) - target).sum(1) for s, values in z.items()}
            delta = np.column_stack([losses[b] - losses[f] for b, f in contrasts])
            bounds, n, up = estimates(frame.loc[mask], delta)
            for i, (b, f) in enumerate(contrasts):
                records.append(
                    dict(
                        section="score",
                        scope=key,
                        target=label,
                        base=b,
                        model=f,
                        n=mask.sum(),
                        series=n,
                        rate=target.mean() if c else None,
                        mean=goal(z[f]).mean() if c else None,
                        start=losses[b].mean(),
                        brier=losses[f].mean(),
                        gain=delta[:, i].mean(),
                        low=bounds[0, i],
                        high=bounds[1, i],
                        up=up[i],
                    )
                )
    seq = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    for v in ("corner", "smoke", "fan", "active", "wrong"):
        for target, prob, truth, cuts in [
            ("any", 1 - z[v][:, 3], times < 3, [0.2, 0.35, 0.5]),
            ("late", z[v][:, 2], times == 2, [0.12, 0.20]),
        ]:
            valid = masks["blocked"]
            for cut in cuts:
                ids = first(valid & (prob >= cut), seq, tick)
                ok = ids[truth[ids]]
                if not len(ids):
                    continue
                bounds, n, _ = estimates(frame.iloc[ids], truth[ids, None].astype(float))
                records.append(
                    dict(
                        section="calls",
                        scope="blocked",
                        target=target,
                        model=v,
                        n=len(ids),
                        series=n,
                        threshold=cut,
                        hits=len(ok),
                        mean=prob[ids].mean(),
                        rate=truth[ids].mean(),
                        low=bounds[0, 0],
                        high=bounds[1, 0],
                        first=same[ok].sum(),
                        lead32=(delay[ok] >= 32).sum(),
                        lead64=(delay[ok] >= 64).sum(),
                        median=np.median(delay[ok]) if len(ok) else None,
                    )
                )
                if v == "fan" and cut == 0.35:
                    for ishit in [True, False]:
                        select = ids[(truth[ids] == ishit) & (delay[ids] >= 64)]
                        if len(select):
                            m = select[(prob[select] + z["corner"][select, 3]).argmax()]
                            print(
                                frame.iloc[m][["series", "demo", "round"]].to_dict(),
                                tick[m],
                                I[k[m]],
                                J[k[m]],
                                prob[m],
                                1 - z["corner"][m, 3],
                                delay[m],
                                same[m],
                            )
    table = pd.DataFrame(records)
    table.to_csv(OUT / "umberline.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            (table.scope == "all") & (table.target == "joint"),
            ["base", "model", "start", "brier", "gain", "low", "high", "up"],
        ]
        .round(6)
        .to_string(index=False)
    )
    print(
        table.loc[
            (table.section == "calls") & (table.threshold == 0.35),
            ["model", "n", "hits", "rate", "mean", "lead32", "lead64"],
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    score(*nominate(prepare()))
