"""Holding a line versus moving into it at preplant clocks, development only.

From each sampled pose, project XY displacement over the previous 16 ticks
in eight steps of eight ticks each. Stop a player when the eye or torso
trajectory would hit the map. Test the current, 8, 16, 32 and 64 tick
projections, with each opponent frozen and both moving. Keep current aim,
stances and smoke fixed. Compare joint reverse motion, no movement and a
cyclically reassigned opponent. Clear rays and reticle distances are
spectator proxies. They cannot certify what players see or where they go.

Use the same unambiguous training links, logistic penalty and held splits
as volleyfirst16. Direction scores condition on the actual first link,
while the remaining Brier scores include all clocks and all 50 directions
plus no kill. Keep the original first-pair mass fixed. Positive gain means
lower Brier. Conditional "favored" contrasts measure which link member
won, not whether the fight occurred. Spectator "alert" counts include
clocks without an opposing gun kill. Ties split unit mass.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from commitjoint16 import data, fitlog
from edgejoint16 import reduce
from edgepath16 import draws
from edgepick16 import sides
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from volleyfirst16 import features, folds
from volleygrid16 import read

CACHE = OUT / "reticlepath-local.npz"
P = I[:25]
Q = J[:25]


def along(scene, start, end):
    u = np.ascontiguousarray(start, dtype="f")
    v = np.ascontiguousarray(end - start, dtype="f")
    return scene.run(u, v, query="DISTANCE")


def movement(scene, eye, body, velocity):
    delta = np.zeros_like(velocity)
    active = (velocity**2).sum(2) > 0
    for k in range(1, 9):
        for start in [eye, body]:
            src = (start + delta)[active]
            if len(src):
                active[active] = clear(scene, src, src + velocity[active])
        delta[active] += velocity[active]
        if k in [1, 2, 4, 8]:
            yield delta.copy()


def align(eye, end, f):
    state = end - eye
    reach = np.linalg.norm(state, axis=1).clip(min=1)
    forward = (f * state).sum(1)
    angle = np.rad2deg(np.arccos((forward / reach).clip(-1, 1)))
    miss = np.sqrt((reach**2 - forward**2).clip(min=0))
    return np.exp(-angle / 5), np.exp(-miss / 16) * (forward > 0)


def crossing(scene, bank, now, base, dest, mid, facing, yaw, v, moving, hidden, ready, near):
    # Freeze the observer. At what point would the opponent's recent
    # horizontal trajectory cross the vertical plane of that reticle?
    right = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros(len(yaw), "f")], axis=1)
    offset = ((dest - base) * right).sum(1)
    rate = (v * right).sum(1)
    depth = ((dest - base) * facing).sum(1)
    angle = np.exp(-np.abs(offset) / 85) * (depth > 0)
    center = along(scene, base, base + depth.clip(min=1)[:, None] * facing)
    straight = (center > 0.97) & (depth > 0)
    left = along(scene, base, base + depth.clip(min=1)[:, None] * facing + right * 45)
    other = along(scene, base, base + depth.clip(min=1)[:, None] * facing - right * 45)
    edge = straight & ((left < 0.97) | (other < 0.97))
    opened = straight * angle * ready
    cover = np.c_[opened, opened * hidden, opened * near, edge * angle, edge * angle * hidden]
    when = np.divide(-offset, rate, out=np.zeros_like(offset), where=abs(rate) > 0.5)

    def sweep(sign):
        t = sign * when
        ids = np.flatnonzero((t > 0) & (t <= 8) & (depth > 0))
        vals = np.zeros((len(v), 6), dtype="f")
        if not len(ids):
            return vals
        move = v[ids] * when[ids, None]
        eye = dest[ids] + move
        torso = mid[ids] + move
        # Straight segment only. Do not use the next sampled replay pose.
        mobile = clear(scene, dest[ids], eye) & clear(scene, mid[ids], torso)
        ray = clear(scene, base[ids], eye) | clear(scene, base[ids], torso)
        veil = obscured(bank, now[ids], base[ids], torso)
        valid = mobile & ray & ~veil
        top, skull = align(base[ids], eye, facing[ids])
        chest, body = align(base[ids], torso, facing[ids])
        weight = np.exp(-t[ids] / 6) * valid
        precise = np.maximum(skull, body) * weight * ready[ids]
        broad = np.maximum(top, chest) * weight * ready[ids]
        vals[ids] = np.c_[weight, precise, broad, precise * hidden[ids], broad * hidden[ids], broad * (1 - moving[ids])]
        return vals

    return [cover, sweep(1), sweep(-1)]


def part(scene, bank, r, z, x, velocity, eye, body, frame, pair, global_index, visible):
    a = P[pair]
    b = Q[pair]
    # Stack both directions so the frozen-target and frozen-source
    # geometry is evaluated at exactly the same pair of poses.
    row = np.tile(frame, 2)
    owner = np.r_[a, b]
    opponent = np.r_[b, a]
    cache_index = np.r_[pair, 25 + b % 5 * 5 + a]
    n = len(owner)
    now = r[row]
    ready = z["state"][global_index[row], cache_index, 16]
    actual = z["state"][global_index[row], cache_index, 9]
    base = eye[row, owner]
    dest = eye[row, opponent]
    mid = body[row, opponent]
    yaw, pitch = np.deg2rad(x[row, owner, 3:5]).T
    facing = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 1)
    current = along(scene, base, dest)
    solid = along(scene, base, mid)
    np.testing.assert_array_equal(visible[now, owner, opponent, 0], solid > 1)
    np.testing.assert_array_equal(visible[now, owner, opponent, 1], current > 1)
    gap = np.linalg.norm(dest - base, axis=1)
    cover = np.where(current <= 1, np.exp(-current.clip(0, 1) * gap / 150), 0.0)
    reverse = np.r_[len(a) + np.arange(len(a)), np.arange(len(a))]
    thin = (current + current[reverse] > 0.84) & (current <= 1)
    moving = np.linalg.norm(velocity[row, owner], axis=1) / 31.25
    wall = (current <= 1) & (solid <= 1)
    hidden = wall & wall[reverse]
    current_head, current_dot = align(base, dest, facing)
    current_body, current_chest = align(base, mid, facing)
    current_near = np.maximum(current_head, current_body)
    current_hit = np.maximum(current_dot, current_chest)
    static = np.c_[
        current_near,
        current_hit,
        actual * current_near,
        actual * current_hit,
        current_hit * ready,
        actual * current_near * ready,
    ]
    # Directional distance to the first intervening map surface, with a
    # separate contrast for a thin occluder relative to the entire segment.
    cover_block = np.c_[cover, cover * thin, cover * current_near, cover * ready, cover * moving]
    sweep = crossing(
        scene, bank, now, base, dest, mid, facing, yaw, velocity[row, opponent], moving, hidden, ready, current_near
    )
    speed = np.c_[moving, moving * current_near, moving * ready, moving * actual]
    dirs = [np.zeros((n, 8), dtype="f") for _ in range(4)]
    had = [np.zeros(n, bool) for _ in dirs]

    def test(k, delta, decay):
        start = base + delta[row, owner] * (k % 2 == 0)
        head = dest + delta[row, opponent]
        torso = mid + delta[row, opponent]
        high = clear(scene, start, head)
        low = clear(scene, start, torso)
        valid = high | low
        idx = np.where(valid)[0]
        valid[idx] &= ~obscured(bank, now[idx], start[idx], torso[idx])
        selected = np.where(valid)[0]
        if not len(selected):
            return
        before = had[k][selected]
        had[k][selected] = True
        mark = facing[selected]
        ah, nh = align(start[selected], head[selected], mark)
        ab, nb = align(start[selected], torso[selected], mark)
        angle = np.maximum(ah * high[selected], ab * low[selected])
        dot = np.maximum(nh * high[selected], nb * low[selected])
        can = ready[selected]
        fresh = (~before) & hidden[selected]
        held = 1 - moving[selected]
        item = decay * np.column_stack(
            [
                np.ones(len(can)),
                angle,
                dot,
                angle * can,
                fresh * angle * can,
                fresh * dot * can,
                held * can * angle,
                angle * (1 - current_near[selected]),
            ]
        )
        dirs[k][selected] = np.maximum(dirs[k][selected], item)

    for sign in [1, -1]:
        for step, delta in enumerate(movement(scene, eye, body, velocity * sign)):
            scale = [1.0, 0.9, 0.7, 0.45][step]
            if sign == 1:
                test(0, delta, scale)
                test(1, delta, scale)
            else:
                test(2, delta, scale)
                test(3, delta, scale)

    # Joint forward movement, independent target advance and joint reverse.
    # The leave-one-still scenario estimates someone walking into a held line.
    def difference(mat):
        return (mat[: len(a)] - mat[len(a) :]).astype("f")

    return np.column_stack([difference(z) for z in [static, cover_block, speed, *dirs[:3], *sweep, dirs[3]]])


def geometry(d, h, z):
    r = z["r"]
    n = len(r)
    x = h[r, -1]
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, -3]
    live = x[..., 5] > 0
    velocity = (x[:, :, :3] - fine[:, :, :3]) / 2
    velocity[..., 2] = 0
    velocity *= np.minimum(1, 31.25 / np.linalg.norm(velocity, axis=2, keepdims=True).clip(min=1))
    velocity *= (live & (fine[:, :, 5] > 0))[:, :, None]
    eye = x[:, :, :3].copy()
    body = eye.copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    body[:, :, 2] += 45 - 14 * x[:, :, 11]
    bank = clouds(d)
    valid = sides(z["valid"])[0]
    visible = np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1]
    out = np.zeros((n, 25, 64), dtype="f")
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for start in range(0, len(ix), 1200):
            k = ix[start : start + 1200]
            t, j = np.where(valid[k])
            out[k[t], j] = part(scene, bank, r[k], z, x[k], velocity[k], eye[k], body[k], t, j, k, visible)
        print("mesh", name, len(ix), flush=True)
        del mesh, scene, tri
    assert np.isfinite(out).all()
    return out


def board():
    with np.load(OUT / "edgeboard-local.npz") as f:
        return {k: f[k] for k in ["r", "valid", "state", "forward", "cue", "side"]}


def groups():
    f = np.arange(15, 23)
    e = np.arange(23, 31)
    both = np.r_[f, e]
    hold = np.r_[15, 16, 18, 19, 20, 21, 23, 24, 26, 27, 28, 29]
    precise = np.r_[0:6]
    cover = np.r_[6:11]
    speed = np.r_[11:15]
    allcols = np.r_[precise, cover, speed, hold]
    return dict(
        base=np.array([], int),
        static=precise,
        cover=cover,
        speed=speed,
        forward=f,
        reverse=np.arange(31, 39),
        exposure=e,
        project=both,
        no_move=np.r_[precise, cover, speed],
        full=allcols,
        compact=np.r_[2, 3, 5, 7, 11, 14, 19, 27, 47],
        compact_static=np.r_[2, 3, 5, 7, 11, 14],
        compact_reverse=np.r_[2, 3, 5, 7, 11, 14, 35, 60, 53],
        retreat=np.r_[56:64],
        plane=np.r_[44:50],
        back_plane=np.r_[50:56],
        open_edge=np.r_[39:44],
        enhanced=np.r_[allcols, 39:50],
        opposite=np.r_[allcols, 39:44, 50:56],
        speed_exposure=np.r_[speed, e],
    )


def bank(d, h, z):
    check = None
    if CACHE.exists():
        with np.load(CACHE) as c:
            np.testing.assert_array_equal(c["r"], z["r"])
            if "retreat" in c.files:
                return np.concatenate([c["bank"], c["sweep"], c["retreat"]], 2)
            check = c["bank"]
    out = geometry(d, h, z)
    if check is not None:
        np.testing.assert_array_equal(out[:, :, :39], check)
    cols = groups()["full"]
    tmp = CACHE.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        r=z["r"],
        bank=out[:, :, :39],
        sweep=out[:, :, 39:56],
        retreat=out[:, :, 56:],
        x=np.ascontiguousarray(out[:, :, cols]),
        cols=cols,
    )
    tmp.replace(CACHE)
    return out


def train(d, n, z, t, g, v, split, base):
    """Fit only on unambiguous training directions. Score held clocks before using labels."""
    r = z["r"]
    a, b = sides(t["edge"])
    j = (a + b).argmax(1)
    y = a.sum(1) > 0
    known = (t["k"] >= 0) & ~t["alt"]
    use, fold = folds(d, r, n, split)
    specs = groups()
    strict = split == "strict"
    variants = (
        list(specs)
        if strict
        else [
            "base",
            "static",
            "exposure",
            "full",
            "no_move",
            "enhanced",
            "compact",
            "compact_static",
            "compact_reverse",
            "retreat",
        ]
    )
    if strict:
        variants.append("peer")
    # The denser candidate blocks are only needed for held prediction.
    # Evaluate all 25 pairs at each test clock, independent of the label.
    row = np.arange(len(r))
    peer = 5 * g["peer"][row, P[j]] + g["peer"][row, Q[j]] % 5
    xs = {}
    for name in variants:
        extra = v[row, peer][:, specs["full"]] if name == "peer" else v[row, j][:, specs[name]]
        xs[name] = np.column_stack([base[row, j], extra]).astype(float)
    pred = {k: np.full((len(r), 25), np.nan) for k in variants}
    for it, (train, test) in enumerate(fold):
        u = train & known
        assert not (train & test).any()
        fixed = base[test].astype(float)
        cur = v[test].astype(float)
        wrong = g["peer"][test]
        for name, x in xs.items():
            model = fitlog(x[u], y[u], 0.15)
            p = model.coef_[0]
            boundary = fixed.shape[-1]
            first = model.intercept_[0] + fixed @ p[:boundary]
            if name != "base":
                cols = specs["full" if name == "peer" else name]
                weight = np.zeros(v.shape[-1])
                weight[cols] = p[boundary:]
                inc = cur @ weight
                if name == "peer":
                    link = 5 * wrong[:, P] + wrong[:, Q] % 5
                    inc = np.take_along_axis(inc, link, axis=1)
                first += inc
            pred[name][test] = expit(first)
        if it % 30 == 0:
            print(split, it, flush=True)
    assert all(np.isfinite(q[use]).all() for q in pred.values())
    with np.load(OUT / f"volleyfirst-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r[use])
        original = f["full"]
    p, q = sides(original[:, :50])
    # Recover the measured direction posterior and validate the exact
    # volleyfirst16 full model. Do not change pair or occurrence mass.
    np.testing.assert_allclose(pred["base"][use] * (p + q), p, atol=1.0e-8)
    return known, y, j, pred, use, p + q, original


def summary(d, r, split, task, scope, name, ref, before, after):
    gain = before - after
    diag = {}
    for key in ["event", "series"]:
        ix = pd.factorize(d[key].to_numpy()[r])[0]
        size = np.bincount(ix)
        total = np.bincount(ix, gain)
        count = draws(len(size))
        diag[key + "_up"] = (total > 0).sum()
        diag[key + "_low"], diag[key + "_high"] = np.quantile((count @ total) / (count @ size), [0.025, 0.975])
    return dict(
        split=split,
        task=task,
        scope=scope,
        model=name,
        ref=ref,
        n=len(r),
        base=before.mean(),
        brier=after.mean(),
        gain=gain.mean(),
        **diag,
    )


def calls(d, r, t, pred, pair, v, wall):
    """First hidden-pair call in a round, false alarms retained.

    Score the pair with greatest original held mass among eligible pairs,
    without using the direction or timing of a realized death. A positive
    reticle gap favors the T; do not downselect based on the death label.
    """
    grp = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    rows = []
    left, right = sides(t["edge"])
    for label, col in [("frozen", 27), ("forward", 19), ("reverse", 35), ("plane", 47), ("back_plane", 53)]:
        favored = v[:, :, col] > 0
        for minimum in [0.1, 0.3]:
            ok = wall & (abs(v[:, :, col]) >= minimum)
            j = np.where(ok, pair, -1).argmax(1)
            for lower in [0, 0.2]:
                keep = ok.any(1) & (pair[np.arange(len(j)), j] >= lower)
                u = np.flatnonzero(keep)
                if not len(u):
                    continue
                ordered = u[np.lexsort((sec[u], grp[u]))]
                ids = ordered[np.unique(grp[ordered], return_index=True)[1]]
                k = j[ids]
                t_adv = favored[ids, k]
                before = np.where(t_adv, pred["base"][ids, k], 1 - pred["base"][ids, k])
                after = np.where(t_adv, pred["full"][ids, k], 1 - pred["full"][ids, k])
                true = np.where(t_adv, left[ids, k], right[ids, k])
                wrong = np.where(t_adv, right[ids, k], left[ids, k])
                mass = pair[ids, k]
                rows.append(
                    dict(
                        split="strict",
                        task="alert",
                        scope=label,
                        threshold=minimum,
                        pair_min=lower,
                        n=len(ids),
                        correct=true.sum(),
                        reversed=wrong.sum(),
                        no_kill=(t["k"][ids] < 0).sum(),
                        observed=true.mean(),
                        old=(mass * before).mean(),
                        forecast=(mass * after).mean(),
                        lead1=true[t["lead"][ids] >= 64].sum(),
                    )
                )
    return rows


def evaluate(d, n, z, t, g, v, split, base):
    r = z["r"]
    known, y, j, pred, use, pair, old = train(d, n, z, t, g, v, split, base)
    rows = []
    ids = np.flatnonzero(known & use)
    a, b = sides(z["state"])
    visible = a[ids, j[ids], 9] + b[ids, j[ids], 9] > 0
    wall = a[ids, j[ids], 13] + b[ids, j[ids], 13] == 0
    early = t["lead"][ids] <= 64
    cues = v[ids, j[ids]]
    loss = {k: (q[ids, j[ids]] - y[ids]) ** 2 for k, q in pred.items()}
    scopes = dict(all=ids >= 0)
    if split == "strict":
        scopes.update(
            early=early,
            late=~early,
            blocked=wall,
            potential=visible,
            clear_no_view=~wall & ~visible,
            core=r[ids] < n,
            extra=r[ids] >= n,
        )
    for label, mask in scopes.items():
        pairs = [(k, "base") for k in pred if k != "base"]
        pairs += [
            ("full", "no_move"),
            ("enhanced", "full"),
            ("compact", "compact_static"),
            ("compact", "full"),
            ("compact", "compact_reverse"),
            ("exposure", "retreat"),
        ]
        if split == "strict":
            pairs.extend(
                [
                    ("full", "peer"),
                    ("full", "static"),
                    ("exposure", "reverse"),
                    ("forward", "reverse"),
                    ("full", "exposure"),
                    ("plane", "back_plane"),
                    ("enhanced", "opposite"),
                ]
            )
        if label != "all":
            pairs = [
                ("exposure", "base"),
                ("full", "base"),
                ("full", "no_move"),
                ("enhanced", "full"),
                ("compact", "base"),
            ]
        for key, ref in pairs:
            rows.append(summary(d, r[ids[mask]], split, "direction", label, key, ref, loss[ref][mask], loss[key][mask]))
    # Use the same joint first-pair forecasts across every arm.
    truth = np.c_[t["edge"][use], t["k"][use] < 0]
    models = [
        "base",
        "full",
        "exposure",
        "no_move",
        "enhanced",
        "compact",
        "compact_static",
        "compact_reverse",
        "retreat",
    ]
    for task in ["edge", "shooter", "victim", "side"]:
        losses = {}
        target = reduce(truth, task)
        for key in models:
            p = pred[key][use]
            reverse = (pair * (1 - p)).reshape(-1, 5, 5).swapaxes(1, 2).reshape(-1, 25)
            score = np.c_[pair * p, reverse, old[:, 50]]
            if key == "base":
                np.testing.assert_allclose(score, old, atol=1e-8)
            assert np.isfinite(score).all()
            losses[key] = ((reduce(score, task) - target) ** 2).sum(1)
        for key, ref in [
            ("full", "base"),
            ("full", "no_move"),
            ("exposure", "base"),
            ("enhanced", "full"),
            ("compact", "base"),
            ("compact", "compact_static"),
            ("compact", "compact_reverse"),
            ("exposure", "retreat"),
            ("compact", "full"),
        ]:
            rows.append(summary(d, r[use], split, task, "all", key, ref, losses[ref], losses[key]))
    if split == "strict":
        rows.extend(calls(d, r, t, pred, pair, v, a[:, :, 13] + b[:, :, 13] == 0))
        for label, col in [("frozen", 27), ("forward", 19), ("reverse", 35), ("plane", 47), ("back_plane", 53)]:
            # Conditional diagnostic only. This does not predict which
            # opponents will actually fight at the time of the alert.
            for minimum in [0.1, 0.3]:
                mask = (abs(cues[:, col]) >= minimum) & wall
                if not mask.any():
                    continue
                ix = ids[mask]
                t_adv = cues[mask, col] > 0
                result = y[ix] == t_adv
                q = pred["base"][ix, j[ix]]
                s = pred["full"][ix, j[ix]]
                before = np.where(t_adv, q, 1 - q)
                after = np.where(t_adv, s, 1 - s)
                rows.append(
                    dict(
                        split=split,
                        task="favored",
                        scope=label,
                        threshold=minimum,
                        n=len(ix),
                        correct=result.sum(),
                        observed=result.mean(),
                        old=before.mean(),
                        forecast=after.mean(),
                        lead1=(t["lead"][ix] >= 64).sum(),
                    )
                )
    return rows


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    z = board()
    t = read()
    g, _ = data()
    np.testing.assert_array_equal(z["r"], g["r"])
    np.testing.assert_array_equal(z["r"], t["r"])
    a = bank(d, h, z)
    base = features(z, g)["full"]
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        rows.extend(evaluate(d, n, z, t, g, a, split, base))
    out = pd.DataFrame(rows)
    out.round(10).to_csv(OUT / "reticlepath.csv", index=False)
    print(
        out.query("scope=='all' and model=='full' and ref=='base'")[
            ["split", "task", "n", "base", "brier", "gain", "event_low", "event_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
