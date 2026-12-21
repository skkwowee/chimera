"""Which T-CT pair will produce the first opposing gun kill in five seconds?

Unordered matchups at regular development preplant cutoffs. Extrapolate
the preceding 16 ticks of XY displacement at most 64 ticks ahead. Stop
at the first blocked 8-tick eye or torso step. Compare both players moving
and each observer held in place against pure reversed motion. Keep weapons,
aim, stance and smoke fixed. These replay cues approximate geometry only.

Conditional choice is evaluated given at least one opposing firearm death.
For all-clock scoring keep the earlier occurrence probability fixed, retain
the no-event option and, for directed links, keep earlier direction odds.
Same-tick first kills split unit mass according to volleygrid16.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from edgejoint16 import combine, reduce
from edgepath16 import draws
from edgepick16 import fit, pool, sides
from edgepick16 import read as board
from history16 import OUT, development, load_forecasts
from reticlepath16 import P, Q, align, movement
from scipy.special import softmax
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from volleyfirst16 import folds
from volleygrid16 import read

CACHE = OUT / "triggerpath-local.npz"
NAMES = ["now", "closing", "entry", "dwell", "single", "mutual", "exact", "frozen_entry", "frozen_aim", "frozen_fresh"]


def paths(scene, banks, absolute, idx, row, j, z, x, eye, body, v, check):
    # Work on both directions of every live unordered pair, then pool
    # symmetrically. Directed row order is the same as reticlepath16.
    n = len(j)
    a, b = P[j], Q[j]
    u = np.tile(row, 2)
    i, k = np.r_[a, b], np.r_[b, a]
    order = np.r_[j, 25 + 5 * (b % 5) + a]
    rr = absolute[u]
    ready = z["state"][idx[u], order, 16]
    current_view = z["state"][idx[u], order, 9]
    actual = z["state"][idx[u], order, 13]
    pitch, yaw = np.deg2rad(x[u, i, 4]), np.deg2rad(x[u, i, 3])
    facing = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 1)
    src, head, torso = eye[u, i], eye[u, k], body[u, k]

    def either(value):
        return np.maximum(value[:n], value[n:])

    def both(value):
        return np.minimum(value[:n], value[n:])

    ea, ep = align(src, head, facing)
    ta, tp = align(src, torso, facing)
    nearby = np.maximum(ea, ta)
    precise = np.maximum(ep, tp)
    now = either(np.maximum(nearby, precise) * current_view * ready)
    blank = either(actual) == 0
    gap = np.linalg.norm(head[:n] - src[:n], axis=1)
    did = check[rr, i, k, 0]
    np.testing.assert_array_equal(clear(scene, src, torso), did)
    np.testing.assert_array_equal(clear(scene, src, head), check[rr, i, k, 1])

    def mark(shift, frozen):
        origin = src if frozen else src + shift[u, i]
        high = head + shift[u, k]
        mid = torso + shift[u, k]
        top = clear(scene, origin, high)
        low = clear(scene, origin, mid)
        ok = top | low
        g = np.where(ok)[0]
        ok[g] &= ~obscured(banks, rr[g], origin[g], mid[g])
        t = np.where(ok)[0]
        wide = np.zeros(len(ok), dtype="f")
        tight = wide.copy()
        if len(t):
            dt, nt = align(origin[t], high[t], facing[t])
            dm, nm = align(origin[t], mid[t], facing[t])
            wide[t] = np.maximum(dt * top[t], dm * low[t]) * (0.25 + 0.75 * ready[t])
            tight[t] = np.maximum(nt * top[t], nm * low[t]) * ready[t]
        return either(ok), either(wide), both(wide), either(tight)

    def simulate(sign):
        score = np.zeros((n, len(NAMES)), dtype="f")
        score[:, 0] = now
        for step, shift in enumerate(movement(scene, eye, body, v * sign)):
            discount = [1.0, 0.85, 0.6, 0.35][step]
            seen, aim, duel, tight = mark(shift, False)
            peek, held, _, dot = mark(shift, True)
            stat = score[:, 2:]
            candidate = discount * np.column_stack([seen, 0 * seen, aim, duel, tight, peek, held, blank * dot])
            stat[:] = np.maximum(stat, candidate)
            score[:, 3] += 0.25 * seen
            if step == 2:
                then = head[:n] + shift[row, b] - src[:n] - shift[row, a]
                closure = (gap - np.linalg.norm(then, axis=1)) / 250
                score[:, 1] = closure * np.exp(-gap / 1200)
        return score

    return simulate(1), simulate(-1)


def extract(d, h, z):
    r = z["r"]
    valid = sides(z["valid"])[0]
    x = h[r, -1]
    old = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, -3]
    v = (x[:, :, :3] - old[:, :, :3]) * 0.5
    v[..., 2] = 0
    v *= np.minimum(1, 31.25 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
    v *= ((x[:, :, 5] > 0) & (old[:, :, 5] > 0))[:, :, None]
    eye = x[:, :, :3].copy()
    body = eye.copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    body[:, :, 2] += 45 - 14 * x[:, :, 11]
    banks = clouds(d)
    check = np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1]
    f = np.zeros((*valid.shape, len(NAMES)), dtype="f")
    reverse = np.zeros_like(f)
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for start in range(0, len(ix), 1200):
            j = ix[start : start + 1200]
            a, b = np.where(valid[j])
            f[j[a], b], reverse[j[a], b] = paths(scene, banks, r[j], j, a, b, z, x[j], eye[j], body[j], v[j], check)
        print("mesh", name, len(ix), flush=True)
        del mesh, scene, tri
    assert np.isfinite(f).all() and np.isfinite(reverse).all()
    assert not f[~valid].any() and not reverse[~valid].any()
    np.testing.assert_array_equal(f[:, :, 0], reverse[:, :, 0])
    assert (f[:, :, 3] <= 1).all()
    tmp = CACHE.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, r=r, x=f, back=reverse, columns=np.array(NAMES))
    tmp.replace(CACHE)


def load(d, h, z):
    if not CACHE.exists():
        extract(d, h, z)
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        np.testing.assert_array_equal(f["columns"], NAMES)
        return f["x"], f["back"]


def fit_candidates(d, r, n, inputs, t, valid, split):
    y = sum(sides(t["edge"]))
    hit = t["k"] >= 0
    np.testing.assert_allclose(y.sum(1), hit)
    use, parts = folds(d, r, n, split)
    with np.load(OUT / f"volleyfirst-{split}-local.npz") as c:
        np.testing.assert_array_equal(r[use], c["r"])
        source = c["full"]
    direction_t, direction_ct = sides(source[:, :50])
    pair = direction_t + direction_ct
    mass = pair.sum(1, keepdims=True)
    assert np.min(mass) > 0
    base = np.zeros_like(y)
    base[use] = pair / mass
    pred = {"base": base}
    for name, features in inputs.items():
        p = np.zeros_like(y)
        for it, (train, test) in enumerate(parts):
            keep = train & hit
            beta = fit(features[keep], valid[keep], y[keep])
            p[test] = softmax(np.where(valid[test], features[test] @ beta, -np.inf), axis=1)
            if it % 30 == 0:
                print(split, name, it, flush=True)
        np.testing.assert_allclose(p.sum(1), use)
        pred[name] = p
    return use, pred, source


def interval(d, r, values):
    result = {}
    for group in ["series", "event"]:
        idx = pd.factorize(d[group].to_numpy()[r])[0]
        count = np.bincount(idx)
        change = np.bincount(idx, values)
        boot = draws(len(count))
        score = boot @ change / (boot @ count)
        result[group + "_up"] = (change > 0).sum()
        result[group + "_low"], result[group + "_high"] = np.quantile(score, [0.025, 0.975])
    return result


def picked(q, truth, k=1):
    choice = np.argsort(-q, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(truth, choice, axis=1).sum(1)


def report(d, r, split, key, ref, task, scope, y, p, q):
    old = ((q - y) ** 2).sum(1)
    err = ((p - y) ** 2).sum(1)
    stats = {}
    if task == "given":
        stats = dict(
            top=picked(p, y).mean(),
            previous=picked(q, y).mean(),
            top2=picked(p, y, 2).mean(),
            previous2=picked(q, y, 2).mean(),
        )
    return dict(
        split=split,
        task=task,
        scope=scope,
        model=key,
        ref=ref,
        n=len(p),
        brier=err.mean(),
        base=old.mean(),
        gain=(old - err).mean(),
        **stats,
        **interval(d, r, old - err),
    )


def calls(d, r, t, mass, truth, pred, hidden):
    """Compare nominations at identical first clocks, then allow each
    model its own first threshold crossing. Counts share mass at ties."""
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    lead = t["lead"] >= 64
    no = t["k"] < 0

    def first(keep):
        u = np.flatnonzero(keep)
        order = u[np.lexsort((sec[u], group[u]))]
        return order[np.unique(group[order], return_index=True)[1]]

    rows = []
    for scope in ["all", "hidden"]:
        available = hidden if scope == "hidden" else r >= 0
        for policy, threshold in [("fixed", 0.5), ("own", 0.3), ("own", 0.5)]:
            top = {}
            for name, q in pred.items():
                joint = q * mass[:, None]
                confidence = joint.max(1)
                u = first(available & ((mass if policy == "fixed" else confidence) >= threshold))
                if not len(u):
                    continue
                correct = picked(q[u], truth[u])
                top[name] = correct
                details = {}
                if policy == "fixed" and name != "base":
                    gain = correct - top["base"]
                    details = dict(gain=gain.mean(), **interval(d, r[u], gain))
                rows.append(
                    dict(
                        split="strict",
                        task=policy,
                        scope=scope,
                        model=name,
                        threshold=threshold,
                        n=len(u),
                        hits=correct.sum(),
                        observed=correct.mean(),
                        forecast=confidence[u].mean(),
                        hits2=picked(q[u], truth[u], 2).sum(),
                        lead1=(lead[u] * correct).sum(),
                        no_kill=no[u].sum(),
                        **details,
                    )
                )
    return rows


def evaluate(d, n, z, t, models, split):
    r = z["r"]
    valid = sides(z["valid"])[0]
    use, pred, source = fit_candidates(d, r, n, models, t, valid, split)
    pair = sum(sides(t["edge"]))
    truth = np.c_[t["edge"][use], t["k"][use] < 0]
    a, b = sides(source[:, :50])
    mass = (a + b).sum(1)
    direction = np.divide(a, a + b, out=np.zeros_like(a), where=a + b > 0)
    joint = {name: combine(mass, p[use], direction) for name, p in pred.items()}
    np.testing.assert_allclose(joint["base"], source, atol=1.0e-8)
    never = ~z["state"][:, :, 13].any(1)
    scopes = dict(all=use)
    pairs = [("live", "base"), ("live", "reverse"), ("reverse", "base")]
    if split == "strict":
        scopes.update(hidden=never, core=r < n, extra=r >= n)
        pairs.extend([("live", "coast"), ("live", "joint"), ("coast", "base"), ("joint", "coast")])
    rows = []
    for label, sel in scopes.items():
        for key, ref in pairs:
            if label != "all" and (key != "live" or ref not in ["base", "reverse"]):
                continue
            held = sel[use]
            death = sel & (t["k"] >= 0)
            rows.append(
                report(d, r[death], split, key, ref, "given", label, pair[death], pred[key][death], pred[ref][death])
            )
            if label == "all" and split == "strict":
                for timing, mask in [("early", t["lead"] < 64), ("late", t["lead"] >= 64)]:
                    at = death & mask
                    rows.append(
                        report(d, r[at], split, key, ref, "given", timing, pair[at], pred[key][at], pred[ref][at])
                    )
            for task in ["pair", "edge", "victim", "shooter"]:
                if label != "all" and task != "pair":
                    continue
                u = reduce(truth, task)[held]
                p = reduce(joint[key], task)[held]
                q = reduce(joint[ref], task)[held]
                rows.append(report(d, r[sel], split, key, ref, task, label, u, p, q))
    if split == "strict":
        rows.extend(calls(d, r, t, mass, pair, pred, never))
    return rows


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    z, _ = board()
    f, b = load(d, h, z)
    t = read()
    r = z["r"]
    np.testing.assert_array_equal(t["r"], r)
    view = pool(z)
    base = np.concatenate([view[k] for k in ["base", "velocity", "side"]], axis=2)

    # Coast keeps the same cutoff reticle and signed half-second closure
    # but drops projected lines. Joint keeps simultaneous motion, omitting
    # the independently frozen-observer opportunities.
    def add(x):
        return np.ascontiguousarray(np.concatenate([base, x], axis=2), dtype="f")

    controls = dict(live=add(f), reverse=add(b))
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        models = dict(**controls, coast=add(f[:, :, :2]), joint=add(f[:, :, :7])) if split == "strict" else controls
        rows.extend(evaluate(d, n, z, t, models, split))
        df = pd.DataFrame(rows)
        df.round(10).to_csv(OUT / "triggerpath.csv", index=False)
    print(
        df.query("model=='live' and ref=='base' and scope=='all'")[
            ["split", "task", "n", "base", "brier", "gain", "event_low", "event_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
