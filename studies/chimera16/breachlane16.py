"""Can an opponent cover a hypothetical approach to a site?

For every living player, probe eye and torso at the farthest directed
nav centers within 300 and 550 units along each site's shortest route.
If stuck at the source, keep the current position. Freeze opponents or
advance them by up to one second from the last 16 ticks of motion, with
static collision stops. Pose, aim, smoke, flashes and gear remain fixed.
These are potential geometric opportunities for spectator analysis.
A probe has no access to an observed future location or route choice.

Each live T with 300 to 1500 route units left contributes once per
eligible site. Score the commitgrid surviving advance at +5 s, and any
death by +5 s at the same cutoffs. Early ends without a positive label
count as misses. A separate plant forecast uses every preplant clock.
Distances, roster, health and clock are augmented with recent motion,
facing, current bilateral sight and prior activity. Wrong reassigns probe
features across living teammates. Reverse shifts opponents backwards.
The controls retain the mover's own features and candidate site.
Hold out event, both teams and map. Gains are paired reductions in
binary Brier loss. Intervals resample clusters with held fits fixed.

For the attribution check, keep Ts with no current geometric ray at
all, who would encounter a loaded opponent aimed within 15 degrees
at one of these waypoints. Name the defender with largest joint
proximity and alignment. Match controls on these exact player clocks.
Success is that defender damaging or killing the T by any means within
five seconds. Gains there measure additional successes per opportunity.
Incoming means more than half the capped speed component toward the
550-unit waypoint over the preceding half-second. Eligible opportunities
can repeat across two sites; the hidden, held-ray subset has unique
player clocks here.

Plant-by-15 uses both sites ordered by commitgrid focus. The leanclock
C4 route includes its drop-and-retrieval proxy wherever available. Weight
lane risks by proximity to that site and clock-time activity, giving the
carrier extra weight. A site swap retains all source positions but uses
the other destination's path. No eventual carrier or plant site is used.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from commitjoint16 import data
from commitstrict16 import compare
from edgepath16 import aim
from exactbridge16 import partners
from firstrike16 import I, J
from history16 import DEST, OUT, development, load_forecasts
from leanexit16 import project
from reticlepath16 import movement
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from sklearn.linear_model import LogisticRegression
from startcover16 import clouds, obscured

CACHE = OUT / "breachlane-local.npz"
NAMES = [
    "near",
    "wall",
    "veiled",
    "flash",
    "clear_near",
    "aim",
    "armed",
    "early",
    "two_guns",
    "move_near",
    "move_aim",
    "move_gain",
]


def plan(d, h, g, t):
    r = g["r"]
    pos = h[r, -1]
    frame = d.iloc[r].reset_index(drop=True)
    nav = np.load(OUT / "pressgrid-local.npz")["nav"][r, :, -1]
    order = np.c_[t["site"], 1 - t["site"]]

    def one(slots):
        v = pos[:, slots, :6]
        return project(frame, v, nav[:, :, slots])[:, :, 1:3, :5, :3]

    target = np.concatenate([one(np.arange(10)), one((np.arange(10) + 5) % 10)], 3)
    target = target[np.arange(len(r))[:, None], order]
    np.testing.assert_allclose(np.linalg.norm(target[:, :, 1] - pos[:, None, :, :3], axis=-1), g["norm"], atol=1e-4)
    return target


def part(scene, xyz, pose, v, scope, ready, flash, bank):
    n = len(pose)
    live = pose[..., 5] > 0
    eye = pose[..., :3].copy()
    body = eye.copy()
    eye[..., 2] += 64 - 18 * pose[..., 11]
    body[..., 2] += 45 - 14 * pose[..., 11]
    q, e = np.where(live[:, I] & live[:, J])
    i, j = I[e], J[e]
    target = xyz[q, :, :, i, :].reshape(-1, 4, 3)
    high = target.copy()
    high[..., 2] += 64 - 18 * pose[q, i, 11, None]
    low = target.copy()
    low[..., 2] += 45 - 14 * pose[q, i, 11, None]
    arm = ready[q, j, None] & ~flash[q, j, None]
    rating = (0.25 + 0.75 * ready[q, j, None]) * ~flash[q, j, None]

    def scatter(values):
        a = np.zeros((n, 50, 2, 2, len(values)), dtype="f")
        a[q, e] = np.stack(values, axis=-1).reshape(len(q), 2, 2, -1)
        return a.reshape(n, 10, 5, 2, 2, -1).transpose(0, 3, 1, 2, 4, 5)

    def line(at):
        # Each i is the hypothetical mover. Its opponent j holds or
        # shifts with the same velocity estimate for both site probes.
        origin = np.repeat(at, 4, axis=0)
        torso = low.reshape(-1, 3)
        wall = clear(scene, origin, torso) | clear(scene, origin, high.reshape(-1, 3))
        u = np.flatnonzero(wall)
        veil = np.zeros(len(wall), bool)
        veil[u] = obscured(bank, q[u // 4], origin[u], torso[u])
        blocked = veil.reshape(-1, 4)
        wall = wall.reshape(-1, 4)
        seen = wall & ~blocked
        a, gate, near = aim(at, low, pose[q, j], scope[q, j])
        return near, wall, blocked, seen, a, gate

    now = eye[q, j]
    near, wall, blocked, seen, a, gate = line(now)
    angle = seen * near * a * rating
    freeze = scatter(
        [near, wall, blocked * near * a, seen * near * a * flash[q, j, None], seen * near, angle, seen & gate & arm]
    )
    best = freeze.max((3, 4))
    early = freeze[:, :, :, :, 0, 5].max(3)
    two = freeze[..., 6].max(4).sum(3) >= 2
    static = np.concatenate([best, early[..., None], two[..., None]], axis=-1)
    rating0 = wall * gate * ready[q, j, None] * near * a
    rank = scatter([rating0 * seen * arm, rating0]).max(4)
    named = np.where(rank.max(3) > 0, rank.argmax(3), -1)

    def run(sign):
        final = list(movement(scene, eye, body, v * sign))[-1]
        near1, _, _, ok, b, _ = line(now + final[q, j])
        score = ok * near1 * b * rating
        moving = scatter([ok * near1, score, np.maximum(0, score - angle)]).max((3, 4))
        return np.concatenate([static, moving], axis=-1).astype("f")

    return run(1), run(-1), named


def generate(d, h, g, t):
    r = g["r"]
    pos = h[r, -1]
    target = plan(d, h, g, t)
    old = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, -3]
    v = (pos[..., :3] - old[..., :3]) * 0.5
    v[..., 2] = 0
    v *= np.minimum(1, 31.25 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
    v *= ((pos[..., 5] > 0) & (old[..., 5] > 0))[..., None]
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    ready = (hand[..., 0] >= 4) & (hand[..., 1] > 0) & (hand[..., 2] == 0)
    flash = np.load(OUT / "flashleft-local.npy", mmap_mode="r")[r, -1] > 0
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[r, -1, :, 2] > 0
    bank = clouds(d)[r]
    x = np.zeros((len(r), 2, 10, len(NAMES)), "f")
    back = np.zeros_like(x)
    named = np.full((len(r), 2, 10, 2), -1, int)
    for name, k in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for offset in range(0, len(k), 360):
            ix = k[offset : offset + 360]
            x[ix], back[ix], named[ix] = part(
                scene, target[ix], pos[ix], v[ix], scope[ix], ready[ix], flash[ix], bank[ix]
            )
        print(name, len(k), flush=True)
        del mesh, scene, tri
    np.testing.assert_array_equal(x[..., :9], back[..., :9])
    assert np.isfinite(x).all() and np.isfinite(back).all()
    assert not (x * ~g["live"][:, None, :, None]).any()
    wrong = np.take_along_axis(x, g["peer"][:, None, :, None], axis=2) * g["live"][:, None, :, None]
    np.testing.assert_allclose(x.sum(2, dtype=float), wrong.sum(2, dtype=float), atol=1e-8)
    np.testing.assert_array_equal(x[..., 6] > 0, named[..., 0] >= 0)
    arrays = dict(r=r, names=NAMES, x=x, wrong=wrong, back=back)
    if CACHE.exists():
        with np.load(CACHE) as c:
            for key, vv in arrays.items():
                np.testing.assert_array_equal(c[key], vv)
    else:
        np.savez(CACHE, **arrays)
    print(CACHE, x.shape, x.dtype, flush=True)
    return dict(x=x, wrong=wrong, back=back, named=named)


def credit(rows, d, g, slot, state, named, eligible, incoming):
    ix, s, j = slot
    r = g["r"][ix]
    with np.load(OUT / "outcomes-local.npz") as y:
        who = y["who"][r, j]
        contact = y["damage"][r, :, j]
    pair = 5 * j[:, None] + np.arange(5)
    with np.load(OUT / "triggerpath-local.npz") as z:
        np.testing.assert_array_equal(z["r"], g["r"])
        path = z["x"][ix[:, None], pair]
    ct = 5 + named[slot][:, 0]
    nearest = 5 + state[..., 0].argmax(1)
    moving = 5 + (path[..., 4] + 0.25 * path[..., 2] + 0.1 * state[..., 0]).argmax(1)
    peer = g["peer"][ix, ct]
    assert len(np.unique(10 * ix[eligible] + j[eligible])) == eligible.sum()
    for ctrl, alt in dict(nearest=nearest, moving=moving, peer=peer).items():
        for scope, ok in dict(
            hidden_held=eligible, incoming_held=eligible & incoming, disagree=eligible & (ct != alt)
        ).items():
            for task in ["damage_by", "kill_by"]:

                def true(a, task=task):
                    return who == a if task == "kill_by" else contact[np.arange(len(a)), a] > 0

                test = true(ct)[ok]
                ref = true(alt)[ok]
                gain = test.astype(float) - ref
                w = np.full(len(test), 1 / len(test))
                rows.append(
                    dict(
                        task=task,
                        scope=scope,
                        ref=ctrl,
                        count=len(test),
                        positive=test.sum(),
                        observed=test.mean(),
                        before=ref.mean(),
                        gain=gain.mean(),
                        **compare(d.iloc[r[ok]], gain, w),
                    )
                )


def attack(g, t, z, d, rows):
    r = g["r"]
    route = g["route"]
    live = g["live"]
    ix, s, j = np.where(live[:, None, :5] & (route[:, :, :5] >= 300) & (route[:, :, :5] <= 1500))
    other = 1 - s
    gap = route[ix, s, j]
    reach = np.exp(-route / 1200) * live[:, None]
    slot = (ix, s, j)
    roster = live.reshape(len(r), 2, 5).sum(2)
    clock = g["clock"][ix] / 100
    support = reach.reshape(len(r), 2, 2, 5).sum(3)
    base = np.c_[
        clock,
        clock**3,
        roster[ix],
        s,
        g["confidence"][ix],
        gap / 1000,
        (gap / 1000) ** 2,
        route[ix, other, j] / 2000,
        support[ix, s],
        support[ix, other],
        g["health"][ix, j],
        g["gear"][ix, j],
        g["carrier"][ix, j],
        (g["carrier"][ix] * reach[ix, s]).sum(1),
    ]
    toward = g["align"][ix, s, j]
    away = g["align"][ix, other, j]
    speed = g["stride"][ix, :, j]
    step = g["step"][ix, s, :, j]
    with np.load(OUT / "edgeboard-local.npz") as q:
        np.testing.assert_array_equal(r, q["r"])
        edges = 5 * (5 + np.arange(5)) + j[:, None]
        state = q["state"][ix[:, None], edges]
    # Control for existing fights at the same location. No future
    # endpoint or aim at contact is used in the exposure probes.
    near = state[..., 0]
    view = np.maximum(state[..., 9], state[..., 10])
    wall = np.maximum(state[..., 13], state[..., 14])
    actual = np.c_[
        near.max(1),
        view.max(1),
        wall.max(1),
        (near * state[..., 2]).max(1),
        (view * state[..., 2] * state[..., 16]).max(1),
    ]
    core = np.c_[
        base,
        speed[:, -2:],
        step,
        g["step"][ix, other, -1, j],
        toward[:, [0, 3]],
        away[:, [0, 3]],
        g["norm"][slot] / 550,
        g["signals"][ix, 1, j],
        actual,
    ]

    def lift(x):
        # Giving the model arm x heading lets it distinguish coverage
        # of the current travel direction from a merely nearby lane.
        return np.c_[core, x, x[:, 5] * toward[:, 0], x[:, 6] * toward[:, 3]]

    x = z["x"][slot]
    with np.load(OUT / "triggerpath-local.npz") as q:
        np.testing.assert_array_equal(r, q["r"])
        pair = 5 * j[:, None] + np.arange(5)
        probed = q["x"][ix[:, None], pair].max(1)
    velocity = probed[:, [2, 3, 4, 7, 8]]
    speed_control = np.c_[core, velocity]
    speed_augmented = np.c_[lift(x), velocity]
    fields = dict(
        distance=base,
        core=core,
        near=np.c_[core, x[:, 0]],
        fixed=lift(x[:, :9]),
        wrong=lift(z["wrong"][slot]),
        back=lift(z["back"][slot]),
        full=lift(x),
        velocity=speed_control,
        augmented=speed_augmented,
    )
    advance = np.stack([t["aim"], t["off"]], 1)[slot]
    delay = np.load(OUT / "outcomes-local.npz")["when"][r[ix], j]
    death = (delay > 0) & (delay <= 320)
    assert not (death & advance).any()
    hidden = wall.max(1) == 0
    held = x[:, 6] > 0
    virtual = z["named"][slot][:, 1] >= 0
    incoming = toward[:, 3] > 0.5
    credit(rows, d, g, slot, state, z["named"], hidden & held, incoming)
    masks = dict(
        all=ix >= 0,
        hidden=hidden,
        held=held,
        hidden_held=hidden & held,
        hidden_open=hidden & ~held,
        incoming_held=hidden & held & incoming,
        incoming_open=hidden & ~held & incoming,
        focus=s == 0,
        utility_block=hidden & virtual & ~held,
        no_guard=hidden & ~virtual,
        veiled=hidden & (x[:, 2] > 0.05),
        carrier=g["carrier"][ix, j],
    )
    return ix, fields, dict(advance5=advance, death5=death), masks


def objective(g, t, z):
    r = g["r"]
    i = np.arange(len(r))
    live = g["live"]
    c = g["carrier"]
    with np.load(OUT / "leanclock-local.npz") as w:
        np.testing.assert_array_equal(r, np.flatnonzero(w["pre"]))
        order = np.c_[t["site"], 1 - t["site"]]
        travel = w["travel"][r[:, None], order]
        known = w["known"][r]
        held = w["held"][r]
    np.testing.assert_array_equal(held, c.any(1))
    np.testing.assert_allclose(travel[held], (g["route"] * c[:, None]).sum(2)[held], atol=0.01)
    delay = np.load(OUT / "plantregion-local.npz")["delay"][r]
    assert (delay > 0).all()
    inside = (np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1].astype(bool) & c).any(1)
    travel = np.where(known[:, None], travel, 0.0)
    clock = g["clock"] / 100.0
    proximity = np.exp(-travel / 750) * known[:, None]
    mass = np.exp(-g["route"] / 1000) * live[:, None]
    move = g["step"][:, :, -1]
    n = len(i)

    def sums(x):
        return x.reshape(n, 2, 2, 5).sum(3).reshape(n, 4)

    def roster(x):
        return (x * live).reshape(n, 2, 5).sum(2)

    base = np.c_[
        clock,
        clock**3,
        roster(live),
        roster(g["gear"]),
        roster(g["health"]),
        g["confidence"],
        known,
        held,
        inside,
        proximity,
        np.log1p(travel / 1000),
        sums(mass),
    ]
    # At T and CT slots, larger values reflect more exposure of that
    # slot to opponents. Keep the two sides' threat terms separate.
    active = mass * (0.6 + 0.2 * g["align"][..., 0] + 0.2 * move)
    cues = g["signals"][:, 1].sum(2)
    core = np.c_[
        base, sums(mass * move), sums(active), sums(mass * cues[:, None]), (move * c[:, None]).sum(2), (cues * c).sum(1)
    ]

    def lift(x, fixed=False):
        wt = active + mass * c[:, None]

        def pool(v):
            return (v * wt).reshape(n, 2, 2, 5).sum(axis=(1, 3))

        # Focus and alternative lane summaries remain distinct here.
        def pressure(v):
            return (v * wt).sum(2)

        stat = np.c_[
            pool(x[..., 0]),
            pool(x[..., 4]),
            pool(x[..., 5]),
            pool(x[..., 6]),
            pool(x[..., 2] + x[..., 3]),
            pressure(x[..., 6]),
            (c[:, None] * x[..., 5]).sum(2),
        ]
        if fixed:
            return np.c_[core, stat]
        return np.c_[core, stat, pool(x[..., 9]), pool(x[..., 10]), pool(x[..., 11])]

    x = z["x"]
    fields = dict(
        distance=base,
        core=core,
        fixed=lift(x, True),
        back=lift(z["back"]),
        wrong=lift(z["wrong"]),
        site_swap=lift(x[:, ::-1]),
        full=lift(x),
    )
    return (
        i,
        fields,
        dict(plant15=delay <= 15),
        dict(all=i >= 0, outside=held & ~inside, no_holder=~held, soon=held & ~inside & (travel.min(1) <= 1500)),
    )


def grade(rows, d, r, ix, fields, labels, masks, folds):
    X = {q: np.asarray(v, dtype=float, order="C") for q, v in fields.items()}
    frame = d.iloc[r[ix]]
    for name, y in labels.items():
        pred = {q: np.zeros(len(y)) for q in X}
        count = np.zeros(len(y), int)
        for train, test in folds:
            a, b = train[ix], test[ix]
            if not b.any():
                continue
            count[b] += 1
            for q, v in X.items():
                m = LogisticRegression(C=0.1, solver="newton-cholesky", max_iter=50, tol=2e-6)
                m.fit(v[a], y[a])
                assert m.n_iter_[0] < 50
                pred[q][b] = expit(v[b] @ m.coef_[0] + m.intercept_[0])
        assert (count == 1).all()
        for scope, keep in masks.items():
            test = frame.iloc[np.flatnonzero(keep)]
            a = y[keep]
            w = np.full(len(a), 1 / len(a))
            for ref, v in pred.items():
                if ref in ("full", "augmented") or (scope != "all" and ref not in ("core", "velocity")):
                    continue
                q = v[keep]
                primary = "augmented" if ref == "velocity" else "full"
                p = pred[primary][keep]
                old = (q - a) ** 2
                new = (p - a) ** 2
                diff = old - new
                rows.append(
                    dict(
                        task=name,
                        scope=scope,
                        ref=ref,
                        model=primary,
                        count=len(a),
                        positive=a.sum(),
                        observed=a.mean(),
                        expected=p.mean(),
                        before=q.mean(),
                        base=old.mean(),
                        brier=new.mean(),
                        gain=diff.mean(),
                        **compare(test, diff, w),
                    )
                )
        print(name, len(y), y.sum(), np.mean((pred["full"] - y) ** 2), flush=True)


def main():
    d, h, *_ = development()
    g, t = data()
    n = len(load_forecasts()[0])
    z = generate(d, h, g, t)
    folds = list(partners(d, g["r"], n, "both", True))
    rows = []
    grade(rows, d, g["r"], *attack(g, t, z, d, rows), folds)
    grade(rows, d, g["r"], *objective(g, t, z), folds)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "breachlane.csv", index=False, float_format="%.10g")
    print(df.query("scope=='all'")[["task", "ref", "count", "base", "brier", "gain"]].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
