"""Early contact warnings after the opening death, development only.

Issue the first forecast at the death tick, including all rapid replies.
At +16 and +32 ticks update only for an intact 5v4 with no earlier
firearm damage between the killer and the victim's four surviving
teammates. Refit the frozen baseline on the SAME at-risk cohort.
No unknown future role at the opening is supplied as a predictor.

Exchange: first unique opposing firearm damage edge between killer
and helpers in either direction. Reply: first unique helper damaging
the killer even after incoming fire. Trade: helper killing the killer
by firearm. All clocks end at opening +128 ticks. Tied first edges,
early round ends without a qualifying event and no contact score none.

Current and substituted velocities are projected from identical poses.
Collision stops, constant speed and static lines approximate opportunity,
not actual sight, attention, intent or traversable routes. Test folds
exclude either team, event and map. Pointwise series bootstrap with
fixed predictions. This is an exploratory spectator study.

Static includes bilateral walls, smoke, facing, past shots, steps, movement
speed and gear. Project for .25, .5 and 1s using prior .25s displacement.
Stale at opening uses -32 to -16 ticks, then always the opening velocity.
Helper/killer updates only that actor, keeping the other's stale velocity.
Peer substitutes cyclic teammates' velocities. Frozen uses only opening
features. Memory adds average and difference of forward and stale features;
mirror uses reverse motion instead. Blocked means no static ray either
way. Position MAE uses mean horizontal error across the four helpers.
Quiet means no own fire or damage in the last 32 ticks and no unsmoked
bilateral static ray.

The Brier score sums over four names and none. Gain means error reduction.
Rates and calls report observed minus predicted; lead is in 64 Hz ticks
relative to the prediction clock. Unstarted additionally requires the
named helper has not fired since the opening through the tick preceding
the required lead. Urgent scores any lead, delayed and factor score
timely events only. Budget gain is extra timely calls per eligible round.
Exact budgets rank fixed opening scores retrospectively. Threshold alerts
use only what is available at forecast. No multiplier for ties or losses.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from exactbridge16 import partners
from exactrole16 import read
from exacttrade16 import outcomes
from fusehunt16 import fit
from history16 import OUT, development
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene


def norm(x):
    return np.linalg.norm(x, axis=-1)


def geometry(d, t, z, j):
    """Use native exactfield rays, cross-checking the reprojected paths."""
    ids = 100 * t["e"] + 10 * t["i"] + t["j"]
    h = np.arange(len(j))[:, None]
    k = t["k"][:, None]

    def lookup(a, b):
        key = 100 * h + 10 * a + b
        ix = np.searchsorted(ids, key)
        np.testing.assert_array_equal(ids[ix], key)
        return t["options"][ix]

    rays = lookup(j, k) | lookup(k, j)[:, :, :, :, [1, 0, 2]]
    anchor = np.flatnonzero(t["age"] == 0)[t["g"]]
    np.testing.assert_array_equal(t["r"], t["r"][anchor])
    now = t["now"]
    step = (now[..., :3] - t["past"][..., :3]) / 2
    # Stale control at tick zero uses -32 to -16 instead.
    old = step[anchor].copy()
    event = t["age"] == 0
    p = np.searchsorted(z["offsets"], [-32, -16])
    old[event] = (z["x"][:, p[1], :, :3] - z["x"][:, p[0], :, :3]) / 2
    delta = np.stack([step, old], axis=2)
    delta[..., 2] = 0
    delta *= np.minimum(1, 31.25 / norm(delta)[..., None].clip(min=1))
    delta[~(now[:, :, 5] > 0)] = 0
    bank = np.zeros((len(j), 4, 2, 2, 3, 3), bool)
    moves = np.zeros((len(j), 10, 2, 3, 2), np.float32)
    for name, ix in d.iloc[t["r"]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        actors = now[ix]
        eye = actors[:, :, :3].copy()
        body = eye.copy()
        eye[:, :, 2] += 64 - 18 * actors[:, :, 11]
        body[:, :, 2] += 45 - 14 * actors[:, :, 11]
        stride = delta[ix]
        shift = np.zeros_like(stride)
        walk = norm(stride) > 0
        q = np.arange(len(ix))[:, None]
        i = j[ix]
        b = k[ix]
        for n in range(1, 9):
            for point in (eye, body):
                if walk.any():
                    start = (point[:, :, None] + shift)[walk]
                    walk[walk] = clear(scene, start, start + stride[walk])
            shift[walk] += stride[walk]
            if n not in (2, 4, 8):
                continue
            u = (2, 4, 8).index(n)
            moves[ix, :, :, u] = shift[..., :2]
            for ai, bi in ((0, 0), (0, 1), (1, 0), (1, 1)):
                for w, (left, right) in enumerate(((1, 0), (0, 1), (1, 1))):
                    if left == 0 and ai:
                        bank[ix, :, ai, bi, u, w] = bank[ix, :, 0, bi, u, w]
                        continue
                    if right == 0 and bi and ai == 0:
                        bank[ix, :, ai, bi, u, w] = bank[ix, :, ai, 0, u, w]
                        continue
                    v = shift[q, i, ai] * left
                    s = np.broadcast_to(shift[q, b, bi] * right, v.shape)

                    def line(a, b, c, scene=scene):
                        return clear(scene, a.reshape(-1, 3), b.reshape(-1, 3)) | clear(
                            scene, a.reshape(-1, 3), c.reshape(-1, 3)
                        )

                    x = eye[q, i] + v
                    y = eye[q, b] + s
                    hit = line(x, y, body[q, b] + s) | line(y, x, body[q, i] + v)
                    bank[ix, :, ai, bi, u, w] = hit.reshape(len(ix), 4)
        del scene, mesh, tri
    np.testing.assert_array_equal(bank[:, :, 0, 0], rays[:, :, 0])
    return bank, rays, moves


def events(z):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    o = outcomes(z["r"], z["tick"], z["killer"], z["victim"], log)
    damage = np.full((len(z["r"]), 10, 2), 999)
    for q, key in enumerate(z["r"]):
        u, v = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, i, j, gun, kind, hp = log[u:v].T
        lag = tick - z["tick"][q]
        ok = (lag > 0) & (lag <= 128) & (kind == 0) & (gun == 1) & (hp > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        for c, (a, b) in enumerate(((i, j), (j, i))):
            subset = ok & (b == z["killer"][q])
            np.minimum.at(damage[q, :, c], a[subset], lag[subset])
    links = damage[np.arange(len(damage))[:, None], o["helpers"]]

    def unique(x):
        wait = x.min((1, 2))
        tags = (x == wait[:, None, None]) & (wait[:, None, None] <= 128)
        first = tags.sum((1, 2)) == 1
        return np.where(tags.any(2) & first[:, None], wait[:, None], 999)

    assert not ((o["wait"] < 999) & (links[:, :, 0] > o["wait"])).any()
    target = np.stack([unique(links), unique(links[:, :, :1]), o["wait"]], 2)
    return o, target, links.min((1, 2))


def load(d):
    t = read()
    with np.load(OUT / "exactgrid-local.npz") as f:
        z = dict(f)
    o, target, first = events(z)
    j = o["helpers"][t["g"]]
    bank, rays, moves = geometry(d, t, z, j)
    return t, z, o, target, first, bank, rays, moves


TASKS = ("exchange", "reply", "trade")


def inputs(t, z, o, bank, rays):
    g = t["g"]
    h = np.arange(len(g))[:, None]
    j = o["helpers"][g]
    k = t["k"][:, None]
    x = t["now"]
    past = t["past"]
    a = x[h, j]
    b = x[h, k]
    marker = z["x"][g, np.searchsorted(z["offsets"], -1), t["v"]][:, None, :3]
    victim = norm(a[..., :3] - marker)
    distance = norm(a[..., :3] - b[..., :3])
    near = np.exp(-distance / 700)
    theta = t["angle"][h, j, k]
    back = t["angle"][h, k, j]
    own = np.exp(-theta / 16)
    opp = np.exp(-back / 16)
    clear1 = t["wall"][h, j, k]
    clear2 = t["wall"][h, k, j]
    smoke = t["smoke"][h, j, k]
    line = (clear1 | clear2) & ~smoke
    shot = np.log1p(t["cues"])
    recent = shot[h, 0, j]
    quiet = ~recent[:, :, [0, 2, 3]].any(2) & ~line

    def block(*values):
        return np.stack(np.broadcast_arrays(*values), axis=2)

    def context(slot, p):
        earlier = past[h, slot]
        return block(
            p[..., 5],
            p[..., 7],
            p[..., 8] > 0,
            p[..., 9],
            t["flash"][h, slot],
            norm(p[..., :2] - earlier[..., :2]),
            shot[h, 0, slot, 0],
            shot[h, 0, slot, 1],
            shot[h, 0, slot, 2],
            shot[h, 0, slot, 3],
            shot[h, 1, slot, 0],
        )

    static = np.concatenate(
        [
            block(
                j < 5,
                a[..., 13],
                t["clock"][:, None],
                near,
                np.exp(-victim / 650),
                clear1,
                clear2,
                smoke,
                line,
                own,
                opp,
                own * opp,
                own * line,
                opp * line,
                own * near,
                opp * near,
            ),
            context(j, a),
            context(k, b).repeat(4, axis=1),
        ],
        axis=2,
    )

    def add(grid):
        candidate = grid.any((2, 3))
        return np.concatenate(
            [
                static,
                grid.any(2),
                grid.any(3),
                block(own * candidate, opp * candidate, own * opp * candidate, near * candidate),
            ],
            axis=2,
        )

    shapes = dict(
        static=static,
        forward=add(bank[:, :, 0, 0]),
        stale=add(bank[:, :, 1, 1]),
        helper=add(bank[:, :, 0, 1]),
        killer=add(bank[:, :, 1, 0]),
        reverse=add(rays[:, :, 1]),
        peer=add(rays[:, :, 2]),
        short=add(rays[:, :, 0, :2]),
    )
    # Persistence of a projected line with different velocities.
    # Stale at death represents the preceding quarter-second movement.
    for name, comp in (("memory", "stale"), ("mirror", "reverse")):
        cur = shapes["forward"][:, :, static.shape[2] :]
        ref = shapes[comp][:, :, static.shape[2] :]
        shapes[name] = np.concatenate([static, (cur + ref) / 2, (cur - ref) / 2], 2)
    return shapes, quiet, clear1 | clear2


def refit(d, r, g, shapes, labels, age):
    n = len(r)
    groups = np.repeat(np.arange(n), 4)
    pred = {}
    folds = list(partners(d, r, 0, "both", True))
    for key, x in shapes.items():
        if age == 0 and key == "frozen":
            continue
        v = x[g].reshape(4 * n, -1)
        target = labels.reshape(4 * n, -1)
        prob = np.zeros_like(labels, dtype=float)
        seen = np.zeros(n, bool)
        for a, b in folds:
            assert not seen[b].any()
            seen[b] = True
            prob[b] = fit(v, target, groups, a, b).reshape(-1, 4, labels.shape[-1])
        assert seen.all() and (prob.sum(1) < 1.0000001).all()
        pred[key] = prob
    return pred


def losses(y, pred):
    def score(v):
        err = v - y
        return (err**2).sum(1) + err.sum(1) ** 2

    return {k: score(a) for k, a in pred.items()}


def compare(d, r, age, y, pred, blocked, rows):
    cost = losses(y, pred)
    metrics = [("forward", key) for key in pred if key not in ("forward", "memory", "mirror")]
    metrics.extend([("memory", "forward"), ("memory", "mirror")])
    if age:
        metrics.extend([("stale", "frozen"), ("helper", "stale"), ("killer", "stale")])
    for scope, mask in dict(all=r >= 0, blocked=blocked.all(1)).items():
        ci = bootstrap(d, r[mask])
        for task, name in enumerate(TASKS):
            for a, b in metrics:
                u = cost[a][mask, task]
                v = cost[b][mask, task]
                rows.append(
                    dict(
                        age=age,
                        metric="brier",
                        scope=scope,
                        task=name,
                        model=a,
                        base=b,
                        n=mask.sum(),
                        events=int(y[mask, :, task].sum()),
                        score=u.mean(),
                        reference=v.mean(),
                        **ci(v - u),
                    )
                )


def calls(d, r, age, label, pred, quiet, rows, fire):
    q = np.arange(len(r))
    for model in ("static", "forward"):
        for t, name in enumerate(TASKS):
            delay = label[:, :, t] - age
            p = pred[model][:, :, t]
            choice = p.argmax(1)
            score = p[q, choice]
            wait = delay[q, choice]
            for scope, use in dict(all=q >= 0, quiet=quiet[q, choice]).items():
                for cut in (0.1, 0.2):
                    mask = use & (score >= cut)
                    if mask.sum() < 20:
                        continue
                    true = wait[mask] < 900
                    expected = score[mask]
                    shot_delay = fire[q, choice][mask] - age
                    rows.append(
                        dict(
                            age=age,
                            metric="calls",
                            scope=scope,
                            task=name,
                            model=model,
                            n=mask.sum(),
                            cut=cut,
                            hits=true.sum(),
                            wrong=((delay[mask].min(1) < 900) & ~true).sum(),
                            empty=(delay[mask].min(1) >= 900).sum(),
                            half=(true & (wait[mask] >= 32)).sum(),
                            one=(true & (wait[mask] >= 64)).sum(),
                            unstarted_half=(true & (wait[mask] >= 32) & (shot_delay >= 32)).sum(),
                            unstarted_one=(true & (wait[mask] >= 64) & (shot_delay >= 64)).sum(),
                            median=np.median(wait[mask][true]) / 64 if true.any() else np.nan,
                            score=true.mean(),
                            reference=expected.mean(),
                            **bootstrap(d, r[mask])(true - expected),
                        )
                    )


def diagnostics(d, r, t, target, g, h, age, moves, bank, blocked, pred, rows):
    helper = t["v"][g, None] // 5 * 5 + np.arange(5)
    helper = helper[helper != t["v"][g, None]].reshape(len(g), 4)
    opening = np.flatnonzero(t["age"] == 0)[h]
    pos = t["now"]
    delta = pos[g[:, None], helper, :2] - pos[opening[:, None], helper, :2]
    motion = moves[opening[:, None], helper, 0, age // 16 - 1]
    ci = bootstrap(d, r)
    for name, control in (("hold", 0 * motion), ("reverse", -motion), ("peer", np.roll(motion, 1, 1))):
        u = norm(delta - motion).mean(1)
        v = norm(delta - control).mean(1)
        rows.append(
            dict(
                age=age,
                metric="position_mae",
                scope="all",
                model="forward",
                base=name,
                n=len(g),
                score=u.mean(),
                reference=v.mean(),
                **ci(v - u),
            )
        )
    current = bank[g, :, 0, 0].any((2, 3))
    old = bank[g, :, 1, 1].any((2, 3))
    for name, use in dict(both=current & old, new=current & ~old, lost=~current & old, none=~current & ~old).items():
        i, j = np.where(use & blocked)
        if len(i) < 20:
            continue
        for a, task in enumerate(TASKS):
            truth = target[i, j, a].astype(float)
            ref = pred["static"][i, j, a]
            rows.append(
                dict(
                    age=age,
                    metric="rate",
                    task=task,
                    scope=name,
                    model="observed",
                    base="static",
                    n=len(i),
                    events=truth.sum(),
                    score=truth.mean(),
                    reference=ref.mean(),
                    **bootstrap(d, r[i])(truth - ref),
                )
            )


def factor(d, r, x, when):
    """Train each second stage only in windows with no early event.
    No early-outcome selection is applied to the held rows."""
    n = len(r)
    v = x.reshape(4 * n, -1)
    groups = np.repeat(np.arange(n), 4)
    early = np.concatenate([when < cut for cut in (32, 64)], 2)
    later = np.concatenate([(when >= cut) & (when <= 128) for cut in (32, 64)], 2)
    out = np.zeros_like(early, dtype=float)
    for a, b in partners(d, r, 0, "both", True):
        mass = fit(v, early.reshape(4 * n, 6), groups, a, b).reshape(-1, 4, 6).sum(1)
        for c in range(6):
            survive = a & ~early[:, :, c].any(1)
            response = fit(v, later[:, :, c].reshape(-1, 1), groups, survive, b).reshape(-1, 4)
            out[b, :, c] = response * (1 - mass[:, c, None])
    return out


def warnings(d, r, label, pred, delayed, quiet, rows, fire):
    """One warning per opening. Compare delayed helper probabilities with
    any-lead urgency. Fixed top-N budgets are retrospective ranks, while
    absolute thresholds require only the current prediction."""
    q = np.arange(len(r))
    ci = bootstrap(d, r)
    for task, name in enumerate(TASKS):
        when = label[:, :, task]
        for low in (32, 64):
            possible = (when >= low) & (when <= 128)
            for size in (100, 250, 500):
                baseline = None
                for key, v in (
                    ("urgent", pred["forward"][:, :, task]),
                    ("delayed", delayed["forward"][:, :, task + (low == 64) * 3]),
                    ("factor", delayed["factor"][:, :, task + (low == 64) * 3]),
                    ("timed_static", delayed["static"][:, :, task + (low == 64) * 3]),
                ):
                    pick = v.argmax(1)
                    ids = np.argsort(-v.max(1), kind="stable")[:size]
                    mask = np.zeros(len(r), bool)
                    mask[ids] = True
                    act = when[q, pick] <= 128
                    enough = mask & possible[q, pick]
                    if baseline is None:
                        baseline = enough.copy()
                    rapid = mask & act & ~enough
                    rows.append(
                        dict(
                            age=0,
                            metric="budget",
                            scope=f"lead{low}",
                            task=name,
                            model=key,
                            base="urgent",
                            n=size,
                            events=possible.sum(),
                            hits=act[ids].sum(),
                            timely=enough.sum(),
                            late=rapid.sum(),
                            wrong=((when[ids].min(1) <= 128) & ~act[ids]).sum(),
                            empty=(when[ids].min(1) > 128).sum(),
                            reference=v.max(1)[ids].mean(),
                            score=(act if key == "urgent" else enough)[ids].mean(),
                            quiet_timely=quiet[q[enough], pick[enough]].sum(),
                            unstarted=(enough & (fire[q, pick] >= low)).sum(),
                            **ci(enough.astype(int) - baseline),
                        )
                    )
            for key in ("static", "forward", "factor"):
                probability = delayed[key][:, :, task + (low == 64) * 3]
                ix = probability.argmax(1)
                score = probability.max(1)
                for cut in (0.1, 0.2):
                    m = score >= cut
                    if m.sum() < 20:
                        continue
                    ok = possible[q, ix]
                    correct = when[q, ix] <= 128
                    rows.append(
                        dict(
                            age=0,
                            metric="advance",
                            scope=f"lead{low}",
                            task=name,
                            model=key,
                            cut=cut,
                            n=m.sum(),
                            hits=correct[m].sum(),
                            timely=ok[m].sum(),
                            unstarted=(ok[m] & (fire[q, ix][m] >= low)).sum(),
                            late=(correct[m] & ~ok[m]).sum(),
                            events=possible.sum(),
                            wrong=((when[m].min(1) <= 128) & ~correct[m]).sum(),
                            empty=(when[m].min(1) > 128).sum(),
                            score=ok[m].mean(),
                            reference=score[m].mean(),
                            **bootstrap(d, r[m])(ok[m] - score[m]),
                        )
                    )


def main():
    d = development()[0]
    t, z, o, y, first, bank, rays, moves = load(d)
    forms, quiet, wall = inputs(t, z, o, bank, rays)
    anchor = np.flatnonzero(t["age"] == 0)[t["g"]]
    forms["frozen"] = forms["forward"][anchor]
    rows = []
    for age in (0, 16, 32):
        g = np.flatnonzero((t["age"] == age) & (first[t["g"]] > age))
        h = t["g"][g]
        r = t["r"][g]
        label = y[h]
        assert (label > age).all()
        if age == 0:
            assert len(g) == len(y)
        truth = label <= 128
        pred = refit(d, r, g, forms, truth, age)
        compare(d, r, age, truth, pred, ~wall[g], rows)
        calls(d, r, age, label, pred, quiet[g], rows, o["fire"][h])
        if age:
            diagnostics(d, r, t, truth, g, h, age, moves, bank, ~wall[g], pred, rows)
        else:
            targets = np.concatenate([truth & (label >= cut) for cut in (32, 64)], 2)
            late = refit(d, r, g, {k: forms[k] for k in ("static", "forward")}, targets, age)
            late["factor"] = factor(d, r, forms["forward"][g], label)
            warnings(d, r, label, pred, late, quiet[g], rows, o["fire"][h])
            for i, name in enumerate(TASKS):
                w = label[:, :, i].min(1)
                rows.append(
                    dict(
                        age=age,
                        metric="coverage",
                        scope="all",
                        task=name,
                        n=len(w),
                        events=(w <= 128).sum(),
                        rapid=(w < 32).sum(),
                        half=((w >= 32) & (w <= 128)).sum(),
                        one=((w >= 64) & (w <= 128)).sum(),
                    )
                )
        print("age", age, len(r), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "volleyreact.csv", index=False, float_format="%.9g")
    print(
        df.query("metric=='brier' and scope=='all' and base in ['static','stale']").iloc[:, :13].to_string(index=False)
    )


if __name__ == "__main__":
    main()
