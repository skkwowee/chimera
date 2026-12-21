"""Can more than one T challenge a CT near a planted C4?

Development postplant pauses with live players on both teams. Evaluate
a hypothetical crouched defender at the recorded marker plus eight nearby
points, also testing each real CT. Reject radial samples blocked at torso
or head height. This is a probe of lines, not a legal defuse volume.
The one-second projection continues prior quarter-second velocity subject
to static collisions, with scope, smoke, flash flags, ammunition and aim
held fixed. A potential sightline cannot establish actual perception.
Lateral probes test either side of the current yaw, stopped by collisions,
at nominal displacements 62.5, 125 and 250. CTs remain in place.

Defuse is the eventual CT win, checked against the bomb_defused event.
Hit means T firearm damage to a CT within 300 straight units of the
marker at impact in ticks 1..320. Tap means a CT starts a defuse with
a T still alive in that same horizon. All pauses contribute, including
early round endings. Training excludes both teams, map and event of each
held fold. Brier gains are reference loss minus model loss. Resampling
uses whole series or events with held predictions fixed. Exploratory.

The separate onset audit takes one observed first defuse flag per plant,
with living Ts. Aim and smoke use those exact poses. The full-tick
archive does not have exact kit, scope or flash information for these
extra instants; omit them. Any subsequent T gun damage to that player
within two seconds counts even after a release. Sustained means two
uninterrupted seconds on the flag. Neither identifies the reason for
stopping. Gaps are filled forward. All named T choices fix their input
before observing which player intervenes.

The lateral forecast contrast was added after the primary forward model.
Probe counts require at least one valid unsmoked potential view with
positive ammo, no reload and no recorded flash flag. A dual requires
two Ts covering the same point. First_T comparisons choose one actor at
the pause; multiple same-tick first hits count as misses. Conditional
reports only unambiguous positive cases. These repeated clocks may
overlap and are not distinct incidents.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from commitstrict16 import compare
from edgepath16 import aim
from exactbridge16 import partners
from fusebehavior16 import features
from fuseclock16 import rounds
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from reticlepath16 import movement
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from sklearn.linear_model import LogisticRegression
from startcover16 import clouds, obscured

CACHE = OUT / "anchorangle-local.npz"
PAIR1, PAIR2 = np.triu_indices(5, k=1)


def observations():
    with np.load(OUT / "fusepulse-local.npz") as f:
        z = dict(f)
    with np.load(OUT / "fuseupdate-local.npz") as f:
        for key in ("r", "tick", "age"):
            np.testing.assert_array_equal(z[key], f[key])
        np.testing.assert_array_equal(f["lags"], [128, 64, 32, 16, 0])
        z["clock"] = f["clock"]
    return z


def assignment(scene, pos, prior, old, bomb, bank):
    n = len(pos)
    live = pos[..., 5] > 0
    # Use a ring of modest offsets around the plant marker.
    theta = np.arange(8) * np.pi / 4
    shifts = np.vstack([np.zeros(3), 42 * np.c_[np.cos(theta), np.sin(theta), np.zeros(8)]])
    probes = bomb[:, None] + shifts
    valid = np.ones((n, 9), bool)
    for h in [31.0, 46.0]:
        high = probes + np.array([0, 0, h])
        valid[:, 1:] &= clear(scene, np.repeat(high[:, 0], 8, axis=0), high[:, 1:].reshape(-1, 3)).reshape(n, 8)
    eye = pos[..., :3].copy()
    body = eye.copy()
    eye[..., 2] += 64 - 18 * pos[..., 11]
    body[..., 2] += 45 - 14 * pos[..., 11]
    v = (pos[..., :3] - prior[..., :3]) * 0.5
    v[..., 2] = 0
    v *= np.minimum(1, 31.25 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
    v *= live[..., None]
    k, i = np.where(live[:, :5])
    k2 = np.repeat(k, 14)
    inv = rotate(live)

    def pack(a):
        out = np.zeros((n, 5, 14), "f")
        out[k, i] = a
        return out

    def simulate(delta):
        start = eye[k, i] + delta[k, i]
        origin = np.repeat(start, 14, axis=0)
        low = np.concatenate([probes + [0, 0, 31], body[:, 5:] + delta[:, 5:]], axis=1)[k]
        high = np.concatenate([probes + [0, 0, 46], eye[:, 5:] + delta[:, 5:]], axis=1)[k]
        end = low.reshape(-1, 3)
        ray = clear(scene, origin, end) | clear(scene, origin, high.reshape(-1, 3))
        use = np.flatnonzero(ray)
        blocked = np.zeros(len(ray), bool)
        blocked[use] = obscured(bank, k2[use], origin[use], end[use])
        wall = ray.reshape(-1, 14) & np.c_[valid, live[:, 5:]][k]
        smoke = blocked.reshape(-1, 14) & wall
        scope = pos[k, i, 10] > 0
        face, gate, near = aim(start, low, pos[k, i], scope)
        lag = aim(start, low, old[k, i], scope)[0]
        wrong = aim(start, low, pos[k, inv[k, i]], scope)[0]
        # CT readiness against each T. Keep the same lines; the
        # incoming view proxy uses each live CT's own aiming vector.
        actual = body[:, :5] + delta[:, :5]
        rr, j = np.where(live[:, 5:])
        reverse = np.zeros((n, 5, 5), dtype="f")
        reverse[rr, j] = aim(eye[rr, j + 5] + delta[rr, j + 5], actual[rr], pos[rr, j + 5], pos[rr, j + 5, 10] > 0)[0]
        direction = (eye[:, :5, :2] + delta[:, :5, :2])[:, :, None] - probes[:, None, :, :2]
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True).clip(min=1)
        wide = (direction[:, PAIR1] * direction[:, PAIR2]).sum(-1) <= np.cos(np.pi / 4)
        return dict(
            valid=valid,
            wall=pack(wall) > 0,
            smoke=pack(smoke) > 0,
            face=pack(face),
            narrow=pack(gate) > 0,
            near=pack(near),
            lag=pack(lag),
            wrong=pack(wrong),
            reverse=reverse.transpose(0, 2, 1),
            wide=wide,
        )

    variants = [simulate(np.zeros_like(v))]
    for sign in (1, -1):
        variants.append(simulate(list(movement(scene, eye, body, sign * v))[-1]))
    angle = np.deg2rad(pos[:, :5, 3])
    side = np.zeros_like(v)
    side[:, :5, :2] = np.stack([-np.sin(angle), np.cos(angle)], axis=-1) * 31.25 * live[:, :5, None]
    for sign in (1, -1):
        for shift in list(movement(scene, eye, body, side * sign))[1:]:
            variants.append(simulate(shift))
    return {key: np.stack([q[key] for q in variants], 1) for key in variants[0]}


def geometry(d, z):
    if CACHE.exists():
        with np.load(CACHE) as f:
            np.testing.assert_array_equal(f["tick"], z["tick"])
            np.testing.assert_array_equal(f["r"], z["r"])
            if f["wall"].shape[1] == 9:
                return dict(f)
    records = d.iloc[z["r"]].reset_index(drop=True).assign(seconds=z["clock"])
    bank = clouds(records)
    x = z["x"]
    blocks = dict(r=z["r"], tick=z["tick"])
    for name, ix in records.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        batch = assignment(scene, x[ix, -1], x[ix, -2], x[ix, 1], z["bomb"][ix], bank[ix])
        for key, values in batch.items():
            if key not in blocks:
                blocks[key] = np.empty((len(x), *values.shape[1:]), dtype=values.dtype)
            blocks[key][ix] = values
        del scene, mesh, tri
    np.testing.assert_array_equal(blocks["wall"][:, 0, :, 9:], z["wall"][:, :5, 5:])
    visible = blocks["wall"][:, 0, :, 9:]
    assert not ((blocks["smoke"][:, 0, :, 9:] != z["smoke"][:, :5, 5:]) & visible).any()
    np.savez_compressed(CACHE, **blocks)
    return blocks


def future(d, z):
    # Exact tick labels kept separate from every predictor. Count only
    # T-to-CT firearm injury with the CT near the marker at impact.
    r = z["r"]
    tick = z["tick"]
    with np.load(OUT / "fusecover-events-local.npz") as f:
        assert len(f["done"]) == 83
        log = f["events"]
    useful = (log[:, 2] >= 0) & (log[:, 2] < 5) & (log[:, 3] >= 5) & (log[:, 4] == 1) & (log[:, 5] == 0)
    log = log[useful]
    n = len(r)
    lead = np.full((n, 5), 321)
    tap = np.full(n, 321)
    tap_ct = np.full(n, -1)
    intervention = np.zeros(n, bool)
    seen = np.zeros(n, bool)
    cases = []
    for row, start, bomb, x, _e in rounds(d):
        holes = np.flatnonzero((x == 0).all((1, 2)))
        if len(holes):
            assert (holes > 0).all() and (np.diff(holes) > 1).all()
            x[holes] = x[holes - 1]
        alive = x[..., 0] > 0
        active = (x[:, 5:, 1] > 0) & alive[:, 5:]
        taps = active & ~np.roll(active, 1, axis=0)
        taps[0] = False
        ix, slot = np.where(taps & alive[:, :5].any(1)[:, None])
        t, i, j = log[log[:, 0] == row, 1:4].T.astype(int)
        assert (t >= 0).all() and (t < len(x)).all()
        reachable = np.linalg.norm(x[t, j, 2:5] - bomb, axis=1) <= 300
        if len(ix):
            trigger = ix[0]
            target = slot[0] + 5
            hit = (t > trigger) & (t <= trigger + 128) & (j == target)
            first = np.full(5, 129)
            np.minimum.at(first, i[hit], t[hit] - trigger)
            duration = active[trigger : trigger + 129, slot[0]]
            long = len(duration) == 129 and duration.all()
            cases.append((row, trigger, target, x[np.maximum(0, trigger - np.array([64, 16, 0]))], bomb, first, long))
        for q in np.flatnonzero(r == row):
            mark = tick[q] - start
            np.testing.assert_array_equal(alive[mark], z["live"][q])
            use = (t > mark) & (t <= mark + 320) & reachable
            np.minimum.at(lead[q], i[use], t[use] - mark)
            ok = np.flatnonzero((ix > mark) & (ix <= mark + 320))
            if len(ok):
                u = ok[0]
                tap[q] = ix[u] - mark
                tap_ct[q] = slot[u] + 5
                intervention[q] = ((j == tap_ct[q]) & (t > ix[u]) & (t <= ix[u] + 128)).any()
            seen[q] = True
    assert seen.all() and not ((lead <= 320) & ~z["live"][:, :5]).any()
    with np.load(OUT / "fuseclock-local.npz") as f:
        lookup = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][lookup], r)
        complete = f["completed"][lookup]
    np.testing.assert_array_equal(complete, 1 - d.win.to_numpy()[r])
    return dict(defuse=complete, hit=(lead <= 320).any(1), tap=tap <= 320), lead, tap, tap_ct, intervention, cases


def audit(rows, d, cases):
    r, delay, ct, raw, bomb, lead, long = [np.asarray(v) for v in zip(*cases, strict=True)]
    with np.load(OUT / "fusekit-local.npz") as f:
        at = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(r, f["r"][at])
        since = f["clock"][at] + delay / 64
        ticks = f["tick"][at] + delay
    with np.load(OUT / "fuseclock-local.npz") as f:
        at = np.searchsorted(f["r"], r)
        assert f["contact"].sum() == len(r)
        np.testing.assert_array_equal(delay, f["wait"][at])
        np.testing.assert_array_equal(ct, f["ct"][at])
    n = len(r)
    x = np.zeros((n, 3, 10, 16), dtype="f")
    x[..., :5] = raw[..., 2:7]
    x[..., 5] = raw[..., 0]
    x[..., 11] = raw[..., 7]
    live = x[:, -1, :5, 5] > 0
    frame = d.iloc[r].reset_index(drop=True).assign(seconds=since)
    bank = clouds(frame)
    stats = {}
    for name, h in frame.groupby("map").indices.items():
        src = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, src)
        v = assignment(scene, x[h, -1], x[h, 1], x[h, 0], bomb[h], bank[h])
        for key, val in v.items():
            if key not in stats:
                stats[key] = np.zeros((n, *val.shape[1:]), dtype=val.dtype)
            stats[key][h] = val
        del mesh, scene, src

    # The final five columns are the actual CTs in slot order.
    def direct(key):
        return stats[key][np.arange(n), :, :, 9 + ct - 5]

    clear0 = direct("wall")
    clean = clear0 & ~direct("smoke")
    rank = clean * (0.2 + 0.8 * direct("face")) * (0.5 + 0.5 * direct("near"))
    aimed = clean & (direct("face") > 0)
    visible = clean[:, 0].sum(1)
    coverage = aimed[:, 0].sum(1)
    near = direct("near")[:, 0] * live
    a, b, c = rank[:, :3].transpose(1, 0, 2)
    peeks = aimed[:, 3:].any(1).sum(1)
    any_side = clean[:, 3:].any(1).sum(1)
    blocked = (clear0[:, 3:] & direct("smoke")[:, 3:]).any((1, 2))
    lateral = (rank[:, 3:] * np.tile([0.9, 0.7, 0.5], 2)[None, :, None]).max(1)
    predicted = (np.maximum(a, 0.65 * b) + 0.02 * near).argmax(1)
    hit = lead.min(1) <= 128
    actor = (lead == lead.min(1, keepdims=True)) & hit[:, None]
    score = actor[np.arange(n), predicted]
    completed = 1 - d.win.to_numpy()[r]
    multiple = live.sum(1) > 1
    for key, m in dict(
        first=hit | ~hit,
        solo=~multiple,
        multi=multiple,
        screened=(visible == 0) & clear0[:, 0].any(1),
        no_ray=visible == 0,
        one_ray=visible == 1,
        two_rays=visible >= 2,
        no_view=coverage == 0,
        one_view=coverage == 1,
        two_views=coverage >= 2,
        projected_only=(coverage == 0) & aimed[:, 1].any(1),
        exposed_by_step=(visible == 0) & (any_side > 0),
        still_blocked=(visible == 0) & (any_side == 0),
        no_side=peeks == 0,
        one_side=peeks == 1,
        two_side=peeks >= 2,
        smoke_on_side=(any_side == 0) & blocked,
    ).items():
        if not m.any():
            continue
        rows.append(
            dict(
                task="onset",
                scope=key,
                n=m.sum(),
                positive=hit[m].sum(),
                observed=hit[m].mean(),
                sustained=long[m].sum(),
                completed=completed[m].sum(),
                named=score[m].sum(),
            )
        )
    for name, v in dict(
        nearest=near,
        current=a + 0.02 * near,
        reverse=np.maximum(a, 0.65 * c) + 0.02 * near,
        side=np.maximum(a, lateral) + 0.02 * near,
    ).items():
        alt = actor[np.arange(n), v.argmax(1)]
        gain = score[multiple].astype(float) - alt[multiple]
        rows.append(
            dict(
                task="onset_pick",
                scope="multi",
                ref=name,
                n=multiple.sum(),
                positive=score[multiple].sum(),
                observed=score[multiple].mean(),
                control=alt[multiple].mean(),
                gain=gain.mean(),
                **compare(d.iloc[r[multiple]], gain, np.full(len(gain), 1 / len(gain))),
            )
        )
    for name, m in dict(
        hit=score & multiple,
        miss=~hit & multiple,
        uncovered=hit & (visible == 0),
        lateral_hit=hit & (visible == 0) & (any_side > 0),
        lateral_miss=~hit & (visible == 0) & (peeks > 0),
    ).items():
        if m.any():
            chosen = np.where(m, a.max(1) + 0.5 * b.max(1), -1).argmax()
            q = chosen
            print(
                name,
                r[q],
                ticks[q],
                frame.iloc[q][["demo", "round"]].tolist(),
                ct[q],
                predicted[q],
                visible[q],
                coverage[q],
                lead[q],
                int(long[q]),
                completed[q],
                peeks[q],
                any_side[q],
                lateral[q].round(2),
                flush=True,
            )


def lines(z, g, mode=0, face="face", dry=False):
    now = z["x"][:, -1]
    loaded = (now[..., 8] > 0) & (now[..., 9] == 0)
    arm = (0.2 + 0.8 * loaded) * z["live"]
    clear = g["wall"][:, mode].copy()
    if not dry:
        clear &= ~g["smoke"][:, mode]
        arm *= now[..., 14] <= 0
    sight = g[face][:, mode]
    forward = g["near"][:, mode]
    # Keep a small weight on a turn in place toward an available line.
    risk = clear * arm[:, :5, None] * (0.18 + 0.82 * sight) * (0.4 + 0.6 * forward)
    defuser = risk[:, :, :9]
    actual = risk[:, :, 9:]
    rush = np.exp(-z["line"][:, -1, 5:] / 350)
    active = (now[:, 5:, 12] > 0) * z["live"][:, 5:]
    ready = np.maximum(rush, active)
    pair = np.minimum(defuser[:, PAIR1], defuser[:, PAIR2])
    joint = pair.max((1, 2))
    separated = (pair * g["wide"][:, mode]).max((1, 2))
    strongest = defuser.max(1)
    low = np.where(g["valid"][:, mode], strongest, np.inf).min(1)
    shot = actual * ready[:, None]
    direct = np.c_[strongest[:, 0], strongest.max(1), low, shot.max((1, 2))]
    double = np.c_[joint, separated, np.sort(shot, axis=1)[:, -2].max(1)]
    # If the marker holder is threatened, can a different T challenge
    # the very CT pressuring that holder? Exclude self from the backup.
    incoming = clear[:, :, 9:] * arm[:, None, 5:] * g["reverse"][:, mode]
    table = np.where(np.eye(5, dtype=bool)[None, :, :, None], 0, actual[:, None])
    ally = table.max(2)
    contest = defuser.max(2)[:, :, None] * incoming
    held = np.c_[contest.max((1, 2)), (contest * ally).max((1, 2)), (contest * (1 - ally)).max((1, 2))]
    stop = defuser.max(2)
    intervene = np.maximum(stop, shot.max(2))
    return direct, double, held, intervene


def inputs(z, g):
    r, tick, age, live, _, base = features()
    np.testing.assert_array_equal(r, z["r"])
    np.testing.assert_array_equal(tick, z["tick"])
    now = z["x"][:, -1]
    ct = live[:, 5:]
    near = np.exp(-z["line"][:, -1] / 350) * live
    action = now[:, 5:, 12] > 0
    kit = now[:, 5:, 15] > 0
    slack = 40 - age[:, None] - 10 + 5 * kit - z["route"][:, -1, 5:] / 220
    time = np.where(ct, slack, -np.inf).max(1)
    enemy = near[:, 5:].max(1)
    own = near[:, :5].max(1)
    path = np.linalg.norm(now[..., :3] + 2 * (now[..., :3] - z["x"][:, 2, :, :3]) - z["bomb"][:, None], axis=-1)
    step = np.exp(-path / 350) * live
    deadline = np.c_[
        (action & ct).any(1),
        enemy,
        own,
        enemy * own,
        expit(-time / 2),
        step[:, 5:].max(1),
        step[:, :5].max(1),
        (near[:, 5:] * kit).max(1),
    ]
    core = np.c_[base["direct"], deadline]
    static = lines(z, g)
    fixed = np.c_[core, *static[:3]]
    designs = dict(
        count=base["strength"],
        previous=base["direct"],
        core=core,
        single=np.c_[core, static[0]],
        multiple=np.c_[core, *static[:2]],
        fixed=fixed,
    )
    for name, idx, heading, dry in [
        ("full", 1, "face", False),
        ("reverse", 2, "face", False),
        ("peer", 1, "wrong", False),
        ("lag", 1, "lag", False),
        ("dry", 1, "face", True),
    ]:
        start = lines(z, g, 0, heading, dry)
        shift = lines(z, g, idx, heading, dry)
        designs[name] = np.c_[core, *start[:3], *shift[:3]]
    side = np.maximum.reduce([np.c_[*lines(z, g, i)[:3]] for i in range(3, 9)])
    designs["lateral"] = np.c_[fixed, side]
    return designs


def fit(d, z, targets, bank):
    r = z["r"]
    truth = np.column_stack(list(targets.values()))
    n = len(load_forecasts()[0])
    p = {k: np.zeros(truth.shape) for k in bank}
    seen = np.zeros(len(r), bool)
    for a, b in partners(d, r, n, "both", True):
        assert not seen[b].any()
        seen[b] = True
        for name, values in bank.items():
            train = values[a]
            mu = train.mean(0)
            sd = train.std(0).clip(min=0.08)
            x = np.ascontiguousarray((train - mu) / sd)
            test = (values[b] - mu) / sd
            for i, y in enumerate(truth.T):
                m = LogisticRegression(C=0.04, solver="newton-cholesky", max_iter=60, tol=2e-6)
                m.fit(x, y[a])
                assert m.n_iter_.max() < 60
                p[name][b, i] = expit(test @ m.coef_[0] + m.intercept_[0])
    assert seen.all()
    return p


def scores(rows, d, z, targets, pred):
    r = z["r"]
    multi = z["live"][:, :5].sum(1) >= 2
    closer = ((z["line"][:, -1, 5:] <= 600) & z["live"][:, 5:]).any(1)
    unseen = ~(z["wall"][:, :5, 5:] & ~z["smoke"][:, :5, 5:]).any((1, 2))
    for ix, (name, y) in enumerate(targets.items()):
        for scope, m in dict(
            all=multi | ~multi, multi=multi, close=closer, hidden=unseen, early=z["age"] <= 10
        ).items():
            p = pred["full"][m, ix]
            for ref, other in pred.items():
                if ref == "full" or (scope != "all" and ref not in ("core", "single", "fixed")):
                    continue
                old = (other[m, ix] - y[m]) ** 2
                cur = (p - y[m]) ** 2
                gain = old - cur
                rows.append(
                    dict(
                        task=name,
                        scope=scope,
                        ref=ref,
                        n=m.sum(),
                        positive=y[m].sum(),
                        observed=y[m].mean(),
                        expected=p.mean(),
                        base=old.mean(),
                        brier=cur.mean(),
                        gain=gain.mean(),
                        **compare(d.iloc[r[m]], gain, np.full(m.sum(), 1 / m.sum())),
                    )
                )


def attribution(rows, d, z, g, lead, tap, intervention):
    # Fix actor at cutoff. Compare the same clocks for every method,
    # with a separate diagnostic among unique first-hitter outcomes.
    near = np.exp(-z["line"][:, -1, :5] / 650) * z["live"][:, :5]
    current = lines(z, g)[3]
    project = np.maximum(current, 0.7 * lines(z, g, 1)[3])
    step = np.maximum.reduce(
        [lines(z, g, k)[3] * scale for k, scale in zip(range(3, 9), [0.9, 0.7, 0.5] * 2, strict=True)]
    )
    choices = dict(
        nearest=near,
        current=current,
        forward=project,
        reverse=np.maximum(current, 0.7 * lines(z, g, 2)[3]),
        side=np.maximum(current, step),
        peer=lines(z, g, face="wrong")[3],
    )
    who = lead.argmin(1)
    yes = lead.min(1) <= 320
    unique = (lead == lead.min(1, keepdims=True)).sum(1) == 1
    multi = z["live"][:, :5].sum(1) >= 2
    weight = 0.03 * near
    for name, values in choices.items():
        picked = (values + weight).argmax(1)
        correct = (who == picked) & yes & unique
        for scope, use in dict(multi=multi, conditional=multi & yes & unique).items():
            rows.append(
                dict(
                    task="first_T",
                    scope=scope,
                    ref=name,
                    n=use.sum(),
                    positive=correct[use].sum(),
                    observed=correct[use].mean(),
                    events=yes[use].sum(),
                )
            )
    ready = (z["x"][:, -1, :5, 8] > 0) & (z["x"][:, -1, :5, 9] == 0) & (z["x"][:, -1, :5, 14] <= 0)
    active = g["wall"][:, :, :, :9] & ~g["smoke"][:, :, :, :9] & (g["face"][:, :, :, :9] > 0) & ready[:, None, :, None]
    n = active[:, 0].sum(1).max(1)
    lat = active[:, 3:].any(1).sum(1).max(1)
    for name, m in dict(
        none=n == 0, single=n == 1, dual=n >= 2, side_only=(n == 0) & (lat > 0), no_side=(n == 0) & (lat == 0)
    ).items():
        hit = intervention[m]
        rows.append(
            dict(
                task="probe",
                scope=name,
                n=m.sum(),
                positive=yes[m].sum(),
                observed=yes[m].mean(),
                taps=(tap[m] <= 320).sum(),
                after_start=hit.sum(),
            )
        )


def main():
    d = development()[0]
    z = observations()
    g = geometry(d, z)
    y, lead, tap, ct, intervention, cases = future(d, z)
    print({k: v.sum() for k, v in y.items()}, flush=True)
    rows = []
    audit(rows, d, cases)
    X = inputs(z, g)
    pred = fit(d, z, y, X)
    scores(rows, d, z, y, pred)
    # Is lateral reach itself helpful, controlling both the static pose
    # and the timing/spacing predictors in the paired baseline?
    check = []
    alt = dict(core=pred["core"], single=pred["single"], fixed=pred["fixed"], full=pred["lateral"])
    scores(check, d, z, y, alt)
    for q in check:
        q["task"] = "side_" + q["task"]
        rows.append(q)
    attribution(rows, d, z, g, lead, tap, intervention)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anchorangle.csv", index=False, float_format="%.10g")
    print(df.query("scope=='all'")[["task", "ref", "base", "brier", "gain"]].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
