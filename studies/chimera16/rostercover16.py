"""Where can two allies contest the same enemy after a plant?

Development spectator study at plant and +15 seconds. Use every ordered
pair of distinct living teammates (i at risk, k able to help). A later
round end, death, or absent competing side makes a checkpoint negative.
All three must still be live at +5s. A common angle means both teammates
have a clear aimed line (30 degrees) to the same opponent, stationary
or from independent lateral probes with that foe frozen. Probe up to
62.5, 125 or 250 units across current yaw, stopping on eye or torso
collisions. This is geometric potential, not legal movement or perception.

Separately track the first opposing gun injury to i within 320 ticks.
Freeze the identity j of that shooter for labels only. Tied distinct
first shooters count as no unique link. Can k see j within 30 degrees
at the hit or over the next 128 ticks (sampled every 8 ticks while both
are alive)? Does k actually damage j with a gun in ticks 1..128 after
the hit? Keep same-tick and early ending cases in the denominator.
The arrival of fire does not establish that it was a response. At these
additional instants the raw timeline lacks flash and scope. Estimate
smoke from active centers, freezing them during each hypothetical move.

All predictors use only positions at or before the forecast cutoff.
Refits exclude the held tournament, map and both teams. The primary
loss gives every ordered teammate pair one vote. Uncertainty resamples
series or events holding forecasts fixed. Positive gains lower Brier.
Checkpoint requires both allies to have ammo, no reload and no active
flash flag. Direct is the subset with a current line at that checkpoint.
The shared angles at a checkpoint are symmetric, so their ordered pair
totals are twice their unordered counts. Fit the asymmetric roles with
the same inputs and targets to show whether they help.

Fixed combines movement, direct aim ignoring obstructions, and current
smoke-adjusted sight. Shift rotates the helper's threat assignment among
surviving opponents. Marginal removes the common-opponent products. Full
adds both lateral reach and 1 s forward rolls from the preceding 0.5 s.
The exploratory split model multiplies injury probability by conditional
helper success, conditioning only in training. Lead counts the first
injury at least a second after cutoff. Rank budgets choose one pair per
clock and retain the highest scores across clocks. Pick gains compare
correctly named helpers at identical clocks. Positive subsets and example
selection are retrospective diagnostics. Hidden means the focal player
has no direct sightline to a live opponent. Both_hidden additionally
rules out a line to or from either teammate and any opponent. Thresholds
ignore facing when defining these two occlusion subsets.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from exactbridge16 import partners
from fuseclock16 import rounds
from gapfresh16 import rotate
from history16 import OUT, development
from reticlepath16 import movement
from sight16 import TriangleMesh, clear, rtcore_scene
from sklearn.linear_model import LogisticRegression
from startcover16 import clouds, obscured

FILE = OUT / "rostercover-local.npz"
SIDE = np.arange(10) // 5
FOE = SIDE[:, None] != SIDE
ALLY = ~FOE & ~np.eye(10, dtype=bool)


def anchors():
    with np.load(OUT / "fusefield-local.npz") as z:
        first = {key: z[key] for key in ["r", "tick", "clock", "live", "wall", "smoke", "angle", "x", "route", "line"]}
        first.update(age=np.zeros(len(first["r"]), int))
    with np.load(OUT / "fusepulse-local.npz") as z, np.load(OUT / "fuseupdate-local.npz") as u:
        np.testing.assert_array_equal(z["tick"], u["tick"])
        np.testing.assert_array_equal(z["r"], u["r"])
        idx = np.isin(z["age"], [5, 15, 20])
        later = {key: (u if key == "clock" else z)[key][idx] for key in first}
        np.testing.assert_array_equal(u["lags"], [128, 64, 32, 16, 0])
        for key in ("x", "route", "line"):
            later[key] = later[key][:, [1, 2, 4]]
    data = {key: np.concatenate([a, later[key]]) for key, a in first.items()}
    starts = np.flatnonzero(np.isin(data["age"], [0, 15]))
    ends = np.flatnonzero(np.isin(data["age"], [5, 20]))
    keys = list(zip(data["r"], data["age"], strict=True))
    assert len(keys) == len(set(keys))
    index = {keys[v]: v for v in starts}
    target = np.full(len(keys), -1)
    for h in ends:
        r, age = keys[h]
        v = index[(r, age - 5)]
        target[v] = h
        assert data["tick"][v] + 320 == data["tick"][h]
        assert not (data["live"][h] & ~data["live"][v]).any()
    return data, starts, target[starts]


def contests(d, z, s):
    with np.load(OUT / "fusecover-events-local.npz") as f:
        assert len(f["done"]) == 83
        log = f["events"]
    ok = (log[:, 2] >= 0) & (log[:, 3] >= 0) & (log[:, 2] // 5 != log[:, 3] // 5) & (log[:, 4] == 1) & (log[:, 5] == 0)
    log = log[ok]
    n = len(s)
    link = np.full((n, 10), -1, int)
    lead = np.full((n, 10), 321, int)
    reply = np.full((n, 10, 10), 129, int)
    records = []
    pulses = []
    seen = np.zeros(n, bool)
    for r, plant, _bomb, x, _e in rounds(d):
        t, a, b = log[log[:, 0] == r, 1:4].T
        holes = np.flatnonzero((x == 0).all((1, 2)))
        assert (holes > 0).all() and (np.diff(holes) > 1).all()
        x[holes] = x[holes - 1]
        for v in np.flatnonzero(z["r"][s] == r):
            h = s[v]
            tick = z["tick"][h] - plant
            np.testing.assert_array_equal(x[tick, :, 0] > 0, z["live"][h])
            seen[v] = True
            for i in np.flatnonzero(z["live"][h]):
                eligible = (t > tick) & (t <= tick + 320) & (b == i)
                if not eligible.any():
                    continue
                first = t[eligible].min()
                who = np.unique(a[eligible & (t == first)])
                lead[v, i] = first - tick
                if len(who) != 1:
                    continue
                j = who[0]
                assert z["live"][h, j]
                link[v, i] = j
                hit = (t > first) & (t <= first + 128) & (a != i) & (b == j)
                np.minimum.at(reply[v, i], a[hit], t[hit] - first)
                for delay in range(0, 129, 8):
                    if first + delay >= len(x) or x[first + delay, j, 0] <= 0:
                        break
                    now = x[first + delay]
                    for k in np.flatnonzero(ALLY[i] & (now[:, 0] > 0)):
                        pulses.append((v, i, j, k, delay))
                        records.append(now[[k, j]])
    assert seen.all()
    v, i, j, k, elapsed = np.asarray(pulses).T
    samples = np.stack(records)
    obs = d.iloc[z["r"][s[v]]].reset_index(drop=True)
    obs["seconds"] = z["clock"][s[v]] + (lead[v, i] + elapsed) / 64
    return dict(link=link, lead=lead, reply=reply), (obs, samples, v, i, k, elapsed)


def eyes(pos):
    eye = pos[..., :3].copy()
    body = eye.copy()
    eye[..., 2] += 64 - 18 * pos[..., 11]
    body[..., 2] += 45 - 14 * pos[..., 11]
    return eye, body


def project(d, z, checks):
    # Cast predicted and event-label rays independently on each map.
    frame = d.iloc[z["r"]].reset_index(drop=True).assign(seconds=z["clock"])
    bank = clouds(frame)
    obs, raw, v, i, k, elapsed = checks
    smoke = clouds(obs)
    ambush = np.full((v.max() + 1, 10, 10), 129)
    event_ids = obs.groupby("map").indices
    actor = np.zeros((*raw.shape[:2], 16), dtype="f")
    actor[..., :5] = raw[..., 2:7]
    actor[..., 11] = raw[..., 7]
    er, br = eyes(actor)
    point = degrees(actor)[:, 0, 1] <= 30
    n = len(frame)
    aim = np.zeros((n, 5, 10, 10), dtype="f")
    gain = np.zeros((n, 5, 10, 10), bool)
    for name, idx in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        h = event_ids[name]
        h = h[point[h]]
        line = clear(scene, er[h, 0], er[h, 1]) | clear(scene, er[h, 0], br[h, 1])
        h = h[line]
        h = h[~obscured(smoke, h, er[h, 0], br[h, 1])]
        np.minimum.at(ambush, (v[h], i[h], k[h]), elapsed[h])
        pos = z["x"][idx, -1]
        live = z["live"][idx]
        eye, body = eyes(pos)
        rows, fr, to = np.where(live[:, :, None] & live[:, None] & FOE)
        q = idx[rows]
        step = (pos[..., :3] - z["x"][idx, 1, :, :3]) / 4
        step[..., 2] = 0
        step *= np.minimum(1, 31.25 / np.linalg.norm(step, axis=2).clip(min=1))[..., None] * live[..., None]
        yaw = np.deg2rad(pos[..., 3])
        side = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], 2) * live[..., None] * 31.25

        def evaluate(delta, mode, weight, scene=scene, eye=eye, body=body, fr=fr, to=to, rows=rows, pos=pos, q=q):
            start = eye[rows, fr] + delta[rows, fr]
            low = body[rows, to].copy()
            high = eye[rows, to].copy()
            nxt = pos.copy()
            nxt[..., :3] += delta
            if mode in (1, 2):
                low += delta[rows, to]
                high += delta[rows, to]
                angle = degrees(nxt)[rows, fr, to]
            else:
                direction = low - start
                theta, pitch = np.deg2rad(pos[rows, fr, 3:5]).T
                vector = np.stack([np.cos(theta) * np.cos(pitch), np.sin(theta) * np.cos(pitch), -np.sin(pitch)], 1)
                angle = np.degrees(
                    np.arccos(((direction * vector).sum(1) / np.linalg.norm(direction, axis=1).clip(min=1)).clip(-1, 1))
                )
            line = clear(scene, start, low) | clear(scene, start, high)
            trial = np.flatnonzero(line)
            line[trial] &= ~obscured(bank, q[trial], start[trial], low[trial])
            if mode == 0:
                np.testing.assert_array_equal(line, z["wall"][q, fr, to] & ~z["smoke"][q, fr, to])
            risk = line * (0.12 + 0.88 * np.exp(-angle / 22)) * weight
            aim[q, mode, fr, to] = np.maximum(aim[q, mode, fr, to], risk)
            gain[q, mode, fr, to] |= line & (angle <= 30)

        evaluate(np.zeros_like(step), 0, 1.0)
        for mode, way in enumerate((step, -step, side, -side), 1):
            for delta, weight in zip(list(movement(scene, eye, body, way))[1:], [1.0, 0.8, 0.6], strict=True):
                evaluate(delta, mode, weight)
        del scene, mesh, tri
    return dict(aim=aim, gain=gain), ambush


def setup(d):
    z, s, after = anchors()
    if FILE.exists():
        with np.load(FILE) as f:
            np.testing.assert_array_equal(z["r"][s], f["r"])
            np.testing.assert_array_equal(z["tick"][s], f["tick"])
            return {k: v[s] for k, v in z.items()}, dict(f)
    info, checks = contests(d, z, s)
    geom, a = project(d, z, checks)
    lane = np.full((len(s), 10, 10), 129, int)
    lane[: len(a)] = a
    aim = geom["gain"][after.clip(min=0)]
    now = z["x"][after.clip(min=0), -1]
    ready = (now[..., 14] <= 0) & (now[..., 8] > 0) & (now[..., 9] == 0)
    direct = aim[:, 0] & ready[:, :, None] & (after[:, None, None] >= 0)
    wide = aim[:, [0, 3, 4]].any(1) & ready[:, :, None] & (after[:, None, None] >= 0)
    aux = dict(r=z["r"][s], tick=z["tick"][s], aim=geom["aim"][s], lane=lane, direct=direct, wide=wide, **info)
    np.savez_compressed(FILE, **aux)
    return {k: v[s] for k, v in z.items()}, aux


def pairs(z, a):
    live = z["live"]
    v, i, k = np.where(live[:, :, None] & live[:, None] & ALLY)
    common = (a["wide"][v, i] & a["wide"][v, k]).any(1)
    direct = (a["direct"][v, i] & a["direct"][v, k]).any(1)
    hit = a["reply"][v, i, k] <= 128
    lane = a["lane"][v, i, k] <= 128
    assert not (direct & ~common).any()
    assert not ((hit | lane) & (a["link"][v, i] < 0)).any()
    return (v, i, k), dict(checkpoint=common, assist=lane, return_fire=hit), direct


def design(z, a, key):
    v, i, k = key
    live = z["live"]
    x = z["x"]
    now = x[:, -1]
    side = SIDE[i]
    counts = live.reshape(-1, 2, 5).sum(2)
    inv = (now[..., 8] > 0) & (now[..., 9] == 0)
    ready = (now[..., 14] <= 0) & inv
    route = np.exp(-z["route"][:, -1] / 850)
    active = live[:, :, None] & live[:, None, :]
    enemy = FOE & active

    def proximity(ix):
        pos = x[:, ix, :, :3]
        gap = np.linalg.norm(pos[:, :, None] - pos[:, None, :], axis=3)
        return np.exp(-gap / 700)

    here = proximity(-1)
    near = here * enemy
    earlier = proximity(1) * enemy
    support = here * active * ALLY
    peer = rotate(live)
    facing = np.exp(-z["angle"] / 30) * enemy
    direct = a["aim"][:, 0]

    def shared(matrix, weight=None, scramble=False):
        # j is never observed. Combine all currently possible opponents.
        incoming = matrix.transpose(0, 2, 1)[v, i]
        exposed = matrix[v, i]
        help_line = matrix[v, k]
        if weight is not None:
            incoming = incoming * weight[v]
            exposed = exposed * weight[v, i, None]
            help_line = help_line * weight[v, k, None]
        if scramble:
            help_line = np.take_along_axis(help_line, peer[v], axis=1)
        joint = help_line * incoming
        both = help_line * exposed
        return np.c_[incoming.max(1), exposed.max(1), help_line.max(1), joint.max(1), both.max(1)]

    base = np.c_[
        side,
        z["age"][v] > 0,
        counts[v, side],
        counts[v, 1 - side],
        now[v, i, 5] / 100,
        now[v, k, 5] / 100,
        now[v, i, 7] / 4000,
        now[v, k, 7] / 4000,
        route[v, i],
        route[v, k],
        ready[v, i],
        ready[v, k],
        now[v, i, 12] > 0,
        now[v, k, 12] > 0,
        here[v, i, k],
        support[v, i].sum(1),
        shared(near)[:, [0, 2, 4]],
    ]
    speed = np.linalg.norm(now[..., :3] - x[:, 1, :, :3], axis=2)
    approach = z["line"][:, 1] - z["line"][:, -1]
    closing = near - earlier
    motion = np.c_[
        base,
        speed[v, i],
        speed[v, k],
        approach[v, i],
        approach[v, k],
        (here - proximity(1))[v, i, k],
        closing[v, i].max(1),
        closing[v, k].max(1),
    ]
    weight = 0.2 + 0.8 * ready
    fixed = np.c_[motion, shared(facing), shared(direct, weight)]
    vel, back = a["aim"][:, 1], a["aim"][:, 2]
    lateral = a["aim"][:, 3:].max(1)
    risk = np.c_[
        side,
        z["age"][v] > 0,
        counts[v, side],
        counts[v, 1 - side],
        now[v, i, 5] / 100,
        now[v, i, 7] / 4000,
        route[v, i],
        ready[v, i],
        now[v, i, 12] > 0,
        support[v, i].sum(1),
        near[v, i].max(1),
        speed[v, i],
        approach[v, i],
        closing[v, i].max(1),
        shared(facing)[:, :2],
        shared(direct, weight)[:, :2],
    ]
    return risk, dict(
        motion=motion,
        heading=np.c_[motion, shared(facing)],
        marginal=np.c_[motion, shared(facing)[:, :3], shared(direct, weight)[:, :3]],
        shift=np.c_[motion, shared(facing, scramble=True), shared(direct, weight, True)],
        fixed=fixed,
        forward=np.c_[fixed, shared(vel, weight)],
        reverse=np.c_[fixed, shared(back, weight)],
        side=np.c_[fixed, shared(lateral, weight)],
        full=np.c_[fixed, shared(vel, weight), shared(lateral, weight)],
    )


def logistic(raw, labels, train, test):
    x = raw[train]
    mean = x.mean(0)
    sd = x.std(0).clip(min=0.12)
    x = np.ascontiguousarray((x - mean) / sd, dtype=float)
    sample = (raw[test] - mean) / sd
    out = []
    for label in labels.T:
        model = LogisticRegression(C=0.008, solver="newton-cholesky", tol=2e-6, max_iter=60)
        model.fit(x, label[train])
        assert model.n_iter_.max() < 60
        out.append(model.predict_proba(sample)[:, 1])
    return np.column_stack(out)


def fit(d, r, arrays, y, key, a):
    risk, forms = arrays
    v, i, k = key
    first = np.r_[True, np.diff(v * 10 + i) != 0]
    contact = a["link"][v, i] >= 0

    truth = np.column_stack(list(y.values()))
    board = {name: np.zeros(truth.shape) for name in forms}
    board["split"] = np.full(truth.shape, np.nan)
    seen = np.zeros(len(r), bool)
    for fold, (train, test) in enumerate(partners(d, r, 0, "both", True)):
        assert not seen[test].any()
        seen[test] = True
        for name, raw in forms.items():
            board[name][test] = logistic(raw, truth, train, test)
        # Injury status is unknown at forecast time. Only fold training
        # rows condition on it, and every tested row receives a forecast.
        start = logistic(risk, contact[:, None], train & first, test)
        follow = logistic(forms["fixed"], truth[:, 1:], train & contact, test)
        board["split"][test, 1:] = start * follow
        if fold % 15 == 0:
            print(fold, seen.sum(), flush=True)
    assert seen.all()
    return board


def scores(d, z, key, y, board, rows):
    v, i, k = key
    groups = d.iloc[z["r"][v]]
    open_line = z["wall"] & ~z["smoke"] & FOE
    screened = ~(open_line | open_line.transpose(0, 2, 1)).any(2)
    models = [
        ("fixed", "motion"),
        ("fixed", "heading"),
        ("fixed", "marginal"),
        ("fixed", "shift"),
        ("split", "fixed"),
        ("heading", "motion"),
        ("full", "fixed"),
        ("forward", "reverse"),
        ("forward", "fixed"),
        ("side", "fixed"),
    ]
    for scope, cut in dict(
        all=v >= 0,
        plant=z["age"][v] == 0,
        later=z["age"][v] == 15,
        T=i < 5,
        CT=i >= 5,
        hidden=~open_line[v, i].any(1),
        both_hidden=screened[v, i] & screened[v, k],
    ).items():
        frame = groups.iloc[np.flatnonzero(cut)]
        w = np.full(cut.sum(), 1 / cut.sum())
        for h, (task, outcome) in enumerate(y.items()):
            label = outcome[cut]
            for model, ref in models:
                if model == "split" and h == 0:
                    continue
                if scope not in ("all", "both_hidden") and (model, ref) not in [("fixed", "motion"), ("full", "fixed")]:
                    continue
                pred = board[model][cut, h]
                base = (board[ref][cut, h] - label) ** 2
                score = (pred - label) ** 2
                gain = base - score
                rows.append(
                    dict(
                        task=task,
                        scope=scope,
                        model=model,
                        ref=ref,
                        n=cut.sum(),
                        positive=label.sum(),
                        observed=label.mean(),
                        expected=pred.mean(),
                        base=base.mean(),
                        brier=score.mean(),
                        gain=gain.mean(),
                        **compare(frame, gain, w),
                    )
                )


def picks(score, group):
    # Stable tie break by slot order, independent of realized outcomes.
    order = np.lexsort((np.arange(len(group)), -score, group))
    first = order[np.r_[True, np.diff(group[order]) != 0]]
    assert np.array_equal(group[first], np.unique(group))
    return first


def choices(d, z, a, key, y, board, direct, rows):
    v, i, k = key
    group = 10 * v + i
    near = -np.linalg.norm(z["x"][v, -1, i, :3] - z["x"][v, -1, k, :3], axis=1)
    close = picks(near, group)
    n = np.bincount(group)[group[close]]
    # Every eligible focal player gets a named candidate. The conditional
    # view is secondary and does not influence who is selected.
    multiple = n >= 2
    for h, (task, label) in enumerate(y.items()):
        who = {q: picks(board[q][:, h], group) for q in ("motion", "fixed", "shift", "marginal", "full")}
        if h:
            who["split"] = picks(board["split"][:, h], group)
        who["closest"] = close
        anchor = who["fixed"]
        available = np.bincount(group, label.astype(int))[group[anchor]] > 0
        for scope, m in dict(choice=multiple, positive=multiple & available).items():
            outcome = label[anchor[m]]
            frame = d.iloc[z["r"][v[anchor[m]]]]
            for name, index in who.items():
                if name == "fixed":
                    continue
                contrast = label[index[m]]
                diff = outcome.astype(float) - contrast
                rows.append(
                    dict(
                        task="pick_" + task,
                        scope=scope,
                        model="fixed",
                        ref=name,
                        n=m.sum(),
                        positive=outcome.sum(),
                        observed=outcome.mean(),
                        base=contrast.mean(),
                        available=available[m].sum(),
                        changed=(anchor[m] != index[m]).sum(),
                        gain=diff.mean(),
                        **compare(frame, diff, np.full(m.sum(), 1 / m.sum())),
                    )
                )
        for name in ("motion", "fixed", "full", "split"):
            if name == "split" and not h:
                continue
            score = board[name][:, h]
            idx = picks(score, v)
            # Rank exactly one ordered pair per forecast clock. The cutoff
            # is a retained fraction for comparison, not an online rule.
            order = idx[np.argsort(-score[idx], kind="stable")]
            for budget in (100, 300, len(order)):
                call = order[:budget]
                observed = label[call]
                late = a["lead"][v[call], i[call]] >= 64
                rows.append(
                    dict(
                        task="rank_" + task,
                        scope=str(budget),
                        model=name,
                        n=budget,
                        positive=observed.sum(),
                        observed=observed.mean(),
                        expected=score[call].mean(),
                        threshold=score[call].min(),
                        lead=(observed & late).sum() if h else None,
                        miss=(~observed).sum(),
                        direct=direct[call].sum(),
                        pairs=y["checkpoint"][call].sum(),
                        aimed=y["assist"][call].sum(),
                        replied=y["return_fire"][call].sum(),
                    )
                )
            if task != "return_fire" or name != "fixed":
                continue
            # Show a correct camera, an incorrect camera and an observed
            # open line without a shot. Outcomes choose examples only.
            for kind, m in dict(
                correct=label, late=label & (a["lead"][v, i] >= 64), miss=~label, angle_only=~label & y["assist"]
            ).items():
                q = order[np.flatnonzero(m[order])[0]]
                r, u, w = v[q], i[q], k[q]
                shooter = a["link"][r, u]
                print(
                    kind,
                    d.iloc[z["r"][r]][["demo", "round"]].tolist(),
                    "row",
                    z["r"][r],
                    "age",
                    z["age"][r],
                    "cut",
                    z["tick"][r],
                    "teammate",
                    u,
                    "helper",
                    w,
                    "first attacker",
                    shooter,
                    "first hit",
                    a["lead"][r, u],
                    "aim delay",
                    a["lane"][r, u, w],
                    "reply delay",
                    a["reply"][r, u, w],
                    "fixed",
                    board["fixed"][q].round(3),
                    "motion",
                    board["motion"][q].round(3),
                    flush=True,
                )


def report(d, z, a, key, y, board, direct):
    v, i, k = key
    rows = []
    for scope, mask in dict(all=v >= 0, plant=z["age"][v] == 0, later=z["age"][v] == 15, T=i < 5, CT=i >= 5).items():
        for kind, cond in dict(all=mask, aimed=y["assist"], no_aim=~y["assist"], hit=a["link"][v, i] >= 0).items():
            use = cond & mask
            link = a["link"][v, i] >= 0
            fire = y["return_fire"]
            lane = y["assist"]
            early = a["lane"][v, i, k] < a["reply"][v, i, k]
            rows.append(
                dict(
                    task="events",
                    scope=scope,
                    model=kind,
                    n=use.sum(),
                    opportunities=np.unique(v[use]).size,
                    plants=np.unique(z["r"][v[use]]).size,
                    pairs=y["checkpoint"][use].sum(),
                    direct=direct[use].sum(),
                    pair_clocks=np.unique(v[use & y["checkpoint"]]).size,
                    direct_clocks=np.unique(v[use & direct]).size,
                    unique_injured=np.unique((v * 10 + i)[use & link]).size,
                    aimed=lane[use].sum(),
                    replied=fire[use].sum(),
                    aimed_and_replied=(fire & lane & use).sum(),
                    aimed_before_reply=(fire & early & use).sum(),
                )
            )
    scores(d, z, key, y, board, rows)
    choices(d, z, a, key, y, board, direct, rows)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "rostercover.csv", index=False, float_format="%.10g")
    print(
        result[(result.scope == "all") & (result.model.isin(["fixed", "split", "full"]))][
            ["task", "model", "ref", "n", "positive", "expected", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


def main():
    d = development()[0]
    z, a = setup(d)
    key, y, direct = pairs(z, a)
    board = fit(d, z["r"][key[0]], design(z, a, key), y, key, a)
    report(d, z, a, key, y, board, direct)


if __name__ == "__main__":
    main()
