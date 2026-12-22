"""Hausmannite. After one kill, is the killer exposed or ready for a second fight?

Start with Pyrolusite's development-only kills and living rivals. Advance
32 ticks from the first sampled reading at 0..7 ticks after the kill.
Require an exact sample now and halfway, from a clock anchor already
available at the first reading. Study only killers still alive, preplant,
with a living rival at this new reading. No conditioning beyond now.
All outcomes start strictly after this reading and stop at round end or
128 ticks from the original kill. Give and Take are the first direction
of opposing gun HP exchange with this killer (simultaneous directions
count as neither). Double and Lost are another gun kill and gun death
for the killer in that future window, allowing intervening events.
Win is victory by the killer's team. Simultaneous kill clocks use a
stable shooter order. First means earliest eligible reading per round.

At this half-second landmark hold everyone except the shooter at the
actual current pose. Frozen measures lines, threats and aim at the
shooter's old position, stance and reticle. Include updated resources,
ammo, reload, flash and recent gun events even in Frozen. Move restores
actual position and stance holding aim fixed. Turn restores aim alone.
Half uses the shooter's quarter-second pose in the current world.
Borrow uses the actual new position and stance with a teammate's change
in reticle (zero if no live teammate). Reverse negates the actual turn.
Current adds actual shooter geometry to Frozen. History also compares
intermediate and current shooter poses against the current rivals, plus
movement, stance and aim changes. All models get displacement, turn
magnitude and current crouch. Geometry changes are measurements and
cannot simulate the consequences of a player's choices.

Fit pooled ridge logistic models with one joint Newton update for new
blocks. Strict leaves out teams, event and map. Teams allows map.
Maps holds out map alone. Equally weight episodes. "raw" denotes Frozen.
Brier rows subtract Current loss from reference loss. Exact checks a
converged refit of Current, shrink gives its extension ninefold penalty.
Price rows use a shared fitted odds ratio between Double and Lost to
recover their joint probabilities. Integrate training-fitted round
probabilities conditional on these outcomes and Frozen. Oracle plugs in
realized outcomes and is hindsight only. Direct forecasts Win outright.
Price rows subtract staged Current loss, refit_price rows subtract staged
Exact. Use 10,000 whole-series resamples of fixed predictions. All new
contrasts exploratory, intervals unadjusted for screening. Current
geometric signals are spectator information. Neither known player
perception nor a causal effect is inferred.

Matched comparisons keep one-to-one nonreused pairs within a demo and
side. Both have an open line to at least one rival with the shooter frozen
(cover), or the actual current position but initial reticle (turn). In
cover, one closes every such rival line and the other remains exposed.
In turn, both start above 15 degrees from all current open rivals and
one ends within 10 while the other stays above 15. Use greedy shortest
distances with per-feature calipers. Because current pose can be reactive,
repeat after excluding any gun HP exchange with the shooter in the last
32 ticks. Movement additionally matches prior damage status, stride
and turn magnitude. Endpoint gaps compare action minus comparison
from the same demo and side. First matched uses at most one episode
per round before pairing. Smoke and rays approximate access without
penetration or recoil.

Alarm rows are the first threshold crossing per round. Coverage uses
all eligible rounds, lead is in seconds on hits. Examples selected after
scoring.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from braunitecue16 import slot
from pyrolusitecue16 import (
    OUT,
    TriangleMesh,
    clear,
    clouds,
    cohort,
    degrees,
    expit,
    eye,
    forecast,
    groups,
    history,
    logistic,
    norm,
    obscured,
    prefix,
    rotate,
    rtcore_scene,
    window,
)
from tidetail16 import intervals

SLOTS = np.arange(10)


def sample():
    d, init, _, _ = cohort()
    b = history()
    off = b["off"]
    use = np.isin(off + 16, off) & np.isin(off + 32, off) & (off >= 0) & (off <= 64)
    a, j = np.where(use & (b["tick"][:, None] + off < b["plant"][:, None]) & (b["remaining"][:, None] > off))
    key = b["r"][a] * 10**7 + b["tick"][a] + off[j]
    values, index = np.unique(key, return_index=True)
    at = init["r"] * 10**7 + init["tick"]
    m = np.flatnonzero(np.isin(at, values))
    p = index[np.searchsorted(values, at[m])]
    i = a[p]
    clock = off[j[p], None] + np.array([0, 16, 32])
    take = np.searchsorted(off, clock)
    np.testing.assert_array_equal(off[take], clock)
    x = b["x"][i[:, None], take]
    np.testing.assert_array_equal(x[:, 0], init["x"][m, 0])
    valid = (clock[:, -1] < b["remaining"][i]) & (b["tick"][i] + clock[:, -1] < b["plant"][i])
    k = init["killer"][m]
    enemy = k[:, None] // 5 != SLOTS // 5
    live = x[:, -1, :, 5] > 0
    ok = valid & live[np.arange(len(k)), k] & (enemy & live).any(1)
    print("available,active,alive", len(k), valid.sum(), ok.sum(), flush=True)
    m = m[ok]
    z = {key: init[key][m] for key in ("killer", "victim", "tick", "r", "age")}
    z["tick"] = z["tick"] + 32
    z["frame"] = init["frame"].iloc[m].reset_index(drop=True)
    z["frame"]["seconds"] += 0.5
    z["x"] = x[ok]
    z["previous"] = init["x"][m, 2]
    z["initial"] = init["seen"][m, 0]
    z["rivals"] = live[ok] & enemy[ok]
    with np.load(OUT / "popfire-local.npz") as file:
        events = file["events"]
    z.update(prefix(events, z["r"], z["tick"]))
    index, ev = window(events, z["r"], z["tick"], 96)
    _, t, src, dst, gun, kind, damage = ev.T
    kill = z["killer"][index]
    out = src == kill
    facing = np.where(out, dst, src)
    lag = t - z["tick"][index]
    valid = (
        (out | (dst == kill)) & (facing >= 0) & (facing // 5 != kill // 5) & (gun == 1) & (lag <= 96 - z["age"][index])
    )
    hp = valid & (kind == 0) & (damage > 0)
    deadly = valid & (kind == 1)
    times = {}
    actuals = {}
    for task, mask in (("give", hp & out), ("take", hp & ~out), ("double", deadly & out), ("lost", deadly & ~out)):
        first = np.full(len(m), 999)
        np.minimum.at(first, index[mask], lag[mask])
        foe = np.full(len(m), -1)
        met = mask & (lag == first[index])
        foe[index[met]] = facing[met]
        times[task] = first
        actuals[task] = foe
    labels = {key: v < 999 for key, v in times.items()}
    labels["give"] = times["give"] < times["take"]
    labels["take"] = times["take"] < times["give"]
    labels["win"] = z["frame"].win.to_numpy() == (z["killer"] < 5)
    z.update(times=times, actuals=actuals)
    print(
        "N/rounds/series",
        len(m),
        len(np.unique(z["r"])),
        z["frame"].series.nunique(),
        {key: v.sum() for key, v in labels.items()},
        flush=True,
    )
    return d, z, labels


def access(z, poses):
    # Share current smoke and current rival poses across all shooter configurations.
    frame = z["frame"]
    bank = clouds(frame)
    x = z["x"][:, -1]
    head = eye(x)
    chest = x[:, :, :3].copy()
    chest[:, :, 2] += 45 - 14 * x[:, :, 11]
    rows, foes = np.where(z["rivals"])
    out = {}
    for key in poses:
        out[key] = np.zeros((len(frame), 10, 2, 4), bool)
    for name, ix in frame.iloc[rows].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r = rows[ix]
        f = foes[ix]
        for key, p in poses.items():
            body = p[r, :3].copy()
            body[:, 2] += 45 - 14 * p[r, 11]
            face = p[r, :3].copy()
            face[:, 2] += 64 - 18 * p[r, 11]
            for g, (start, middle, top) in enumerate(((face, chest[r, f], head[r, f]), (head[r, f], body, face))):
                v = middle - start
                side = np.c_[-v[:, 1], v[:, 0], np.zeros(len(r), "f")]
                side *= 12 / norm(side).clip(1)[:, None]
                for j, end in enumerate((middle, top, middle + side, middle - side)):
                    line = clear(scene, start, end) & ~obscured(bank, r, start, end)
                    if j >= 2:
                        line &= clear(scene, middle, end)
                    out[key][r, f, g, j] = line
        del mesh, scene, tri
    return out


def frame_metrics(z, pose, view):
    x = z["x"][:, -1].copy()
    a = np.arange(len(x))
    k = z["killer"]
    x[a, k] = pose
    theta = degrees(x)
    gap = norm(x[:, :, :3] - pose[:, None, :3])
    own = theta[a, k]
    rival = theta[a, :, k]
    live = z["rivals"]
    armed = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    shot = np.exp(-z["activity"][:, :, 0] / 16)
    see = view.any(-1)
    exposed = see.any(-1)
    metrics = [exposed.sum(1), np.where(exposed, np.exp(-gap / 700), 0).max(1)]
    for j, err in enumerate((own, rival)):
        gate = see[:, :, j]
        aim = np.exp(-err / 12)
        joint = aim * gate
        metrics.extend(
            [
                (aim * live).max(1),
                gate.any(1),
                joint.max(1),
                (joint * view[:, :, j].mean(-1)).max(1),
                (gate * np.exp(-err / 3)).max(1),
            ]
        )
        if j == 1:
            metrics.extend([(joint * shot).max(1), (joint * armed).max(1)])
    return dict(
        x=np.column_stack(metrics),
        lines=exposed,
        out=see[:, :, 0],
        incoming=see[:, :, 1],
        dist=gap,
        own=own,
        rival=rival,
    )


def signals(z):
    old, half, now = z["x"].transpose(1, 0, 2, 3)
    a = np.arange(len(now))
    k = z["killer"]
    p, q, t = (s[a, k] for s in [old, half, now])
    turns = t[:, 3:5] - p[:, 3:5]
    turns[:, 0] = (turns[:, 0] + 180) % 360 - 180
    peer = rotate(now[:, :, 5] > 0)[a, k]
    change = now[a, peer, 3:5] - old[a, peer, 3:5]
    change[peer == k] = 0
    angles = {"move": p[:, 3:5], "turn": t[:, 3:5], "reverse": p[:, 3:5] - turns, "borrow": p[:, 3:5] + change}
    rays = access(z, dict(frozen=p, half=q, current=t))
    forms = {key: frame_metrics(z, g, rays[key]) for key, g in [("frozen", p), ("half", q), ("current", t)]}
    for name, yaw_pitch in angles.items():
        key = "frozen" if name == "turn" else "current"
        pose = (p if key == "frozen" else t).copy()
        pose[:, 3:5] = yaw_pitch
        pose[:, 4] = pose[:, 4].clip(-89, 89)
        forms[name] = frame_metrics(z, pose, rays[key])
    live = now[:, :, 5] > 0
    rivals = z["rivals"]
    activity = z["activity"]
    quiet = activity[a, k, 1:3].min(1) >= 32
    first = degrees(old)
    near = norm(old[:, :, :3] - p[:, None, :3])
    initial = z["initial"]
    line = (initial[a, k] | initial[a, :, k]) & rivals
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (now[:, :, 14] <= 0)
    hp = now[:, :, 5] / 100
    equipment = now[:, :, 7] / 4500
    velocity = norm(now[:, :, :3] - half[:, :, :3])
    stance = now[:, :, 11]
    shot = np.exp(-activity[:, :, 0] / 16)
    resources = []
    for active in [rivals, live & ~rivals]:
        resources.extend([active.sum(1), (active * hp).sum(1), (active * equipment).sum(1), (active * ready).sum(1)])
    move = t[:, :3] - p[:, :3]
    stride = norm(move)
    turn = norm(turns)
    initial_stride = norm(p[:, :3] - z["previous"][a, k, :3])
    frozen = forms["frozen"]
    base = np.c_[
        z["age"] / 8,
        z["frame"].seconds.to_numpy() / 90,
        k < 5,
        np.column_stack(resources),
        p[:, 5] / 100,
        t[:, 5] / 100,
        t[:, 6] / 100,
        t[:, 7] / 4500,
        ready[a, k],
        t[:, 9],
        t[:, 14] > 0,
        t[:, 10],
        (t[:, 8].clip(0, 20)) / 20,
        (t[:, 8] <= 3),
        p[:, 11],
        initial_stride / 60,
        np.exp(-activity[a, k, :3] / 16),
        quiet,
        line.any(1),
        (line * np.exp(-first[a, k] / 12)).max(1),
        (line * np.exp(-first[a, :, k] / 12)).max(1),
        (rivals * np.exp(-near / 700)).max(1),
        (rivals * shot).max(1),
        (rivals * velocity).max(1) / 60,
        (rivals * np.exp(-frozen["dist"] / 600)).max(1),
        frozen["x"],
    ]
    # Give every change-of-geometry test generic speed and turn magnitude.
    generic = np.c_[stride / 120, np.minimum(turn, 90) / 90, t[:, 11], norm(t[:, :3] - q[:, :3]) / 60]
    common = np.c_[base, generic]
    actual = forms["current"]
    advance = now[a, k, :3] - half[a, k, :3]
    before = half[a, k, :3] - old[a, k, :3]
    towards = now[:, :, :3] - now[a, k, None, :3]
    closing = (advance[:, None] * towards).sum(2) / norm(towards).clip(1)
    aimed = np.exp(-actual["own"] / 12) * actual["out"]
    danger = np.exp(-actual["rival"] / 12) * actual["incoming"]
    h = forms["half"]
    obs = actual["lines"]
    opened = obs & ~h["lines"]
    closed = ~obs & h["lines"]
    last_yaw = t[:, 3] - q[:, 3]
    late_turn = np.abs((last_yaw + 180) % 360 - 180)
    path = np.c_[
        norm(before) / 60,
        (advance * before).sum(1) / (norm(before) * norm(advance)).clip(1),
        late_turn.clip(max=90) / 90,
        stance[a, k] - q[:, 11],
        opened.any(1),
        closed.any(1),
        (opened * aimed).max(1),
        (opened * danger).max(1),
        (danger * closing).sum(1) / 60,
        (aimed * closing).sum(1) / 60,
        (aimed * np.exp(-h["own"] / 12)).max(1),
        (danger * np.exp(-h["rival"] / 12)).max(1),
        (aimed * ready[a, k, None]).max(1),
        (aimed * shot[a, k, None]).max(1),
        (danger * shot[a, k, None]).max(1),
    ]
    extras = {key: w["x"] for key, w in forms.items() if key != "frozen"}
    extras["history"] = np.c_[actual["x"], path]
    z.update(quiet=quiet, forms=forms, stride=stride, turn=turn, peer=peer)
    print(
        "quiet",
        quiet.sum(),
        "frozen,half,current",
        *[forms[key]["lines"].any(1).sum() for key in ("frozen", "half", "current")],
        flush=True,
    )
    return common, extras


def cohorts(z):
    c = z["forms"]["current"]
    frozen = z["forms"]["frozen"]
    moved = z["forms"]["move"]
    at = frozen["lines"].any(1)
    now = c["lines"].any(1)
    start = np.where(moved["out"], moved["own"], 999).min(1)
    angle = np.where(c["out"], c["own"], 999).min(1)
    possible = (start > 15) & (start < 999)
    return dict(cover=(at & ~now, at & now, frozen), turn=(possible & (angle <= 10), possible & (angle > 15), moved))


def paired(z, name, case, control, geom, mode):
    # Calipers use the threats faced if the actual new movement (cover)
    # or aim adjustment (turn) had been omitted.
    avail = case | control
    if mode == "quiet":
        avail = avail & z["quiet"]
    if mode == "first":
        ids = np.flatnonzero(avail)
        early = ids[np.unique(z["r"][ids], return_index=True)[1]]
        avail = np.zeros(len(case), bool)
        avail[early] = True
    left = np.flatnonzero(case & avail)
    right = np.flatnonzero(control & avail)
    frame = z["frame"]
    k = z["killer"]
    d = frame.groupby(["series", "demo"]).ngroup().to_numpy()
    same = (d[left, None] == d[right]) & (k[left, None] // 5 == k[right] // 5) & (z["r"][left, None] != z["r"][right])
    u, v = np.where(same)
    i, j = left[u], right[v]
    sight = geom["lines"]
    own = np.where(geom["out"], geom["own"], 180).min(1)
    threat = np.where(geom["incoming"], geom["rival"], 180).min(1)
    dist = np.where(sight, geom["dist"], 9999).min(1)
    x = z["x"][:, -1]
    killer = x[np.arange(len(k)), k]
    # Angles are clipped before differencing. Extra soft penalties prefer
    # comparable recent contact, resources and the same number exposed.
    features = np.c_[killer[:, 5] / 65, own.clip(max=70) / 45, threat.clip(max=70) / 45, dist / 650]
    soft = [
        z["quiet"],
        sight.sum(1),
        z["rivals"].sum(1) / 2,
        ((x[:, :, 5] > 0) & ~z["rivals"]).sum(1) / 2,
        z["stride"] / 90,
        killer[:, 14] > 0,
        killer[:, 9] > 0,
    ]
    if name == "turn":
        soft.append(z["turn"].clip(max=90) / 65)
    penalties = np.column_stack(soft).astype(float)
    delta = features[i] - features[j]
    small = penalties[i] - penalties[j]
    scale = 0.70 if mode == "tight" else 1
    accept = (abs(delta) <= scale).all(1)
    if mode == "movement":
        accept &= z["quiet"][i] == z["quiet"][j]
        accept &= abs(z["stride"][i] - z["stride"][j]) <= 24
        accept &= abs(z["turn"][i] - z["turn"][j]) <= 24
        if name == "turn":
            accept &= abs(own[i] - own[j]) <= 25
    score = (delta**2).sum(1) + 0.25 * (small**2).sum(1)
    seen = set()
    ids = []
    for row in np.argsort(score, kind="stable"):
        if not accept[row] or i[row] in seen or j[row] in seen:
            continue
        ids.append(row)
        seen.update([i[row], j[row]])
    a = i[ids]
    b = j[ids]
    assert len(a) == len(np.unique(a)) == len(np.unique(b))
    return a, b, features


def summarize(rows, frame, panel, split, scope, design, keys, left, right):
    if frame.series.nunique() < 3:
        return
    left = left.astype(float)
    right = right.astype(float)
    delta = left - right
    ci = intervals(frame, np.ones(len(frame)), delta)
    for j, key in enumerate(keys):
        rows.append(
            dict(
                panel=panel,
                split=split,
                scope=scope,
                design=design,
                endpoint=key,
                n=len(left),
                one=left[:, j].mean(),
                two=right[:, j].mean(),
                difference=delta[:, j].mean(),
                **{name: v[j] for name, v in ci.items()},
            )
        )


def compare(z, y, rows):
    truth = np.column_stack(list(y.values()))
    match = {}
    for name, (case, control, geom) in cohorts(z).items():
        for mode in ("all", "quiet", "first", "tight", "movement"):
            a, b, features = paired(z, name, case, control, geom, mode)
            assert (z["frame"].series.to_numpy()[a] == z["frame"].series.to_numpy()[b]).all()
            frame = z["frame"].iloc[a]
            summarize(rows, frame, "paired", "pooled", mode, name, list(y), truth[a], truth[b])
            if mode == "all":
                controls = np.c_[features * np.array([65, 45, 45, 650]), z["quiet"], z["stride"], z["turn"]]
                summarize(
                    rows,
                    frame,
                    "balance",
                    "pooled",
                    mode,
                    name,
                    ["hp", "own_capped", "opponent_capped", "range", "quiet", "displacement", "turn_size"],
                    controls[a],
                    controls[b],
                )
            if mode in ("all", "quiet"):
                match[name, mode] = a, b
            print(
                "match",
                name,
                mode,
                len(a),
                frame.series.nunique(),
                np.round(truth[a].mean(0) - truth[b].mean(0), 4),
                flush=True,
            )
    return match


def refit(base, variant, y, p, cv):
    x = np.c_[base, variant]
    n = len(x)
    for key in ("double", "lost", "win"):
        p[key]["exact"] = np.full(n, np.nan)
    p["win"]["shrink"] = np.full(n, np.nan)
    for tr, te in zip(*cv, strict=True):
        fold = x[tr]
        s = np.c_[np.ones(n), ((x - fold.mean(0)) / fold.std(0).clip(0.025)).clip(-5, 5)]
        for key in ("double", "lost", "win"):
            beta = logistic(s[tr], y[key][tr], penalty=100)
            p[key]["exact"][te] = expit(s[te] @ beta)
        s[:, 1 + base.shape[1] :] /= 3
        beta = logistic(s[tr], y["win"][tr], penalty=100)
        p["win"]["shrink"][te] = expit(s[te] @ beta)
    assert all(np.isfinite(v).all() for branch in p.values() for v in branch.values())


def prices(base, y, p, cv):
    # Fit a shared Double-Lost odds ratio and round prices using training
    # outcomes only. Integrate the two held marginals for each geometry.
    n = len(base)
    truth = np.eye(4)[y["double"].astype(int) + 2 * y["lost"]]
    out = {name: np.zeros(n) for name in ("raw", "move", "turn", "current", "exact", "oracle")}
    for tr, te in zip(*cv, strict=True):
        ref = base[tr]
        s = ((base - ref.mean(0)) / ref.std(0).clip(0.025)).clip(-5, 5)
        x = np.c_[np.ones(n), s]
        w = logistic(np.c_[x[tr], 6 * truth[tr, 1:]], y["win"][tr], penalty=100)
        win = expit((x[te] @ w[:-3])[:, None] + np.r_[0, 6 * w[-3:]])
        out["oracle"][te] = (win * truth[te]).sum(1)
        link = logistic(np.c_[x[tr], 6 * y["double"][tr]], y["lost"][tr], penalty=100)
        ratio = np.exp(6 * link[-1])
        for name in ("raw", "move", "turn", "current", "exact"):
            d = p["double"][name][te]
            h = p["lost"][name][te]
            q = 1 + (ratio - 1) * (d + h)
            both = 2 * ratio * d * h / (q + np.sqrt(q * q - 4 * ratio * (ratio - 1) * d * h))
            joint = np.c_[1 - d - h + both, d - both, h - both, both]
            assert joint.min() > -1e-8
            out[name][te] = (win * joint).sum(1)
    return out


def score(d, z, y, base, variants, pairs, rows):
    tasks = list(y)
    truth = np.column_stack(list(y.values()))
    all_rows = np.arange(len(truth))
    first = np.unique(z["r"], return_index=True)[1]
    rest = np.setdiff1d(all_rows, first)
    frozen = z["forms"]["frozen"]["lines"].any(1)
    now = z["forms"]["current"]["lines"].any(1)
    for split, cv in groups(d, z):
        bank = variants if split == "strict" else {k: variants[k] for k in ("move", "turn", "current")}
        ok, p = forecast(base, bank, y, cv)
        assert ok.all()
        predicted = {name: np.column_stack([p[key][name] for key in tasks]) for name in p["win"]}
        assert all(np.isfinite(v).all() for v in predicted.values())
        risk = {key: (pred - truth) ** 2 for key, pred in predicted.items()}
        refit(base, variants["current"], y, p, cv)
        price = prices(base, y, p, cv)
        win = {key: (value - y["win"]) ** 2 for key, value in price.items()}
        for key in ("raw", "current"):
            win["direct_" + key] = risk[key][:, -1]
        for key in ("exact", "shrink"):
            win["direct_" + key] = (p["win"][key] - y["win"]) ** 2
        print("brier", split, "frozen", risk["raw"].mean(0), "current", risk["current"].mean(0), flush=True)
        print("price", split, {k: round(float(v.mean()), 6) for k, v in win.items()}, flush=True)
        scopes = dict(all=all_rows, first=first)
        if split == "strict":
            scopes.update(repeat=rest, quiet=np.flatnonzero(z["quiet"]), blocked=np.flatnonzero(~frozen & ~now))
        for label, sub in scopes.items():
            frame = z["frame"].iloc[sub]
            for key in risk:
                if key == "current":
                    continue
                if label not in ("all", "first") and key not in ("raw", "move", "turn"):
                    continue
                summarize(
                    rows, frame, "brier", split, label, key + "_vs_current", tasks, risk[key][sub], risk["current"][sub]
                )
            if label in ("all", "first"):
                for key in ("raw", "direct_exact", "direct_shrink", "direct_raw", "current"):
                    summarize(
                        rows,
                        frame,
                        "refit_price",
                        split,
                        label,
                        key + "_vs_exact",
                        ["win"],
                        win[key][sub, None],
                        win["exact"][sub, None],
                    )
                for key in ("double", "lost", "win"):
                    validate = (p[key]["exact"][sub] - y[key][sub]) ** 2
                    baseline = (p[key]["raw"][sub] - y[key][sub]) ** 2
                    summarize(
                        rows, frame, "refit", split, label, "raw_vs_exact", [key], baseline[:, None], validate[:, None]
                    )
            for key in win:
                if key == "current" or (key in ("exact", "direct_exact", "direct_shrink") and label != "all"):
                    continue
                summarize(
                    rows,
                    frame,
                    "price",
                    split,
                    label,
                    key + "_vs_current",
                    ["win"],
                    win[key][sub, None],
                    win["current"][sub, None],
                )
        if split == "strict":
            strict = p
            for (design, scope), (a, b) in pairs.items():
                for key in ("raw", "current"):
                    delta = truth - predicted[key]
                    summarize(
                        rows,
                        z["frame"].iloc[a],
                        "residual",
                        split,
                        scope,
                        design + "_" + key,
                        tasks,
                        delta[a],
                        delta[b],
                    )
    return strict


def examples(rows, z, y, p):
    forms = z["forms"]
    c = forms["current"]
    old = forms["move"]
    at = forms["frozen"]
    for task, limit in (("give", 0.40), ("lost", 0.4), ("double", 0.30)):
        prob = p[task]["current"]
        base = p[task]["raw"]
        lag = z["times"][task]
        eligible = np.flatnonzero(prob >= limit)
        first = eligible[np.unique(z["r"][eligible], return_index=True)[1]]
        hit = first[y[task][first]]
        miss = first[~y[task][first]]
        rows.append(
            dict(
                panel="alarm",
                split="strict",
                design="current",
                scope="first",
                endpoint=task,
                n=len(first),
                hits=len(hit),
                rounds=len(np.unique(z["r"])),
                estimated=prob[first].mean(),
                observed=y[task][first].mean(),
                threshold=limit,
                lead=np.median(lag[hit]) / 64,
                lead32=(lag[hit] >= 32).sum(),
            )
        )
        print("calls", task, len(first), len(hit), prob[first].mean(), np.median(lag[hit]) / 64, flush=True)
        for use in (hit, miss, hit[lag[hit] >= 32]):
            if not len(use):
                continue
            i = use[(prob[use] - base[use]).argmax()]
            r = z["frame"].iloc[i]
            which = c["rival"] if task == "lost" else c["own"]
            choice = c["incoming"] if task == "lost" else c["out"]
            who = np.where(choice[i], which[i], 999).argmin() if choice[i].any() else -1
            print(
                "example",
                task,
                r.series,
                r.demo,
                r["round"],
                z["tick"][i],
                z["age"][i],
                "K V threat actual",
                *[slot(g) for g in (z["killer"][i], z["victim"][i], who, z["actuals"][task][i])],
                "forecast",
                np.round([base[i], prob[i]], 4),
                "lines",
                at["lines"][i].sum(),
                c["lines"][i].sum(),
                "old/new aim",
                np.round([old["own"][i, who], c["own"][i, who]], 2) if who >= 0 else "-",
                "events give take double lost",
                *[t[i] for t in z["times"].values()],
                "won",
                y["win"][i],
                flush=True,
            )


def main():
    d, z, y = sample()
    base, variants = signals(z)
    rows = []
    pairs = compare(z, y, rows)
    strict = score(d, z, y, base, variants, pairs, rows)
    examples(rows, z, y, strict)
    pd.DataFrame(rows).to_csv(OUT / "hausmannitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
