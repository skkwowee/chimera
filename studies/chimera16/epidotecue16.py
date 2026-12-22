"""Epidote. Do teammates swing toward a fallen player's last angle?

Development only. For each unique opposing gun killer at a tick, select
their lowest-slot victim in a simultaneous tie. Retain the current read
if the round continues, the killer is still alive by death feed, and at
least one victim teammate is alive. No future survival or engagement
requirements. Friendly gear and poses, team deaths, movement, discharge
and damage taken are shared. No aiming at known enemy positions, target
identity as input, or opponent telemetry. Opposing death counts and
killer alive status assume public kill feed. Death pose for the victim
is the last sample eight ticks BEFORE death. Teammate slots are 1-based
in examples. T and CT evaluated together. Tick rate 64 Hz.

Fixed primary test. At 32 ticks after a teammate dies, identify which
surviving teammate first damages that killer by gun in the NEXT 96 ticks
or until round end. Ties and no return are null, even if an earlier hit
occurred before this clock. Strict summed Brier on five helper slots plus
null. Compare Swing against End. Both see the latest aim, displacement,
approach, braking, own gun and step timing and visibility to hypothetical
locations in front of the victim. Swing also measures changing alignment
of each helper with the SAME hypothetical location in two steps from
the death through the clock, and splits the contribution of motion and
rotation. No measured enemy gaze, smoke or hearing. These observations
cannot establish what caused a reaction or if anyone intended cover.

Additional outcomes. Trade requires the named first responder killing
that opponent by gun, Safe also surviving to the same deadline. Fresh
requires no discharge in the 32 ticks through decision, then a first
discharge at least 32 ticks later but by the hit. Round forecasts use
the same inputs and the victim side's actual round outcome. Evaluate
also at +64 ticks from death, same 96-tick horizon, with Swing using
only the most recent 32 ticks. No comparison of scores across distinct
risk sets is a claim about gains. Clocks overlap in rounds.

Old freezes motion and actions at death for the SAME players and live
counts at decision. Body omits shared probes. At 48, 250, 600 and 1200
units from a victim at eye height and yaw offsets 0, +/-20 and +/-50
degrees test wall clearance from both allies. Discount absolute yaw
error by exp(-error/18) and less central probes by exp(-offset/50).
Move adds the last 32 ticks of occlusion and bearing changes under the
latest aim. Swing includes Move and changing aim at the moving origin.
Peer rotates turns among surviving teammates, Past substitutes changes
in the 32 ticks before death, Reverse flips rotations and Shift swaps
the two earlier yaws. All preserve final poses and fit anew.

Exploratory audit after primary scoring. Wall fixes all bearings at the
latest sample while Drift fixes all occlusions. Turn measures aim change
from a fixed final origin, Separate adds that block to Move. Conditions
New and Held count helper opportunities. Choose the currently strongest
shared probe above or equal to 0.40. New requires blocked rays at both
previous samples and Held requires clear rays at both. Quiet means no
gun discharge for 32 ticks through cutoff, for individual actors here,
for all surviving teammates in the main score. Residual is observed minus
expected per opportunity. These estimates are descriptive and unmatched.

Ridge fits team outcomes from inputs pooled by maxima and means and
allocation from centered actor features among training responders.
Close, Assign and Chance retain Swing but substitute proximity weights,
End allocation or End event rates. Calls use the first threshold crossing
per round at each landmark separately. Correct counts refer to first
name among actual events, with no threshold except on call rows. Lead
is median seconds to reply among correct calls. Price fits round win
with nested realized reply, trade and safe indicators interacting with
roster and clock only in training, then integrates using the forecasts.
Strict excludes map, both teams and event. Overlapping refit panels,
development only. Series resampled together holding forecasts fixed.
Positive gains favor the named model. Role probabilities and round win
are separate from empirical outcomes. Examples selected after scoring
to illustrate large revisions, never as evidence of calibration.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from exactbridge16 import partners
from history16 import OUT, development
from peonycue16 import slot
from sight16 import TriangleMesh, clear, rtcore_scene
from teakcue16 import stats
from varisciteview16 import ridge

TIMES = np.array([-32, -16, -8, 0, 16, 32, 48, 64])


def dataset():
    chunks = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f, np.load(OUT / f"camelliacue-{k}-local.npz") as c:
            np.testing.assert_array_equal(f["kills"], c["kills"])
            chunks.append((f["kills"], f["x"][:, [0, 1, 2, 3, 5, 7, 9, 11]], c["remaining"], c["seconds"]))
    kills, x, left, clock = [np.concatenate(p) for p in zip(*chunks, strict=True)]
    ix = np.lexsort(kills.T[::-1])
    ix = ix[np.r_[True, (np.diff(kills[ix, :3], axis=0) != 0).any(1)]]
    r, t, i, j = kills[ix].T
    # Public alive flags are reconstructed from death events. Skip missing
    # victim histories. Never condition on availability of later poses.
    keep = x[ix, 2, j, 5] > 0
    print("deaths", len(ix), "missing", sum(~keep), flush=True)
    return (
        development()[0],
        kills[ix[keep]],
        x[ix[keep]],
        left[ix[keep]],
        clock[ix[keep]],
        np.load(OUT / "popfire-local.npz")["events"],
    )


def build(data, age):
    d, kills, poses, left, clock, raw = data
    r, t, k, v = kills.T
    at = np.searchsorted(TIMES, age)
    side = v // 5
    n = len(r)
    index = np.arange(n)
    l, f = np.searchsorted(raw[:, 0], [r, r + 1])
    count = f - l
    u = np.repeat(index, count)
    q = np.arange(len(u)) + (l - count.cumsum() + count)[u]
    dt = raw[q, 1] - t[u]
    m = (dt > -64) & (dt <= age + 96)
    dt, u = dt[m], u[m]
    i, j, gun, kind, amt = raw[q[m], 2:].T
    dead = (j >= 0) & (kind == 1)
    fire = (kind == 2) & (gun == 1) & (i >= 0)
    received = (kind == 0) & (j >= 0) & (amt > 0)
    hit = received & (gun == 1) & (i >= 0) & (j == k[u]) & (i // 5 == side[u])
    frag = dead & (gun == 1) & (i >= 0) & (j == k[u]) & (i // 5 == side[u])

    def first(mask, who, after):
        dst = np.full((n, 10), 999)
        a = mask & (dt > after)
        np.minimum.at(dst, (u[a], who[a]), dt[a])
        return dst

    death = first(dead, j, -9)
    dealt = first(hit, i, age)
    alltrade = first(frag, i, age)
    shot = first(fire, i, age)
    live = (poses[:, 2, :, 5] > 0) & (death > age)
    ally = np.arange(10) // 5 == side[:, None]
    mates = live & ally
    valid = (left > age) & live[index, k] & mates.any(1)
    act, person = np.where(mates & valid[:, None])
    good = np.where(valid)[0]
    size = mates.sum(1)[good]
    g = np.repeat(np.arange(len(good)), size)
    assert np.array_equal(good[g], act)
    begin = size.cumsum() - size
    wrong = begin[g] + (np.arange(len(g)) - begin[g] + 1) % size[g]
    track = poses[act, : at + 1, person].copy()
    for m in range(1, len(track[0])):
        missing = track[:, m, 5] <= 0
        track[missing, m] = track[missing, m - 1]
    anchor = poses[good, 2, v[good]]
    loc = dealt.argmin(1)
    order = np.sort(dealt, axis=1)
    reply = order[good, 0] < order[good, 1]
    answer = loc[good]
    got = good, answer
    assert mates[got][reply].all()
    safe = death[got] == 999
    trade = alltrade[got] < 999

    def history(end):
        lag = end - dt
        out = np.zeros((n, 10, 7))
        for h, (a, b) in enumerate(((fire, i), ((kind == 3) & (i >= 0), i), (received, j))):
            for s in (0, 1):
                m = a & (lag >= 16 * s) & (lag < 16 * (s + 1))
                np.add.at(out[:, :, h * 2 + s], (u[m], b[m]), 1)
                if h == 0:
                    np.maximum.at(out[:, :, 6], (u[m], b[m]), 1 - lag[m] / 32)
        return out

    now, old = history(age), history(0)
    quiet = now[got][:, 6] == 0
    lead = shot[got] - age
    fresh = quiet & (lead >= 32) & (shot[got] <= dealt[got])
    targets = dict(
        reply=reply,
        trade=reply & trade,
        safe=reply & trade & safe,
        fresh=reply & fresh,
        survive=reply & safe,
        delayed=reply & (dealt[got] >= age + 64),
    )
    frame = d.iloc[r[good]].reset_index(drop=True)
    win = frame.win.to_numpy(bool) == (side[good] == 0)
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r[good]]
    _, ix, group = np.unique(demo, return_index=True, return_inverse=True)
    arena = frame["map"].to_numpy()[ix]
    folds = dict(
        strict=list(partners(d, r[good[ix]], 0, "both", True)),
        teams=list(partners(d, r[good[ix]], 0, "both", False)),
        maps=[(arena != a, arena == a) for a in np.unique(arena)],
    )
    for folds_k in folds.values():
        assert (np.stack([b for a, b in folds_k]).sum(0) == 1).all()
    current = now[act, person]
    assert not (person == v[act]).any() and (track[:, -1, 5] > 0).all()
    print("landmark", age, len(good), len(g), {k: int(v.sum()) for k, v in targets.items()}, flush=True)
    return dict(
        frame=frame,
        age=age,
        folds=folds,
        group=group,
        g=g,
        person=person,
        begin=begin,
        size=size,
        wrong=wrong,
        r=r[good],
        tick=t[good],
        k=k[good],
        v=v[good],
        side=side[good],
        anchor=anchor,
        track=track,
        clock=clock[good],
        other=(live & ~ally).sum(1)[good],
        now=current,
        old=old[act, person],
        victim=old[good, v[good]],
        targets=targets,
        answer=answer,
        win=win,
        shot=lead,
        lag=dealt[got] - age,
        kill=alltrade[got] - age,
        chosen=(person == answer[g]) & reply[g],
    )


def norm(dx):
    return np.linalg.norm(dx, axis=-1)


def eye(a):
    q = a[..., :3].copy()
    q[..., 2] += 64 - 18 * a[..., 11]
    return q


def dist(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def angle(a):
    return np.degrees(np.arctan2(a[..., 1], a[..., 0]))


def rays(t):
    g = t["g"]
    loc = eye(t["anchor"])
    advance = np.repeat([48, 250, 600, 1200], 5)
    rotate = np.tile([-50, -20, 0, 20, 50], 4)
    yaw = np.radians(t["anchor"][:, 3, None] + rotate)
    shift = np.stack((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)), axis=-1)
    targets = (loc[:, None] + shift * advance[None, :, None]).astype("f")
    # 0 is the original kill, -3,-2,-1 are the current 32 tick window.
    helper = eye(t["track"][:, [3, -3, -2, -1]])
    maps = t["frame"]["map"].to_numpy()
    joint = np.zeros((*helper.shape[:2], len(rotate)), bool)
    victim = np.zeros(targets.shape[:2], bool)
    for arena in np.unique(maps):
        triangles = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, triangles)
        v = np.flatnonzero(maps == arena)
        victim[v] = clear(scene, np.repeat(loc[v], len(rotate), axis=0), targets[v].reshape(-1, 3)).reshape(len(v), -1)
        w = np.flatnonzero(maps[g] == arena)
        for m in range(4):
            if t["age"] == 32 and m == 1:
                joint[w, m] = joint[w, 0]
                continue
            origin = np.repeat(helper[w, m], len(rotate), axis=0)
            rays = clear(scene, origin, targets[g[w]].reshape(-1, 3)).reshape(len(w), -1)
            joint[w, m] = rays & victim[g[w]]
        del mesh, scene, triangles
    heading = angle(targets[g, None] - helper[:, :, None])
    t.update(heading=heading, joint=joint, weight=np.exp(-np.abs(rotate) / 50)[None, :])


def rawstate(t, old=False):
    g = t["g"]
    a = t["anchor"][g]
    tr = t["track"]
    x, mid, prev = (tr[:, j] for j in ([3, 1, 0] if old else [-1, -2, -3]))
    activity = t["old"] if old else t["now"]
    offset = eye(a) - eye(x)
    gap = norm(offset).clip(min=1)
    near = np.exp(-gap / 600)
    approach = (norm(eye(a) - eye(prev)) - gap) / 120
    turn = dist(x[:, 3], mid[:, 3])
    prior = dist(mid[:, 3], prev[:, 3])
    speed = norm(x[:, :3] - mid[:, :3]) / 60
    start = norm(mid[:, :3] - prev[:, :3]) / 60
    align = np.exp(-dist(x[:, 3], angle(offset)) / 32)
    parallel = np.cos(np.radians(x[:, 3] - a[:, 3]))
    ready = (x[:, 8] > 0) & (x[:, 9] == 0) & (x[:, 14] <= 0)
    own = np.c_[
        near,
        np.exp(-gap / 200),
        np.log1p(gap) / 8,
        np.abs(offset[:, 2]) / 256,
        approach,
        near * approach,
        speed,
        start,
        start - speed,
        (start > 0.45) & (speed < 0.25),
        align,
        near * align,
        parallel,
        parallel * near,
        np.minimum(1, turn / 45),
        np.minimum(1, prior / 45),
        x[:, 5] / 100,
        x[:, 6] / 100,
        x[:, 7] / 4000,
        x[:, 8] > 0,
        x[:, 9:13],
        np.minimum(x[:, 14], 1),
        ready,
        near * ready,
        activity,
        near * activity[:, 6],
    ]
    m = 0 if old else -1
    seen = t["joint"][:, m]
    error = dist(t["heading"][:, m], x[:, 3, None])
    precision = np.exp(-error / 18) * t["weight"]
    likely = np.max(precision * seen, 1)
    cover = np.c_[
        precision.max(1),
        seen.mean(1),
        (seen * precision).mean(1),
        likely,
        likely * near,
        likely * ready,
        likely * activity[:, 6],
        (seen & (error < 35)).mean(1),
        (seen[:, 5:] * precision[:, 5:]).max(1),
    ]
    return own, cover


def interaction(t, name, fixed=False):
    # Keep the final stance and angle fixed under every control.
    tr = t["track"]
    y = tr[:, [-3, -2, -1], 3]
    if name == "peer":
        turns = y[t["wrong"]]
    elif name == "past":
        turns = tr[:, [0, 1, 3], 3]
    elif name == "shift":
        turns = y[:, [1, 0, 2]]
    else:
        turns = y
    dyaw = turns - turns[:, -1, None]
    if name == "reverse":
        dyaw = -dyaw
    if name in ("move", "wall", "drift"):
        dyaw = np.zeros_like(dyaw)
    valid = t["joint"][:, 1:] if not fixed and name != "drift" else t["joint"][:, [-1]]
    bearings = t["heading"][:, 1:] if not fixed and name != "wall" else t["heading"][:, [-1]]
    diff = dist(bearings, (y[:, -1, None] + dyaw)[:, :, None])
    quality = np.exp(-diff / 18) * t["weight"][:, None]
    shared = quality * valid
    pre, mid, end = shared.transpose(1, 0, 2)
    start, late, final = quality.transpose(1, 0, 2)
    change = (end - pre).clip(min=0)
    added = (end - mid).clip(min=0)
    earlier = (mid - pre).clip(min=0)
    held = np.minimum(end, np.minimum(mid, pre))
    angle_only = dist(t["heading"][:, [-1]], (y[:, -1, None] + dyaw)[:, :, None])
    swing = end * (angle_only[:, 0] > 35)
    escape = (pre - end).clip(min=0)
    return np.c_[
        change.max(1),
        added.max(1),
        earlier.max(1),
        held.max(1),
        escape.max(1),
        np.minimum(earlier, added).max(1),
        swing.max(1),
        pre.max(1),
        mid.max(1),
        (final - start).max(1).clip(min=0),
        (final - late).max(1).clip(min=0),
        np.minimum(final, start).max(1),
        (end * (diff[:, 0] > 45)).max(1),
        ((diff[:, 0] > 45) & (diff[:, 2] < 25) & valid[:, -1]).mean(1),
    ]


def inputs(t):
    rays(t)
    own, base = rawstate(t)
    frame = np.c_[own, base]
    move = interaction(t, "move")
    z = dict(old=np.column_stack(rawstate(t, True)), body=own, end=frame, move=np.c_[frame, move])
    for name in ("wall", "drift"):
        z[name] = np.c_[frame, interaction(t, name)]
    for name in ["swing", "peer", "past", "reverse", "shift"]:
        z[name] = np.c_[frame, move, interaction(t, name)]
        if name != "shift":
            z["separate_" + name] = np.c_[frame, move, interaction(t, name, True)]
    z["turn"] = np.c_[frame, interaction(t, "swing", True)]
    z["separate"] = z.pop("separate_swing")
    return z


def forecasts(t, z):
    """Estimate event probabilities and allocate them across living teammates."""
    g = t["g"]
    n = t["size"]
    a = t["anchor"]
    begin = t["begin"]
    observed = t["targets"]
    y = np.column_stack([*observed.values(), t["win"]]).astype(float)
    ids = t["group"]
    folds = t["folds"]
    fit = n > 0
    block = np.c_[
        np.ones(len(n)),
        t["side"],
        n,
        t["other"],
        n == 1,
        t["other"] == 1,
        np.sign(n - t["other"]),
        n == t["other"],
        t["clock"] / 100,
        a[:, 5] / 100,
        a[:, 6] / 100,
        a[:, 7] / 4000,
        a[:, 9],
        a[:, 10],
        t["victim"],
    ]
    out = {}
    for key, x in z.items():
        assert np.isfinite(x).all()
        avg = np.add.reduceat(x, begin, axis=0) / n[:, None]
        mx = np.maximum.reduceat(x, begin, axis=0)
        team = np.c_[block, mx, avg[:, :35]]
        rate = ridge(team, y, fit, ids, folds, 70, True)
        train = observed["reply"][g]
        choice = ridge(x - avg[g], (t["chosen"] - 1 / n[g])[:, None], train, ids[g], folds, 45)
        for split, b in rate.items():
            est = b.clip(1e-7, 1)
            est[:, 1:-1] = np.minimum(est[:, 1:-1], est[:, :1])
            est[:, 2] = np.minimum(est[:, 2], np.minimum(est[:, 1], est[:, 4]))
            shares = (1 / n[g] + choice[split][:, 0]).clip(0.005, 1)
            shares /= np.add.reduceat(shares, begin)[g]
            roles = np.zeros((len(n), 5))
            roles[g, t["person"] % 5] = shares
            np.testing.assert_allclose(roles.sum(1), 1)
            out[split, key] = est, roles
        if key in ("end", "swing"):
            price(t, out, key, team)
    return out


def price(t, out, key, team):
    # Learn a conditional response surface with interactions. Only use
    # realized outcomes for training. Integrate over all branches at test.
    n = t["size"]
    context = np.c_[
        np.ones(len(n)),
        t["side"],
        n / 4,
        t["other"] / 4,
        n == 1,
        t["other"] == 1,
        n == t["other"],
        np.sign(n - t["other"]),
        t["clock"] / 100,
    ]
    ids = t["group"]
    branch = t["targets"]
    order = np.column_stack([branch[k] for k in ("reply", "trade", "safe")])

    def design(p):
        return np.c_[team, (context[:, None, :] * p[:, :, None]).reshape(len(n), -1)]

    y = t["win"][:, None].astype(float)
    x = design(order)
    count = ids.max() + 1
    reg = np.eye(x.shape[1]) * 70
    reg[0, 0] = 0
    xx = np.stack([x[ids == q].T @ x[ids == q] for q in range(count)])
    xy = np.stack([x[ids == q].T @ y[ids == q] for q in range(count)])
    for s, folds in t["folds"].items():
        est, roles = out[s, key]
        new = est.copy()
        xp = design(est[:, :3])
        for train, test in folds:
            beta = np.linalg.solve(xx[train].sum(0) + reg, xy[train].sum(0))
            take = test[ids]
            new[take, -1] = (xp[take] @ beta)[:, 0].clip(0, 1)
        out[s, key + "_price"] = new, roles


def named(t, p, task):
    est, role = p
    y = t["targets"][task]
    rate = est[:, list(t["targets"]).index(task)]
    who = t["answer"] % 5
    correct = role.argmax(1) == who
    q = rate[:, None] * role
    prob = np.where(y, q[np.arange(len(q)), who], 1 - rate)
    loss = (q * q).sum(1) + (1 - rate) ** 2 + 1 - 2 * prob
    return loss, correct & y, q.max(1), role.argmax(1) + 5 * t["side"]


def calls(t, p, task, model, out):
    l, hit, prob, who = named(t, p, task)
    for threshold in [0.20, 0.30, 0.40] if task == "reply" else [0.10, 0.20, 0.30]:
        ids = np.lexsort((-prob, t["tick"], t["r"]))
        ids = ids[prob[ids] >= threshold]
        ids = ids[np.unique(t["r"][ids], return_index=True)[1]]
        if not len(ids):
            continue
        ok = ids[hit[ids]]
        lead = t["lag"][ok]
        out.append(
            dict(
                age=t["age"],
                split="strict",
                task=task,
                model=model,
                sub="call",
                cut=threshold,
                n=len(ids),
                correct=len(ok),
                expected=prob[ids].sum(),
                wrong=((who != t["answer"]) & t["targets"][task])[ids].sum(),
                lead=np.median(lead) / 64 if len(lead) else np.nan,
                second=(lead >= 64).sum(),
                fresh=t["targets"]["fresh"][ok].sum(),
                safe=t["targets"]["safe"][ok].sum(),
            )
        )
    return l


def evidence(t, bank):
    _, hit, p, who = named(t, bank["strict", "swing"], "reply")
    _, _, old, _ = named(t, bank["strict", "end"], "reply")
    _, _, safe, _ = named(t, bank["strict", "swing"], "safe")
    for k, take in [
        ("safe", hit & t["targets"]["safe"] & t["targets"]["fresh"]),
        ("miss", ~hit),
        ("second", hit & t["targets"]["safe"] & (t["lag"] >= 64)),
    ]:
        idx = np.flatnonzero(take & (t["size"] > 1))
        if not len(idx):
            continue
        # Select one high-profile revision for illustration only.
        r = idx[np.argmax(p[idx] - old[idx] + 0.15 * p[idx])]
        h = np.where((t["g"] == r) & (t["person"] == who[r]))[0][0]
        yaw = t["track"][h, -3:, 3]
        e = dist(t["heading"][h, 1:], yaw[:, None])
        weight = t["joint"][h, 1:] * np.exp(-e / 18) * t["weight"]
        q = weight[2].argmax()
        print(
            t["age"],
            k,
            t["frame"].iloc[r]["demo"],
            t["frame"].iloc[r]["round"],
            t["r"][r],
            t["tick"][r],
            "attacker victim call",
            slot(t["k"][r]),
            slot(t["v"][r]),
            slot(who[r]),
            "end swing safe",
            np.round([old[r], p[r], safe[r]], 4),
            "earlier cue yaw",
            np.round(yaw),
            "error",
            np.round(e[:, q]),
            "wall",
            t["joint"][h, 1:, q].astype(int),
            "shot hit kill",
            [(t[key][r] + t["age"]) if t[key][r] < 800 else None for key in ("shot", "lag", "kill")] if hit[r] else [],
            "win",
            t["win"][r],
            flush=True,
        )


def movements(t, bank, out):
    """Probe-level residuals against the static forecast at the same clock."""
    g = t["g"]
    id = t["person"] % 5
    yaw = t["track"][:, [-3, -2, -1], 3]
    miss = dist(t["heading"][:, 1:], yaw[:, :, None])
    visible = t["joint"][:, 1:]
    weights = t["weight"] * np.exp(-miss[:, -1] / 18) * visible[:, -1]
    q = weights.argmax(1)
    rows = np.arange(len(g))
    recent = visible[rows, 1, q]
    seen = visible[rows, 0, q]
    aimed = weights.max(1) >= 0.40
    quiet = t["now"][:, 6] == 0
    fresh = aimed & ~seen & ~recent
    held = aimed & seen & recent
    for name, m in (("new", fresh), ("held", held), ("new_quiet", fresh & quiet), ("held_quiet", held & quiet)):
        for task in ("reply", "safe", "fresh", "win"):
            y = t["win"][g] if task == "win" else t["chosen"] & t["targets"][task][g]
            for model in ("end", "swing"):
                rates, roles = bank["strict", model]
                pred = rates[g, -1] if task == "win" else rates[g, list(t["targets"]).index(task)] * roles[g, id]
                out.append(
                    dict(
                        age=t["age"],
                        model=model,
                        task=task,
                        split="strict",
                        sub=name,
                        n=m.sum(),
                        events=y[m].sum(),
                        expected=pred[m].sum(),
                        observed=y[m].mean(),
                        residual=(y - pred)[m].mean(),
                        **stats(t["frame"].iloc[g[m]], (y - pred)[m]),
                    )
                )


def analyze(t, z, out):
    bank = forecasts(t, z)
    g = t["g"]
    count = t["size"]
    masks = dict(
        all=count > 0,
        choice=count >= 2,
        quiet=np.maximum.reduceat(t["now"][:, 6], t["begin"]) == 0,
        equal=count == t["other"],
        behind=count < t["other"],
    )

    def compare(task, key, ref, m, sub, s, y, loss0, loss1, a, b, exp):
        gain = (loss0 - loss1)[m]
        out.append(
            dict(
                age=t["age"],
                task=task,
                model=key,
                ref=ref,
                split=s,
                sub=sub,
                n=m.sum(),
                events=y[m].sum(),
                old=loss0[m].mean(),
                score=loss1[m].mean(),
                gain=gain.mean(),
                previous=a[m].sum(),
                correct=b[m].sum(),
                expected=exp[m].sum(),
                **stats(t["frame"].iloc[m], gain),
            )
        )

    for s in t["folds"]:
        rate, role = bank[s, "swing"]
        near = z["end"][:, 1] + 0.005
        close = np.zeros_like(role)
        close[g, t["person"] % 5] = near / np.add.reduceat(near, t["begin"])[g]
        bank[s, "close"] = rate, close
        bank[s, "assign"] = rate, bank[s, "end"][1]
        bank[s, "chance"] = bank[s, "end"][0], role
        for j, (task, y) in enumerate(t["targets"].items()):
            loss, hit, _, _ = named(t, bank[s, "swing"], task)
            controls = ["end", "old", "move"]
            if s == "strict" and task in ("reply", "safe", "fresh"):
                controls += ["body", "turn", "peer", "past", "reverse", "shift", "close", "assign", "chance"]
                if task != "fresh":
                    for name in ("end", "swing", "old"):
                        calls(t, bank[s, name], task, name, out)
            for ref in controls:
                prior, ok, _, _ = named(t, bank[s, ref], task)
                for name, mask in masks.items():
                    if name != "all" and (s != "strict" or task not in ("reply", "safe") or ref not in ("old", "end")):
                        continue
                    compare(task, "swing", ref, mask, name, s, y, prior, loss, ok, hit, rate[:, j])
            if task in ("reply", "safe", "fresh"):
                # Exploratory component checks retain all decision clocks.
                for key, refs in [
                    ("move", ["end", "wall", "drift"]),
                    ("turn", ["end"]),
                    ("separate", ["end", "move", "swing", "separate_peer", "separate_reverse", "separate_past"]),
                ]:
                    new, ok, _, _ = named(t, bank[s, key], task)
                    for ref in refs:
                        if s != "strict" and ref not in ("end", "move"):
                            continue
                        prior, ok0, _, _ = named(t, bank[s, ref], task)
                        compare(task, key, ref, count > 0, "audit", s, y, prior, new, ok0, ok, bank[s, key][0][:, j])
        for key, ref in (("swing", "end"), ("swing", "old"), ("swing_price", "swing"), ("end_price", "end")):
            y = t["win"]
            p, q = bank[s, key][0][:, -1], bank[s, ref][0][:, -1]
            compare(
                "win", key, ref, count > 0, "all", s, y, (q - y) ** 2, (p - y) ** 2, (q > 0.5) == y, (p > 0.5) == y, p
            )
    movements(t, bank, out)
    evidence(t, bank)


def main():
    data = dataset()
    out = []
    for age in (32, 64):
        t = build(data, age)
        z = inputs(t)
        analyze(t, z, out)
    df = pd.DataFrame(out)
    df.to_csv(OUT / "epidotecue.csv", index=False, float_format="%.10g")
    print(
        df[
            (df.split == "strict")
            & (df["sub"] == "all")
            & (df.ref.isin(["end", "old", "move"]))
            & (df.task.isin(["reply", "safe", "win"]))
        ][["age", "task", "model", "ref", "old", "score", "gain", "series_low", "series_high", "previous", "correct"]]
        .round(6)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
