"""Andradite. Name opponents before a high-explosive grenade lands.

Development spectator only. Start at Monazite quiet preplant pauses
(no gunshot or opposing HP for 64 ticks and at least two players alive
per side). One observation per in-flight HE from Flight, including dead
owners. Require at least 32 ticks remaining on its nominal 104-tick fuse
based on the observed contiguous projectile track. No future survival,
hit or round length filter. Do not read future landing coordinates.

Primary fixed before scoring. Which exact subset of the five opposing
slots loses HP to that owner by HE as the first action at +32..128?
Require no earlier global gunshot or opposing HP. Simultaneous hits
count together, even with a coincident shot. Earlier and unrelated
actions, no damage and short-round misses count as the empty set.
Compare strict summed 32-state Brier for Flow vs Body. Both know fuse,
velocity of grenade, a simulated bounce, wall cover to five body probes,
player speed and present pose. Flow adds continued horizontal player
motion and projected body cover. The victim may have started moving
before a throw. No claim of noticing a projectile, intent or avoidance.

Landing estimate from Flightpath's point collisions with elasticity
.45 and nominal gravity. Flow takes the last eight ticks of observed
motion through at most 0.5 seconds, stopping the whole shift if blocked
at the torso. Reverse negates it. Pre uses a velocity interval ending
at or before projectile birth. Peer uses another live opponent's
velocity. Drift pools a fan of earlier and later arrivals at constant
heading and a pair of displaced headings. Ignore player collisions,
floor and changes of stance. Nearby replaces simulated landing with
the projectile at the read. Air instead uses the no-collision endpoint.

Estimate probability of no earlier global action and conditional risk
to each player using training labels only. For the quiet gate, stop at
the earlier of nominal detonation or the owner's first HE damage tick.
Require the full lead interval in every case. Neither that outcome
nor the target identity enters predictions. Mix the conditional product
law with all-empty if early action is predicted. Separate keeps every
marginal, discards this shared early-action risk. All clocks count even
if a different event actually happened first. Strict excludes event,
teams and map. Teams lets maps overlap. Maps excludes map only. Paired
series intervals hold forecasts fixed, refits overlap. Positive gains
reduce Brier. Secondary hypotheses are exploratory.

"""

from pathlib import Path

import numpy as np
import pandas as pd
from dioptasecue16 import strata
from garnetcue16 import stats
from history16 import OUT
from irokocue16 import logistic
from monazitecue16 import load
from onyxcue16 import alerts
from peonycue16 import slot
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured


def sample():
    u, f = load()
    ids = u["absolute"][::2]
    flight = np.load(OUT / "flight-local.npy", mmap_mode="r")[ids]
    a, i = np.where((flight[:, :, 0] > 0) & (flight[:, :, 0] <= 73))
    q = np.arange(len(a))
    row = 2 * a + i // 5
    r = ids[a]
    left = (105 - flight[a, i, 0]).astype(int)
    assert ((left >= 32) & (left <= 104)).all()
    e = 5 * (1 - i[:, None] // 5) + np.arange(5)
    mask = u["live"][row[:, None], e]
    lab = np.load(OUT / "blastlabels-local.npy", mmap_mode="r")[r[:, None], i[:, None], e]
    hp, kill, lag = lab.transpose(2, 0, 1)
    assert not (hp[~mask] > 0).any()
    lead = u["lead"][row]
    first = np.where(lag > 0, lag, 999).min(1)
    assert (lead <= first).all()
    calm = (lead >= np.minimum(left, first)) & (lead >= 32)
    true = (lag >= 32) & (lag == lead[:, None])
    assert not true[~calm].any()
    print("timing", len(a), np.unique((lag - left[:, None])[lag > 0], return_counts=True), flush=True)
    print("events", np.bincount((lag > 0).sum(1)), np.bincount(true.sum(1)), flush=True)
    with np.load(OUT / "flightpath-local.npz") as z:
        trajectory = z["position"][r, i]
    b = np.load(OUT / "blastbody-local.npz")
    # Reindex cache explicitly by owner/target.
    board = np.full((len(flight), 10, 10), -1)
    sl = np.searchsorted(ids, b["r"])
    use = ids[sl.clip(max=len(ids) - 1)] == b["r"]
    board[sl[use], b["i"][use], b["j"][use]] = np.flatnonzero(use)
    match = board[a[:, None], i[:, None], e]
    assert ((match >= 0) == mask).all()
    body = {key: b[key][match] * mask[:, :, None] for key in ("still", "move", "reverse", "soft")}
    x = u["snap"][row]
    pos = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r]
    for j in range(1, 17):
        missing = (pos[:, j, :, 5] <= 0) & u["live"][row]
        pos[:, j][missing] = pos[:, j - 1][missing]
    y = dict(
        r=u["r"][row],
        tick=u["tick"][row],
        row=row,
        a=a,
        q=q,
        i=i,
        e=e,
        mask=mask,
        flight=flight[a, i],
        left=left,
        true=true,
        calm=calm,
        lead=lead,
        hp=hp,
        kill=kill,
        lag=lag,
        body=body,
        x=x,
        pose=pos,
        xyz=trajectory,
        frame=u["frame"].iloc[row].reset_index(drop=True),
        folds=u["folds"],
        group=u["group"][row],
        win=u["win"][row],
    )
    return y, u, f


def probes(z):
    # Additional prefix-only probe controls use the same body geometry
    # and map as Blastbody. One center per victim and per variant.
    q, e, pos, mask = [z[k] for k in ("q", "e", "pose", "mask")]
    start = z["x"][q[:, None], e, :3].copy()
    duck = z["x"][q[:, None], e, 11].clip(0, 1)
    start[:, :, 2] += 36 - 10 * duck
    t = np.full_like(q, 16)
    old = 16 - (104 - z["left"] + 7) // 8

    def motion(b):
        prev = pos[q[:, None], b[:, None] - 1, e]
        end = pos[q[:, None], b[:, None], e]
        speed = (end[:, :, :2] - prev[:, :, :2]) * 8
        speed[(end[:, :, 5] <= 0) | (prev[:, :, 5] <= 0)] = 0
        speed *= np.minimum(1, 250 / np.linalg.norm(speed, axis=2).clip(min=1))[:, :, None]
        return speed

    curr = motion(t)
    before = motion(old)
    g = np.arange(5)
    eligible = (g[:, None] != g[None, :]) & mask[:, None, :]
    peer = np.where(eligible, (g[None, :] - g[:, None]) % 5, 10).argmin(2)
    assert np.all(mask[q[:, None], peer])
    substituted = curr[q[:, None], peer]
    left = z["left"][:, None, None] / 64

    def rotate(angle):
        b = np.deg2rad(angle)
        return curr * np.cos(b) + np.stack([-curr[:, :, 1], curr[:, :, 0]], 2) * np.sin(b)

    moves = dict(
        pre=before * 0.5,
        peer=substituted * 0.5,
        short=curr * 0.25,
        long=curr * left.clip(max=0.875),
        positive=rotate(35) * 0.5,
        negative=rotate(-35) * 0.5,
    )
    result = {k: np.zeros_like(z["body"]["move"]) for k in moves}
    result["check"] = np.zeros_like(z["body"]["move"])
    moves["check"] = curr * 0.5
    smoke = clouds(z["frame"])
    clear_now = np.zeros_like(mask)
    for name, ix in z["frame"].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, b = np.where(mask[ix])
        a = ix[a]
        blast = z["xyz"][a, 2]
        initial = start[a, b]
        eye = initial.copy()
        eye[:, 2] += 28 - 8 * duck[a, b]
        obj = z["xyz"][a, 0]
        clear_now[a, b] = clear(scene, eye, obj) & ~obscured(smoke, a, eye, obj)
        crouch = duck[a, b]
        for label, step in moves.items():
            target = initial.copy()
            target[:, :2] += step[a, b]
            ok = clear(scene, initial, target)
            target[~ok] = initial[~ok]
            diff = target - blast
            normal = diff[:, [1, 0]] * [1, -1]
            normal *= 13 / np.linalg.norm(normal, axis=1).clip(min=1)[:, None]
            values = []
            for h, w in [(0, 0), (-26, 0), (26, 0), (7, 1), (7, -1)]:
                point = target.copy()
                point[:, 2] += h * (1 - 0.3 * crouch)
                point[:, :2] += w * normal
                values.append(clear(scene, blast, point))
            result[label][a, b] = np.c_[np.linalg.norm(diff, axis=1), values[0], np.mean(values, axis=0)]
        del mesh, scene, tri
    np.testing.assert_allclose(result.pop("check"), z["body"]["move"], atol=0.001)
    z["body"].update(result)
    z.update(clear_now=clear_now, bones=start, speed=np.linalg.norm(curr, axis=2), curr=curr, before=before, peer=peer)


def features(z, u, f):
    a, q, e, i, left, mask = [z[k] for k in ("a", "q", "e", "i", "left", "mask")]
    life = left / 104
    live = u["live"][z["row"]]
    state = f["state"][a, :25]
    path = f["x"][a]
    currently = z["body"]["still"]
    near = np.exp(-currently[:, :, 0] / 250) * mask
    active = np.load(OUT / "flight-local.npy", mmap_mode="r")[u["absolute"][z["row"]], :, 0] > 0
    # Competition before landing includes threatened firefights and
    # other projectiles already in flight. All inputs stop at the read.
    chance = np.maximum(state[:, :, 2], state[:, :, 3])
    gate = np.c_[
        life,
        z["frame"].seconds.to_numpy() / 100,
        live.sum(1),
        active.sum(1),
        near.max(1),
        (near * currently[:, :, 2]).max(1),
        (state[:, :, 0] * chance).max(1),
        state[:, :, 9:11].max((1, 2)),
        path[:, :, 2].max(1),
        path[:, :, 4].max(1),
        path[:, :, 5].max(1),
        np.log1p(25 * path[:, :, 4].max(1)),
        path[:, :, 4].max(1) * life,
    ]
    x = z["x"][q[:, None], e]

    def spread(*cols):
        return np.stack(np.broadcast_arrays(*cols), 2)

    clip = (z["speed"] / 250).clip(max=1.2)
    motion = z["flight"][:, 4:]
    speed = np.linalg.norm(motion, axis=1)
    base = spread(
        life[:, None],
        (left == 104)[:, None],
        (i < 5)[:, None],
        speed[:, None] / 1000,
        x[:, :, 5] / 100,
        x[:, :, 6] / 100,
        x[:, :, 11],
        clip,
    )

    def radial(distance):
        return spread(np.minimum(distance, 800) / 400, np.exp(-distance / 220), (distance < 350), (distance < 225))

    def body_key(b):
        distance = b[:, :, 0]
        share = b[:, :, 2]
        return np.concatenate(
            [
                radial(distance),
                spread(
                    share,
                    b[:, :, 1],
                    share * np.exp(-distance / 350),
                    (distance < 350) * share,
                    share * (distance < 225),
                ),
            ],
            axis=2,
        )

    def join(*cols):
        return np.concatenate(cols, axis=2)

    def center(channel):
        return radial(np.linalg.norm(z["bones"] - z["xyz"][:, channel, None], axis=2))

    now = center(0)
    stable = body_key(currently)
    common = join(base, now)
    fixed = join(common, stable)
    variants = dict(nearby=common, air=join(common, center(1)), landing=join(common, center(2)), body=fixed)
    direct = z["body"]

    def update(key):
        slide = direct[key]
        gap = (currently[:, :, 0] - slide[:, :, 0]) / 125
        return join(body_key(slide), spread(gap, gap * near, gap * currently[:, :, 2], gap * life[:, None]))

    for name, key in [("flow", "move"), ("reverse", "reverse"), ("pre", "pre"), ("peer", "peer"), ("soft", "soft")]:
        variants[name] = join(fixed, update(key))
    variants["drift"] = join(
        fixed, np.mean([update(key) for key in ["short", "long", "move", "positive", "negative"]], axis=0)
    )
    # Rough screen opportunity plus a personal course correction after
    # launch. No reconstructed flashes, sounds or on-screen pixels.
    offset = z["xyz"][:, None, 0] - z["bones"]
    bearing = np.rad2deg(np.arctan2(offset[:, :, 1], offset[:, :, 0]))
    current = np.cos(np.deg2rad(bearing - x[:, :, 3]))
    pos = z["pose"]
    old = np.cos(np.deg2rad(bearing - pos[q[:, None], -3, e, 3]))
    distance = np.linalg.norm(offset, axis=2)
    seen = np.exp(-distance / 450)
    escape = (
        ((z["bones"][:, :, :2] - z["xyz"][:, None, 2, :2]) * z["curr"]).sum(2) / currently[:, :, 0].clip(min=1) / 250
    )
    visible = (
        z["clear_now"] & (current >= np.cos(np.deg2rad(53))) & ~(f["state"][a[:, None], 5 * e + i[:, None] % 5, 24] > 0)
    )

    def response(aim, d):
        return spread(
            aim,
            aim * seen,
            (current - old) * seen,
            escape,
            escape * seen,
            visible,
            d,
            d * seen,
            d * aim,
            d * aim * seen,
            visible * d,
            visible * escape,
        )

    changed = ((z["curr"] - z["before"]) * (z["bones"][:, :, :2] - z["xyz"][:, None, 2, :2])).sum(2)
    changed = changed / currently[:, :, 0].clip(min=1) / 250
    rotated = changed[q[:, None], z["peer"]]
    variants["reaction"] = join(variants["flow"], response(current, changed))
    variants["misplace"] = join(variants["flow"], response(current, rotated))
    z.update(visible=visible, away=escape, changed=changed, seen=current, distance=distance)
    return gate, variants


STATES = (np.arange(32)[:, None] >> np.arange(5)) & 1
SIZE = STATES.sum(1)


def prepare(z, u, f):
    q, row, a, e, i = [z[k] for k in ("q", "row", "a", "e", "i")]
    buddies = 5 * (i[:, None] // 5) + np.arange(5)
    live = u["live"][row[:, None], buddies] & (buddies != i[:, None])
    edge = buddies[:, :, None] * 5 + e[:, None, :] % 5
    rev = e[:, None, :] * 5 + buddies[:, :, None] % 5
    pair = np.minimum(buddies[:, :, None], e[:, None, :]) * 5 + np.maximum(buddies[:, :, None], e[:, None, :]) - 5
    t = u["damage"][row[:, None, None], edge]
    hit = u["damage"][row[:, None, None], rev]
    opp = u["damage"][row[:, None], 5 * i[:, None] + e % 5]
    owner_in = u["damage"][row[:, None], 5 * e + i[:, None] % 5]
    help_time = np.where(live[:, :, None], t, 193).min(1)
    return_time = np.minimum(hit.min(1), owner_in)
    target = z["true"]
    after = target & (help_time > z["lag"]) & (help_time <= z["lag"] + 64)
    before = after & (help_time < return_time) & (help_time < opp)
    # Extend the follow-up horizon to 3s using the event tape and
    # verify the first three seconds of each link independently.
    raw = np.load(OUT / "popfire-local.npz")["events"]
    _, _, shooter, victim, gun, kind, hp = raw.T
    raw = raw[(kind == 0) & (gun == 1) & (hp > 0) & (shooter >= 0) & (victim >= 0) & (shooter // 5 != victim // 5)]
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    idx = np.repeat(q, hi - lo)
    pos = np.arange(len(idx)) + (hi - (hi - lo).cumsum())[idx]
    lag = raw[pos, 1] - z["tick"][idx]
    keep = (lag > 0) & (lag <= 320)
    times = np.full((len(q), 10, 10), 999)
    np.minimum.at(times, (idx[keep], raw[pos[keep], 2], raw[pos[keep], 3]), lag[keep])
    full = times[q[:, None, None], buddies[:, :, None], e[:, None, :]]
    np.testing.assert_array_equal(np.minimum(full, 193), t)
    later = np.where(live[:, :, None], full, 999).min(1)
    assist = target & (later > z["lag"]) & (later <= z["lag"] + 192)
    death = u["death"][row[:, None], e]
    phase = z["calm"]
    s = f["state"][a[:, None, None], edge]
    p = f["x"][a[:, None, None], pair]

    def best(v):
        return (v * live[:, :, None]).max(1)

    geometry = np.stack(
        [
            best(s[:, :, :, 0]),
            best(s[:, :, :, 2]),
            best(s[:, :, :, 3]),
            best(s[:, :, :, 9]),
            best(p[:, :, :, 2]),
            best(p[:, :, :, 4]),
            best(s[:, :, :, 2] * p[:, :, :, 2]),
            best(p[:, :, :, 2] * s[:, :, :, 16]),
            best(s[:, :, :, 0] * s[:, :, :, 2]),
        ],
        axis=2,
    )
    hp = z["hp"]
    # Follow-up and loss labels are never used for cohort selection.
    z.update(
        after=after,
        before_hit=before,
        assist=assist,
        later=later,
        fatal=target & (death <= 320),
        heavy=target & (hp >= 25),
        death=death,
        help_time=help_time,
        return_time=return_time,
    )
    assert not (target & ~phase[:, None]).any()
    print(
        "follow", target.sum(), after.sum(), assist.sum(), before.sum(), z["fatal"].sum(), z["heavy"].sum(), flush=True
    )
    return geometry


def estimate(x, y, fit, test, penalty=12):
    a = np.array(x[fit], float)
    b = np.array(x[test], float)
    mid = a.mean(0)
    scale = a.std(0).clip(min=0.02)
    a = np.c_[np.ones(len(a)), np.clip((a - mid) / scale, -5, 5)]
    b = np.c_[np.ones(len(b)), np.clip((b - mid) / scale, -5, 5)]
    if y[fit].sum() < 2:
        return np.full(len(b), (y[fit].sum() + 0.5) / (1 + fit.sum()))
    return expit(b @ logistic(a, y[fit], penalty=penalty))


def law(p, g):
    hit = np.where(STATES[None, :, :] == 1, p[:, None, :], 1 - p[:, None, :])
    active = hit.prod(2) * g[:, None]
    active[:, 0] += 1 - g
    assert np.allclose(active.sum(1), 1)
    return active


def fit(z, gate, forms, geometry):
    # Fit pooled opponent models on the at-risk training clocks only.
    # No actual gate, hit, or team action is available on held clocks.
    mask = z["mask"]
    calm = z["calm"]
    y = z["true"]
    q, e = np.where(mask)
    flat = {k: np.ascontiguousarray(v[q, e], dtype=float) for k, v in forms.items()}
    h = z["x"]
    use = z["e"][q, e]
    common = np.c_[
        h[q, use, 5:8] / [100, 100, 5000],
        z["left"][q] / 104,
        z["body"]["move"][q, e, 0].clip(max=500) / 500,
        z["body"]["move"][q, e, 2],
        z["speed"][q, e] / 250,
    ]
    support = dict(
        basic=common, pressure=np.c_[common, geometry[q, e]], peer=np.c_[common, geometry[q, z["peer"][q, e]]]
    )
    bank = {}
    for split, plans in z["folds"].items():
        methods = list(flat) if split == "strict" else ["body", "flow", "peer", "pre", "reverse", "drift"]
        hold = np.zeros(len(calm))
        forecasts = {name: np.zeros_like(mask, dtype=float) for name in methods}
        extras = {k: {m: np.zeros_like(mask, dtype=float) for m in support} for k in ("assist", "fatal", "heavy")}
        for train, test in plans:
            tr, te = train[z["group"]], test[z["group"]]
            if not te.any():
                continue
            hold[te] = estimate(gate, calm, tr, te)
            at = te[q]
            cond = (tr & calm)[q]
            for key in methods:
                forecasts[key][q[at], e[at]] = estimate(flat[key], y[q, e], cond, at)
            positive = tr[q] & y[q, e]
            for task, candidates in extras.items():
                for model, inputs in support.items():
                    candidates[model][q[at], e[at]] = estimate(inputs, z[task][q, e], positive, at, 18)
        assert ((hold > 0) & (hold < 1)).all()
        laws = {name: law(v, hold) for name, v in forecasts.items()}
        base = forecasts["flow"] * hold[:, None]
        laws["separate"] = law(base, np.ones_like(hold))
        laws["ignore"] = law(forecasts["flow"], np.ones_like(hold))
        # Positive dependence sensitivity. Given a quiet prefix, share
        # the same uniform draw across rivals with probability one fifth.
        # Each individual probability remains fixed.
        marginal = forecasts["flow"]
        lower = np.where(STATES[None, :, :] == 0, marginal[:, None, :], 0).max(2)
        upper = np.where(STATES[None, :, :] == 1, marginal[:, None, :], 1).min(2)
        together = (upper - lower).clip(min=0) * hold[:, None]
        together[:, 0] += 1 - hold
        assert np.allclose(together @ STATES, base) and np.allclose(together.sum(1), 1)
        laws["linked"] = 0.8 * laws["flow"] + 0.2 * together
        assert np.allclose(base, laws["flow"] @ STATES)
        assert np.allclose(base, laws["separate"] @ STATES)
        for store in extras.values():
            for key, v in store.items():
                store[key] = v * base
        bank[split] = dict(laws=laws, extras=extras, gate=hold)
        print("fitted", split, flush=True)
    return bank


def tables(z, bank, strict_lead=False):
    group = z["frame"]
    labels = z["true"] & ((z["lead"] >= 64)[:, None] if strict_lead else True)
    truth_id = labels @ (1 << np.arange(5))
    y = labels.sum(1)
    onehot = np.eye(len(STATES))[truth_id]
    rows = []
    pairs = [
        ("flow", "body"),
        ("flow", "reverse"),
        ("flow", "peer"),
        ("flow", "pre"),
        ("drift", "body"),
        ("drift", "flow"),
        ("flow", "separate"),
        ("flow", "ignore"),
        ("body", "landing"),
        ("landing", "air"),
        ("air", "nearby"),
        ("flow", "soft"),
        ("reaction", "flow"),
        ("reaction", "misplace"),
        ("linked", "flow"),
    ]
    slices = dict(
        all=y >= 0,
        long=z["left"] >= 64,
        short=z["left"] < 64,
        hidden=~z["visible"].any(1),
        moving=((z["speed"] > 100) & (z["body"]["still"][:, :, 0] < 500) & z["mask"]).any(1),
    )
    if strict_lead:
        slices = dict(second=z["left"] >= 64)
    for split, result in bank.items():
        laws = result["laws"]
        truth = dict(set=onehot, any=y > 0, multi=y > 1, count=np.eye(6)[y], mean=y, individual=labels.astype(float))
        preds = {
            k: dict(
                set=p,
                any=1 - p[:, 0],
                multi=p[:, SIZE >= 2].sum(1),
                count=p @ np.eye(6)[SIZE],
                mean=p @ SIZE,
                individual=p @ STATES,
            )
            for k, p in laws.items()
        }
        for task, actual in truth.items():
            errs = {k: np.square(pred[task] - actual).reshape(len(y), -1).sum(1) for k, pred in preds.items()}
            for name, m in slices.items():
                if name not in ("all", "long", "second") and (split != "strict" or task != "set"):
                    continue
                for left, right in pairs:
                    if right not in preds or left not in preds:
                        continue
                    if name != "all" and (left, right) not in pairs[:7]:
                        continue
                    if task == "individual" and right == "separate":
                        continue
                    diff = errs[right][m] - errs[left][m]
                    pred = preds[left][task][m]
                    if task in ("count", "set"):
                        rate = (y[m] > 0).mean()
                        avg = 1 - pred[:, 0].mean()
                    else:
                        rate = actual[m].sum() / m.sum()
                        avg = pred.sum() / m.sum()
                    rows.append(
                        dict(
                            split=split,
                            test=task,
                            subset=name,
                            model=left,
                            ref=right,
                            n=m.sum(),
                            events=actual[m].sum() if task not in ("count", "set") else (y[m] > 0).sum(),
                            rate=rate,
                            expected=avg,
                            err=errs[left][m].mean(),
                            prev=errs[right][m].mean(),
                            gain=diff.mean(),
                            **stats(group[m], diff),
                        )
                    )
        if strict_lead:
            continue
        # Extra forecasts answer whether damage from a *different*
        # teammate follows within three seconds of the HE.
        for task, candidates in result["extras"].items():
            errors = {k: np.square(v - z[task]).sum(1) for k, v in candidates.items()}
            for right in ["basic", "peer"]:
                diff = errors[right] - errors["pressure"]
                rows.append(
                    dict(
                        split=split,
                        test=task,
                        subset="all",
                        model="pressure",
                        ref=right,
                        n=len(y),
                        events=z[task].sum(),
                        rate=z[task].sum() / len(y),
                        expected=candidates["pressure"].sum() / len(y),
                        err=errors["pressure"].mean(),
                        prev=errors[right].mean(),
                        gain=diff.mean(),
                        **stats(group, diff),
                    )
                )
    return rows


def contrast(z, strict):
    # Compare running away from the predicted landing with running
    # toward it, balancing initial range, walls, timing and pace.
    q, g = np.where(z["mask"])
    wall = z["body"]["still"][q, g, 2]
    dist = z["body"]["still"][q, g, 0]
    pace = z["speed"][q, g]
    dx = z["away"][q, g]
    ready = (z["left"][q] <= 88) & (dist < 500) & (pace > 45)
    visible = z["visible"][q, g]
    positive = dx > 0.16
    toward = dx < -0.16
    change = z["changed"][q, g]
    older = dx - change
    away_new = change > 0.20
    toward_new = change < -0.20
    watch = np.c_[dist // 75, wall > 0.4, z["left"][q] // 24, pace > 150]
    tight = np.c_[watch, np.digitize(older, [-0.16, 0.16])]
    y = z["true"][q, g]
    rates = dict(
        hit=y,
        damage=(z["lag"][q, g] > 0),
        heavy=z["heavy"][q, g],
        loss=z["fatal"][q, g],
        revised=y - (strict["flow"] @ STATES)[q, g],
        frozen=y - (strict["body"] @ STATES)[q, g],
    )
    rows = []
    d = dict(frame=z["frame"].iloc[q].reset_index(drop=True))
    for tag, take, other, mat in [
        ("run", positive, toward, watch),
        ("prior", positive, toward, tight),
        ("bend", away_new, toward_new, tight),
        ("screen", away_new, toward_new, watch),
    ]:
        keep = ready & (take | other)
        if tag == "screen":
            keep &= visible
        ix = np.flatnonzero(keep)
        if len(ix) < 20:
            continue
        for rec in strata(d, ix, mat[ix], rates, [(tag, take)]):
            rec["ref"] = "toward"
            rows.append(rec)
    return rows


def detail(z, t, p, nom, tag):
    frame = z["frame"].iloc[t]
    watched = z["true"][t] | nom[t]
    print(
        tag,
        frame.demo,
        frame["round"],
        frame.seconds,
        "r",
        z["r"][t],
        "tick",
        z["tick"][t],
        "owner",
        slot(z["i"][t]),
        "fuse",
        z["left"][t],
        "lead",
        z["lead"][t],
        "prob",
        round(p[t], 4),
        "call",
        [slot(i) for i in z["e"][t, nom[t]]],
        "actual",
        [slot(i) for i in z["e"][t, z["true"][t]]],
        "watched",
        [slot(i) for i in z["e"][t, watched]],
        "dist",
        np.rint(z["body"]["still"][t, watched, 0]).astype(int).tolist(),
        "moving",
        np.rint(z["body"]["move"][t, watched, 0]).astype(int).tolist(),
        "speed",
        np.rint(z["away"][t, watched] * 250).astype(int).tolist(),
        "hp",
        z["hp"][t, watched].tolist(),
        "lag",
        z["lag"][t, watched].tolist(),
        "follow",
        z["later"][t, watched].tolist(),
        "death",
        z["death"][t, watched].tolist(),
        "won",
        z["win"][t],
        flush=True,
    )


def calls(z, d):
    rows = []
    labels = z["true"]
    q = z["q"]
    for name in ("flow", "body", "drift", "separate", "reverse"):
        p = d[name]
        point = p @ STATES
        exact = p[:, 1:].argmax(1) + 1
        best = np.argmax(point, 1)
        focus = np.arange(5) == best[:, None]
        entire = STATES[exact].astype(bool)
        for subset, keep, lead in [("alert", q >= 0, 32), ("early", z["left"] >= 64, 64)]:
            y = labels & (z["lead"] >= lead)[:, None]
            count = y.sum(1)
            tasks = [
                ("exact", p[q, exact], (entire == y).all(1), entire),
                ("name", point.max(1), y[q, best], focus),
                ("multi", p[:, SIZE >= 2].sum(1), count >= 2, entire),
                ("any", 1 - p[:, 0], count > 0, entire),
            ]
            for test, score, hit, nom in tasks:
                if name in ("separate", "reverse") and test not in ("exact", "multi"):
                    continue
                top = np.zeros(z["r"].max() + 1)
                np.maximum.at(top, z["r"][keep], score[keep])
                budget = 50 if test == "multi" else 100
                threshold = np.partition(top, -budget)[-budget]
                # Pooled bins report calibration before selecting calls.
                if name in ("flow", "body") and subset == "alert":
                    for low in [0, 0.1, 0.25, 0.5, 0.7, 0.85]:
                        upper = {0: 0.1, 0.1: 0.25, 0.25: 0.5, 0.5: 0.7, 0.7: 0.85, 0.85: 1.1}[low]
                        ix = (score >= low) & (score < upper)
                        if not ix.any():
                            continue
                        gap = hit[ix] - score[ix]
                        rows.append(
                            dict(
                                split="strict",
                                model=name,
                                test=test,
                                subset="bin",
                                level=low,
                                n=ix.sum(),
                                events=hit[ix].sum(),
                                rate=hit[ix].mean(),
                                expected=score[ix].mean(),
                                gain=gap.mean(),
                                **stats(z["frame"][ix], gap),
                            )
                        )
                for level in [0.25, 0.5, 0.7, 0.85, threshold]:
                    ix = alerts(z, 0, keep & (score >= level), score)
                    if len(ix) < 5:
                        continue
                    good = ix[hit[ix]]
                    key = subset + (str(budget) if threshold == level else "")
                    row = dict(
                        split="strict",
                        model=name,
                        test=test,
                        subset=key,
                        level=level,
                        n=len(ix),
                        events=len(good),
                        rate=len(good) / len(ix),
                        expected=score[ix].mean(),
                        anyhit=(count[ix] > 0).sum(),
                        both=(count[ix] >= 2).sum(),
                        quick=(z["lead"][ix] < lead).sum(),
                        competing=(~z["calm"][ix]).sum(),
                        help=z["assist"][good].any(1).sum(),
                        heavy=z["heavy"][good].any(1).sum(),
                    )
                    if len(good):
                        row.update(lead=np.median(z["lead"][good]) / 64)
                    if level == threshold and name == "flow":
                        resid = hit[ix] - score[ix]
                        row.update(gain=resid.mean(), **stats(z["frame"].iloc[ix], resid))
                    rows.append(row)
                    if name == "flow" and level == threshold and subset == "early" and test == "exact":
                        delta = score - d["body"][q, exact]
                        order = ix[np.argsort(-delta[ix])]
                        for tag, mask in [
                            ("correct", hit),
                            ("both", hit & (count >= 2)),
                            ("helper", hit & z["assist"].any(1)),
                            ("different", ~hit & (count > 0)),
                            ("miss", ~hit & (count == 0)),
                        ]:
                            for i in order[mask[order]][:1]:
                                detail(z, i, score, nom, tag)
                    if name == "flow" and level == threshold and subset == "early" and test == "multi":
                        same = hit & (entire == y).all(1)
                        order = ix[np.argsort(-score[ix])]
                        for i in order[same[order]][:1]:
                            detail(z, i, score, nom, "multiple")
    return rows


def main():
    z, u, f = sample()
    probes(z)
    gate, forms = features(z, u, f)
    support = prepare(z, u, f)
    del u, f
    bank = fit(z, gate, forms, support)
    rows = tables(z, bank) + tables(z, bank, True)
    rows.extend(contrast(z, bank["strict"]["laws"]))
    rows.extend(calls(z, bank["strict"]["laws"]))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "andraditecue.csv", index=False, float_format="%.10f")
    print(
        table.loc[
            (table.test == "set")
            & (table.subset.isin(["all", "second"]))
            & (table.model == "flow")
            & (table.ref == "body"),
            ["split", "subset", "n", "events", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
