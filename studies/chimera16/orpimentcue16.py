"""Orpiment. Why does a crosshair on a blocked opponent predict danger?

Development only. At +16 ticks from a fresh nonlethal preplant gun hit,
use the 7,201 Hemimorphite clocks where both duelists live. For each
other live player estimate receiving opposing firearm damage in the next
112 ticks. Short rounds end observation. Also forecast all-cause death,
traded gun death and team win. Traded requires a distinct ally to kill
the original gun killer with a gun within 96 ticks, no later than the
endpoint, and remain alive through the trade tick. First clocks include
all eligible players on the first reading with such players per round.

Primary strict Brier contrast compares adding alignment on hidden
links to observed alignment plus matching geometric opportunities.
Each direction is tested separately. An open link is an unflashed
observer's ray to head or torso, without a smoke proxy. No field of
view test. The other links are classified in order by positive flash
report on a clear physical, unsmoked line, active estimated smoke on
a clear physical line, lateral shoulder exposure, any open head or torso
line at injury or +8, corner, and residual wall. Corner requires opening
a static central line by shifting either player 64 units laterally
or extending both players' recent displacement 16 ticks, including
the opposite direction. Check paths at head and torso. These probes
do not establish legal movement. Earlier, projected and lateral views
are approximate. Static geometry, reported flash duration and smoke
ellipsoids cannot establish visibility or perception. Locations of
unseen rivals are spectator information and must stay out of player advice.

Base includes opportunities by channel, positions relative to the
opposition, movement, resources, firing and recent gun HP activity.
Full adds alignment to blocked rivals. In retains incoming alignment
and its interaction with return alignment. Self adds the player's own
blocked alignment alone. Wrong cycles headings within teams, earlier
uses the heading at injury and twist adds 25 degrees for the blocked
channels. The mechanics, bore, light, opened and reversed follow-ups
measure recent fire, straight-line crosshair miss, recently changed
flash readings and a velocity projection in both directions.

Descriptive rows are per directed opponent link, close within six
degrees, adjacent over six through 20, remote beyond 20. Opening means
an open line at one of +16, +32 or +48 ticks from the decision. No
sample counts hits with none of those three snapshots open. A line
need not precede a hit. Matched compares close with adjacent, balancing
map, distance bin, each player's movement bin, attacker in the original
duel and projected opening. Series intervals hold cell weights fixed.

No_open excludes any open opponent line into the player. Quiet also
excludes recent personal gunfire and opposing damage taken or dealt
over half a second. In descriptive and matched rows, quiet instead
requires both endpoints silent and no such damage by or to the target.
Alerts choose the highest qualifying forecast at the earliest qualifying
clock per round, ties by player slot. Wall alerts limit quiet to a
highest weighted threat in the corner or residual wall channel.
Named counts that threat contributing to the first injury tick.
Lead is to the event among hits, early indicates at least a second.

Other contrasts exploratory. Ridge linear probability refits use
training means and scales, clipping predictions to [0,1]. Strict
excludes both teams, event and map. Teams retains map, maps excludes
only map. Series bootstrap holds predictions fixed. Weights are one
per eligible player. Wounds and outcomes may overlap.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from peonycue16 import slot
from rhodonitecue16 import ID, OUT, degrees, eye, groups, load, rotate
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from tidetail16 import intervals

NAMES = ("open", "flash", "smoke", "shoulder", "recent", "corner", "wall")
BINS = 10_000_000


def sample():
    d, t = load()
    keep = (t["pair"] > 16).all(1) & (t["remaining"] > 16) & (t["tick"] + 16 < t["plant"])
    keep &= ((t["x"][:, 4, :, 5] > 0) == ((t["now"][:, :, 5] > 0) & (t["lag"] > 16))).all(1)
    z = {k: v[keep] for k, v in t.items()}
    assert keep.sum() == 7201
    frame = d.iloc[z["r"]].reset_index(drop=True)
    frame["seconds"] = (z["tick"] + 16 - z["start"]) / 64
    x = z["x"][:, 4]
    live = x[:, :, 5] > 0
    active = live[:, :, None] & live[:, None, :] & ((ID[:, None] // 5) != (ID // 5))
    outsider = live & (z["i"][:, None] != ID) & (z["j"][:, None] != ID)
    r, v = np.where(outsider)
    assert len(r) == 41693
    z.update(cur=x, live=live, active=active, outsider=outsider, frame=frame, index=r, player=v)
    with np.load(OUT / "refugegrid-local.npz") as f:
        raw = f["x"]
        u = np.arange(len(raw))
        both = (raw[u, 5, f["i"], 5] > 0) & (raw[u, 5, f["j"], 5] > 0)
        sub = u[both][keep]
        np.testing.assert_array_equal(raw[sub, 7], x)
        z["later"] = raw[sub[:, None], np.searchsorted(f["off"], [32, 48, 64])]
        np.testing.assert_array_equal(f["off"][7], 16)
    return d, z


def geometry(z):
    frame = z["frame"]
    active = z["active"]
    # All post-decision snapshots occur only in the separate future outcome.
    times = (0, 8, 16, 32, 48, 64)
    bank = [clouds(frame.assign(seconds=frame.seconds + (dt - 16) / 64)) for dt in times]
    poses = [*np.moveaxis(z["x"][:, 2:], 1, 0), *np.moveaxis(z["later"], 1, 0)]
    sight = np.zeros((len(times), *active.shape), bool)
    probes = {k: np.zeros_like(active) for k in ("flash", "smoke", "shoulder", "step", "ahead", "back")}
    for direction in ("ahead", "back"):
        z["shift_" + direction] = np.zeros((len(frame), 10, 3), "f")
    for name, ix in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        u, i, j = np.where(active[ix])
        r = ix[u]
        for k, x in enumerate(poses):
            a = x[r, i]
            b = x[r, j]
            p = eye(a)
            q = eye(b)
            chest = b[:, :3].copy()
            chest[:, 2] += 45 - 14 * b[:, 11]
            valid = (a[:, 5] > 0) & (b[:, 5] > 0)
            line = (clear(scene, p, q) | clear(scene, p, chest)) & valid
            mist = obscured(bank[k], r, p, chest)
            light = a[:, 14] > 0
            sight[k, r, i, j] = line & ~mist & ~light
            if k != 2:
                continue
            probes["flash"][r, i, j] = line & ~mist & light
            probes["smoke"][r, i, j] = line & mist
            delta = chest - p
            side = np.c_[-delta[:, 1], delta[:, 0], np.zeros(len(r), "f")]
            side /= np.linalg.norm(side, axis=1, keepdims=True).clip(1)
            probes["shoulder"][r, i, j] = ~line & (
                clear(scene, p, chest + 12 * side) | clear(scene, p, chest - 12 * side)
            )
            body = a[:, :3].copy()
            body[:, 2] += 45 - 14 * a[:, 11]
            for s in (-64, 64):
                offset = s * side
                src = clear(scene, p, p + offset) & clear(scene, body, body + offset)
                dst = clear(scene, q, q + offset) & clear(scene, chest, chest + offset)
                hit = (src & (clear(scene, p + offset, q) | clear(scene, p + offset, chest))) | (
                    dst & (clear(scene, p, q + offset) | clear(scene, p, chest + offset))
                )
                probes["step"][r, i, j] |= hit
            vel = 2 * (x[:, :, :3] - poses[1][:, :, :3])
            vel[:, :, 2] = 0
            vel *= 64 / np.linalg.norm(vel, axis=2, keepdims=True).clip(64)
            for key, sign in [("ahead", 1), ("back", -1)]:
                da = sign * vel[r, i]
                db = sign * vel[r, j]
                da *= (clear(scene, p, p + da) & clear(scene, body, body + da))[:, None]
                db *= (clear(scene, q, q + db) & clear(scene, chest, chest + db))[:, None]
                z["shift_" + key][r, i] = da
                probes[key][r, i, j] = clear(scene, p + da, q + db) | clear(scene, p + da, chest + db)
        del scene, mesh, tri
    recent = sight[0] | sight[1]
    corner = probes["step"] | probes["ahead"] | probes["back"]
    category = np.select(
        [sight[2], probes["flash"], probes["smoke"], probes["shoulder"], recent, corner], np.arange(6), default=6
    )
    z.update(
        channel=np.where(active, category, -1), later_line=sight[3:].any(0), open_now=sight[2], recent=recent, **probes
    )
    print("lines", np.bincount(category[active]), flush=True)


def outcomes(z):
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"].astype("i8")
    rr, t, i, j, gun, kind, amount = e.T
    assert ((t >= 0) & (t < BINS - 512)).all()
    enemy = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1)
    hurt = enemy & (kind == 0) & (amount > 0)
    dead = enemy & (kind == 1)
    seq = np.sort((rr[hurt] * 100 + i[hurt] * 10 + j[hurt]) * BINS + t[hurt])
    key = (z["r"][:, None, None] * 100 + ID[:, None] * 10 + ID) * BINS + z["tick"][:, None, None] + 16
    off = np.searchsorted(seq, key, side="right")
    lag = np.where(off < len(seq), seq[off.clip(max=len(seq) - 1)] - key, 999).clip(max=999)
    past = np.where(off > 0, key - seq[(off - 1).clip(0)], 999).clip(max=999)
    assert (lag > 0).all() and (past >= 0).all()
    assert not ((lag <= 112) & ~z["active"]).any()
    first = lag.min(1)
    r, v = z["index"], z["player"]
    victim = z["lag"][r, v]
    killer = z["killer"][r, v]
    tick = z["lag"][r, killer]
    answer = z["killer"][r, killer]
    shots = np.unique(rr[dead] * 10 + j[dead])
    gun_kill = np.isin(z["r"][r] * 10 + v, shots) & (victim <= 128) & (killer >= 0)
    returned = np.isin(z["r"][r] * 10 + killer, shots) & (answer >= 0) & (answer != v) & (z["lag"][r, answer] > tick)
    trade = gun_kill & returned & (tick > victim) & (tick <= np.minimum(128, victim + 96))
    success = z["win"][r] == (v // 5 == z["j"][r] // 5)
    z.update(lag_hit=lag, past_hit=past, first_hit=first[r, v])
    return dict(injury=first[r, v] <= 112, death=victim <= 128, trade=trade, win=success)


def pressure(z, r, j):
    # Estimate the smallest crosshair miss to three target heights
    # in map units. Motion projects at most 64 units over the next
    # quarter second. Use the same head/torso wall clearance checks
    # for both directions. Recoil, hitboxes and acceleration are unknown.
    x = z["cur"]
    p = eye(x)
    pitch = np.deg2rad(x[:, :, 4])
    yaw = np.deg2rad(x[:, :, 3])
    direction = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], axis=2)

    def compute(key):
        shift = np.zeros_like(p) if key == "now" else z["shift_" + key]
        source = p + shift
        miss = np.full((len(r), 10), 1.0e4, "f")
        for h in [0, 17, 32]:
            delta = (source[r, j, None] - source[r]).copy()
            delta[:, :, 2] -= h * (1 - 0.35 * x[r, j, None, 11])
            aim = direction[r]
            depth = (delta * aim).sum(-1)
            dist = np.linalg.norm(delta - aim * depth[..., None], axis=2)
            miss = np.minimum(miss, np.where(depth > 0, dist, 1.0e4))
        return np.exp(-miss / 18)

    flash = x[:, :, 14]
    changed = np.logical_or.reduce(
        [(flash != z["x"][:, i, :, 14]) & (flash > t / 64) for i, t in enumerate([32, 24, 16, 8])]
    )
    z["changed"] = changed
    return {k: compute(k) for k in ("now", "ahead", "back")}


def design(z):
    x = z["cur"]
    old = z["x"][:, 3]
    r, j = z["index"], z["player"]
    a = np.arange(10)
    speed = np.linalg.norm(x[:, :, :2] - old[:, :, :2], axis=2)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    recent = np.exp(-z["age16"] / 8)
    our = x[r, j]
    active = z["active"][r, :, j]
    channel = z["channel"][r, :, j]
    back = z["channel"][r, j, :]
    assert (active == (channel >= 0)).all() and (active == (back >= 0)).all()
    links = np.linalg.norm(x[r, :, :3] - our[:, None, :3], axis=-1)
    near = np.exp(-links / 650)
    friends = (a // 5 == j[:, None] // 5) & (a != j[:, None]) & z["live"][r]
    fast = recent[r]
    available = ready[r]

    def peak(v):
        return v.max(1)

    charge = (fast + 1) * (0.5 + 0.5 * available)
    last = np.exp(-z["past_hit"] / 16)
    acts = last[r, :, j]
    returns = last[r, j, :]
    friend_hp = (friends * x[r, :, 5]).sum(1)
    enemy_hp = (active * x[r, :, 5]).sum(1)
    count = friends.sum(1) + 1
    opposing = active.sum(1)
    own = ready[r, j]
    took = recent[r, j]
    resource = np.c_[
        our[:, 5:8],
        our[:, 8].clip(0, 10),
        our[:, 9:12],
        our[:, 14] > 0,
        own,
        took,
        speed[r, j],
        j < 5,
        count,
        opposing,
        count - opposing,
        friend_hp - enemy_hp,
        peak(near * friends),
        peak(near * active),
        peak(near * active * fast),
        peak(fast * active),
        peak(acts),
        peak(returns),
        peak(near * active * ~z["outsider"][r]),
        (z["tick"][r] - z["start"][r]) / 64,
    ]
    columns = [resource]

    def add(q):
        p = np.column_stack(q)
        start = sum(x.shape[1] for x in columns)
        columns.append(p)
        return np.arange(start, start + p.shape[1])

    angles = degrees(x)
    at = np.exp(-angles[r, :, j] / 6)
    reply = np.exp(-angles[r, j, :] / 6)
    face = channel == 0
    can = back == 0
    controls = []
    for k in range(len(NAMES)):
        m = channel == k
        b = back == k
        controls.extend([m.any(1), peak(m * near), peak(m * charge), b.any(1)])
    for name in ("recent", "ahead", "back", "step"):
        m = z[name][r, :, j] & active
        controls.extend([m.any(1), peak(m * near)])
    controls.extend(
        [
            peak(at * face),
            peak(reply * can),
            peak(at * face * charge),
            peak(at * face * reply * can),
            peak(at * face * near),
            peak(reply * can * near),
            peak(at * face) * own,
            peak(at * face) * took,
            peak(at * face) * speed[r, j],
        ]
    )
    static = np.r_[np.arange(resource.shape[1]), add(controls)]

    def features(ai, ret):
        q = {}
        for k in range(1, len(NAMES)):
            m = channel == k
            q[NAMES[k]] = add([peak(m * ai), peak(m * ai * charge), peak(m * ai * near), peak(m * ai * ret)])
        q["self"] = add([peak((back == k) * ret) for k in range(1, len(NAMES))])
        return q

    def join(items, omit=()):
        return np.concatenate([static, *[q for k, q in items.items() if k not in omit]])

    obs = features(at, reply)
    actual = join(obs)
    forms = {"base": static, "full": actual, "in": join(obs, ["self"]), "self": np.r_[static, obs["self"]]}
    for key in list(obs)[:-1]:
        forms["no_" + key] = join(obs, [key])
    forms["physical"] = join(obs, ["wall", "corner", "recent", "self"])
    forms["barrier"] = join(obs, ["flash", "smoke", "shoulder", "self"])
    forms["aggregate"] = np.r_[
        static,
        add(
            [
                peak(active * at),
                peak(active * at * charge),
                peak(active * at * near),
                peak(active * reply),
                peak(active * at * reply),
            ]
        ),
    ]
    # Earlier aim uses earlier headings at current locations. Wrong keeps
    # current positions but cycles headings among live teammates.
    for kind in ("wrong", "earlier", "twist"):
        alt = x.copy()
        if kind == "wrong":
            alt[:, :, 3:5] = x[np.arange(len(x))[:, None], rotate(z["live"]), 3:5]
        if kind == "earlier":
            alt[:, :, 3:5] = z["x"][:, 2, :, 3:5]
        if kind == "twist":
            alt[:, :, 3] += 25
        f = np.exp(-degrees(alt) / 6)
        forms[kind] = join(features(f[r, :, j], f[r, j, :]))
    # Probe alignment to an impending opening at constant velocity, or in reverse.
    for k in ("ahead", "back"):
        op = z[k][r, :, j] & (channel >= 4)
        forms[k] = np.r_[actual, add([peak(op * at), peak(op * at * charge), peak(op * at * reply), peak(op * reply)])]

    focus = pressure(z, r, j)
    other = channel > 0
    moving = x[r, :, :2] - old[r, :, :2]
    approach = (moving * (our[:, None, :2] - x[r, :, :2])).sum(2) / links.clip(1)
    # Separate the latent swept area from a report of ongoing action.
    active_now = fast
    contest = z["past_hit"][r, :, j] < 32
    near_corner = channel == 5
    groups = [channel == 1, channel == 2, (channel == 3) | (channel == 4), near_corner, channel == 6]

    def aim_features(align):
        feats = []
        for m in groups:
            feats.extend([peak(m * align), peak(m * align * available), peak(m * align * active_now)])
        feats.extend(
            [
                peak(other * align * (approach > 0)),
                peak(other * align * reply),
                peak(other * align * contest),
                peak(other * align * returns),
            ]
        )
        return add(feats)

    simple = aim_features(at)
    bore = aim_features(focus["now"])
    fresh = z["changed"][r]
    light = add(
        [peak(at * fresh * (channel == 1)), peak(fresh * (channel == 1)), peak((channel == 1) * fresh * focus["now"])]
    )
    forms["mechanics"] = np.r_[actual, simple]
    forms["bore"] = np.r_[actual, simple, bore]
    forms["light"] = np.r_[actual, simple, bore, light]
    forms["opened"] = np.r_[actual, simple, bore, light, aim_features(focus["ahead"])]
    forms["reversed"] = np.r_[actual, simple, bore, light, aim_features(focus["back"])]
    facing = np.where(channel > 0, at * charge, -1)
    watch = facing.argmax(1)
    z.update(watch=watch, opening=face.any(1), aim=angles[r, :, j], reply=angles[r, j, :], channels=channel)
    board = np.column_stack(columns)
    assert np.isfinite(board).all()
    return board, forms


def fit(d, z, board, forms, labels):
    r = z["index"]
    y = np.column_stack(list(labels.values()))
    # Sufficient statistics by demo reuse only training rows across refits.
    f = z["frame"]
    a, b, g = np.unique(f.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    ix = g[r]
    unique = np.arange(len(a))
    co = np.column_stack([np.ones(len(y)), board, y])
    n = co.shape[1]
    gram = np.empty((len(a), n, n))
    for k in unique:
        u = co[ix == k]
        gram[k] = u.T @ u
    m = board.shape[1]
    for name, (train, test) in groups(d, z):
        assert (test.sum(0) == 1).all()
        selected = (
            list(forms)
            if name == "strict"
            else [
                "base",
                "full",
                "wrong",
                "earlier",
                "in",
                "aggregate",
                "mechanics",
                "bore",
                "light",
                "opened",
                "reversed",
            ]
        )
        out = {k: np.full_like(y, np.nan, dtype=float) for k in selected}
        for t, h in zip(train, test, strict=True):
            assert not (t & h).any()
            np.testing.assert_array_equal(t, t[b][g])
            data = gram[t[b]].sum(0)
            hold = h[r]
            if not hold.any():
                continue
            total = data[0, 0]
            mu = data[0, 1:] / total
            cov = data[1:, 1:] - total * mu[:, None] * mu
            # Equivalent to C-scaled ridge after standardizing in the
            # training fold with a minimum SD of .025. Intercept is free.
            reg = np.diag(cov)[:m] / total
            block = cov[:m, :m] + np.diag(250 * reg.clip(0.025**2))
            cross = cov[:m, m:]
            u = board[hold] - mu[:m]
            for k in selected:
                use = forms[k]
                coef = np.linalg.solve(block[np.ix_(use, use)], cross[use])
                out[k][hold] = (u[:, use] @ coef + mu[m:]).clip(0, 1)
        for k in selected:
            assert np.isfinite(out[k]).all()
        yield name, out


def evaluate(z, labels, split, out, rows):
    r = z["index"]
    frame = z["frame"].iloc[r].reset_index(drop=True)
    rounds = z["r"][r]
    first = np.zeros(len(r), bool)
    start = np.unique(rounds, return_index=True)[1]
    first[np.isin(r, r[start])] = True
    j = z["player"]
    no_damage = (z["past_hit"][r, :, j].min(1) > 32) & (z["past_hit"][r, j, :].min(1) > 32)
    quiet = no_damage & ~z["opening"] & (z["age16"][r, j] > 32)
    subsets = {"all": np.ones(len(r), bool), "first": first, "no_open": ~z["opening"], "quiet": quiet}
    for j, (task, y) in enumerate(labels.items()):
        for scope, scope_mask in subsets.items():
            use = np.flatnonzero(scope_mask)
            original = frame.iloc[use]
            alts = [(k, "full") for k in out if k != "full"]
            if split == "strict":
                alts.extend(
                    [
                        ("base", k)
                        for k in ("aggregate", "physical", "barrier", "in", "self", "wrong", "twist", "earlier")
                    ]
                )
            alts.extend(
                [
                    ("mechanics", "bore"),
                    ("bore", "light"),
                    ("light", "opened"),
                    ("reversed", "opened"),
                    ("aggregate", "opened"),
                ]
            )
            err = {k: (v[use, j] - y[use]) ** 2 for k, v in out.items()}
            diff = np.stack([err[k] - err[v] for k, v in alts], axis=1)
            ci = intervals(original, np.ones(len(use)), diff)
            for i, (k, v) in enumerate(alts):
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        task=task,
                        n=len(use),
                        model=v,
                        ref=k,
                        score=err[v].mean(),
                        base=err[k].mean(),
                        gain=diff[:, i].mean(),
                        expected=out[v][use, j].mean(),
                        observed=y[use].mean(),
                        **{key: val[i] for key, val in ci.items()},
                    )
                )
                if scope == "all" and k == "base" and v == "full":
                    print(
                        split,
                        task,
                        len(use),
                        err[k].mean(),
                        err[v].mean(),
                        ci["series_low"][i],
                        ci["series_high"][i],
                        flush=True,
                    )


def matched(z, quiet, rows):
    # Descriptive common-support contrast. Cap each coarsened cell at
    # its smaller group size. Reuse eligible edges across clocks.
    r, v = z["index"], z["player"]
    x = z["cur"]
    speed = np.linalg.norm(x[:, :, :2] - z["x"][:, 3, :, :2], axis=2)
    angles = z["aim"]
    frame = z["frame"]
    for code in (2, 5, 6):
        for scope, mask in [("all", True), ("quiet", quiet)]:
            u, i = np.where((z["channels"] == code) & (angles <= 20) & mask)
            k = r[u]
            j = v[u]
            close = angles[u, i] <= 6
            gap = np.linalg.norm(x[k, i, :3] - x[k, j, :3], axis=1)
            arena = pd.factorize(frame["map"])[0][k]
            cell = np.column_stack(
                [
                    arena,
                    np.searchsorted([480, 960, 1600], gap),
                    speed[k, i] > 12,
                    speed[k, j] > 12,
                    z["outsider"][k, i],
                    z["ahead"][k, i, j],
                ]
            )
            _, g = np.unique(cell, axis=0, return_inverse=True)
            count = np.bincount(g)
            a = np.bincount(g, close.astype(float))
            b = count - a
            w = np.minimum(a, b)[g] / np.where(close, a[g], b[g])
            assert w.sum() > 0
            np.testing.assert_allclose(w[close].sum(), w[~close].sum())
            series = pd.factorize(frame.series)[0][k]
            n = series.max() + 1
            draws = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=10000)
            for task, y in [("hit", z["lag_hit"][k, i, j] <= 112), ("line", z["later_line"][k, i, j])]:
                means = []
                trials = []
                for role in (close, ~close):
                    mean = np.bincount(series, w * role * y)
                    total = np.bincount(series, w * role)
                    means.append(mean.sum() / total.sum())
                    trials.append((draws @ mean) / (draws @ total).clip(1.0e-12))
                low, high = np.quantile(trials[0] - trials[1], [0.025, 0.975])
                rows.append(
                    dict(
                        split="matched",
                        scope=scope,
                        task=task,
                        n=len(k),
                        model=NAMES[code],
                        ref="adjacent",
                        total_weight=w[close].sum(),
                        close_rate=means[0],
                        adjacent_rate=means[1],
                        difference=means[0] - means[1],
                        series_low=low,
                        series_high=high,
                    )
                )


def summary(z, y, out, rows):
    # Rates are per directed edge. Exclude pair participants as targets.
    r, v = z["index"], z["player"]
    ch = z["channels"]
    at = z["aim"]
    line = z["later_line"][r, :, v]
    lag = z["lag_hit"][r, :, v]
    hp = lag <= 112
    x = z["cur"]
    report = z["changed"][r]
    age = z["age16"][r]
    clear = ~z["opening"]
    no_damage = (z["past_hit"][r, :, v].min(1) > 32) & (z["past_hit"][r, v, :].min(1) > 32)
    silent = (age > 32) & (z["age16"][r, v, None] > 32) & no_damage[:, None]
    matched(z, silent, rows)
    for code, name in enumerate(NAMES):
        tests = {"all": np.ones_like(line), "quiet": silent, "unseen": clear[:, None]}
        if code == 1:
            tests.update(updated=report, unchanged=~report)
        if code == 5:
            tests.update(forward=z["ahead"][r, :, v], lateral=z["step"][r, :, v] & ~z["ahead"][r, :, v])
        for tag, valid in tests.items():
            for sector, sel in [("close", at <= 6), ("adjacent", (at > 6) & (at <= 20)), ("remote", at > 20)]:
                m = (ch == code) & sel & valid
                if not m.any():
                    continue
                hits = hp & m
                rows.append(
                    dict(
                        split="descriptive",
                        scope=tag,
                        task=name,
                        model=sector,
                        n=m.sum(),
                        hits=hits.sum(),
                        observed=hits.sum() / m.sum(),
                        opening=line[m].mean(),
                        no_sample=(hits & ~line).sum(),
                        untouched=(hits & no_damage[:, None]).sum(),
                        rounds=np.unique(z["r"][r[np.where(m)[0]]]).size,
                    )
                )
    watch = z["watch"]
    dst = ch[np.arange(len(r)), watch]
    hazard = z["lag_hit"][r, watch, v]
    key = z["r"][r]
    clock = z["tick"][r] + 16
    clean = clear & no_damage & (z["age16"][r, v] > 32)
    options = {"no_open": clear, "quiet": clean, "wall": clean & (dst >= 5)}
    print("quiet", clean.sum(), flush=True)
    for task in ("injury", "death"):
        target = list(y).index(task)
        yes = y[task]
        dt = z["first_hit"] if task == "injury" else z["lag"][r, v] - 16
        for model in ("base", "full", "mechanics"):
            p = out[model][:, target]
            for scope, mask in options.items():
                for cut in [0.25, 0.40] if task == "injury" else [0.15, 0.25]:
                    candidate = np.flatnonzero(mask & (p >= cut))
                    if not len(candidate):
                        continue
                    order = candidate[np.lexsort((v[candidate], -p[candidate], clock[candidate], key[candidate]))]
                    selected = order[np.unique(key[order], return_index=True)[1]]
                    success = selected[yes[selected]]
                    rounds = len(np.unique(key[mask]))
                    q = dict(
                        split="alert",
                        scope=scope,
                        task=task,
                        model=model,
                        threshold=cut,
                        n=len(selected),
                        rounds=rounds,
                        coverage=len(selected) / rounds,
                        hits=len(success),
                        miss=len(selected) - len(success),
                        expected=p[selected].mean(),
                        observed=yes[selected].mean(),
                        seconds=np.median(dt[success]) / 64 if len(success) else np.nan,
                        early=(dt[success] >= 64).sum(),
                        named=(hazard[success] == dt[success]).sum() if task == "injury" else None,
                        died=y["death"][success].sum(),
                        traded=y["trade"][success].sum(),
                        won=y["win"][success].sum(),
                    )
                    rows.append(q)
                    if model != "full" or task != "injury" or cut != 0.25:
                        continue
                    print("alert", q, flush=True)
                    if scope != "wall":
                        continue
                    for mode in ("early", "hit", "miss"):
                        if mode == "early":
                            pool = success[(dt[success] >= 64) & (hazard[success] == dt[success])]
                        elif mode == "hit":
                            pool = success[(hazard[success] == dt[success]) & y["death"][success]]
                        else:
                            pool = selected[~yes[selected]]
                        gain = p[pool] - out["base"][pool, target]
                        for ix in pool[np.argsort(-gain)[:3]]:
                            b = r[ix]
                            f = z["frame"].iloc[b]
                            a = watch[ix]
                            player = v[ix]
                            print(
                                "case",
                                mode,
                                f.pair,
                                f["map"],
                                f["round"],
                                key[ix],
                                clock[ix],
                                slot(z["i"][b]),
                                slot(z["j"][b]),
                                slot(a),
                                slot(player),
                                NAMES[dst[ix]],
                                "aim",
                                round(float(at[ix, a]), 2),
                                "angleBack",
                                round(float(z["reply"][ix, a]), 2),
                                "seen later",
                                line[ix, a],
                                "side",
                                z["step"][b, a, player],
                                "move",
                                z["ahead"][b, a, player],
                                "hp",
                                x[b, player, 5],
                                "dt",
                                dt[ix],
                                "death",
                                z["lag"][b, player] - 16,
                                "killer",
                                slot(z["killer"][b, player]),
                                "traded",
                                y["trade"][ix],
                                "won",
                                y["win"][ix],
                                "estimate",
                                round(p[ix], 4),
                                round(out["base"][ix, target], 4),
                                flush=True,
                            )


def main():
    started = time.monotonic()
    d, z = sample()
    y = outcomes(z)
    geometry(z)
    print("geometry", time.monotonic() - started, flush=True)
    x, forms = design(z)
    rows = []
    for split, output in fit(d, z, x, forms, y):
        evaluate(z, y, split, output, rows)
        if split == "strict":
            summary(z, y, output, rows)
        print("elapsed", time.monotonic() - started, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "orpimentcue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
