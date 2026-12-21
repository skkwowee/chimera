"""Forecast two seconds after the observed gun kill. Development only.

Start at the end of the first opposing gun kill tick inside a regular
preplant window, which need not be the first death of the round. Use all
reefrole zero-delay rows. The fixed ally is the teammate of the victim
most exposed to the shooter by that window's earlier geometry. Keep even
those killed in the next half-second. No later pose supplies predictors.
Recorded shots, hits and steps are events, not proof of awareness.

Track a direct trade on the shooter or repeat kill by the shooter, then
other helper death or survival without a trade. Intervening deaths are
allowed. Terminal distinguishes eight outcomes by including the extra
death of the helper after trading, or shooter death otherwise. Joint
projects these outcomes to four roles or the two death flags. Fixed_loss
retains each pair death pattern probability but substitutes training role
proportions inside each pattern. Fixed_role applies the reciprocal check.

Fresh uses exact poses, resources, past cues, C4, current sight and
pressure. Dry removes smoke and flash from that comparison. History adds
prior aim and exposure, equipment and strafe probes. Move both players,
only the shooter or only the helper in projected trials. Stop movement
at a static eye or torso obstacle, freeze heading and current smoke, test
lines at 0.25, 0.5, 1 and 1.5 s. These are motion probes, not routes or
observations. Forward, reverse and peer change only the velocity used.
Opening labels a currently blocked line some forward probe can open.
Static labels the other blocked cases. Hot and clean follow reefrole.

Late predicts resolution 64 to 128 ticks early with a three-way model.
Time splits a six-way role model, cond rescales joint probabilities by
predicted delay given role. Mix averages the three. Temper is a follow-up
to apparent overconfidence, moving time logits 25 percent toward half
the training trade and repeat proportions. Top K is a ranking comparison
at equal volume. Call requires correct direction, either just the pair.
Late calls count early hits only. Any_time ignores the delay constraint.

Win scores use shooter-side probabilities. Direct and integrated models
share current features. Only training data contribute realized roles.
Clocks have equal mass, with a second check weighting series and rounds
equally. Intervals resample series holding forecasts fixed. Overlapping
splits do not give independent replications. No causal effects inferred.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from firstrike16 import I, J
from gaplivecache16 import FIELDS
from gapliveview16 import flash_estimate
from history16 import OUT, development, load_forecasts
from inletrole16 import common, fit, intercept, norm, reactions, softmax_fit
from order16 import weights
from reefrole16 import path as reef
from scipy.special import expit
from tidetail16 import intervals
from volleyfirst16 import folds
from volleygrid16 import read
from zones16 import ZONE, DemoParser, sources

OFF = np.array([-128, -64, -32, -16, -8, -1, 0])
DIR = OUT / "deltarole_local"
SPLITS = ("strict", "maps", "teams", "extra")


def timing():
    g = read()
    with np.load(reef("strict")) as f:
        r = f["0__r"]
        ally = f["0__h"]
        role = f["0__y"]
    idx = np.searchsorted(g["r"], r)
    np.testing.assert_array_equal(g["r"][idx], r)
    k = g["k"][idx]
    assert np.all(k >= 0)
    return dict(r=r, ally=ally, role=role, s=I[k], v=J[k], lag=g["lead"][idx])


def extract(path, name, d, r, h, lag):
    bounds = np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz"))["rounds"]
    start, end = bounds[d["round"].to_numpy() - 1].T
    origin = start + 64 * d.seconds.to_numpy(int)
    tick = origin + lag
    assert (tick < end).all()
    times = np.maximum(tick[:, None] + OFF, start[:, None])
    # Query near-previous frames too in case of an isolated missing tick.
    requested = np.unique(np.r_[start, origin, times.ravel(), times.ravel() - 1])
    parser = DemoParser(str(path))
    cols = ["team_num", *FIELDS, "has_helmet", "inventory", "active_weapon_name", ZONE]
    data = parser.parse_ticks(cols, ticks=requested.tolist())
    roster = data[data.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    x = np.zeros((len(d), len(OFF), 10, len(FIELDS) + 5), dtype="f")
    miss = np.zeros((len(d), len(OFF)), bool)
    for ix in d.groupby("round").indices.values():
        initial = roster.loc[start[ix[0]]]
        ids = [p for team in (2, 3) for p in sorted(initial.index[(initial.team_num == team) & (initial.health > 0)])]
        assert len(ids) == 10
        check = roster.reindex(pd.MultiIndex.from_product([origin[ix], ids]))
        np.testing.assert_array_equal(check.health.fillna(0).to_numpy().reshape(-1, 10), h[ix, -1, :, 5])
        sought = times[ix].copy()
        sel = (sought <= end[ix, None]) & ~np.isin(sought, roster.index.get_level_values("tick"))
        miss[ix] = sel
        sought[sel] -= 1
        state = roster.reindex(pd.MultiIndex.from_product([sought.ravel(), ids]))
        rec = state[FIELDS].copy()
        active = state.health > 0
        rec["carrier"] = active & state.inventory.map(lambda a: isinstance(a, list) and "C4 Explosive" in a)
        rec["inside"] = active & state[ZONE].eq(True)
        rec["equip"] = active & state.active_weapon_name.eq("C4 Explosive")
        rec["helmet"] = active & state.has_helmet.eq(True)
        rec["sniper"] = active & state.active_weapon_name.isin(["AWP", "SSG 08", "SCAR-20", "G3SG1"])
        value = rec.fillna(0).to_numpy(dtype="f").reshape(len(ix), len(OFF), 10, -1)
        x[ix] = np.where((times[ix] <= end[ix, None])[:, :, None, None], value, 0)
    assert np.isfinite(x).all()
    return dict(r=r, x=x, tick=tick, remaining=end - tick, miss=miss)


def parse(shard):
    d, h = development()[:2]
    t = timing()
    r = t["r"]
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    DIR.mkdir(exist_ok=True)
    todo = {name: p for p, name in sources() if name in set(names)}
    assert len(todo) == len(set(names))
    for j, name in enumerate(sorted(todo)):
        if shard is not None and j % 4 != shard:
            continue
        q = np.flatnonzero(names == name)
        path = DIR / (name.replace("/", "_") + ".npz")
        if not path.exists():
            data = extract(todo[name], name, d.iloc[r[q]], r[q], h[r[q]], t["lag"][q])
            temp = path.with_suffix(".new.npz")
            np.savez_compressed(temp, **data)
            temp.replace(path)
        with np.load(path) as f:
            np.testing.assert_array_equal(f["r"], r[q])
        print(j, name, len(q), flush=True)


def timeline(d, t):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[t["r"]]
    n = len(key)
    cues = np.zeros((n, 2, 10, 4))
    outcome = np.zeros((n, 2), bool)
    role = np.full(n, 3)
    lead = np.full(n, -1)
    prior = np.zeros((n, 2))
    for q, (i, tick) in enumerate(zip(key, t["tick"], strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [i, i + 1])
        _, stamp, actor, victim, gun, kind, _ = log[lo:hi].T
        dt = stamp - tick
        killer, helper = t["s"][q], t["ally"][q]
        for k, upper in enumerate([-32, 0]):
            active = (dt <= upper) & (dt > upper - 32)
            hit = active & (gun == 1) & (kind == 0)
            for col, persons in enumerate(
                [actor[active & (kind == 2) & (gun == 1)], actor[active & (kind == 3)], actor[hit], victim[hit]]
            ):
                cues[q, k, :, col] = np.bincount(persons[persons >= 0], minlength=10)
        # Emissions by the two tracked players towards each other at or before the death.
        early = (dt <= 0) & (dt > -32) & (kind == 0) & (gun == 1)
        prior[q] = [(early & (actor == a) & (victim == b)).sum() for a, b in ((killer, helper), (helper, killer))]
        dead = (kind == 1) & (dt > 0) & (dt <= 128)
        outcome[q] = [(dead & (victim == z)).any() for z in (killer, helper)]
        trade = dead & (gun == 1) & (actor == helper) & (victim == killer)
        repeat = dead & (gun == 1) & (actor == killer) & (victim == helper)
        role[q] = 0 if trade.any() else 1 if repeat.any() else 2 if outcome[q, 1] else 3
        if role[q] < 2:
            lead[q] = dt[trade | repeat].item()
    np.testing.assert_array_equal(role, t["role"])
    with np.load(reef("strict")) as f:
        np.testing.assert_array_equal(lead[role < 2], f["0__lead"][role < 2])
    t.update(cues=cues, dead=outcome, prior=prior, lead=lead)


def probes(meta, t):
    from gapfresh16 import rotate
    from sight16 import TriangleMesh, clear, rtcore_scene
    from startcover16 import clouds, obscured

    x = t["x"]
    n = len(x)
    pick = np.column_stack([t["s"], t["ally"]])
    idx = np.arange(n)[:, None]
    now = x[:, -1]
    live = now[:, :, 5] > 0
    prev = x[:, 3]
    stride = (now[:, :, :3] - prev[:, :, :3]) * 0.5
    stride[:, :, 2] = 0
    stride *= np.minimum(1, 31.25 / np.linalg.norm(stride, axis=2, keepdims=True).clip(1))
    peer = rotate(live)
    theta = np.deg2rad(now[:, :, 3])
    lateral = 24 * np.stack([-np.sin(theta), np.cos(theta), np.zeros_like(theta)], axis=2)
    delta = np.stack([stride, -stride, stride[idx, peer], lateral, -lateral], axis=2)[idx, pick]
    # Parallel K and H paths for each candidate movement model.
    inventory = np.column_stack([t["clock"] + OFF[j] / 64 for j in (2, 3, 4, 6)])
    fog = [clouds(meta.assign(seconds=clock)) for clock in inventory.T]
    fresh = np.zeros((n, 5, 4, 2, 3, 4), dtype="f")
    old = np.zeros((n, 4, 2, 4), dtype="f")
    # Predictive control keeps weapons oriented at their cutoff headings.
    for name, ix in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)

        def geometry(poses):
            eye = poses[:, :, :3].copy()
            chest = eye.copy()
            eye[..., 2] += 64 - 18 * poses[:, :, 11]
            chest[..., 2] += 45 - 14 * poses[:, :, 11]
            a, b = np.deg2rad(poses[:, :, 3:5]).transpose(2, 0, 1)
            aim = np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), -np.sin(b)], 2)
            return eye, chest, aim

        def observe(eye, head, chest, aim, screen, ix=ix, scene=scene):
            free = clear(scene, eye, head) | clear(scene, eye, chest)
            smoke = obscured(screen, ix, eye, chest)
            vec = chest - eye
            distance = np.linalg.norm(vec, axis=1)
            angle = np.rad2deg(np.arccos(((vec * aim).sum(1) / distance.clip(min=1)).clip(-1, 1)))
            return np.c_[free & ~smoke, np.exp(-angle / 10), np.exp(-distance / 700), smoke]

        for l, j in enumerate((2, 3, 4, 6)):
            eye, chest, aim = geometry(x[ix[:, None], j, pick[ix]])
            for a, b in [(0, 1), (1, 0)]:
                old[ix, l, a] = observe(eye[:, a], eye[:, b], chest[:, b], aim[:, a], fog[l])
        for option in range(5):
            stride0 = delta[ix, :, option]
            active = np.linalg.norm(stride0, axis=2) > 0
            shift = np.zeros_like(stride0)
            for j in range(1, 13):
                for source in (eye, chest):
                    if active.any():
                        pos = (source + shift)[active]
                        active[active] = clear(scene, pos, pos + stride0[active])
                shift[active] += stride0[active]
                if j not in (2, 4, 8, 12):
                    continue
                period = (2, 4, 8, 12).index(j)
                for a, b in [(0, 1), (1, 0)]:
                    for move, (m1, m2) in enumerate([(1, 0), (0, 1), (1, 1)]):
                        src = eye[:, a] + m1 * shift[:, a]
                        dest = m2 * shift[:, b]
                        fresh[ix, option, period, a, move] = observe(
                            src, eye[:, b] + dest, chest[:, b] + dest, aim[:, a], fog[-1]
                        )
        del mesh, scene, tri
        print("rays", name, len(ix), flush=True)
    assert np.isfinite(old).all() and np.isfinite(fresh).all()
    t.update(probe=fresh, history=old)


def grid():
    from inletrole16 import routes
    from recoverfield16 import rays

    d = development()[0]
    t = timing()
    r = t["r"]
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    for name in sorted(set(names)):
        idx = np.flatnonzero(names == name)
        with np.load(DIR / (name.replace("/", "_") + ".npz")) as f:
            np.testing.assert_array_equal(f["r"], r[idx])
            for k in ("tick", "remaining", "x", "miss"):
                val = f[k]
                if k not in t:
                    t[k] = np.zeros((len(r), *val.shape[1:]), val.dtype)
                t[k][idx] = val
    row = np.arange(len(r))
    now = t["x"][:, -1]
    hp = now[:, :, 5]
    assert (hp[row, t["s"]] > 0).all() and (hp[row, t["ally"]] > 0).all()
    assert (hp[row, t["v"]] == 0).all()
    assert (now[:, :, 15].sum(1) <= 1).all()
    print(
        "clocks",
        len(r),
        "missing",
        t["miss"].sum(0),
        "carriers",
        now[:, :, 15].sum(),
        "planted",
        now[:, :, 13].max(1).sum(),
        "helmets",
        now[:, :, 18].sum(),
        flush=True,
    )
    meta = d.iloc[r].reset_index(drop=True)
    t["clock"] = meta.seconds.to_numpy() + t["lag"] / 64
    t["dist"], t["nav"] = routes(meta, t["x"][:, [-1, -1]])
    timeline(d, t)
    probes(meta, t)
    t["wall"], t["smoke"] = rays(meta, now, t["clock"])
    print("site fallback", ((~t["nav"][:, 0]) & (hp[:, None] > 0)).sum(), "rays", t["wall"].sum(), flush=True)
    np.savez_compressed(OUT / "deltarole-local.npz", **t)


def path(split):
    return OUT / f"deltarole-{split}-local.npz"


# Terminal code 2*role + one extra death indicator. Trades already
# imply killer death, so the free indicator there is helper death.
# Repeats and other helper losses imply helper death. Surviving
# without trading is the last pair of classes.
DEATH = np.array([[1, 0], [1, 1], [0, 1], [1, 1], [0, 1], [1, 1], [0, 0], [1, 0]])
JOINT = 2 * DEATH[:, 0] + DEATH[:, 1]
ROLE = np.repeat(np.arange(4), 2)


def inputs(d, h, t):
    x = t["x"]
    r = t["r"]
    now = x[:, -1]
    meta = pd.get_dummies(d["map"]).to_numpy(float)
    with np.load(OUT / "pressgrid-local.npz") as f:
        raw, width = common(h[:, -1], d.seconds.to_numpy(), f["dist"][:, :, -1, :, 0], f["carrier"], meta)
    here, k = common(now, t["clock"], t["dist"][:, 0], now[:, :, 15] > 0, meta[r])
    assert k == width
    # Inletrole expects poses at -33,-32,-16 and 0 relative to the
    # new cutoff. Estimate flash age first on the full observed history.
    selected = x[:, [1, 2, 3, 6]].copy()
    selected[:, :-1, :, 14] = 0
    selected[:, -1, :, 14] = flash_estimate(x[..., 14], -OFF)[:, -1]
    action = reactions(dict(t, x=selected))
    dry = selected.copy()
    dry[..., 14] = 0
    neutral = reactions(dict(t, x=dry, smoke=np.zeros_like(t["smoke"])))
    idx = np.arange(len(r))[:, None]
    slots = np.c_[t["s"], t["ally"]]
    pair = now[idx, slots]
    old = x[idx, -5, slots]
    delta = pair[:, :, :3] - old[:, :, :3]
    speed = np.linalg.norm(delta, axis=2)
    gap = pair[:, ::-1, :3] - pair[:, :, :3]
    drift = (delta * gap).sum(2) / np.linalg.norm(gap, axis=2).clip(min=1)
    yaw = np.cos(np.deg2rad(pair[:, :, 3] - old[:, :, 3]))
    pre = t["history"]
    seen = pre[:, :, :, 0]
    aim = pre[:, :, :, 1]
    # Was the killer likely facing the dead victim rather than the helper?
    body = x[idx, -2, slots, :3]
    u = body[:, ::-1] - body
    v = x[idx, -2, t["v"][:, None], :3] - body
    separation = (u * v).sum(2) / (np.linalg.norm(u, axis=2) * np.linalg.norm(v, axis=2)).clip(1)
    cues = np.concatenate(
        [
            t["prior"],
            speed,
            drift,
            yaw,
            separation,
            pair[:, :, 18],
            pair[:, :, 19],
            pair[:, :, 10],
            pair[:, :, 11],
            pair[:, :, 8].clip(0, 10),
            pair[:, :, 9],
            seen[:, :3].mean(1),
            aim[:, :3].mean(1),
            aim[:, -1] - aim[:, -2],
            (aim * seen).max(1),
            pre[:, 0, :, 2] - pre[:, -1, :, 2],
        ],
        axis=1,
    )

    def trajectory(values):
        visible, aligned, proximity, _ = values.transpose(4, 0, 1, 2, 3)
        attack = visible * aligned
        return np.column_stack(
            [
                visible[:, :, 0, 0].mean(1),
                visible[:, :, 1, 0].mean(1),
                visible[:, :, 0, 1].mean(1),
                visible[:, :, 1, 1].mean(1),
                visible[:, :2, :, 2].mean(1),
                visible[:, 2:, :, 2].mean(1),
                attack.max(1).reshape(len(x), -1),
                attack[:, :2, :, 2].max(1),
                attack[:, 2:, :, 2].max(1),
                aligned[:, :, :, 2].mean(1),
                proximity[:, -1, 0, 2],
            ]
        )

    forward, backward, peer, left, right = [trajectory(t["probe"][:, i]) for i in range(5)]
    lateral = np.maximum(left, right)
    return raw, here, width, action, neutral, cues, forward, backward, peer, lateral


def hazard(y, x, a, b):
    return softmax_fit(x[a], y[a], x[b])


def build(split):
    d, h = development()[:2]
    with np.load(OUT / "deltarole-local.npz") as f:
        t = dict(f)
    raw, here, width, action, neutral, cues, forward, backward, peer, lateral = inputs(d, h, t)
    generic, who, wrong, traits = action
    r = t["r"]
    sign = np.where(t["s"] < 5, 1.0, -1.0)
    role = t["role"]
    n = len(r)
    outcome = d.win.to_numpy(float)
    win = (outcome[r] == (sign == 1)).astype(float)
    use0, groups = folds(d, np.arange(len(d)), len(load_forecasts()[0]), split)
    use = use0[r]
    loc = np.cumsum(use) - 1
    with np.load(reef(split)) as f:
        np.testing.assert_array_equal(r[use], f["0__r"])
        np.testing.assert_array_equal(role[use], f["0__y"])
        qs = {k: f["0__" + k] for k in ("balanced", "full", "old", "wrong")}
        hot = f["0__hot"]
        clean = f["0__noduel"]
    lead = t["lead"]
    dying = t["dead"].astype(int)
    code = 2 * role + np.where(role == 0, dying[:, 1], dying[:, 0])
    np.testing.assert_array_equal(dying, DEATH[code])
    both = JOINT[code]
    aged = np.where(role < 2, role + 2 * (lead >= 64), role + 2)
    delayed = np.where((role < 2) & (lead >= 64), role, 2)
    assert (aged == np.clip(aged, 0, 5)).all()
    info = {}
    direct = {}
    seen = np.zeros(n, int)
    for step, (aa, bb) in enumerate(groups):
        a, b = aa[r], bb[r]
        if not b.any():
            continue
        assert not (a & b).any()
        seen[b] += 1
        ids = loc[b]
        train = raw[aa]
        m = train.mean(0)
        scale = train.std(0).clip(0.05)
        beta = fit(intercept((train - m) / scale), outcome[aa], 120)
        prior = (intercept(((here - m) / scale).clip(-8, 8)) @ beta) * sign

        def std(v, a=a):
            return norm(v, a).clip(-5, 5)

        status = std(here) * sign[:, None]
        present = std(generic)
        match = std(who)
        base = np.c_[status * 0.45, present * 0.8, match]
        only = np.r_[0:4, 12:19]
        near = np.c_[status * 0.45, present[:, only] * 0.8, match[:, np.r_[0:17, 24:39]]]
        added = np.c_[base, std(cues) * 0.60, std(lateral) * 0.4]
        exact = np.c_[added, std(forward) * 0.72]
        reverse = np.c_[added, std(backward) * 0.72]
        false = np.c_[added, std(peer) * 0.72]
        dry = np.c_[status * 0.45, std(neutral[0]) * 0.8, std(neutral[1])]
        for name, v in dict(
            fresh=base, dry=dry, near=near, history=added, forward=exact, reverse=reverse, peer=false
        ).items():
            qs.setdefault(name, np.zeros((use.sum(), 4)))[ids] = hazard(role, v, a, b)

        def save(key, val, ids=ids):
            info.setdefault(key, np.zeros((use.sum(), *val.shape[1:])))[ids] = val

        save("terminal", hazard(code, exact, a, b))
        save("deaths", hazard(both, exact, a, b))
        save("timed", hazard(aged, exact, a, b))
        save("late", hazard(delayed, exact * 0.65, a, b))
        save("late_static", hazard(delayed, base * 0.65, a, b))
        save("late_back", hazard(delayed, reverse * 0.65, a, b))
        left = a & (role < 2)
        m = exact[left] * 0.55
        aug = np.column_stack([m, 2 * role[left]])
        late_fit = softmax_fit(
            aug,
            (lead[left] >= 64).astype(int),
            np.vstack([np.c_[exact[b] * 0.55, np.full(b.sum(), k)] for k in (0, 2)]),
        )[:, 1]
        save("wait", late_fit.reshape(2, -1).T)
        save("freq", np.broadcast_to(np.bincount(code[a], minlength=8) / a.sum(), (b.sum(), 8)))
        # Same state and dynamic features on both direct and integrated
        # forecasts. Only training examples contribute realized outcomes.
        state = intercept(np.c_[prior, sign, 0.45 * status])
        contact = np.c_[state, 0.36 * present, 0.28 * match, 0.14 * std(cues), 0.10 * std(lateral), 0.16 * std(forward)]
        for name, x in (("simple", intercept(np.c_[sign, status[:, :width]])), ("roster", state), ("direct", contact)):
            bias = np.zeros(n) if name == "simple" else prior
            co = fit(x[a], win[a], 100, bias[a])
            direct.setdefault(name, np.zeros(use.sum()))[ids] = expit(x[b] @ co + bias[b])
        loss = DEATH[:, 1] - DEATH[:, 0]
        identity = np.c_[np.eye(4) * 2, [-4, 4, 2.5, 0]]
        status_change = np.c_[DEATH * 2, loss * 4]
        # Use both terminal death indicators and allow deviations by role.
        mark = std(traits)
        diff = mark[:, None, :] * np.repeat(DEATH[:, None, :], 4, axis=1).reshape(8, 8)[None, :, :]
        for name, target, levels in (
            ("role", role, identity),
            ("survival", both, np.c_[np.eye(4) * 1.5, [0, 4, -4, 0]]),
            ("terminal", code, np.c_[status_change, identity[ROLE, :4]]),
        ):
            choices = np.broadcast_to(levels, (n, *levels.shape))
            if name == "terminal":
                choices = np.concatenate([choices, diff], axis=2)
            width_ = choices.shape[2]
            train_x = np.c_[contact[a], choices[np.where(a)[0], target[a]]]
            co = fit(train_x, win[a], 100, prior[a])
            val = expit((contact[b] @ co[:-width_] + prior[b])[:, None] + choices[b] @ co[-width_:])
            save("price_" + name, val)
        if step % 25 == 0:
            print(split, step, len(groups), flush=True)
    np.testing.assert_array_equal(seen, use)
    qs["joint"] = info["terminal"].reshape(-1, 4, 2).sum(2)
    qs["time"] = info["timed"] @ np.eye(4)[[0, 1, 0, 1, 2, 3]]
    qs["swap"] = qs["forward"][:, [1, 0, 2, 3]]
    for name, v in qs.items():
        direct["role_" + name] = (info["price_role"] * v).sum(1)
    direct["survival"] = (info["price_survival"] * info["deaths"]).sum(1)
    direct["terminal"] = (info["price_terminal"] * info["terminal"]).sum(1)
    direct["frequency"] = (info["price_terminal"] * info["freq"]).sum(1)
    direct["half"] = (direct["direct"] + direct["terminal"]) * 0.5
    direct["pool"] = (direct["role_forward"] + direct["terminal"]) * 0.5
    for v in qs.values():
        np.testing.assert_allclose(v.sum(1), 1, atol=1e-8)
    np.savez(
        path(split),
        r=r[use],
        role=role[use],
        code=code[use],
        win=win[use],
        lead=lead[use],
        hot=hot,
        clean=clean,
        blocked=~t["history"][use, -1, :, 0].astype(bool).any(1),
        **info,
        **{"q_" + k: v for k, v in qs.items()},
        **{"p_" + k: v for k, v in direct.items()},
    )


def score_split(d, split):
    with np.load(path(split)) as f:
        z = dict(f)
    p = {k[2:]: v for k, v in z.items() if k.startswith("p_")}
    q = {k[2:]: v for k, v in z.items() if k.startswith("q_")}
    r = z["r"]
    n = len(r)
    frame = d.iloc[r]
    win = z["win"]
    y = z["role"]
    code = z["code"]
    lead = z["lead"]
    rows = []

    def compare(mask, scope, task, bank, contrast, weighted=False):
        m = frame.iloc[mask]
        w = weights(m) if weighted else np.full(len(m), 1 / len(m))
        old = np.column_stack([bank[k][mask] for k, v in contrast])
        new = np.column_stack([bank[v][mask] for k, v in contrast])
        effect = intervals(m, w, old - new)
        effect.update(base=w @ old, score=w @ new, gain=w @ (old - new))
        for j, (a, b) in enumerate(contrast):
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task=task,
                    ref=a,
                    model=b,
                    n=len(m),
                    **{k: v[j] for k, v in effect.items()},
                )
            )

    def error(v, actual):
        return np.square(v - np.eye(v.shape[1])[actual]).sum(1)

    one = r >= 0
    term = {"learned": z["terminal"]}
    # Within each fixed casualty mask, substitute training frequencies
    # of the roles. The reciprocal control preserves every role mass.
    for name, group in (("fixed_loss", JOINT), ("fixed_role", ROLE)):
        proj = np.eye(4)[group]
        freq = z["freq"]
        scale = (z["terminal"] @ proj) / (freq @ proj).clip(min=1e-12)
        q0 = freq * scale[:, group]
        np.testing.assert_allclose(q0 @ proj, z["terminal"] @ proj, atol=1e-7)
        term[name] = q0
        p[name] = (z["price_terminal"] * q0).sum(1)
    terminal = {k: error(v, code) for k, v in term.items()}
    compare(one, "all", "terminal", terminal, [("fixed_loss", "learned"), ("fixed_role", "learned")])
    deaths = {
        "direct": z["deaths"],
        "joint": z["terminal"] @ np.eye(4)[JOINT],
        "fixed_role": term["fixed_role"] @ np.eye(4)[JOINT],
    }
    for name, v in list(deaths.items()):
        a = v[:, 2] + v[:, 3]
        b = v[:, 1] + v[:, 3]
        if name == "joint":
            deaths["independent"] = np.column_stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b])
    compare(
        one,
        "all",
        "loss_set",
        {k: error(v, JOINT[code]) for k, v in deaths.items()},
        [("fixed_role", "joint"), ("direct", "joint"), ("independent", "joint")],
    )
    for i, key in enumerate(("shooter", "helper")):
        label = DEATH[code, i]
        masks = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        compare(
            one,
            "all",
            "death_" + key,
            {k: np.square(v @ masks[:, i] - label) for k, v in deaths.items()},
            [("fixed_role", "joint"), ("direct", "joint")],
        )
    refs = [
        ("simple", "roster"),
        ("roster", "direct"),
        ("direct", "survival"),
        ("direct", "terminal"),
        ("direct", "pool"),
        ("direct", "half"),
        ("survival", "terminal"),
        ("fixed_loss", "terminal"),
        ("fixed_role", "terminal"),
        ("frequency", "terminal"),
        ("role_forward", "terminal"),
        ("role_forward", "role_joint"),
        ("direct", "role_forward"),
        ("direct", "role_joint"),
        ("direct", "role_time"),
    ] + [
        ("role_" + k, "role_forward")
        for k in ("fresh", "peer", "near", "reverse", "balanced", "history", "wrong", "swap", "time")
    ]
    winloss = {k: np.square(v - win) for k, v in p.items()}
    compare(one, "all", "win", winloss, refs)
    compare(one, "rounds", "win", winloss, refs, True)
    compare(one, "all", "win_log", {k: -np.log(np.where(win, v, 1 - v).clip(min=1e-12)) for k, v in p.items()}, refs)
    contrasts = [(k, "forward") for k in ("balanced", "full", "old", "fresh", "near", "history", "peer", "reverse")] + [
        ("near", "fresh"),
        ("dry", "fresh"),
        ("fresh", "history"),
        ("forward", "joint"),
        ("balanced", "joint"),
        ("forward", "time"),
    ]
    role = {k: error(v, y) for k, v in q.items()}
    pair = {k: np.square(v[:, :2].sum(1) - (y < 2)) for k, v in q.items()}
    compare(one, "all", "role", role, contrasts)
    compare(one, "all", "pair", pair, contrasts)
    compare(one, "all", "role_log", {k: -np.log(v[np.arange(n), y].clip(min=1e-12)) for k, v in q.items()}, contrasts)
    compare(
        y < 2,
        "resolved",
        "direction",
        {k: np.square(v[:, 0] / v[:, :2].sum(1) - (y == 0)) for k, v in q.items()},
        contrasts,
    )
    with np.load(OUT / "deltarole-local.npz") as g:
        lookup = np.searchsorted(g["r"], r)
        np.testing.assert_array_equal(g["r"][lookup], r)
        moves = g["probe"][lookup, :, :, :, :, 0].astype(bool).any((2, 3, 4))
        x = g["x"][lookup]
        flash = flash_estimate(x[..., 14], -OFF)[:, -1]
        slots = np.c_[g["s"][lookup], g["ally"][lookup]]
        smoke = g["history"][lookup, -1, :, 3].astype(bool).any(1)
        z["utility"] = smoke | (flash[np.arange(n)[:, None], slots] > 0.1).any(1)
        z["opening"] = z["blocked"] & moves[:, 0]
        z["static"] = z["blocked"] & ~moves[:, 0]
    for scope in ("blocked", "clean", "hot", "utility", "opening", "static"):
        m = z[scope]
        compare(m, scope, "role", role, contrasts[:8])
        if scope == "utility":
            compare(m, scope, "role", role, [("dry", "fresh")])
        if split == "strict":
            for name in ("balanced", "fresh", "forward", "history", "reverse", "peer"):
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        task="duel_cal",
                        model=name,
                        n=m.sum(),
                        positive=(y[m] < 2).sum(),
                        observed=(y[m] < 2).mean(),
                        forecast=q[name][m, :2].sum(1).mean(),
                        early=(lead[m] >= 64).sum(),
                    )
                )
        compare(m, scope, "win", winloss, [("direct", "role_forward"), ("direct", "terminal")])
    early = lead >= 64
    late = {
        "time": z["timed"][:, 2:4],
        "cond": q["joint"][:, :2] * z["wait"],
        **{k: z[k][:, :2] for k in ("late", "late_static", "late_back")},
    }
    late["mix"] = (late["time"] + late["cond"] + late["late"]) / 3
    # Exploratory shrinkage toward half the training role prevalence.
    prior = 0.5 * z["freq"].reshape(n, 4, 2).sum(2)[:, :2]

    def residual(p0):
        return np.c_[p0, 1 - p0.sum(1)].clip(min=1e-10)

    tempered = (residual(late["time"]) ** 0.75) * (residual(prior) ** 0.25)
    late["temper"] = tempered[:, :2] / tempered.sum(1, keepdims=True)
    comparison = [
        ("time", "temper"),
        ("late_static", "late"),
        ("late_back", "late"),
        ("late", "time"),
        ("late", "cond"),
        ("late", "mix"),
        ("time", "mix"),
    ]
    compare(one, "all", "late_pair", {k: (v.sum(1) - early) ** 2 for k, v in late.items()}, comparison)
    late_y = np.where(early, y, 2)
    compare(one, "all", "late_role", {k: error(np.c_[v, 1 - v.sum(1)], late_y) for k, v in late.items()}, comparison)
    if split != "strict":
        return rows
    for j, scope in enumerate(("trade", "repeat", "other_dead", "survived")):
        mask = y == j
        for name in ("balanced", "fresh", "forward", "joint"):
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task="calibration",
                    model=name,
                    n=mask.sum(),
                    forecast=q[name][:, j].mean(),
                    rate=mask.mean(),
                    observed=win[mask].mean(),
                    scenario=z["price_role"][mask, j].mean(),
                    mean_value=z["price_role"][:, j].mean(),
                )
            )
    ordinary = {k: q[k][:, :2] for k in ("balanced", "fresh", "history", "forward", "joint", "reverse", "peer")}
    for late_only, bank in [(False, ordinary), (True, late)]:
        for name, v in bank.items():
            for direction in (False, True):
                true = (v.argmax(1) == y) if direction else (y < 2)
                forecast = v.max(1) if direction else v.sum(1)
                task = ("late_" if late_only else "") + ("call" if direction else "either")
                for count in (100, 300):
                    ix = np.argsort(-forecast, kind="stable")[:count]
                    allhits = true[ix].sum()
                    proper = true[ix] & (early[ix] | (not late_only))
                    events = ix[proper]
                    rows.append(
                        dict(
                            split=split,
                            scope=f"top_{count}",
                            task=task,
                            model=name,
                            n=count,
                            positive=len(events),
                            observed=proper.mean(),
                            forecast=forecast[ix].mean(),
                            any_time=allhits,
                            false_calls=count - len(events),
                            early=early[events].sum(),
                            median_seconds=np.median(lead[events]) / 64 if len(events) else np.nan,
                        )
                    )
    return rows


def score():
    d = development()[0]
    frame = pd.DataFrame([row for split in SPLITS for row in score_split(d, split)])
    frame.to_csv(OUT / "deltarole.csv", index=False, float_format="%.10f")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parse", type=int)
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.parse is not None:
        parse(args.parse)
        return
    if args.grid:
        grid()
        return
    if args.split:
        build(args.split)
        return
    if not args.score:
        parse(None)
        grid()
        for split in SPLITS:
            build(split)
    score()


if __name__ == "__main__":
    main()
