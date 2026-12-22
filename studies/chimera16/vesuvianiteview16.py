"""Vesuvianite. Ten-slot projected exposure at injury, +16 and +32.
All poses and smoke use only the history at that age. Output axis order
is observer, target, (wall-clear, also smoke-clear, weighted sight).
Temporary spectator development forecasts. Not a perception model.

Run Scapolite first to provide the shared +32 cache. Then --bank-only
writes /dev/shm/vesuvianiteview-safe-local.npz. Cache order matches all
20,409 Axinite pair windows. Tick is the initial injury, decision tick
is tick + age. Replace missing past samples of living players with the
present pose (four affected clocks), keeping current positions, yielding
zero projected velocity on that span. Validate every +32 prediction input
against Scapolite. No future labels in the exposure cache.

Primary is Brier for a living teammate of the wounded player dealing
opposing firearm HP strictly before taking any in the next two seconds
or to round closure (deal), at the original hit, walk vs static. One row
per helper. Fit and score only still-preplant decisions at each age.
Later clocks require the unchanged roster in the source sample. Compare
within clock only. Take is the reverse, exchange excludes simultaneous
sides, linked requires the first HP on the initiating opponent. Success
is a gun kill and living to the horizon. Loss is death to an enemy gun.
Trade is a surviving gun kill on someone who got a gun kill since the
decision. Margin is success minus loss. Joint learns direction on train
events then multiplies by event risk at all held clocks. Only observed
rows assess direction conditional on a realized exchange. Death and
kill-survival compete in a separate direction model.

Current geometry, movement, recent damage, shot and step emissions,
HP, gear and access remain in the static comparator. Walk adds Scapolite
paths over the prior half second; fresh uses the last quarter. Peer
reassigns forecast geometry to the next live eligible teammate, swap
cycles the targeted rival, flat ignores velocity, reverse negates it,
open retains just the clear-ray summary. Past uses impact-time projected
lines. Frozen keeps every impact feature but refits to the later target.
Walk_impact transfers the impact model to the updated clock's inputs.
None drops emission cues, early drops their newest 16 ticks. No_step and
no_gun remove emission channels separately. Observed damage stays.

Turn adds latest quarter-second movement, orientation, change in aim
against current positions and interactions with clear projected angles
and preceding emissions. Prior_turn uses the prior quarter, other_turn
uses another eligible actor where available. Same_move drops motion
terms, same_aim drops angular changes; retain current orientation.
No_sound_weight drops both emission interactions; no_step_weight and
no_gun_weight drop one. No sound reception, intent or causal attribution.

Strict folds hold out teams, map and event; teams allows map; maps
excludes map only. Positive gains are paired Brier reductions (margin
uses squared error). Bootstrap series with held probabilities fixed,
secondary checks exploratory. First alerts take the highest candidate
at the first qualifying injury clock per round and threshold. Quiet
requires no unobscured opposing line and no own discharge in the prior
half second. Late requires 64 ticks of lead; clean also requires that
lead to the helper's first gunfire or gun HP either way. Lead is median
seconds among hits. First-alert gain is observed minus forecast. Printed
slots are one-based. Times are absolute ticks with lags at 64 Hz.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from bayberrycue16 import probes
from camelliaview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from scipy.special import softmax
from seleniteview16 import roll
from sight16 import TriangleMesh, rtcore_scene
from startcover16 import clouds
from varisciteview16 import ridge
from zirconoliteview16 import sightlines

KEYS = ("here", "walk", "fresh", "reverse", "flat")
BANK = Path("/dev/shm/vesuvianiteview-safe-local.npz")
PAIR = BANK.with_name("axinitepair-local.npz")


def read():
    with np.load(PAIR) as f:
        z = {k: f[k] for k in ("r", "tick", "v", "age")}
    with np.load(OUT / "rhenitebank-local.npz") as g:
        for key, value in z.items():
            np.testing.assert_array_equal(value, g[key])
        z.update(live=g["ten_live"], k=g["ten_k"])
    with np.load(OUT / "refugegrid-local.npz") as b:
        ix = pd.MultiIndex.from_arrays([b[k] for k in ("r", "tick", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "v")])
        )
        assert ix.min() >= 0
        off = z["age"][:, None] + np.array([-32, -16, 0])
        loc = np.searchsorted(b["off"], off)
        np.testing.assert_array_equal(b["off"][loc], off)
        z["x"] = b["x"][ix[:, None], loc]
        z["seconds"] = (z["tick"] + z["age"] - b["start"][ix]) / 64
        z["pre"] = b["plant"][ix] > z["tick"] + z["age"]
    np.testing.assert_array_equal(z["x"][:, -1, :, 5] > 0, z["live"])
    missing = (z["x"][:, :, :, 5] == 0) & z["live"][:, None, :]
    print("gaps", missing.sum((0, 2)), missing.any((1, 2)).sum(), flush=True)
    z["x"] = np.where(missing[:, :, :, None], z["x"][:, 2:3], z["x"])
    print(len(ix), np.unique(z["age"], return_counts=True), flush=True)
    return development()[0], z


def build(d, z):
    if BANK.exists():
        return
    root = Path.home() / ".awpy"
    x = z["x"][:, -1]
    n = len(x)
    frame = d.iloc[z["r"]].reset_index(drop=True).assign(seconds=z["seconds"])
    smoke = clouds(frame)
    result = {key: np.zeros((n, 10, 10, 3), "f") for key in KEYS}
    old = z["age"] == 32
    with np.load(BANK.with_name("scapoliteview-local.npz")) as f:
        for key in ("r", "tick", "v", "live"):
            np.testing.assert_array_equal(z[key][old], f[key])
        for key in KEYS:
            result[key][old] = f[key]
    for name, ix in frame.groupby("map").indices.items():
        ix = ix[~old[ix]]
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        nav = root / "navs" / f"de_{name}.json"
        for start in range(0, len(ix), 1200):
            idx = ix[start : start + 1200]
            live = z["live"][idx]
            spot = probes(nav, x[idx], live)
            delta = spot - x[idx, :, None, :3]
            mag = np.linalg.norm(delta, axis=3)
            raw = z["x"][idx]
            current = raw[:, -1, :, :3] - raw[:, 0, :, :3]
            short = raw[:, -1, :, :3] - raw[:, 1, :, :3]
            still = 1.8 * (np.arange(9) == 0) - mag / 450
            weights = {}
            for key, v in dict(walk=current, reverse=-current, flat=current * 0, fresh=short * 2).items():
                tilt = (delta * v[:, :, None]).sum(3) / mag.clip(1) / 125
                weights[key] = softmax(still + 1.8 * tilt.clip(-1, 1), axis=2).astype("f")
            h, b, j = np.where(live[:, 5:, None] & live[:, None, :5])
            for m in range(0, len(h), 1200):
                q = slice(m, m + 1200)
                a = h[q]
                r = idx[a]
                i = b[q] + 5
                k = j[q]
                rays = sightlines(scene, smoke, r, spot[a, i], spot[a, k], x[r, i], x[r, k]).astype("f")
                for key in KEYS:
                    if key == "here":
                        pair = rays[:, 0, 0]
                    else:
                        w = weights[key]
                        pair = np.einsum("mabh,ma,mb->mh", rays, w[a, i], w[a, k])
                    result[key][r, i, k] = pair[:, [0, 1, 2]]
                    result[key][r, k, i] = pair[:, [0, 1, 3]]
        del mesh, scene, tri
        print(name, len(ix), flush=True)
    temp = BANK.with_suffix(".tmp.npz")
    np.savez(temp, **{k: z[k] for k in ("r", "tick", "v", "age", "live")}, **result)
    temp.replace(BANK)


def verify(t):
    with np.load(BANK) as f, np.load(BANK.with_name("scapoliteview-local.npz")) as prior:
        for key in ("r", "tick", "v", "age", "live"):
            np.testing.assert_array_equal(t[key], f[key])
        for key in KEYS:
            p = f[key]
            np.testing.assert_array_equal(p[t["age"] == 32], prior[key])
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1.00001
            assert (p[..., 2] <= p[..., 1] + 1e-5).all()
            assert (p[..., 1] <= p[..., 0] + 1e-5).all()
            assert not p[~t["live"]].any()
            assert not p.transpose(0, 2, 1, 3)[~t["live"]].any()
            np.testing.assert_allclose(p[:, :, :, :2], p.transpose(0, 2, 1, 3)[:, :, :, :2], atol=1e-6)
    print("verified", BANK, flush=True)


def samples(d, t):
    r = t["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, g = np.unique(demo, return_index=True, return_inverse=True)
    folds = {}
    with np.load(OUT / "rhenitebank-local.npz") as f:
        for s in ("strict", "teams", "maps"):
            tr, te = f["train_" + s], f["test_" + s]
            np.testing.assert_array_equal(tr, tr[:, idx][:, g])
            np.testing.assert_array_equal(te, te[:, idx][:, g])
            assert (te.sum(0) == 1).all() and not (tr & te).any()
            folds[s] = list(zip(tr[:, idx], te[:, idx], strict=True))
        y = f["ten_y"]
        life = f["ten_death"]
    live = t["live"]
    friends = (t["v"][:, None] // 5 == np.arange(10) // 5) & live & (np.arange(10) != t["v"][:, None])
    a, i = np.where(friends & t["pre"][:, None])
    k = t["k"][a]
    assert (i // 5 != k // 5).all()
    foe = np.arange(5) + (1 - i[:, None] // 5) * 5
    with np.load(PAIR) as f:
        dmg = f["damage"]
        frag = f["frag"]
        dealt = dmg[a, i].min(1)
        taken = dmg[a[:, None], foe, i[:, None] % 5].min(1)
        attacker = dmg[a, i, k % 5]
        loss = frag[a[:, None], foe, i[:, None] % 5].min(1)
        kill = frag[a, i].min(1)
    assert np.array_equal(y[a, i, 11], loss <= 128)
    assert np.array_equal(y[a, i, 8], (kill <= 128) & (life[a, i] > 128))
    positive = dealt < taken
    at = np.minimum(dealt, taken)
    close = y[a, i, 8] | y[a, i, 11]
    win = (t["v"][a] // 5 == 0) == d.win.to_numpy()[r[a]]
    truth = dict(
        deal=positive,
        take=taken < dealt,
        linked=positive & (attacker == dealt),
        hit_live=positive & (life[a, i] > 128),
        late=positive & (dealt >= 64),
        loss=y[a, i, 11],
        success=y[a, i, 8],
        trade=y[a, i, 10],
        contest=close,
        win=win,
    )
    timing = dict(
        deal=dealt,
        linked=dealt,
        take=taken,
        loss=loss,
        success=kill,
        contest=np.where(y[a, i, 11], loss, kill),
        first=at,
    )
    return a, i, g, folds, truth, timing


def pulses(t):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    when = t["tick"] + t["age"]
    n = len(when)
    pulses = np.zeros((n, 10, 2, 2), "f")
    later = np.full((n, 10), 999)
    rows, tick, source, _, gun, kind, _ = raw.T
    take = (source >= 0) & ((kind == 3) | ((kind == 2) & (gun == 1)))
    code = tick[take] + (rows[take].astype(np.int64) << 32)
    assert np.all(np.diff(code) >= 0)
    stream = source[take]
    action = kind[take]
    bound = when + (t["r"].astype(np.int64) << 32)
    lo, hi = np.searchsorted(code, [bound - 31, bound + 129])
    count = hi - lo
    h = np.repeat(np.arange(n), count)
    e = np.arange(len(h)) + (lo + count - count.cumsum())[h]
    age = bound[h] - code[e]
    at = age >= 0
    np.add.at(pulses, (h[at], stream[e[at]], age[at] // 16, action[e[at]] - 2), 1)
    fire = (~at) & (action[e] == 2)
    np.minimum.at(later, (h[fire], stream[e[fire]]), -age[fire])
    return np.log1p(pulses), later


def matrix(t, a, i, sound):
    live = t["live"]
    k = t["k"][a]
    v = t["v"][a]
    row = np.arange(len(a))
    n = len(live)
    idx = pd.MultiIndex.from_arrays([t[h] for h in ("r", "tick", "v", "age")])
    earliest = idx.get_indexer(pd.MultiIndex.from_arrays([t[h] for h in ("r", "tick", "v")] + [np.zeros(n, int)]))
    assert earliest.min() >= 0
    np.testing.assert_array_equal(live, live[earliest])
    eligible = live & (np.arange(10) != t["v"][:, None])
    peer = roll(eligible)[a, i]
    other = roll(live)[a, k]
    with np.load(PAIR) as z:
        edge = z["edge"]
    with np.load(OUT / "tourmalinitebank-local.npz") as z:
        access = z["access"][:, :, :, 0, 0]
    with np.load(BANK) as f:
        here = f["here"]
        walk = f["walk"]
        clear = here[a, i, :, 1].max(1)
    x = t["x"][:, -1]
    xyz = x[:, :, :3]
    ally = (np.arange(10) // 5 == i[:, None] // 5) & live[a] & (np.arange(10) != i[:, None])
    enemy = (np.arange(10) // 5 != i[:, None] // 5) & live[a]
    count = live.reshape(n, 2, 5).sum(2)
    dist = np.linalg.norm(xyz[a] - xyz[a, i, None], axis=2)
    reach = np.exp(-dist / 750)

    def state(slot):
        now = x[a, slot]
        delta = now[:, :3] - t["x"][a, 0, slot, :3]
        yaw = np.deg2rad(now[:, 3] - t["x"][a, 0, slot, 3])
        return np.c_[
            now[:, 5] / 100,
            now[:, 6] / 100,
            now[:, 7] / 5500,
            now[:, 8] > 0,
            now[:, 9:11],
            now[:, 14] > 0,
            np.linalg.norm(delta, axis=1) / 125,
            np.cos(yaw),
            np.sin(yaw),
            access[a, 2, slot],
            (access[a, 2, slot] - access[a, 0, slot]) * 10,
        ]

    foe = (1 - i[:, None] // 5) * 5 + np.arange(5)
    cols = [0, 1, 2, 5, 13, 15, 17, 19, 23, 24]
    incoming = edge[a[:, None], foe, i[:, None] % 5]
    prior = np.c_[
        edge[a, i, k % 5][:, cols], edge[a, k, i % 5][:, cols], edge[a, i].max(1)[:, cols], incoming.max(1)[:, cols]
    ]
    direct = np.c_[
        np.ones(len(a)),
        i // 5,
        count[a] / 4,
        t["seconds"][a] / 100,
        state(i),
        state(v),
        state(k),
        prior,
        reach[row, k],
        reach[row, v],
        (reach * enemy).max(1),
        (reach * ally).max(1),
    ]

    def path(p, b=a, slot=i, target=k):
        open_ = p[b, slot, :, 1]
        out = p[b, slot, :, 2]
        inc = p[b, :, slot, 2]
        support = live[b] & (np.arange(10) != slot[:, None]) & (np.arange(10) // 5 == slot[:, None] // 5)
        help_ = (support[:, :, None] * p[b, :, :, 2]).max(1)
        return (
            2
            * np.c_[
                open_.max(1),
                open_.sum(1) / 2,
                out.max(1),
                inc.max(1),
                out.sum(1) / 2,
                inc.sum(1) / 2,
                np.sort(inc, axis=1)[:, -2],
                (inc - out).max(1),
                (out - inc).max(1),
                np.minimum(out, inc).max(1),
                (inc * help_).max(1),
                open_[row, target],
                out[row, target],
                inc[row, target],
                help_[row, target],
            ]
        )

    # Replay emissions only. Approximate location at the pause.
    def cue(h):
        enemy_near = ((sound[a, :, h] * reach[:, :, None]) * enemy[:, :, None]).sum(1)
        own_team = (sound[a, :, h] * ally[:, :, None]).sum(1)
        return np.c_[sound[a, i, h], sound[a, k, h], sound[a, v, h], enemy_near, own_team]

    plain = np.c_[direct, path(here)]
    base = np.c_[plain, cue(0), cue(1)]
    extra = dict(
        walk=path(walk), peer=path(walk, slot=peer), swap=path(walk, target=other), past=path(walk, b=earliest[a])
    )
    extra["open"] = extra["walk"][:, :2]
    with np.load(BANK) as f:
        for key in ("fresh", "reverse", "flat"):
            extra[key] = path(f[key])

    # Which currently projected opening did a potential responder
    # just turn toward? Hold current positions fixed through the turn.
    def reaction(slot, second):
        x = t["x"]
        now = x[a, 2]
        line = now[:, :, :3] - now[row, slot, None, :3]
        unit = line / np.linalg.norm(line, axis=2, keepdims=True).clip(min=1)

        def alignment(at):
            yaw, pitch = np.deg2rad(x[a, at, slot, 3:5]).T
            aim = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
            dot = (unit * aim[:, None, :]).sum(2)
            return np.exp(-np.rad2deg(np.arccos(dot.clip(-1, 1))) / 20)

        old = alignment(second - 1)
        after = alignment(second)
        delta = after - old
        toward = walk[a, slot, :, 1]
        motion = x[a, second, slot, :3] - x[a, second - 1, slot, :3]
        advance = (unit * motion[:, None, :]).sum(2) / 62.5
        near = np.exp(-np.linalg.norm(line, axis=2) / 750)
        speed = np.linalg.norm(motion, axis=1) / 62.5
        sig = sound[a, :, 1]
        features = [speed, after[row, k], delta[row, k], advance[row, k]]
        for salience in (enemy * near, toward, toward * sig[:, :, 0], toward * sig[:, :, 1]):
            features.extend(
                [
                    (salience * delta).max(1),
                    (-salience * delta).max(1),
                    (salience * advance).max(1),
                    (-salience * advance).max(1),
                    (salience * after).max(1),
                ]
            )
        return np.column_stack(features)

    extra["turn"] = np.c_[extra["walk"], reaction(i, 2)]
    extra["prior_turn"] = np.c_[extra["walk"], reaction(i, 1)]
    extra["other_turn"] = np.c_[extra["walk"], reaction(peer, 2)]
    offset = extra["walk"].shape[1]
    t0 = extra["turn"]
    at = np.arange(t0.shape[1]) - offset
    extra["same_aim"] = t0[:, (at != 2) & ((at < 4) | ((at - 4) % 5 >= 2))]
    extra["same_move"] = t0[:, (at != 0) & (at != 3) & ((at < 4) | (~np.isin((at - 4) % 5, [2, 3])))]
    extra["no_sound_weight"] = t0[:, : offset + 14]
    extra["no_step_weight"] = t0[:, : offset + 19]
    extra["no_gun_weight"] = t0[:, (at < 14) | (at >= 19)]
    extra["no_step"] = extra["walk"]
    extra["no_gun"] = extra["walk"]
    frozen_index = pd.MultiIndex.from_arrays([a, i]).get_indexer(pd.MultiIndex.from_arrays([earliest[a], i]))
    assert frozen_index.min() >= 0
    extra["frozen"] = extra["walk"][frozen_index]
    extra["none"] = extra["walk"]
    extra["early"] = extra["walk"]
    return (
        base,
        extra,
        dict(all=a >= 0, blocked=clear == 0, quiet=(clear == 0) & ~sound[a, i, :, 0].any(1), choice=peer != i),
        frozen_index,
    )


def fit_models(t, g, folds, a, base, extras, y, frozen):
    # Same-source fits at each clock. Injury-only fit is additionally
    # evaluated later on contemporaneous and frozen inputs in held games.
    age = t["age"][a]
    fitlist = (0, 16, 32)
    target = np.column_stack(list(y.values())).astype(float)
    out = {s: {} for s in folds}
    terms = [("deal", "take"), ("success", "loss")]
    for name in ("static", *extras):
        x = base if name == "static" else np.c_[base, extras[name]]
        if name == "frozen":
            x = np.c_[base[frozen], extras[name]]
        if name in ("no_step", "no_gun"):
            take = 0 if name == "no_step" else 1
            x = np.c_[base[:, :-20], base[:, -20 + take :: 2], extras[name]]
        if name == "none":
            x = np.c_[base[:, :-20], extras[name]]
        if name == "early":
            x = np.c_[base[:, :-20], base[:, -10:], extras[name]]
        for s in out:
            out[s][name] = np.zeros_like(target)
        for h in fitlist:
            if h == 0 and name in ("past", "frozen"):
                for s in out:
                    out[s][name][age == 0] = out[s]["walk"][age == 0]
                continue
            m = age == h
            now = (
                folds
                if name
                in (
                    "static",
                    "walk",
                    "peer",
                    "reverse",
                    "past",
                    "frozen",
                    "turn",
                    "same_move",
                    "same_aim",
                    "no_sound_weight",
                )
                else {"strict": folds["strict"]}
            )
            if h == 0 and name in ("walk", "static"):
                result = ridge(x, target, m, g[a], now, 45, True)
                for s, p in result.items():
                    out[s][name + "_impact"] = p.clip(0.0001, 0.9999)
                    out[s][name][m] = out[s][name + "_impact"][m]
                continue
            grp = g[a[m]]
            used = np.unique(grp)
            compressed = {s: [(tr[used], te[used]) for tr, te in f if te[used].any()] for s, f in now.items()}
            result = ridge(x[m], target[m], m[m], np.searchsorted(used, grp), compressed, 45, True)
            for s, p in result.items():
                out[s][name][m] = p.clip(0.0001, 0.9999)
        if name in ("static", "walk", "peer", "flat", "past"):
            use = folds if name in ("static", "walk") else {"strict": folds["strict"]}
            for s in use:
                out[s][name + "_joint"] = out[s][name].copy()
            for positive, negative in terms:
                j = list(y).index(positive)
                k = list(y).index(negative)
                active = y[positive] | y[negative]
                for h in fitlist:
                    m = age == h
                    grp = g[a[m]]
                    used = np.unique(grp)
                    compressed = {s: [(tr[used], te[used]) for tr, te in f if te[used].any()] for s, f in use.items()}
                    answer = ridge(
                        x[m], target[m, j : j + 1], active[m], np.searchsorted(used, grp), compressed, 60, True
                    )
                    for s, p in answer.items():
                        joint = out[s][name + "_joint"]
                        prob = p[:, 0].clip(0.005, 0.995)
                        mass = (joint[m, j] + joint[m, k]).clip(0.001, 0.999)
                        joint[m, j] = prob * mass
                        joint[m, k] = (1 - prob) * mass
        print(name, flush=True)
    return out


def score(d, t, a, i, truth, timing, masks, out, later):
    r = t["r"][a]
    tick = t["tick"][a] + t["age"][a]
    age = t["age"][a]
    rows = []
    names = list(truth)
    labels = dict(truth)
    labels["exchange"] = truth["take"] | truth["deal"]
    labels["margin"] = truth["success"].astype(float) - truth["loss"]

    def p(z, key):
        if key == "exchange":
            return (z[:, names.index("take")] + z[:, names.index("deal")]).clip(max=1)
        if key == "margin":
            return z[:, names.index("success")] - z[:, names.index("loss")]
        return z[:, names.index(key)]

    for h in (0, 16, 32):
        for scope in ("all", "quiet"):
            mask = masks[scope] & (age == h)
            ci = bootstrap(d, r[mask])
            for split, pred in out.items():
                tasks = list(labels)
                if split != "strict" or scope != "all":
                    tasks = ["deal", "take", "success", "loss", "exchange", "margin"]
                for key in tasks:
                    target = labels[key][mask]
                    comparisons = [("walk", "static"), ("walk", "peer"), ("walk", "reverse")]
                    if h > 0:
                        comparisons.extend([("walk", "past"), ("walk", "frozen"), ("walk", "walk_impact")])
                    if key in ("deal", "take", "success", "loss", "margin"):
                        comparisons.extend([("walk_joint", "walk"), ("walk_joint", "static_joint")])
                    if split == "strict" and scope == "all":
                        comparisons.extend(
                            [
                                ("walk", ctrl)
                                for ctrl in ("swap", "open", "flat", "fresh", "none", "early", "no_step", "no_gun")
                            ]
                        )
                    if scope == "all" and split == "strict" and key in ("deal", "take", "exchange", "success", "loss"):
                        comparisons.extend([("turn", ctrl) for ctrl in ("walk", "prior_turn", "other_turn")])
                    if scope == "all" and key in ("deal", "exchange"):
                        comparisons.extend([("turn", ctrl) for ctrl in ("same_move", "same_aim", "no_sound_weight")])
                        if split != "strict":
                            comparisons.append(("turn", "walk"))
                        else:
                            comparisons.extend([("turn", ctrl) for ctrl in ("no_step_weight", "no_gun_weight")])
                    if scope != "all" and split != "strict":
                        comparisons = comparisons[:1]
                    for model, ref in comparisons:
                        if key not in ("deal", "success", "loss", "exchange") and ref not in ("static", "walk", "peer"):
                            continue
                        prob = p(pred[model], key)[mask]
                        baseline = p(pred[ref], key)[mask]
                        val = (prob - target) ** 2
                        rows.append(
                            dict(
                                split=split,
                                age=h,
                                scope=scope,
                                target=key,
                                model=model,
                                ref=ref,
                                n=len(val),
                                pred=prob.mean(),
                                rate=target.mean(),
                                brier=val.mean(),
                                **ci((baseline - target) ** 2 - val),
                            )
                        )
                if scope == "all" and split == "strict":
                    for key, alt in (("deal", "take"), ("success", "loss")):
                        keep = mask & (truth[key] | truth[alt])
                        ci_active = bootstrap(d, r[keep])
                        target = truth[key][keep]

                        def ratio(z, key=key, alt=alt, keep=keep):
                            x = p(z, key)[keep]
                            return x / (x + p(z, alt)[keep])

                        prob = ratio(pred["walk_joint"])
                        val = (prob - target) ** 2
                        for ref in ("static_joint", "peer_joint", "flat_joint", "past_joint"):
                            rows.append(
                                dict(
                                    split=split,
                                    age=h,
                                    scope="observed",
                                    target=key,
                                    model="walk_joint",
                                    ref=ref,
                                    n=len(val),
                                    pred=prob.mean(),
                                    rate=target.mean(),
                                    brier=val.mean(),
                                    **ci_active((ratio(pred[ref]) - target) ** 2 - val),
                                )
                            )
        # One forecast per round for each independent age/target/threshold.
        for split, pred in out.items():
            for key in ("deal", "success", "take", "contest", "clean"):
                if split != "strict" and key != "deal":
                    continue
                for name in ("static", "walk", "walk_joint", "turn"):
                    if key in ("contest", "clean") and name == "walk_joint":
                        continue
                    if split != "strict" and name != "walk":
                        continue
                    for cut in (0.04, 0.08, 0.12) if key == "clean" else (0.15, 0.30, 0.45):
                        prob = p(pred[name], key)
                        use = masks["quiet"] & (age == h) & (prob >= cut)
                        ids = first(r, tick, prob, use)
                        if not len(ids):
                            continue
                        hit = truth[key][ids]
                        wait = timing[key][ids][hit]
                        pre = np.minimum(later[a[ids], i[ids]], timing["first"][ids])
                        clean = hit & (pre >= 64) & (timing[key][ids] >= 64)
                        rows.append(
                            dict(
                                split=split,
                                age=h,
                                scope="quiet",
                                target=key,
                                model=name,
                                ref="first",
                                n=len(ids),
                                cut=cut,
                                pred=prob[ids].mean(),
                                rate=hit.mean(),
                                hits=hit.sum(),
                                late=(wait >= 64).sum(),
                                lead=np.median(wait) / 64 if len(wait) else np.nan,
                                clean=clean.sum(),
                                won=truth["win"][ids][hit].sum(),
                                trade=truth["trade"][ids][hit].sum(),
                                **bootstrap(d, r[ids])(hit - prob[ids]),
                            )
                        )
                        if split == "strict" and name in ("walk", "turn") and key == "deal" and cut == 0.3:
                            for group in (clean, ~hit):
                                q = ids[group]
                                if len(q):
                                    b = q[prob[q].argmax()]
                                    v = d.iloc[r[b]]
                                    print(
                                        name,
                                        h,
                                        v.pair,
                                        v["map"],
                                        v["round"],
                                        tick[b],
                                        "slot",
                                        i[b] + 1,
                                        "injured",
                                        t["v"][a[b]] + 1,
                                        "source",
                                        t["k"][a[b]] + 1,
                                        "p",
                                        round(prob[b], 3),
                                        "dealt",
                                        timing["deal"][b],
                                        "took",
                                        timing["take"][b],
                                        "shot",
                                        later[a[b], i[b]],
                                        "kill",
                                        timing["success"][b],
                                        "win",
                                        truth["win"][b],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "vesuvianiteview.csv", index=False, float_format="%.8f")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank-only", action="store_true")
    d, t = read()
    build(d, t)
    verify(t)
    if parser.parse_args().bank_only:
        return
    a, i, g, folds, y, times = samples(d, t)
    sound, later = pulses(t)
    y["clean"] = y["deal"] & (times["deal"] >= 64) & (later[a, i] >= 64)
    times["clean"] = times["deal"]
    base, extras, masks, frozen = matrix(t, a, i, sound)
    out = fit_models(t, g, folds, a, base, extras, y, frozen)
    score(d, t, a, i, y, times, masks, out, later)


if __name__ == "__main__":
    main()
