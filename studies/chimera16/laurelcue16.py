"""Laurel. A two-player firing clock before the first mutual injury.

Fixed primary before scoring. In development demos take a unique firearm
discharge with a living opponent who fired 1..8 ticks earlier. At least
three combined shots over ticks -15..0, no opposing firearm HP exchange
involving either in -31..0, no mutual damage earlier in the round. Require
32 ticks since freeze, preplant, both shooting angles within 20 degrees
of the other torso at the pause. Use first qualifying tick per T-CT pair
even if no further shot. Several pairs may share an actor or a pause.
Use spectator geometry. Neither a view nor intent is established.

Primary strict equal-pair three-class Brier of first pair gun HP damage
in +1..32 ticks. T first, CT first, or neither/tie. Base indicators of
current orientation, sampled wall and smoke, inventory proxies and recent
fire are held fixed. Age adds a four-state forecast of near-term firing
order using side and ticks since last shot. Sequence also uses the last
two observed inter-shot intervals per player. Compare the same models
for first pair hit by tick eight (Fast), or before exchanges involving
another player (Clean). Finish needs that first damaging player by +32
to kill that opponent with a firearm by +128. Retain further requires
no subsequent opposing gun trade by the victim's ally within 128 ticks.
Win scores both side probabilities. Future outcomes stop at round end.

As in Kauri, train a smoothed empirical tree for each player's next shot
time in +1..8 or later. Period adds a previous gap in 3..16 ticks, zero
bucket outside, to Age. Previous substitutes the earlier gap. Sequence
uses both. Wrong substitutes the other player's gaps with original age.
Transfer separately uses interval counts among all discharges in training
demos, conditional on making it through the elapsed ticks. The two actor
laws factorize to T firing first, CT first, tie, neither within 8 ticks.

Fit logistic C=.1 with training standardization for occurrence and T
direction given occurrence. Add firing forecasts to both logits. Within
each outer fold the training features remove their own series from clock
counts, including every smoothing level. Direct omits those forecasts.
Raw adds clipped gaps instead. Rich adds sequence to Raw. Weapon controls
named gun categories for the latest discharge, recording unknown where
simultaneous discharges have multiple possible weapons. No player IDs
are saved. Strict excludes teams, event and map. Teams permits map overlap.
Core and extra are sections of strict predictions. Series intervals
condition on fixed forecasts. Positive gain means lower summed Brier.
Ten-bin ECE uses class zero, always the T event. Calls use the first
round clock exceeding or equaling .5 for HP or .35 for Finish, then
highest directional probability, with lead always to first pair injury.

Prime local archives with arguments 0, 1, 2, then weapons. Default
command computes all metrics. Local prediction archive includes future
event ticks and results for replay reveal only. Development only.
"""

import sys

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from gaplivecache16 import FIELDS
from history16 import DEST, OUT, development, load_forecasts
from irokocue16 import logistic
from kauricue16 import eye, order, torso
from scipy.special import expit
from startcover16 import clouds, obscured
from teakcue16 import stats

RAW = OUT / "laurelcue_local"


def opportunities(r, events, start, plant):
    _, tick, src, dst, gun, kind, hp = events.T
    valid = (src >= 0) & (gun == 1)
    fire = valid & (kind == 2)
    hit = valid & (dst >= 0) & (src // 5 != dst // 5) & (kind == 0) & (hp > 0)
    death = (kind == 1) & (dst >= 0)
    died = np.full(10, np.inf)
    np.minimum.at(died, dst[death], tick[death])
    first = np.full((10, 10), np.inf)
    np.minimum.at(first, (src[hit], dst[hit]), tick[hit])
    fires = tick[fire]
    actors = src[fire]
    eligible = (fires >= start + 32) & (fires < plant) & ~pd.Series(fires).duplicated(keep=False).to_numpy()
    lag = fires[:, None] - fires[None]
    u, v = np.where(eligible[:, None] & (lag > 0) & (lag <= 8) & (actors[:, None] // 5 != actors[None] // 5))
    if not len(u):
        return np.empty((0, 4), int)
    t = fires[u]
    left = np.minimum(actors[u], actors[v])
    right = np.maximum(actors[u], actors[v])
    alive = (died[left] > t) & (died[right] > t)
    fresh = (first[left, right] > t) & (first[right, left] > t)
    age = t[:, None] - tick[None, hit]

    def busy(slot):
        touch = (src[None, hit] == slot[:, None]) | (dst[None, hit] == slot[:, None])
        return (touch & (age >= 0) & (age < 32)).any(1)

    enough = ((lag[u] >= 0) & (lag[u] < 16) & ((actors[None] == left[:, None]) | (actors[None] == right[:, None]))).sum(
        1
    ) >= 3
    keep = alive & fresh & enough & ~busy(left) & ~busy(right)
    return np.unique(np.c_[np.full(len(t), r), t, left, right][keep], axis=0)


def extraction(part):
    from fireclock16 import DemoParser, sources

    d = development()[0]
    demos = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    assert len(demos) == 83
    paths = {k: p for p, k in sources() if k in demos}
    RAW.mkdir(exist_ok=True)
    all_events = np.load(OUT / "popfire-local.npz")["events"]
    total = 0
    for h, k in enumerate(sorted(demos)):
        if h % 3 != part:
            continue
        path = RAW / f"{h}.npz"
        if path.exists():
            continue
        key = k.replace("/", "_")
        frame = d.iloc[demos[k]]
        bounds = np.load(OUT / "smokecenters_local" / f"{key}.npz")["rounds"]
        plant = np.load(DEST / "clock_local" / f"{key}.npy")[:, 0]
        jobs = []
        for no, g in frame.groupby("round"):
            r = g.index.min()
            lo, hi = np.searchsorted(all_events[:, 0], [r, r + 1])
            start = bounds[no - 1, 0]
            expiry = start + plant[no - 1] if np.isfinite(plant[no - 1]) else np.inf
            jobs.append(opportunities(r, all_events[lo:hi], start, expiry))
        q = np.vstack(jobs)
        if not len(q):
            np.savez(path, q=q, x=np.zeros((0, 10, len(FIELDS))), start=np.zeros(0, int))
            continue
        start = bounds[d["round"].to_numpy()[q[:, 0]] - 1, 0]
        parser = DemoParser(str(paths[k]))
        table = parser.parse_ticks(["team_num", *FIELDS], ticks=np.unique(np.r_[start, q[:, 1]]).tolist())
        table = table[table.team_num.isin([2, 3])].set_index(["tick", "steamid"]).sort_index()
        assert table.index.is_unique
        rosters = {}
        for when in np.unique(start):
            at = table.loc[when]
            at = at[at.health > 0]
            ids = sorted(at.index[at.team_num == 2]) + sorted(at.index[at.team_num == 3])
            assert len(ids) == 10
            rosters[when] = ids
        users = np.asarray([rosters[t] for t in start], np.uint64)
        idx = pd.MultiIndex.from_arrays([np.repeat(q[:, 1], 10), users.ravel()])
        x = table.reindex(idx)[FIELDS].fillna(0).to_numpy("f").reshape(len(q), 10, -1)
        np.savez(path, q=q, x=x, start=start)
        total += len(q)
        if h % 12 < 3:
            print(h, len(q), total, flush=True)
    print("done", part, total, flush=True)


def visibility(frame, x, i, j):
    from pathlib import Path

    from refugeline16 import rays
    from sight16 import TriangleMesh, rtcore_scene

    idx = np.arange(len(i))
    pose = np.stack([x[idx, i], x[idx, j]], axis=1)
    wall = np.zeros((len(i), 2))
    smoke = np.zeros((len(i), 2), bool)
    bank = clouds(frame)
    for k in (0, 1):
        smoke[:, k] = obscured(bank, idx, eye(pose[:, k]), torso(pose[:, 1 - k]))
    for arena, ix in frame.groupby("map").indices.items():
        path = Path.home() / ".awpy" / "tris" / f"de_{arena}.tri"
        tri = np.fromfile(path, dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for c in (0, 1):
            wall[ix, c] = rays(scene, pose[ix, c].astype("f"), pose[ix, 1 - c].astype("f")) / 4
        del mesh, scene, tri
    return wall, smoke


def assemble():
    d = development()[0]
    n = len(load_forecasts()[0])
    all_ = []
    for h in range(83):
        with np.load(RAW / f"{h}.npz") as f:
            all_.append(dict(f))
    x = np.concatenate([z["x"] for z in all_])
    records = np.concatenate([z["q"] for z in all_])
    start = np.concatenate([z["start"] for z in all_])
    r, tick, i, j = records.T
    idx = np.arange(len(x))
    alive = (x[idx, i, 5] > 0) & (x[idx, j, 5] > 0)
    aim = degrees(x)
    meet = alive & (aim[idx, i, j] <= 20) & (aim[idx, j, i] <= 20)
    first = ~pd.DataFrame(records[meet][:, [0, 2, 3]]).duplicated().to_numpy()
    ids = idx[meet][first]
    assert (i[ids] < 5).all() and (j[ids] >= 5).all()
    print("clocks", len(x), "missing", int((~alive).sum()), "mutual", meet.sum(), "selected", len(ids), flush=True)
    ids = ids[np.lexsort((j[ids], i[ids], tick[ids], r[ids]))]
    x, r, tick, i, j, start, aim = [a[ids] for a in (x, r, tick, i, j, start, aim)]
    assert not x[:, :, 13].any()
    frame = d.iloc[r].reset_index(drop=True)
    frame["seconds"] = (tick - start) / 64
    path = RAW / "visibility.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["q"], np.c_[r, tick, i, j])
            wall, smoke = f["wall"], f["smoke"]
    else:
        wall, smoke = visibility(frame, x, i, j)
        np.savez(path, q=np.c_[r, tick, i, j], wall=wall, smoke=smoke)
    flag = {}
    for key, exclude in (("strict", True), ("teams", False)):
        train, test = zip(*partners(d, r, n, "both", exclude), strict=True)
        flag[key] = (np.stack(train), np.stack(test))
        assert (np.stack(test).sum(0) == 1).all()
    return dict(
        frame=frame,
        r=r,
        tick=tick,
        start=start,
        i=i,
        j=j,
        wall=wall,
        smoke=smoke,
        x=x,
        aim=aim,
        core=r < n,
        flags=flag,
        k=np.arange(len(r)),
    )


def annotate(z):
    """Reconstruct prior discharge clocks and separately label future events."""
    m = len(z["r"])
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    ages = np.full((m, 2, 3), 999, int)
    count = np.zeros((m, 2, 3), int)
    shots = np.full((m, 2), 999, int)
    damage = shots.copy()
    kill = shots.copy()
    next_other = np.full(m, 999, int)
    other_any = next_other.copy()
    ret = kill.copy()
    for h, (i, j, t, l, b) in enumerate(zip(z["i"], z["j"], z["tick"], lo, hi, strict=True)):
        _, clock, src, dst, gun, kind, hp = raw[l:b].T
        lag = clock - t
        shot = (kind == 2) & (gun == 1) & (src >= 0)
        opp = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1)
        hit = opp & (kind == 0) & (hp > 0)
        death = opp & (kind == 1)
        involved = (src == i) | (src == j) | (dst == i) | (dst == j)
        pair = ((src == i) & (dst == j)) | ((src == j) & (dst == i))
        assert not (hit & pair & (lag <= 0)).any()
        assert not (hit & involved & (lag > -32) & (lag <= 0)).any()
        assert (shot & (lag == 0)).sum() == 1
        next_other[h] = lag[(lag > 0) & hit & involved & ~pair].min(initial=999)
        other_any[h] = lag[(lag > 0) & hit & ~pair].min(initial=999)
        for side, (a, v) in enumerate(((i, j), (j, i))):
            ticks = np.unique(-lag[shot & (src == a) & (lag > -64) & (lag <= 0)])
            ages[h, side, : min(3, len(ticks))] = ticks[:3]
            count[h, side] = [(ticks < 16).sum(), (ticks < 32).sum(), len(ticks)]
            post = (src == a) & (lag > 0)
            shots[h, side] = lag[post & shot].min(initial=999)
            damage[h, side] = lag[post & hit & (dst == v)].min(initial=999)
            kill[h, side] = lag[post & death & (dst == v)].min(initial=999)
            if kill[h, side] <= 128:
                ret[h, side] = (
                    lag[death & (dst == a) & (src != v) & (lag > kill[h, side])].min(initial=999) - kill[h, side]
                )
    order_ = np.sort(ages[:, :, 0], 1)
    assert (order_[:, 0] == 0).all() and (order_[:, 1] >= 1).all() and (order_[:, 1] <= 8).all()
    assert (count[:, :, 0].sum(1) >= 3).all()
    z.update(
        ages=ages,
        count=count,
        shots=shots,
        damage=damage,
        kill=kill,
        ret=ret,
        next_other=next_other,
        other_any=other_any,
    )
    z["period"] = ages[:, :, 1] - ages[:, :, 0]


def design(z):
    x = z["x"]
    idx = z["k"]
    i, j = z["i"], z["j"]
    angle = z["aim"]
    live = x[:, :, 5] > 0
    slot = np.arange(10)
    gap = x[idx, i, :3] - x[idx, j, :3]
    dist = np.linalg.norm(gap, axis=1)
    base = [np.c_[z["frame"].seconds.to_numpy(), dist, np.exp(-dist / 600), abs(gap[:, 2])]]
    angles = []
    for c, (a, b) in enumerate(((i, j), (j, i))):
        actor = x[idx, a]
        mates = (slot // 5 == a[:, None] // 5) & live
        pals = mates & (slot != a[:, None])
        error = angle[idx, a, b]
        angles.append(error)
        aiming = np.exp(-error / 4)
        wall = z["wall"][:, c]
        smoke = z["smoke"][:, c]
        age = z["ages"][:, c, 0]
        another = (pals * np.exp(-angle[idx, :, b] / 8)).max(1)
        base.append(
            np.c_[
                mates.sum(1),
                (x[:, :, 5] * mates).sum(1),
                (x[:, :, 7] * mates).sum(1),
                actor[:, 5:8],
                actor[:, 8] == 0,
                actor[:, 9:12],
                actor[:, 14] > 0,
                error,
                aiming,
                np.exp(-error),
                another,
                wall,
                smoke,
                (wall > 0) * ~smoke * aiming,
                z["count"][:, c],
                age,
                age == 0,
            ]
        )
    f = np.concatenate(base, axis=1).astype(float)
    assert np.isfinite(f).all()
    z["angles"] = np.stack(angles, 1)
    z["face"] = z["angles"].max(1) < 5
    return f


def first(damage, limit=32):
    a, b = damage.T
    return np.select([(a < b) & (a <= limit), (b < a) & (b <= limit)], [0, 1], default=2)


def outcomes(z):
    hp = first(z["damage"])
    lead = z["damage"].min(1)
    clean = np.where(lead >= z["next_other"], 2, hp)
    finish = np.where((hp == first(z["kill"], 128)) & (hp != 2), hp, 2)
    retain = np.where((finish < 2) & (z["ret"].min(1) > 128), finish, 2)
    return dict(
        hp=hp, clean=clean, finish=finish, retain=retain, win=z["frame"].win.to_numpy(int), fast=first(z["damage"], 8)
    )


def probability_trees(z):
    """Conditional clock counts and a wrong-player lookup holding lag fixed."""
    n = len(z["r"])
    sr = pd.factorize(z["frame"].series)[0]
    group = np.repeat(sr, 2)
    target = z["shots"].ravel().clip(1, 9) - 1
    age = z["ages"][:, :, 0].ravel()
    ident = np.tile(np.arange(2), n) * 10 + age
    p = z["period"].ravel()
    b = (z["ages"][:, :, 2] - z["ages"][:, :, 1]).ravel()
    p = np.where((p >= 3) & (p <= 16), p, 0)
    b = np.where((b >= 3) & (b <= 16), b, 0)
    swap_p = p.reshape(n, 2)[:, ::-1].ravel()
    swap_b = b.reshape(n, 2)[:, ::-1].ravel()
    nodes = dict(
        age=(ident, ident),
        period=(17 * ident + p, 17 * ident + swap_p),
        previous=(17 * ident + b, 17 * ident + swap_b),
        sequence=((17 * ident + p) * 17 + b, (17 * ident + swap_p) * 17 + swap_b),
    )

    def encode(a, b):
        index, values = pd.factorize(np.r_[a, b])
        return index, index[: len(a)] * 9 + target, len(values) * 9

    lookup = {key: (encode(v, w), encode(v * 10000 + group, w * 10000 + group)) for key, (v, w) in nodes.items()}
    pool = firing_prior(z)

    def law(train):
        include = np.repeat(train, 2)

        def histogram(meta):
            index, codes, length = meta
            return np.bincount(codes[include], minlength=length).reshape(-1, 9)[index]

        distributions = {}
        scores = {}
        for key, (node, series) in lookup.items():
            count = histogram(node) - histogram(series)
            if key == "age":
                prob = count + 0.25
            else:
                prob = count + 20 * distributions["period" if key == "sequence" else "age"]
            prob = prob / prob.sum(1, keepdims=True)
            distributions[key] = prob
            u, v = prob.reshape(2 * n, 2, 9).transpose(1, 0, 2)
            fast = (u * (1 - v.cumsum(1))).sum(1)
            slow = (v * (1 - u.cumsum(1))).sum(1)
            tie = (u[:, :8] * v[:, :8]).sum(1)
            out = np.c_[fast, slow, tie, u[:, 8] * v[:, 8]]
            assert np.allclose(out.sum(1), 1)
            scores[key] = out[:n]
            if key == "sequence":
                scores["wrong"] = out[n:]
        u, v = pool(train).reshape(n, 2, 9).transpose(1, 0, 2)
        fast = (u * (1 - v.cumsum(1))).sum(1)
        slow = (v * (1 - u.cumsum(1))).sum(1)
        scores["transfer"] = np.c_[fast, slow, (u[:, :8] * v[:, :8]).sum(1), u[:, 8] * v[:, 8]]
        return scores

    return law


def binary(features, truth, train, test):
    coef = logistic(features[train], truth[train])
    return expit(features[test] @ coef)


def model(z, base, y, panel):
    law = probability_trees(z)
    n = len(base)
    scores = {}
    labels = ["hp", "win", "finish", "clean", "fast", "retain"] if panel == "strict" else ["hp", "finish", "win"]
    raw = np.c_[z["period"].clip(max=16), (z["ages"][:, :, 2] - z["ages"][:, :, 1]).clip(max=16)]
    gun = names(z)
    for train, test in zip(*z["flags"][panel], strict=True):
        clocks = law(train)
        for name, q in clocks.items():
            scores.setdefault("order", {}).setdefault(name, np.full((n, 4), np.nan))[test] = q[test]

        def add(q):
            return np.c_[q[:, :3], (q[:, 0] - q[:, 1]) * z["face"]]

        blocks = {name: np.c_[base, add(q)] for name, q in clocks.items()}
        blocks["direct"] = base
        blocks["raw"] = np.c_[base, raw]
        blocks["rich"] = np.c_[base, raw, add(clocks["sequence"])]
        blocks["weapon"] = np.c_[base, gun, add(clocks["age"])]
        blocks["weapon_sequence"] = np.c_[base, gun, add(clocks["sequence"])]
        for name, design in blocks.items():
            mu = design[train].mean(0)
            sd = design[train].std(0)
            f = np.c_[np.ones(n), (design - mu) / np.where(sd < 1e-8, 1, sd)]
            for key in labels:
                if key != "hp" and name not in ("sequence", "age", "direct", "transfer"):
                    continue
                target = y[key]
                if key == "win":
                    p = binary(f, target, train, test)
                    out = np.c_[p, 1 - p]
                else:
                    any_hit = target < 2
                    event = binary(f, any_hit, train, test)
                    direction = binary(f, target == 0, train & any_hit, test)
                    out = np.c_[event * direction, event * (1 - direction), 1 - event]
                scores.setdefault(key, {}).setdefault(name, np.full((n, out.shape[1]), np.nan))[test] = out
    for bank in scores.values():
        for v in bank.values():
            assert np.isfinite(v).all() and np.allclose(v.sum(1), 1)
    return scores


def prepare():
    z = assemble()
    annotate(z)
    x = design(z)
    y = outcomes(z)
    y["order"] = order(z)
    return z, x, y


def weapons():
    """Use only discharges with a uniquely known gun name at the tick."""
    from fireclock16 import GUNS, DemoParser, sources

    d = development()[0]
    frame = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    paths = {k: p for p, k in sources() if k in frame}
    assert len(frame) == 83
    for h, k in enumerate(sorted(frame)):
        where = RAW / f"gun-{h}.npz"
        if where.exists():
            continue
        data = DemoParser(str(paths[k])).parse_event("weapon_fire")
        data["weapon"] = data.weapon.str.removeprefix("weapon_")
        grp = data[data.weapon.isin(GUNS)].groupby("tick").weapon
        available = grp.nunique() == 1
        table = grp.first().loc[available]
        np.savez(where, tick=table.index.to_numpy(int), weapon=table.to_numpy(str))
        if h % 8 == 0:
            print("gun", h, flush=True)


def firing_prior(z):
    """Transfer from every firearm discharge of training demos only."""
    d = development()[0]
    log = np.load(OUT / "popfire-local.npz")["events"]
    rounds, ticks, slots = log[(log[:, 4] == 1) & (log[:, 5] == 2) & (log[:, 2] >= 0), :3].T
    # At most one discharge per player and tick.
    rounds, slots, ticks = np.unique(np.c_[rounds, slots, ticks], axis=0).T
    delta = np.diff(ticks)
    gap = np.where((np.diff(rounds) == 0) & (np.diff(slots) == 0), delta, 999)
    last = np.r_[999, gap]
    period = np.where((last >= 3) & (last <= 16), last, 0)
    previous = np.where(period > 0, np.r_[0, period[:-1]], 0)
    wait = np.r_[gap, 999].clip(1, 17) - 1
    codes = d.series.astype(str) + "/" + d.demo
    ix, lookup = pd.factorize(codes)
    hist = np.bincount(
        (ix[rounds] * 289 + 17 * period + previous) * 17 + wait, minlength=len(lookup) * 289 * 17
    ).reshape(len(lookup), 289, 17)
    demo = ix[z["r"]]
    series = pd.factorize(z["frame"].series)[0]
    own = np.repeat(series, 2)
    active = np.where((z["period"] >= 3) & (z["period"] <= 16), z["period"], 0).ravel()
    b = (z["ages"][:, :, 2] - z["ages"][:, :, 1]).ravel()
    older = np.where((active > 0) & (b >= 3) & (b <= 16), b, 0)
    node = 17 * active + older
    age = z["ages"][:, :, 0].ravel()
    key = age[:, None] + np.arange(8)

    def raw(train):
        index, where = np.unique(demo[train], return_index=True)
        share = np.zeros((series.max() + 1, 289, 17), int)
        np.add.at(share, series[train][where], hist[index])
        counts = share.sum(0)[node] - share[own, node]
        f = counts + 0.125
        wait = np.take_along_axis(f, key, 1)
        full = (f * (np.arange(17) >= age[:, None])).sum(1)
        conditional = np.c_[wait, full - wait.sum(1)] / full[:, None]
        return conditional

    return raw


def names(z):
    d = development()[0]
    demo = d.series.astype(str) + "/" + d.demo
    keys = sorted(demo.unique())
    targets = z["tick"][:, None] - z["ages"][:, :, 0]
    guns = np.full(targets.shape, "unknown", dtype="<U32")
    for k, ix in pd.Series(demo.iloc[z["r"]].to_numpy()).groupby(demo.iloc[z["r"]].to_numpy()).indices.items():
        with np.load(RAW / f"gun-{keys.index(k)}.npz") as f:
            lookup = pd.Series(f["weapon"], index=f["tick"])
            guns[ix] = lookup.reindex(targets[ix].ravel()).fillna("unknown").to_numpy().reshape(-1, 2)
    z["guns"] = guns
    types = [
        "ak47",
        "m4a1_silencer",
        "m4a1",
        "aug",
        "famas",
        "galilar",
        "mp9",
        "mac10",
        "glock",
        "usp_silencer",
        "deagle",
        "unknown",
    ]
    return np.concatenate([guns == key for key in types], axis=1)


def measure(z, panel, y, preds, rows):
    frame = z["frame"]
    groups = dict(
        all=np.ones(len(frame), bool),
        core=z["core"],
        extra=~z["core"],
        first=~frame.duplicated(["series", "demo", "round"]).to_numpy(),
        close=z["face"],
        clear=((z["wall"] > 0) & ~z["smoke"]).all(1),
        known=(z["guns"] != "unknown").all(1),
        active=((z["period"] >= 3) & (z["period"] <= 16) & (z["ages"][:, :, 0] < z["period"])).all(1),
    )
    for key, bank in preds.items():
        labels = 1 - y[key] if key == "win" else y[key]
        targets = np.eye(next(iter(bank.values())).shape[1])[labels]
        main = [("age", "sequence")]
        controls = [("age", "transfer"), ("sequence", "transfer")]
        if key in ("order", "hp"):
            controls.extend([("period", "sequence"), ("wrong", "sequence"), ("previous", "sequence")])
        if key != "order":
            controls.append(("direct", "sequence"))
        if key == "hp":
            controls.extend([("raw", "rich"), ("weapon", "weapon_sequence")])
        for scope, sel in groups.items():
            if scope != "all" and (panel != "strict" or key not in ("hp", "order")):
                continue
            f = frame.iloc[sel]
            t = targets[sel]

            def scores(v, t=t):
                return (
                    ((v - t) ** 2).sum(1),
                    -np.log((v * t).sum(1).clip(1e-12)).mean(),
                    (v.argmax(1) == t.argmax(1)).mean(),
                    abs(np.bincount((10 * v[:, 0]).astype(int).clip(0, 9), v[:, 0] - t[:, 0])).sum() / len(t),
                )

            for ref, name in main + (controls if scope == "all" else []):
                p0 = bank[ref][sel]
                p = bank[name][sel]
                b, n0, a0, e0 = scores(p0)
                v, n, a, e = scores(p)
                rows.append(
                    dict(
                        task=key,
                        split=panel,
                        scope=scope,
                        ref=ref,
                        model=name,
                        n=len(f),
                        series=f.series.nunique(),
                        rounds=f.drop_duplicates(["series", "demo", "round"]).shape[0],
                        rate=t[:, 0].mean(),
                        forecast=p[:, 0].mean(),
                        base=b.mean(),
                        score=v.mean(),
                        gain=(b - v).mean(),
                        ref_nll=n0,
                        nll=n,
                        ref_acc=a0,
                        accuracy=a,
                        ref_ece=e0,
                        ece=e,
                        **stats(f, b - v),
                    )
                )


def audit(z, y, p, rows):
    start = z["ages"][:, :, 0]
    active = ((z["period"] >= 3) & (z["period"] <= 16) & (start < z["period"])).all(1)
    wait = z["period"] - start
    seq = p["order"]["sequence"]
    gap = seq[:, 0] - seq[:, 1]
    hp = y["hp"]
    cases = dict(
        all=hp >= 0,
        opening=start[:, 0] == 0,
        reply=start[:, 1] == 0,
        due_t=active & (wait[:, 0] < wait[:, 1]),
        due_ct=active & (wait[:, 0] > wait[:, 1]),
        favor_t=gap >= 0.5,
        favor_ct=gap <= -0.5,
        actual_t=y["order"] == 0,
        actual_ct=y["order"] == 1,
        first_t=hp == 0,
        first_ct=hp == 1,
    )
    for name, m in cases.items():
        rows.append(
            dict(
                task="audit",
                scope=name,
                n=m.sum(),
                series=z["frame"].series[m].nunique(),
                first_t=(hp[m] == 0).sum(),
                first_ct=(hp[m] == 1).sum(),
                no_unique=(hp[m] == 2).sum(),
                t_shot=(y["order"][m] == 0).sum(),
                ct_shot=(y["order"][m] == 1).sum(),
                t_convert=(y["finish"][m] == 0).sum(),
                ct_convert=(y["finish"][m] == 1).sum(),
                t_stay=(y["retain"][m] == 0).sum(),
                ct_stay=(y["retain"][m] == 1).sum(),
                t_win=y["win"][m].mean(),
            )
        )
    for key in ("hp", "finish"):
        for name in ("age", "sequence", "transfer", "direct"):
            v = p[key][name][:, :2]
            best = v.max(1)
            threshold = 0.5 if key == "hp" else 0.35
            ok = np.flatnonzero(best >= threshold)
            idx = ok[np.lexsort((z["j"][ok], z["i"][ok], -best[ok], z["tick"][ok], z["r"][ok]))]
            choice = idx[np.unique(z["r"][idx], return_index=True)[1]]
            chosen = v[choice].argmax(1)
            yes = chosen == y[key][choice]
            shot = z["damage"][choice, chosen][yes]
            rows.append(
                dict(
                    task=key + "_call",
                    scope="first",
                    model=name,
                    n=len(choice),
                    hits=yes.sum(),
                    rate=yes.mean(),
                    forecast=best[choice].mean(),
                    median_lead=np.median(shot) / 64,
                    quarter=(shot >= 16).sum(),
                    converted=(chosen == y["finish"][choice]).sum(),
                )
            )


def main():
    z, x, y = prepare()
    rows = []
    for panel in ("strict", "teams"):
        pred = model(z, x, y, panel)
        print(panel, flush=True)
        measure(z, panel, y, pred, rows)
        if panel == "strict":
            audit(z, y, pred, rows)
            fields = {
                k: z[k] for k in ("r", "tick", "i", "j", "ages", "angles", "damage", "shots", "kill", "ret", "guns")
            }
            fields.update({key + "_" + name: v for key, bank in pred.items() for name, v in bank.items()})
            np.savez(OUT / "laurelcue-local.npz", **fields)
    f = pd.DataFrame(rows)
    print(
        f.query("scope=='all' and ref=='age' and split=='strict'")[
            ["task", "model", "base", "score", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )
    f.to_csv(OUT / "laurelcue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "weapons":
        weapons()
    elif len(sys.argv) > 1:
        extraction(int(sys.argv[1]))
    else:
        main()
