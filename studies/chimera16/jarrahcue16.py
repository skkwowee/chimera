"""Jarrah. Forecast a silent player's next shot from opposing gunfire.

Fixed primary before scoring. One vote per living actor with no firearm
discharge over ticks -63..0 at regular preplant development pauses. Name
the closest in angular error among living opponents screened by estimated
smoke with at least one static wall ray open. No viewport restriction.
First firearm discharge in ticks 1..64 by the actor, regardless of target.
Keep early deaths and round ends as misses absent a shot. Compare strict
held Brier from Base against Source. Exclude map, event and both teams.
Other refit panels overlap. Series intervals hold forecasts fixed.

Control present and prior alignment, current health, activity, alternate
sightlines, flash, readiness, smoke count, age and geometry, side shot
counts in each preceding half second, and whether the named enemy already
injured the actor. Source adds that enemy's discharge in ticks -31..0
and alignment toward the actor at the latest discharge. Approximate with
poses sampled every eight ticks, preceding or on the emission, using
current duck. Earlier uses -63..-32. Wrong substitutes the next best
aligned living enemy regardless of screening or wall. Buddy points at
the best aligned alternative living teammate of the actor from the
enemy's view, falling back to the actor. Both includes Wrong and Earlier.
Full adds Source to Both. Report adds the bare firing indicator to Base.
Fold-local standardized ridge logistic C=.1, positive gain lowers Brier.

Ready requires a first shot at ticks 32..128. Named and Under require
opposing firearm damage to and from the named player within 192 ticks.
Hit counts outgoing damage on any opposing player through tick 192.
Pointed requires the first shot by tick 64 and its recorded angle within
ten degrees of the enemy torso frozen at the pause. It cannot establish
who was targeted or where a bullet went. Neither cues nor geometry imply
actual perception, awareness, communication or intentional return fire.

Audit counts actors firing by tick 64 as hits. Series intervals on audit
rows cover conditional fractions aligned within ten degrees among these
shooters. Aligned_emission substitutes the enemy position at the last
recent emission. Exact counts damage on the named opponent by tick 64.
Quiet requires no current view of any enemy, no view of the named source
at either of the last two half-second samples and no opposing gun injury
in that second. Dark adds reverse smoke and youngest crossing aged 1..<18.
Other_only requires shots by the alternative and silence of named source.
Own_only reverses these conditions. Neither and New refer to the named
player's two consecutive half seconds only. Away exceeds ten degrees now.
Alerts use the leading actor at the first qualifying pause per round.
Volume100 sets thresholds retrospectively from held round maxima.

Run with 0, 1, 2 sequentially then repair to cache anonymous local firing
poses for the retrospective audit. Repair uses freeze rosters to resolve
ambiguous simultaneous discharges for missing audit rows. Run without
arguments for forecasts and aggregates. No cached shot pose enters any
forecast. The exact poses are used in reveals and for Pointed labels only.
"""

import sys

import numpy as np
import pandas as pd
from competition16 import degrees
from ebonycue16 import events
from history16 import OUT, development
from islegrid16 import SPLITS
from teakcue16 import crossing, predict, stats

FILE = OUT / "jarrahcue-events-local.npz"
FIELDS = ["X", "Y", "Z", "yaw", "pitch", "duck_amount"]


def extract(shard):
    """Cache only local slot, relative development ID, tick and pose."""
    from fireclock16 import GUNS, DemoParser, sources

    d = development()[0]
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    assert len(groups) == 83
    paths = {k: p for p, k in sources() if k in groups}
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    gun = raw[(raw[:, 5] == 2) & (raw[:, 4] == 1) & (raw[:, 2] >= 0)]
    archive = {}
    if FILE.exists():
        with np.load(FILE) as f:
            archive = dict(f)
    for loc, name in enumerate(sorted(groups)):
        if loc % 3 != shard:
            continue
        key = str(loc)
        if key in archive:
            continue
        frame = d.iloc[groups[name]]
        with np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz")) as f:
            bounds = f["rounds"]
        z = DemoParser(str(paths[name])).parse_event("weapon_fire", player=FIELDS)
        z = z[z.weapon.str.removeprefix("weapon_").isin(GUNS)]
        blocks = []
        for rnd, group in frame.groupby("round"):
            first = group.index.min()
            start, stop = bounds[rnd - 1]
            use = z[(z.tick >= start) & (z.tick <= stop)]
            lo, hi = np.searchsorted(gun[:, 0], [first, first + 1])
            ticks, actors = gun[lo:hi, 1:3].T
            if not len(ticks):
                continue
            # Infer the anonymous actor for each user only within the
            # current round from unique emissions on the reference tape.
            assert np.array_equal(np.sort(use.tick.to_numpy()), ticks)
            single = ~pd.Series(ticks).duplicated(keep=False).to_numpy()
            mapping = dict(zip(ticks[single], actors[single], strict=True))
            by_player = use.user_steamid
            known = use.tick.map(mapping)
            links = known.groupby(by_player).nunique()
            assert (links <= 1).all()
            ids = known.groupby(by_player).max().dropna()
            assert ids.is_unique
            slot = by_player.map(ids).fillna(-1).to_numpy(int)
            matched = slot >= 0
            pose = use[["user_" + field for field in FIELDS]].to_numpy(float)
            assert np.isfinite(pose).all()
            k = use.tick.to_numpy(int)
            assert np.isin(k[matched] * 10 + slot[matched], ticks * 10 + actors).all()
            blocks.append(np.c_[np.full(len(k), first), k, slot, pose][matched])
        archive[key] = np.vstack(blocks)
        if len(archive) % 8 == 0:
            np.savez(FILE, **archive)
            print("demos", len(archive), flush=True)
    np.savez(FILE, **archive)
    print("completed", shard, len(archive), flush=True)


def world():
    d, h = development()[:2]
    with np.load(OUT / "islegrid-local.npz") as f:
        r = f["r"]
        flags = {s: (f[s + "_train"], f[s + "_test"]) for s in SPLITS}
    with np.load(OUT / "estuarygrid-local.npz") as f:
        np.testing.assert_array_equal(r, f["row"])
        data = {k: f[k] for k in ("tick", "r", "emit", "damage", "start", "remaining")}
    frame = d.iloc[r].reset_index(drop=True)
    np.testing.assert_array_equal(data["tick"], data["start"] + 64 * frame.seconds.to_numpy())
    shots = data["emit"][:, :, :, 0]
    x = h[r, -1]
    previous = h[r, -2]
    live = x[:, :, 5] > 0
    assert (live <= (h[r, -3, :, 5] > 0)).all()
    with np.load(OUT / "pastview-local.npz") as f:
        screen = f["smoke"][r, -1]
        view = f["possible"][r, -3:]
        flash = f["flash"][r, -1]
    wall = np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1].any(-1)
    side = np.arange(10) // 5
    opp = side[:, None] != side
    can = live[:, None, :] & live[:, :, None] & opp
    silent = ~shots.any(1)
    choices = can & silent[:, :, None] & wall & screen
    angle = degrees(x)
    k, i = np.where(choices.any(2))
    j = np.where(choices, angle, np.inf).argmin(2)[k, i]
    assert choices[k, i, j].all()
    slots = np.arange(10)

    def competitor(mask, a):
        valid = mask & (slots != a[:, None])
        p = np.where(valid, angle[k, i], np.inf).argmin(1)
        return np.where(valid.any(1), p, a)

    other = competitor(can[k, i], j)
    buddy_mask = live[k] & (side == side[i, None]) & (slots != i[:, None])
    buddy = np.where(buddy_mask, angle[k, j], np.inf).argmin(1)
    buddy = np.where(buddy_mask.any(1), buddy, i)
    cloud = np.zeros(len(k), int)
    age = np.full(len(k), np.inf)
    gap = np.ones(len(k))
    selected = np.full(screen.shape, -1, int)
    selected[k, i, j] = np.arange(len(k))
    e = events(frame)
    e = e[(e[:, 1] < 23) & (e[:, 6] == 0)]
    for a in range(0, len(e), 2048):
        b = e[a : a + 2048]
        row = b[:, 0].astype(int)
        blocked, radial, _ = crossing(x[row], b[:, 3:6])
        chosen = selected[row]
        l, u, v = np.where(blocked & (chosen >= 0))
        idx = chosen[l, u, v]
        np.add.at(cloud, idx, 1)
        np.minimum.at(age, idx, b[l, 1])
        np.minimum.at(gap, idx, radial[l, u, v])
    assert (cloud > 0).all()
    assert not view[k, -1, i, j].any()
    with np.load(OUT / "fireclock-local.npz") as f:
        np.testing.assert_array_equal(f["counts"][r, -2:], shots)
        past = f["counts"][r, :2].sum(1)
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        link = i * 5 + j % 5
        state = f["state"][k, link]
        cue = f["cue"][k, link]
    aim = np.exp(-angle / 20)
    lag = np.exp(-degrees(previous) / 20)
    np.testing.assert_allclose(state[:, 2], aim[k, i, j], atol=1e-6)
    np.testing.assert_allclose(state[:, 3], aim[k, j, i], atol=1e-6)
    nearby = (view[k, -1, i] & opp[i]).any(1)
    earlier = view[k, :-1, i, j].any(1)
    hurt = data["damage"][k].sum(1)[np.arange(len(k)), :, i]
    incoming = hurt[np.arange(len(k)), j] > 0
    teams = shots[k].reshape(len(k), 2, 2, 5).sum(3)
    counts = np.log1p(teams.reshape(len(k), 4))
    soft = (age[:, None] + np.arange(1, 65) / 64 - 20).clip(0, 1).mean(1)
    exposed = can[k, i] & view[k, -1, i]
    distance = np.linalg.norm(x[k, i, :3] - x[k, j, :3], axis=1)
    root = data["r"][k]
    tick = data["tick"][k]
    return dict(
        frame=frame.iloc[k].reset_index(drop=True),
        k=k,
        i=i,
        j=j,
        other=other,
        buddy=buddy,
        r=r[k],
        root=root,
        tick=tick,
        flags=flags,
        x=x[k],
        age=age,
        cloud=cloud,
        gap=gap,
        soft=soft,
        count=choices[k, i].sum(1),
        distance=distance,
        theta=angle[k, i, j],
        state=state,
        counts=counts,
        observed=exposed.any(1),
        open_aim=(exposed * aim[k, i]).max(1),
        other_aim=(exposed * aim[k, :, i]).max(1),
        shots=shots[k],
        nearby=nearby,
        earlier=earlier,
        incoming=incoming,
        hurt=hurt.sum(1),
        past=past[k, i],
        current=aim[k, i, j],
        delta=aim[k, i, j] - lag[k, i, j],
        cue=cue,
        flash=flash[k, i],
        back=screen[k, j, i],
        old=aim[k, j, i] - lag[k, j, i],
        remaining=data["remaining"][k],
    )


def tape(z):
    """Two nonoverlapping shot histories, future labels kept separate."""
    root, now, i, j = (z[q] for q in ("root", "tick", "i", "j"))
    n = len(root)
    after = np.full(n, 999)
    before = np.full((n, 2, 10), -999)
    outgoing = np.full((n, 10), 999)
    incoming = after.copy()
    with np.load(OUT / "popfire-local.npz") as f:
        events_ = f["events"]
    for key, indices in pd.Series(root).groupby(root).indices.items():
        l, h = np.searchsorted(events_[:, 0], [key, key + 1])
        _, tick, src, dst, gun, kind, amount = events_[l:h].T
        shot = (kind == 2) & (src >= 0) & (gun == 1)
        damage = (kind == 0) & (amount > 0) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
        for b in indices:
            lag = tick - now[b]
            history = shot & (lag > -64) & (lag <= 0)
            np.maximum.at(before[b], ((lag[history] > -32).astype(int), src[history]), lag[history])
            future = (lag > 0) & (lag <= 192)
            fire = future & shot & (src == i[b])
            after[b] = lag[fire].min(initial=999)
            hit = damage & future & (src == i[b])
            np.minimum.at(outgoing[b], dst[hit], lag[hit])
            incoming[b] = lag[damage & future & (src == j[b]) & (dst == i[b])].min(initial=999)
    np.testing.assert_array_equal(z["shots"] > 0, before > -999)
    assert ((after == 999) | (after <= z["remaining"])).all()
    same = outgoing[np.arange(n), j]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[z["r"], i, j, 0]
    np.testing.assert_array_equal(same, np.where((gun > 0) & (gun <= 192), gun, 999))
    return before, dict(shot=after, same=same, hit=outgoing.min(1), incoming=incoming)


def angle(p, q):
    """Angular error of a gun's heading relative to a frozen target proxy."""
    xyz = q[:, :3] - p[:, :3]
    xyz[:, 2] += 45 - 14 * q[:, 5] - 64 + 18 * p[:, 5]
    yaw, pitch = np.deg2rad(p[:, 3:5]).T
    u = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 1)
    return np.rad2deg(np.arccos(((xyz * u).sum(1) / np.linalg.norm(xyz, axis=1).clip(1)).clip(-1, 1)))


def model(z, before):
    i, j = z["i"], z["j"]
    ids = np.arange(len(i))
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")

    def inputs(target, source, which):
        lag = before[ids, which, source]
        present = lag > -999
        step = -1 - ((-np.where(present, lag, 0) + 7) // 8)
        assert (8 * (step[present] + 1) <= lag[present]).all()
        assert (lag[present] - 8 * (step[present] + 1) < 8).all()

        def take(slot):
            a = pose[z["r"], step, slot]
            assert (a[:, 5] > 0).all()
            return np.c_[a[:, :5], z["x"][ids, slot, 11]]

        aim = np.exp(-angle(take(source), take(target)) / 10)
        return np.c_[present, aim * present]

    current = inputs(i, j, 1)
    lag = inputs(i, j, 0)
    wrong = inputs(i, z["other"], 1) * (j != z["other"])[:, None]
    buddy = inputs(z["buddy"], j, 1)
    x = z["state"]
    static = np.c_[
        x[:, 0],
        x[:, 2:4],
        z["delta"],
        z["old"],
        x[:, 16:20],
        x[:, 22:26],
        z["flash"].clip(0, 3),
        z["count"],
        z["cloud"],
        z["gap"],
        z["age"] < 1,
        z["soft"],
        z["observed"],
        z["open_aim"],
        z["other_aim"],
        z["earlier"],
        z["back"],
        z["hurt"] > 0,
        z["incoming"],
        z["past"] > 0,
        z["counts"],
        j != z["other"],
        i != z["buddy"],
        z["cue"][:, 8:10],
        i < 5,
    ]
    assert np.isfinite(static).all()
    fit = dict(
        base=static,
        report=np.c_[static, current[:, 0]],
        source=np.c_[static, current],
        wrong=np.c_[static, wrong],
        earlier=np.c_[static, lag],
        buddy=np.c_[static, buddy],
        both=np.c_[static, lag, wrong],
        full=np.c_[static, lag, wrong, current],
    )
    return fit, current


def target(u):
    fire = u["shot"]
    return dict(
        fire=fire <= 64,
        ready=(fire >= 32) & (fire <= 128),
        hit=u["hit"] <= 192,
        named=u["same"] <= 192,
        under=u["incoming"] <= 192,
    )


def resolve(z, b, u):
    """Use cached events only in retrospective diagnostics."""
    with np.load(FILE) as f:
        assert len(f.files) == 83
        fire = np.concatenate([f[str(k)] for k in range(83)])
    code = pd.MultiIndex.from_arrays(fire[:, :3].T.astype(int))
    assert code.is_unique
    count = len(z["i"])
    idx = np.arange(count)

    def match(slot, lag):
        t = z["tick"] + lag
        target = pd.MultiIndex.from_arrays([z["root"], t, slot])
        ref = code.get_indexer(target)
        ok = (abs(lag) < 999) & (ref >= 0)
        pose = fire[ref, 3:].copy()
        pose[~ok] = np.nan
        np.testing.assert_array_equal(fire[ref[ok], 1] - z["tick"][ok], lag[ok])
        return pose, ok

    i, j, k = z["i"], z["j"], z["other"]
    reply, ok = match(i, u["shot"])
    prior = b[idx, 1, j]
    source, shot = match(j, prior)

    def frozen(slot):
        p = z["x"][idx, slot]
        return np.c_[p[:, :5], p[:, 11]]

    fixed = frozen(j)
    error = angle(reply, fixed)
    initial = angle(frozen(i), fixed)
    np.testing.assert_allclose(z["theta"], initial, atol=0.025)
    before = angle(frozen(i), source)
    late = angle(reply, source)
    earliest = z["tick"] + prior
    assert (earliest[shot] <= z["tick"][shot]).all()
    assert ((z["tick"] + u["shot"])[ok] > z["tick"][ok]).all()
    return dict(
        valid=ok,
        matched=shot,
        error=error,
        initial=initial,
        source=late,
        before=before,
        wrong=angle(reply, frozen(k)),
        opposing=angle(source, frozen(i)),
        flip=angle(frozen(i), frozen(k)),
        original=np.linalg.norm(source[:, :3] - fixed[:, :3], axis=1),
    )


def fits(z, s, bank, y):
    """Equivalent standardized C=.1 logistic, shared first Newton fit."""
    from irokocue16 import logistic
    from scipy.special import expit

    f = z["frame"]
    k = z["k"]
    tr, te = z["flags"][s]
    test = te[:, k].any(0)
    assert (te[:, k].sum(0) <= 1).all()
    pred = {key: np.full(len(k), np.nan) for key in bank}
    for a, b in zip(tr, te, strict=True):
        fit = a[k]
        check = b[k]
        if not check.any():
            continue
        assert not np.intersect1d(f.series[fit], f.series[check]).size
        if s == "strict":
            for field in ("event", "map"):
                assert not np.intersect1d(f[field][fit], f[field][check]).size
            left = set("|".join(f.pair[fit].unique()).split("|"))
            right = set("|".join(f.pair[check].unique()).split("|"))
            assert not left & right
        start = None
        for key, x in bank.items():
            v = x[fit]
            mu = v.mean(0)
            scale = v.std(0)
            scale = np.where(scale < 1e-8, 1, scale)
            v = (v - mu) / scale
            coeff = logistic(np.c_[np.ones(len(v)), v], y[fit], start)
            if key == "base":
                start = coeff
            pred[key][check] = expit(coeff[0] + ((x[check] - mu) / scale) @ coeff[1:])
    for v in pred.values():
        np.testing.assert_array_equal(test, np.isfinite(v))
    return test, pred


def groups(z, b):
    idx = np.arange(len(z["r"]))
    j = z["j"]
    report = b[idx, 1, j] > -999
    prior = b[idx, 0, j] > -999
    other = z["other"]
    alternate = j != other
    wrong = alternate & (b[idx, 1, other] > -999)
    quiet = (~z["observed"]) & (~z["earlier"]) & (z["hurt"] == 0)
    dark = quiet & (z["age"] >= 1) & (z["age"] < 18) & z["back"]
    return dict(
        all=np.ones(len(j), bool),
        report=report,
        new=report & ~prior,
        old=prior & ~report,
        neither=~report & ~prior,
        other_only=wrong & ~report,
        own_only=report & ~wrong & alternate,
        alternate=alternate,
        distant=z["distance"] > 1500,
        quiet=quiet,
        dark=dark,
        report_quiet=quiet & report,
        report_dark=dark & report,
        report_blind=report & (z["flash"] > 0),
        away=z["theta"] > 10,
        report_away=report & (z["theta"] > 10),
        other_away=wrong & ~report & (z["theta"] > 10),
    )


def repair():
    """Resolve ambiguous simultaneous discharges from roster at freeze end."""
    from fireclock16 import GUNS, DemoParser, sources

    z = world()
    b, u = tape(z)
    a = resolve(z, b, u)
    missing = ((u["shot"] <= 64) & ~a["valid"]) | ((b[np.arange(len(z["i"])), 1, z["j"]] > -999) & ~a["matched"])
    if not missing.any():
        return
    d = development()[0]
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    paths = {k: p for p, k in sources() if k in groups}
    with np.load(FILE) as f:
        archive = dict(f)
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    roots = np.unique(z["root"][missing])
    for loc, name in enumerate(sorted(groups)):
        need = np.intersect1d(groups[name], roots)
        if not need.size:
            continue
        with np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz")) as f:
            bounds = f["rounds"]
        parser = DemoParser(str(paths[name]))
        shots = parser.parse_event("weapon_fire", player=FIELDS)
        shots = shots[shots.weapon.str.removeprefix("weapon_").isin(GUNS)]
        clock = bounds[d["round"].to_numpy()[need] - 1]
        roster = parser.parse_ticks(["team_num", "health"], ticks=clock[:, 0].tolist())
        data = archive[str(loc)]
        for root, (start, end) in zip(need, clock, strict=True):
            use = shots[(shots.tick >= start) & (shots.tick <= end)]
            at = roster[(roster.tick == start) & (roster.health > 0)]
            players = pd.Index(
                list(map(str, sorted(at.steamid[at.team_num == 2]) + sorted(at.steamid[at.team_num == 3])))
            )
            assert len(players) == 10
            actor = players.get_indexer(use.user_steamid.astype(str))
            assert (actor >= 0).all()
            tick = use.tick.to_numpy()
            q = raw[(raw[:, 0] == root) & (raw[:, 4] == 1) & (raw[:, 5] == 2)]
            np.testing.assert_array_equal(np.sort(10 * tick + actor), np.sort(q[:, 1] * 10 + q[:, 2]))
            add = np.c_[np.full(len(use), root), tick, actor, use[["user_" + k for k in FIELDS]].to_numpy()]
            data = np.vstack([data[data[:, 0] != root], add])
        archive[str(loc)] = data
    np.savez(FILE, **archive)


def audit(z, u, a, masks, rows):
    f = z["frame"]
    fire = u["shot"] <= 64
    for scope, mask in masks.items():
        m = mask & fire
        if not m.any():
            continue
        known = m & a["matched"]
        alternate = m & (z["other"] != z["j"])

        def quant(v, take=m):
            return np.median(v[take]) if take.any() else np.nan

        rows.append(
            dict(
                task="audit",
                split="strict",
                scope=scope,
                n=mask.sum(),
                series=f.series[mask].nunique(),
                hits=m.sum(),
                rate=m.sum() / mask.sum(),
                aligned=(a["error"][m] <= 10).sum(),
                tight=(a["error"][m] <= 5).sum(),
                turn_in=((a["initial"][m] > 10) & (a["error"][m] <= 10)).sum(),
                median_lead=quant(u["shot"]) / 64,
                initial=quant(a["initial"]),
                error=quant(a["error"]),
                correction=quant(a["initial"] - a["error"]),
                exact=(u["same"][m] <= 64).sum(),
                opponent_hit=(u["incoming"][mask] <= 64).sum(),
                emissions=known.sum(),
                aligned_emission=(a["source"][known] <= 10).sum(),
                alternate=alternate.sum(),
                aligned_other=(a["wrong"][alternate] <= 10).sum(),
                **stats(f.iloc[m], (a["error"][m] <= 10).astype(float)),
            )
        )


def evaluate(z, u, a, masks, key, y, s, test, p, rows):
    f = z["frame"]

    def compare(scope, m, ref, model):
        trial = m & test
        if trial.sum() < 5:
            return
        old = p[ref][trial]
        new = p[model][trial]
        label = y[trial]
        d = f.iloc[trial]
        b = (old - label) ** 2
        v = (new - label) ** 2

        def nll(q):
            return -np.log(np.where(label, q, 1 - q).clip(1e-10)).mean()

        def ece(q):
            return abs(np.bincount((q * 10).astype(int).clip(0, 9), q - label)).sum() / len(q)

        rows.append(
            dict(
                task=key,
                split=s,
                scope=scope,
                n=trial.sum(),
                series=d.series.nunique(),
                rounds=len(d.drop_duplicates(["series", "demo", "round"])),
                clocks=np.unique(z["r"][trial]).size,
                hits=label.sum(),
                rate=label.mean(),
                forecast=new.mean(),
                ref=ref,
                model=model,
                base=b.mean(),
                score=v.mean(),
                gain=(b - v).mean(),
                ref_nll=nll(old),
                nll=nll(new),
                ref_ece=ece(old),
                ece=ece(new),
                **stats(d, b - v),
            )
        )

    for ref, new in [
        ("base", "source"),
        ("wrong", "source"),
        ("earlier", "source"),
        ("base", "report"),
        ("report", "source"),
        ("buddy", "source"),
        ("both", "full"),
        ("base", "full"),
    ]:
        compare("all", test, ref, new)
    if s != "strict" or key not in ("fire", "pointed", "ready"):
        return
    for scope in ("report", "new", "dark", "quiet", "report_dark", "alternate", "report_away"):
        compare(scope, masks[scope], "base", "source")
    if key == "fire":
        for m in f["map"].unique():
            compare("omit_" + m, ~f["map"].eq(m).to_numpy(), "base", "source")
    groups = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()

    def alert(name, cut, scope):
        v = p[name]
        ok = np.flatnonzero(test & (v >= cut))
        order = np.lexsort((z["i"][ok], -v[ok], z["tick"][ok], groups[ok]))
        active = ok[order]
        chosen = active[np.unique(groups[active], return_index=True)[1]]
        if not len(chosen):
            return
        yes = y[chosen]
        lead = u["shot"][chosen]
        short = lead <= 64
        aligned = a["error"][chosen] <= 10
        rows.append(
            dict(
                task=key + "_alert",
                scope=scope,
                split=s,
                model=name,
                n=len(chosen),
                series=f.series.iloc[chosen].nunique(),
                threshold=cut,
                forecast=v[chosen].mean(),
                hits=yes.sum(),
                rate=yes.mean(),
                median_lead=np.median(lead[yes]) / 64 if yes.any() else np.nan,
                useful=(yes & (lead >= 32)).sum(),
                aligned=(short & aligned).sum(),
                exact=(u["same"][chosen] <= 64).sum(),
                **stats(f.iloc[chosen], yes.astype(float)),
            )
        )

    for name in ("source", "base", "wrong", "earlier", "report", "full"):
        alert(name, 0.5 if key == "fire" else 0.3, "threshold")
        peak = np.full(groups.max() + 1, -1.0)
        np.maximum.at(peak, groups[test], p[name][test])
        alert(name, np.sort(peak)[-100], "volume100")


def main():
    z = world()
    before, u = tape(z)
    x, _ = model(z, before)
    a = resolve(z, before, u)
    masks = groups(z, before)
    y = target(u)
    assert a["valid"][y["fire"]].all() and a["matched"][masks["report"]].all()
    y["pointed"] = y["fire"] & (a["error"] <= 10)
    rows = []
    audit(z, u, a, masks, rows)
    for s in SPLITS:
        for key in ("fire", "pointed", "ready", "named", "hit", "under") if s == "strict" else ("fire", "pointed"):
            test, p = fits(z, s, x, y[key])
            evaluate(z, u, a, masks, key, y[key], s, test, p, rows)
            if key == "fire" and s == "strict":
                _, ref, _ = predict(z, s, {"source": x["source"]}, y[key])
                np.testing.assert_allclose(ref["source"], p["source"], atol=0.0002)
        print(s, flush=True)
    df = pd.DataFrame(rows)
    print(
        df.query("task=='fire' and scope=='all' and model=='source' and ref=='base'")[
            ["split", "n", "hits", "base", "score", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )
    df.to_csv(OUT / "jarrahcue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1] == "repair":
        repair()
    else:
        extract(int(sys.argv[1]))
