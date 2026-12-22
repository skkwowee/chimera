"""Danburite. Will a CT leave the nearer bombsite to reinforce the other?

At each preplant development pause require an alive defender within 1,100
route units of the nearer public footprint with at least 350 units more
to the other. Require a living CT with the opposite site nearer. No enemy
location, inventory, carrier, or eventual plant in selection or inputs.
Use shared friendly positions, movement, HP, gunfire and estimated screens,
public alive counts, and Marshview anonymous 125ms step bins with any
friendly report removed. This is a potential cue, not observed audibility,
attention or communication. Missing demo audio channels count as silence. A report denotes an
estimated pulse at one CT, never an actual communication.

Primary is strict-held per-candidate Brier reduction adding site assignment
of step reports beyond per-CT movement and state, recent friendly fire,
injury and screen assignment, step totals and own reports. Assign pressure
by the reporting CT's *current* relative distance to the sites. Wrong rotates
reports among living CTs. Old substitutes ages 1-2s. Compare also omitting
all contact reports vs just HP/fire or screen. Quiet means a candidate moved
<60 units in the last second and has no own shot, HP loss, or screen then.

Rotate labels an observed +5s shift of >=300 displacement and >=300 route
units closer to the farther site, with >=350 more progress than toward home.
Leanreply checks jumps and uses straight distance without reliable route.
Death, early end or missing sample is failure. Objective labels use closest
public 3D footprint to the actual future planter point. Away or home in
1-15s require at least a second of lead before a recorded plant. Early
plants count as misses. CT win, movement and plant labels are associations.
Rotation onset and successful denial are not inferred. First calls take the
first qualifying pause per round, highest simultaneous score then slot.
Delayed requires the first 0.5s sampled 75-unit displacement at or after
one second among actual rotations. Cross and lead give median seconds to
this threshold and to away plants respectively among associated successes.

Ridge fits omit both teams, tournament and map for strict, omit both teams
and tournament for teams, or omit only the test map. Full vs ref is the
primary. Strong adds CT losses, phase interactions and previous site
assignment of reports. Fresh adds the current step assignment. Long adds
four seconds of pretrend to strong, long_step includes step assignment
and half splits the last second. Shuffle and long_swap permute only the
non-candidate living teammates. All secondary comparisons exploratory.
Intervals are pointwise over series, forecasts fixed.

In contrast rows, only one living CT has a potential step report over
the past second. Require all living CTs free of sampled sight, own shots
and HP loss for that second, and no CT death. Compare the *other* CTs on
opposite sites at the same pause with equal weight per pause. Observed is
rotation toward the reporting CT's nearer site, offsite the reverse.
Raw gain is their difference, fitted gain subtracts the predicted gap.
New requires no report in the preceding second among now living CTs.
Earliest restricts onset to the last half second. Stationary enforces
quiet on both matched sides. Once retains the earliest match per round.
Held predictions fixed in series bootstrap. Exploratory secondary results.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, norm
from defuseaudit16 import round_limits
from foxgloveview16 import matrix
from gapradar16 import graph, sites
from history16 import DEST, OUT, development
from pressmove16 import centers
from rotateroute16 import bootstrap
from scipy.spatial import cKDTree


def outcomes(d, h, r, j, target, dist, nav):
    keys = ["series", "demo", "round", "seconds"]
    later = d.iloc[r][keys].copy()
    later.seconds += 5
    b = pd.MultiIndex.from_frame(d[keys]).get_indexer(pd.MultiIndex.from_frame(later))
    present = b >= 0
    missing = (~present) & (round_limits(d)[r] >= 320)
    b = np.where(present, b, r)
    alive = present & (h[b, -1, j + 5, 5] > 0)
    diff = dist[r, :, -1, j + 5] - dist[b, :, -1, j + 5]
    good = (nav[r, :, -1, j + 5] & nav[b, :, -1, j + 5]).all(1)
    gain = np.where(good[:, None], diff[:, :, 0], diff[:, :, 1])
    displacement = norm(h[r, -1, j + 5, :3] - h[b, -1, j + 5, :3])
    jump = (abs(gain) > np.minimum(1600, 2 * displacement + 100)[:, None]).any(1)
    u = np.arange(len(r))
    rotate = (
        alive
        & (displacement >= 300)
        & ~jump
        & (gain[u, target] >= 300)
        & (gain[u, target] - gain[u, 1 - target] >= 350)
    )
    plant = np.empty((len(d), 4))
    for (s, m), ix in d.groupby(["series", "demo"]).indices.items():
        plant[ix] = np.load(DEST / "clock_local" / f"{s}_{m}.npy")[d["round"].to_numpy()[ix] - 1]
    delay = plant[:, 0] / 64 - d.seconds.to_numpy()
    zone = np.full(len(d), -1)
    folder = Path.home() / ".awpy"
    info = json.loads((folder / "maps/map-data.json").read_text())
    for m, ix in d.groupby("map").indices.items():
        tree, _ = graph(folder / "navs" / f"de_{m}.json")
        roots = sites(m, tree.data, info["de_" + m])
        k = ix[(delay[ix] > 0) & np.isfinite(plant[ix]).all(1)]
        gap = np.array([cKDTree(tree.data[g]).query(plant[k, 1:])[0] for g in roots])
        zone[k] = gap.argmin(0)
    soon = (delay[r] >= 1) & (delay[r] <= 15)
    assert np.all(zone[r][soon] >= 0)
    away = soon & (zone[r] == target)
    home = soon & (zone[r] == 1 - target)
    won = d.win.to_numpy()[r] == 0
    labels = dict(rotate=rotate, away=away, home=home, both=rotate & away, win=won, converted=rotate & won)
    np.testing.assert_array_equal(h[b[present], -11], h[r[present], -1])
    upcoming = h[b, -10:, j + 5, :3]
    crossed = norm(upcoming - h[r, -1, j + 5, None, :3]) >= 75
    assert crossed[rotate].any(1).all()
    crossing = np.where(rotate, (crossed.argmax(1) + 1) / 2, np.nan)
    labels["delayed"] = rotate & (crossing >= 1)
    return labels, delay[r], missing, crossing, gain[u, target]


def prepare():
    d, h = development()[:2]
    with np.load(OUT / "pressgrid-local.npz") as grid:
        dist, nav, live = grid["dist"], grid["nav"], grid["live"]
        np.testing.assert_array_equal(grid["ages"], [128, 64, 0])
    np.testing.assert_array_equal(live, h[:, -1, :, 5] > 0)
    ct = live[:, 5:]
    route = dist[:, :, -1, 5:, 0]
    home = route.argmin(1)
    near = route.min(1)
    gap = route.max(1) - near
    away = (ct[:, None, :] & (home[:, :, None] != home[:, None, :])).any(2)
    pre = ~h[:, -1, :, 13].any(1)
    r, j = np.where(pre[:, None] & ct & away & (near <= 1100) & (gap >= 350))
    target = 1 - home[r, j]
    idx = np.arange(len(r))
    sides = np.c_[target, 1 - target]
    valid = ct[r]
    buddies = valid & (np.arange(5) != j[:, None])
    n = valid.sum(1)
    count = live[r, :5].sum(1)
    order = np.where(
        ct[:, :, None] & (np.arange(5) != np.arange(5)[:, None]), (np.arange(5)[:, None] - np.arange(5)) % 5, 6
    ).argmin(1)
    # For each listener slot, cyclic next living slot.
    peer = order[r]
    assert (valid[idx[:, None], peer] | ~valid).all()
    assert (peer[idx, j] != j).all()
    traj = dist[r[:, None], sides, :, 5:, 0]
    lines = dist[r[:, None], sides, :, 5:, 1]
    path = traj[:, :, -1]
    far = home[r] == target[:, None]
    press = np.tanh((path[:, 1] - path[:, 0]) / 700)
    share = np.exp(-path / 900) * valid[:, None]
    x = h[r, -1, 5:]
    xy = x[:, :, :3]
    prior = h[r, -5:, 5:, :3]
    motion = norm(np.diff(prior, axis=1))
    speed = motion[:, -2:].sum(1)
    pos = centers(d)[r[:, None], sides]
    ray = pos[:, :, None, :] - xy[:, None, :, :2]
    aim = np.cos(np.arctan2(ray[..., 1], ray[..., 0]) - np.deg2rad(x[:, None, :, 3]))
    friendship = norm(xy - xy[idx, j, None])
    clock = d.seconds.to_numpy()[r] / 100

    def selfteam(v):
        return np.c_[v[idx, j], (v * buddies).sum(1) / (n - 1)]

    def side(v):
        return np.c_[(v * press * buddies).sum(1), (v[:, None] * share * buddies[:, None]).sum(2)]

    with np.load(OUT / "pastview-local.npz") as z:
        flash = z["flash"][r, -1, 5:] > 0
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, 5:].transpose(2, 0, 1)
    health = x[:, :, 5] / 100
    gear = x[:, :, 7] / 5000
    state = np.c_[
        np.ones(len(r)),
        clock,
        clock**2,
        n,
        count,
        n - count,
        n > count,
        selfteam(health),
        selfteam(gear),
        selfteam(x[:, :, 10]),
        selfteam(x[:, :, 11]),
        selfteam(flash),
        side(health),
        side(gear),
        side(flash),
        selfteam((item >= 4) & (ammo > 0) & (reload == 0)),
    ]
    shape = np.c_[
        path[idx, :, j] / 1000,
        lines[idx, :, -1, j] / 1000,
        np.where(buddies[:, None], path, np.inf).min(2) / 1000,
        share.sum(2),
        (valid & far).sum(1),
        (valid & ~far).sum(1),
        np.where(buddies, friendship, np.inf).min(1) / 1000,
        selfteam(aim[:, 0]),
        aim[idx, 1, j],
    ]

    def movement(k):
        m = motion[:, 2 * k : 2 * k + 2].sum(1) / 250
        rel = ((traj[:, :, k] - traj[:, :, k + 1]) / 250).clip(-1.1, 1.1)
        delta = rel[:, 0] - rel[:, 1]
        return np.c_[
            selfteam(m),
            selfteam(m < 0.24),
            selfteam(delta),
            selfteam(delta > 0.5),
            rel[idx, :, j],
            side(m),
            side(delta),
            side(aim[:, 0] * m),
            side(delta > 0.5),
        ]

    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        lookup = np.full((len(d), 10), -1)
        lookup[z["r"], z["j"]] = np.arange(len(z["r"]))
        loc = lookup[r, 5:]
        assert (loc[valid] >= 0).all()
        pulses = z["bits"][loc].sum(-1) * valid[:, :, None]
    with np.load(OUT / "fireclock-local.npz") as z:
        shoot = z["counts"][r, :, 5:]
    with np.load(OUT / "pastview-local.npz") as z:
        screens = z["possible"][r, :, 5:, :5].any(3)
        view = screens[:, -4:]

    def contacts(k):
        sight = view[:, 2 * k : 2 * k + 2].any(1)
        fire = shoot[:, 2 * k : 2 * k + 2].sum(1) > 0
        loss = h[r, -5 + 2 * k, 5:, 5] > h[r, -3 + 2 * k, 5:, 5]
        step = pulses[:, :, 2 - 2 * k : 4 - 2 * k].sum(2)
        return np.stack([sight, fire, loss, step > 0, np.log1p(step)], 2).astype(float)

    recent = contacts(1)
    old = contacts(0)

    def pool(v):
        return np.column_stack([selfteam(q) for q in v.transpose(2, 0, 1)])

    def assign(v):
        return np.column_stack([side(q) for q in v.transpose(2, 0, 1)])

    # Controls: lost teammates, clock-dependent effects, team geometry
    # and previous report location. Permute only other *living* CTs.
    rank = (buddies.cumsum(1) - 1) % (n[:, None] - 1)
    nextslot = np.sort(np.where(buddies, np.arange(5), 99), axis=1)[idx[:, None], (rank + 1) % (n[:, None] - 1)]
    assert (nextslot != j[:, None]).all() and (nextslot < 5).all()
    assert ((nextslot != np.arange(5)) | (n[:, None] == 2) | ~buddies).all()
    gap_ally = friendship.clip(max=3000) / 1000
    movement_now = movement(1)
    deceased = (h[r, -3, 5:, 5] > 0) & ~valid
    last = (traj[:, 1, 1] - traj[:, 0, 1]) / 1000
    losses = np.c_[deceased.sum(1), (deceased * last.clip(-1, 1)).sum(1), shoot[:, -2:].sum((1, 2)).clip(max=5)]
    slow = speed[idx, j] < 60
    site_geometry = np.c_[
        side(gap_ally),
        side(aim[:, 0]),
        side(aim[:, 1]),
        np.where(far & buddies, friendship, 1e4).min(1) / 1000,
        shape[:, 0] ** 2,
        shape[:, 1] ** 2,
        side(speed / 250),
    ]
    tempo = np.c_[
        clock > 0.5,
        clock > 0.8,
        clock**3,
        clock[:, None] * movement_now,
        slow[:, None] * movement_now,
        slow[:, None] * pool(recent[:, :, :3]),
        selfteam(speed < 10),
    ]
    extra = np.c_[losses, site_geometry, tempo]
    # Further sensitivity. Four-second tempo, facing changes, movement
    # relative to public center and earlier potentially visible enemies.
    approach = norm(pos[:, :, None] - h[r, None, -9, 5:, :2]) - norm(ray)
    earlier = screens[:, :-4].any(1)
    movement4 = norm(h[r, -9, 5:, :3] - xy)
    shift = (h[r, -9, 5:, 5] - x[:, :, 5]) / 100
    turn = np.cos(np.deg2rad(h[r, -9, 5:, 3] - x[:, :, 3]))
    pretrend = np.c_[
        selfteam(movement4 / 1000),
        side(movement4 / 1000),
        selfteam(turn),
        side(turn),
        side(shift),
        side(earlier),
        selfteam(earlier),
        selfteam(shift),
        side(approach[:, 0] / 1000),
        side(approach[:, 1] / 1000),
        approach[idx, :, j] / 1000,
        (movement4[idx, j] < 150),
        clock[:, None] * pool(recent),
    ]
    halves = np.column_stack([side((pulses[:, :, j] > 0).astype(float)) for j in [0, 1]])
    blocks = dict(
        pretrend=pretrend,
        halves=halves,
        state=state,
        shape=shape,
        move=movement(1),
        lag=movement(0),
        direct=pool(recent[:, :, :3]),
        sight=assign(recent[:, :, :1]),
        fight=assign(recent[:, :, 1:3]),
        count=pool(recent[:, :, 3:]),
        step=assign(recent[:, :, 3:]),
        peer=assign(recent[idx[:, None], peer][:, :, 3:]),
        old=assign(old[:, :, 3:]),
        prior=pool(old),
        previous=assign(old),
        other=assign(recent[idx[:, None], peer]),
        extra=extra,
        buddies=assign(recent[idx[:, None], nextslot][:, :, 3:]),
        nearest=side((recent[:, :, 3]) * (friendship < 1000)),
        awayonly=np.c_[((recent[:, :, 3:] * buddies[:, :, None]) * far[:, :, None]).sum(1)],
    )
    base = "state shape lag move"
    ref = base + " direct sight fight count prior"
    full = ref + " step"
    specs = dict(
        motion=base,
        team=base + " direct count prior",
        ref=ref,
        full=full,
        wrong=ref + " peer",
        stale=ref + " old",
        past=base + " prior previous",
        swap=base + " direct count prior other",
        no_motion=full.replace("lag move", ""),
        no_fire=full.replace("fight", ""),
        no_sight=full.replace("sight", ""),
        reports=base + " count step",
    )
    strong = ref + " extra previous"
    specs.update(
        strong=strong,
        fresh=strong + " step",
        shuffle=strong + " buddies",
        site=strong + " awayonly",
        nearby=strong + " nearest",
    )
    specs.update(
        long=strong + " pretrend",
        long_step=strong + " pretrend step",
        long_swap=strong + " pretrend buddies",
        half=strong + " pretrend step halves",
    )
    x, forms = matrix(blocks, specs)
    y, delay, missing, crossing, progress = outcomes(d, h, r, j, target, dist, nav)
    quiet = (speed[idx, j] < 60) & ~recent[idx, j, :3].any(1)
    slot = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    clear = ~(recent[:, :, :3].any(2) & valid).any(1) & ~deceased.any(1)
    reporter = recent[:, :, 3].argmax(1)
    stable = ((traj[:, :, 1].argmin(1) == home[r]) | ~valid).all(1)
    t = dict(
        fast=(pulses[:, :, 0] > 0).any(1) & ~pulses[:, :, 1:].any((1, 2)),
        progress=progress,
        reporter=reporter,
        stable=stable,
        new=~old[:, :, 3].any(1),
        crossing=crossing,
        clear=clear,
        silent=~recent[idx, j, 3].astype(bool),
        many=n >= 3,
        one=recent[:, :, 3].sum(1) == 1,
        r=r,
        j=j,
        slot=slot,
        target=target,
        quiet=quiet,
        speed=speed[idx, j],
        delay=delay,
        signal=(recent[:, :, 3].astype(bool) & far & valid).any(1),
        home=(recent[:, :, 3].astype(bool) & ~far & valid).any(1),
        hurt=(recent[:, :, 2].astype(bool) & far & valid).any(1),
        missing=missing,
    )
    print("candidates", len(r), len(np.unique(slot)), d.series.iloc[r].nunique(), "missing live clocks", missing.sum())
    return d, t, x, forms, y


def matched(d, t, y, p, split, rows):
    # Within the same clock, compare defenders potentially switching
    # toward vs away from the only CT reporting a recent step. Exclude
    # that CT. Each matched clock has equal weight on each side.
    r = t["r"]
    common = t["silent"] & t["one"] & t["many"] & t["clear"]
    for scope, mask in dict(
        common=common,
        stationary=common & t["quiet"],
        new=common & t["new"],
        earliest=common & t["fast"],
        stable=common & t["stable"],
        once=common,
    ).items():
        to = mask & t["signal"]
        off = mask & t["home"]
        assert not np.any(to & off)
        n1 = np.bincount(r[to], minlength=len(d))
        n2 = np.bincount(r[off], minlength=len(d))
        use = np.flatnonzero((n1 > 0) & (n2 > 0))
        if scope == "once":
            meta = d.iloc[use]
            earliest = meta.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
            use = np.sort(earliest.index.to_numpy())
        if len(use) < 25:
            continue

        def avg(v, subset, denom, u=use):
            return np.bincount(r[subset], weights=v[subset], minlength=len(d))[u] / denom[u]

        def stats(v, fn=avg, to=to, off=off, n1=n1, n2=n2):
            return fn(v, to, n1), fn(v, off, n2)

        ci = bootstrap(d, use)
        for label in ("rotate", "delayed", "away"):
            if split != "strict" and label != "rotate":
                continue
            left, right = stats(y[label])
            for model in ("raw", "strong", "fresh", "long", "long_step"):
                if split != "strict" and model not in ("long", "long_step"):
                    continue
                if label != "rotate" and model in ("long", "long_step"):
                    continue
                baseline, opposite = stats(np.zeros(len(r)) if model == "raw" else p[model][label])
                rows.append(
                    dict(
                        split=split,
                        part="contrast_" + scope,
                        label=label,
                        model=model,
                        n=len(use),
                        rounds=d.iloc[use].groupby(["series", "demo", "round"]).ngroups,
                        observed=left.mean(),
                        offsite=right.mean(),
                        estimate=baseline.mean(),
                        alternate=opposite.mean(),
                        **ci(left - right - (baseline - opposite)),
                    )
                )
        if split == "strict" and scope in ("earliest", "stationary"):
            # Illustrative extremes by held-score contrast in each outcome stratum.
            left, right = stats(y["rotate"])
            u, v = stats(p["fresh"]["rotate"] - p["strong"]["rotate"])
            for select in [left > right, left < right]:
                if not select.any():
                    continue
                key = use[select][(u - v)[select].argmax()]
                metadata = d.iloc[key]
                ix = np.flatnonzero(mask & (r == key))
                print(
                    scope,
                    metadata.demo,
                    metadata["round"],
                    metadata.seconds,
                    "reporter",
                    t["reporter"][ix[0]] + 1,
                    "candidate CT",
                    t["j"][ix] + 1,
                    "toward reporter",
                    t["signal"][ix],
                    "progress",
                    t["progress"][ix].round(),
                    "moved",
                    y["rotate"][ix],
                    "strong",
                    p["strong"]["rotate"][ix].round(3),
                    "fresh",
                    p["fresh"]["rotate"][ix].round(3),
                    "plant",
                    t["delay"][ix[0]],
                )


def score(d, t, y, p, split, rows):
    r = t["r"]
    tick = d.seconds.to_numpy()[r]
    for scope, mask in dict(
        all=r >= 0,
        quiet=t["quiet"],
        silent=t["quiet"] & t["silent"] & t["many"],
        clear=t["quiet"] & t["clear"] & t["silent"],
        paired=t["clear"] & t["silent"] & t["one"] & t["many"],
        covered=~t["missing"],
    ).items():
        if split != "strict" and scope not in ("all", "quiet", "clear"):
            continue
        ci = bootstrap(d, r[mask])
        for label, outcome in y.items():
            if scope != "all" and label not in ("rotate", "delayed"):
                continue
            loss = {name: (pred[label][mask] - outcome[mask]) ** 2 for name, pred in p.items()}
            for name, pred in p.items():
                if label not in ("rotate", "delayed") and name not in (
                    "full",
                    "motion",
                    "team",
                    "ref",
                    "strong",
                    "fresh",
                    "long",
                    "long_step",
                ):
                    continue
                if scope not in ("all", "quiet") and name not in ("fresh", "shuffle", "long_step", "long_swap"):
                    continue
                ref = {
                    "full": "ref",
                    "fresh": "strong",
                    "strong": "fresh",
                    "shuffle": "fresh",
                    "nearby": "fresh",
                    "site": "fresh",
                    "long": "long_step",
                    "long_step": "long",
                    "long_swap": "long_step",
                    "half": "long_step",
                }.get(name, "full")
                rows.append(
                    dict(
                        split=split,
                        part=scope,
                        label=label,
                        model=name,
                        reference=ref,
                        n=mask.sum(),
                        rounds=len(np.unique(t["slot"][mask])),
                        observed=outcome[mask].mean(),
                        estimate=pred[label][mask].mean(),
                        brier=loss[name].mean(),
                        **ci(loss[ref] - loss[name]),
                    )
                )
    for scope, mask in dict(
        all=r >= 0, quiet=t["quiet"], remote=t["quiet"] & t["silent"] & t["signal"] & ~t["home"]
    ).items():
        for label in ("rotate", "delayed", "away"):
            for model in ("motion", "strong", "fresh", "full"):
                if (split != "strict" or scope == "remote") and model != "fresh":
                    continue
                q = p[model][label]
                for cut in (0.3, 0.5, 0.7):
                    u = first(t["slot"], tick, q, mask & (q >= cut))
                    if len(u) < 10:
                        continue
                    truth = y[label][u]
                    stats = bootstrap(d, r[u])(truth.astype(float))
                    plant = t["delay"][u[y["away"][u]]]
                    rows.append(
                        dict(
                            split=split,
                            part="first_" + scope,
                            label=label,
                            model=model,
                            n=len(u),
                            rounds=len(np.unique(t["slot"][mask])),
                            cut=cut,
                            positive=len(np.unique(t["slot"][mask & y[label]])),
                            hits=truth.sum(),
                            observed=truth.mean(),
                            estimate=q[u].mean(),
                            low=stats["low"],
                            high=stats["high"],
                            delayed=y["delayed"][u].sum(),
                            rotate=y["rotate"][u].sum(),
                            away=len(plant),
                            home=y["home"][u].sum(),
                            both=y["both"][u].sum(),
                            won=y["win"][u].sum(),
                            cross=np.median(t["crossing"][u[y["rotate"][u]]]) if y["rotate"][u].any() else np.nan,
                            lead=np.median(plant) if len(plant) else np.nan,
                        )
                    )
                    if (
                        split == "strict"
                        and scope == "remote"
                        and label == "rotate"
                        and model == "fresh"
                        and cut == 0.3
                    ):
                        for sl in (y["both"][u], ~truth):
                            k = u[sl & t["signal"][u]]
                            if not len(k):
                                continue
                            i = k[(q[k] - p["motion"][label][k]).argmax()]
                            meta = d.iloc[r[i]]
                            print(
                                meta.demo,
                                meta["round"],
                                meta.seconds,
                                "CT",
                                t["j"][i] + 1,
                                "to",
                                t["target"][i],
                                q[i],
                                p["motion"][label][i],
                                p["strong"][label][i],
                                "cross",
                                t["crossing"][i],
                                "speed",
                                t["speed"][i],
                                "far hurt",
                                t["hurt"][i],
                                "plant",
                                t["delay"][i],
                                "outcomes",
                                {z: int(v[i]) for z, v in y.items()},
                            )


def main():
    d, t, x, forms, y = prepare()
    rows = []
    for split, p in forecast(d, t, x, forms, y):
        score(d, t, y, p, split, rows)
        matched(d, t, y, p, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "danburiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
