"""Piedmontite. Is there time to shoot back at the next contact?

Development-only spectator warnings on every regular preplant clock.
Primary risk set: living player with loaded non-reloading held firearm
proxy and >16 64-Hz ticks of estimated delay. Primary label: opposing
gun HP strictly before that delay minus one tick and before personal
discharge. Timers use reticleraw16 primary and deployment offsets,
binding maximum capped at 128, 0 on missing. Weapon switches, parser
class errors, ongoing actions and the server timebase complicate this.
A timer is no proof a player could not respond or heard a cue.

Transfer: predict the distribution of incoming gun damage for ALL
living players. Integrate this distribution only through each held
player's current delay window. Compare an exclusive-lock-only training
baseline on the exact same labels. Forecasts never need a future
discharge, life state, exposure, or duration to define eligibility.

Secondary pragmatic outcome: first incoming damage at ticks 64..160,
no personal gunshot until strictly after that hit plus 16 ticks.
Earlier harm is failure. Death or round end can account for silence,
and an actor need not be locked at impact. This endpoint uses the
quiet vulnerable cohort including non-guns, empty clips and reloads.
Quiet means no personal discharge in the past 32 ticks, no estimated
opponent on screen at cutoff. The same clock may have an active duel.
Cover counts another ally hitting the same source after that incoming
hit using earliest pair hits only, through +192 from the pause.

Integrated interpolates clipped ridge cumulative hit risks at eight-tick
knots. Monotone adds a running maximum. Direct fits locked examples only.
Fixed uses 64 ticks for everybody. Hidden is the quiet subset of lock.
Early restricts to at least 33 ticks of delay; tail requires the hit
at +32 ticks or later. Held uses the secondary endpoint; three predicts
quiet to tick 63, incoming HP by tick 160 given quiet, and no shot by
16 ticks past the hit given both. Two combines the last two stages.
Every held player is scored without applying realized conditions.
Pair rows keep risk fixed and vary allocation to the first gun source,
trained on all incoming damage through +160 in training demos.
Named gives fractional credit for ties, killed counts any death within
16 ticks of qualifying harm. Pair scores include absence as a class.
Lane groups can overlap. Opener rows are exploratory first alerts
restricted to a specific projected lane pattern. They share the
observed-minus-forecast gain convention of other alert rows. Early_open
is a closed torso ray now with an opening after half a second, late_open
stays closed through half a second and opens by 1.5s. Enter is a projected torso opening when moving
but not holding at a sampled time. Incoming opens with victim held still.
Hold freezes the player at risk, alone freezes opponents, swap and old
only alter the delay input; precise elapsed integration remains fixed.
Assist adds other allies' ready angles; wrong rotates opponent columns.
Compare fresh vs reversed trajectories, held vs continuing, stale
or wrong role, and excluding step/shot proxies. Geometry uses edgeboard
and pathgrid, including opposing positions and visibility estimates.
Signals are recent shots and potential step reach, not reception.
Strict leaves out both teams, tournament, map. Series intervals keep
predictions fixed. Gains are Brier reduction except first calls, where
gain is observed minus expected. First calls choose one named slot per
round, earliest qualifying clock. Seconds to hit among hits only.
"""

import numpy as np
import pandas as pd
from edgepick16 import OUT, development, read
from exactbridge16 import partners
from firstrike16 import I, J
from rotateroute16 import bootstrap
from seleniteview16 import roll
from varisciteview16 import ridge


def data():
    z, t = read()
    r = z["r"]
    d, h, *_ = development()
    live = h[r, -1, :, 5] > 0
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    with np.load(OUT / "reticleraw-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        pose = f["x"][:, [0, 1, -1]]
    loaded = (hand[:, :, 0] >= 4) & (hand[:, :, 1] > 0) & (hand[:, :, 2] == 0)
    wait = np.fmax(pose[:, :, :, 3] / 2 - pose[:, :, :, 0] * 64, (pose[:, :, :, 4] - pose[:, :, :, 0]) * 64)
    wait = np.nan_to_num(wait).clip(0, 128)
    gun = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r]
    gun = np.where(gun > 0, gun, 193)
    take = np.column_stack([t["time"][:, j == J].min(1) for j in range(10)])
    seen = np.stack([z["state"][:, j == I, 9].any(1) for j in range(10)], 1)
    shots = np.load(OUT / "fireclock-local.npz")["counts"][r, -1]
    quiet = live & ~seen & (shots == 0)
    j, i = np.where(live)
    armed = loaded[j, i]
    wait0 = wait[j, 2, i]
    lock = armed & (wait0 > 16)
    risk = quiet[j, i] & (lock | ~armed)
    status = dict(lock=lock, hidden=lock & quiet[j, i], held=risk, all=j >= 0, early=lock & (wait0 >= 33))
    delta = take[j, i]
    fired = gun[j, i]
    # Open upper endpoint to account for exact threshold integer cases.
    end = np.ceil(wait0 - 1).astype(int).clip(0, 128)
    end = np.maximum(end - 1, 0)
    assert np.array_equal(delta <= end, delta < wait0 - 1)
    harm = (delta <= end) & (delta < fired)
    slow = (delta >= 64) & (delta <= 160) & (fired > delta + 16)
    half = (delta >= 32) & (delta <= 160) & (fired > delta + 16)
    won = d.win.to_numpy()[r[j]] == (i < 5)
    follow = np.zeros_like(won)
    e, edge = np.where(t["time"] <= 192)
    idx = np.full_like(live, -1, int)
    idx[j, i] = np.arange(len(j))
    a = idx[e, J[edge]]
    follow_edge = (
        (I[None, :] // 5 == J[edge, None] // 5) & (I[None, :] != J[edge, None]) & (J[None, :] == I[edge, None])
    )
    yes = (t["time"][e, edge] == delta[a]) & (
        follow_edge & (t["time"][e] > delta[a, None]) & (t["time"][e] <= 192)
    ).any(1)
    follow[a[yes]] = True

    info = dict(
        delta=delta,
        fire=fired,
        end=end,
        wait=wait0,
        harm=harm,
        slow=slow,
        half=half,
        win=won,
        cover=follow,
        item=hand[j, i, 0],
    )
    names = d.groupby(["series", "demo"]).ngroup().to_numpy()[r[j]]
    _, first, g = np.unique(names, return_index=True, return_inverse=True)
    demo = r[j[first]]
    arena = d["map"].to_numpy()[demo]
    folds = dict(
        strict=list(partners(d, demo, 0, "both", True)),
        teams=list(partners(d, demo, 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    for sets in folds.values():
        assert (sum(te.astype(int) for _, te in sets) == 1).all()
    # Separate silence due to recorded deaths from windows where the
    # player was still alive. Labels do not participate in selection.
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rep = np.full(rounds.max() + 1, len(d))
    np.minimum.at(rep, rounds, np.arange(len(d)))
    event = np.load(OUT / "popfire-local.npz")["events"]
    freeze = np.zeros(len(r), np.int64)
    frame = d.iloc[r]
    for (series, demo), where in frame.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as f:
            start = f["rounds"][:, 0]
        freeze[where] = start[frame["round"].to_numpy()[where] - 1]
    now = freeze + 64 * frame.seconds.to_numpy(int)
    info["tick"] = now[j]
    death = np.full(len(i), 999)
    ep = rep[rounds[r[j]]]
    assert np.isin(np.unique(event[:, 0]), rep).all()
    for slot in range(10):
        ok = (event[:, 5] == 1) & (event[:, 3] == slot)
        stamp = (event[ok, 0].astype(np.int64) << 32) + event[ok, 1]
        stamp = np.r_[np.sort(stamp), np.iinfo(np.int64).max]
        k = i == slot
        pos = (ep[k].astype(np.int64) << 32) + info["tick"][k]
        death[k] = np.minimum(stamp[np.searchsorted(stamp, pos + 1)] - pos, 999)
    info["death"] = death
    print(
        len(i),
        "lock",
        lock.sum(),
        harm[lock].sum(),
        "short discharges",
        (lock & (fired <= end)).sum(),
        "held",
        risk.sum(),
        slow[risk].sum(),
        flush=True,
    )
    return d, r[j], i, g, folds, status, info, designs(z, r, h, live, hand, pose, wait, loaded, j, i)


def designs(z, r, h, live, hand, pose, wait, loaded, j, i):
    target = np.array([np.where(a == J)[0] for a in range(10)])
    peer = roll(live)[j, i]
    p = pose[j, -1, i]
    dv = np.nan_to_num(p[:, 14:17] - pose[j, 1, i, 14:17])
    speed = np.linalg.norm(dv, axis=1) / 62.5
    angle = np.deg2rad(p[:, 12] - pose[j, 1, i, 12])
    x = h[r[j], -1, i]
    item, ammo, reload = hand[j, i].T
    age = wait[j, -1, i] / 64

    # All state below precedes or includes only the pause.
    def exposure(key, slot):
        return z[key][j[:, None], target[slot]]

    state = exposure("state", i)
    a = state.max(1)
    near = state[:, :, 0]
    face = state[:, :, 2]
    own = state[:, :, 3]
    recent = exposure("cue", i)
    sight = state[:, :, 9] > 0
    clear = state[:, :, 13] > 0

    def channel(q):
        return np.c_[q.max(1), (q * face).max(1), (q * near).max(1)]

    # Coarse status and physical exposure.
    timer = np.c_[np.ones(len(j)), age, age**2]
    own_state = np.c_[
        np.ones(len(j)),
        i < 5,
        loaded[j, i],
        item == 1,
        item == 2,
        item == 3,
        item == 4,
        ammo.clip(0, 20) / 20,
        reload > 0,
        x[:, 5] / 100,
        x[:, 7] / 5000,
        p[:, 9] > 0,
        p[:, 10] > 0,
        speed,
        np.nan_to_num(1 - np.cos(angle)),
        a[:, 10],
        recent[:, :, 3].max(1),
    ]
    direct = np.c_[
        own_state,
        a[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15]],
        channel(state[:, :, 16]),
        channel(state[:, :, 22]),
        channel(state[:, :, 24]),
        channel(state[:, :, 9] * state[:, :, 16]),
        ((1 - state[:, :, 15]) * clear * face).max(1),
        np.sort(face * clear, axis=1)[:, -2],
    ]
    cue = np.c_[recent.max(1), channel(recent[:, :, 2]), channel(recent[:, :, 8])]
    basic = np.c_[direct, cue]

    def role(slot, horizon):
        z = wait[j, horizon, slot] / 64 * loaded[j, slot]
        return np.c_[z, z > 0, z > 0.25, z > 0.75, z * speed, z * sight.any(1), z * face.max(1)]

    status = role(i, -1)
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")

    def movement(slot, direction, mode):
        q = grid[r[j, None], target[slot], direction]
        if mode == "hold":
            q = q[:, :, :, :, [0]]
        if mode == "alone":
            q = q[:, :, :, [0], :]
        both = q[:, :, :, min(q.shape[3] - 1, 1), min(q.shape[4] - 1, 1)]
        summary = []
        for gross in (both, q.mean((3, 4))):
            summary.extend(
                [
                    gross.max(1),
                    (gross * near[:, :, None]).max(1),
                    (gross * face[:, :, None]).max(1),
                    (gross * own[:, :, None]).max(1),
                ]
            )
        return np.column_stack(summary)

    assert np.isfinite(basic).all()
    yield "duration", timer
    yield "location", np.c_[basic, status]
    motion = movement(i, 0, "both")
    yield "geometry", np.c_[basic, motion]
    yield "full", np.c_[basic, status, motion]
    yield "hold", np.c_[basic, status, movement(i, 0, "hold")]
    yield "alone", np.c_[basic, status, movement(i, 0, "alone")]
    yield "back", np.c_[basic, status, movement(i, 1, "both")]
    yield "peer", np.c_[basic, status, movement(peer, 0, "both")]
    yield "old", np.c_[basic, role(i, 0), motion]
    yield "swap", np.c_[basic, role(peer, -1), motion]
    yield "mute", np.c_[direct, status, motion]
    # Are any of my teammates currently covering the same rival?
    # Predicted pathways have independent stop and keep-moving options.
    allied = live[j] & (np.arange(10)[None, :] // 5 == i[:, None] // 5) & (np.arange(10)[None, :] != i[:, None])
    attention = z["state"][:, :, 2].reshape(-1, 10, 5)
    ready = loaded & (wait[:, -1] <= 1)
    on = z["state"][:, :, 9].reshape(-1, 10, 5)
    lean = z["forward"][:, :, 0].reshape(-1, 10, 5)
    active = allied & ready[j]
    now = (active[:, :, None] * attention[j] * on[j]).max(1)
    soon = (active[:, :, None] * attention[j] * lean[j]).max(1)
    threat = exposure("forward", i)[:, :, 0]

    def guards(x):
        return np.c_[x.max(1), x.sum(1), channel(x * threat), channel(x * sight), channel(x * (1 - state[:, :, 15]))]

    common = np.c_[basic, status, motion, active.sum(1) / 4, allied.sum(1) / 4]
    yield "assist", np.c_[common, guards(now), guards(soon)]
    yield "wrong", np.c_[common, guards(np.roll(now, 1, axis=1)), guards(np.roll(soon, 1, axis=1))]


def models(x, g, folds, info, status):
    # For transfer, no discharge restriction in the training labels.
    ticks = np.arange(8, 161, 8)
    time = info["delta"]
    shot = info["fire"]
    hit = time[:, None] <= ticks
    target = np.c_[hit, info["slow"], info["half"], info["win"], np.minimum(time, shot) >= 64]
    allfit = ridge(x, target, g >= 0, g, folds, 50, True)
    direct = ridge(x, info["harm"][:, None].astype(float), status["lock"], g, folds, 50, True)
    # Estimated silence through tick 63. A later shot can prevent success.
    eligible = np.minimum(time, shot) >= 64
    exposed = time <= 160
    y = np.c_[exposed, info["slow"]]
    late = ridge(x, y, eligible, g, folds, 50, True)
    conv = ridge(x, info["slow"][:, None].astype(float), eligible & exposed, g, folds, 75, True)
    row = np.arange(len(time))

    def at(p, t):
        l = t // 8
        rem = t % 8
        return p[row, l] * (1 - rem / 8) + p[row, l + 1] * (rem / 8)

    parts = {}
    for key in folds:
        p = allfit[key]
        dist = np.c_[np.zeros(len(p)), p[:, : len(ticks)]].clip(0, 1)
        end = info["end"]
        gate = p[:, -1].clip(0, 1)
        after = late[key].clip(0, 1)
        rate = conv[key][:, 0].clip(0, 1)
        parts[key] = dict(
            integrated=at(dist, end),
            tail=(at(dist, end) - at(dist, np.minimum(end, 31))).clip(0, 1),
            monotone=at(np.maximum.accumulate(dist, axis=1), end),
            fixed=dist[:, 8],
            direct=direct[key][:, 0].clip(0, 1),
            gate=gate,
            slow=p[:, -4].clip(0, 1),
            half=p[:, -3].clip(0, 1),
            two=gate * after[:, 1],
            three=gate * after[:, 0] * rate,
            landed=gate * after[:, 0],
            win=p[:, -2].clip(0, 1),
        )
    return parts


def compare(d, r, g, folds, info, status, inputs):
    pred = {s: {} for s in folds}
    rows = []
    for key, x in inputs:
        parts = models(
            x,
            g,
            folds if key in ("full", "geometry", "location", "duration") else {"strict": folds["strict"]},
            info,
            status,
        )
        for split, scores in parts.items():
            pred[split][key] = scores
        print(key, flush=True)
    for split, parts in pred.items():
        for scope in ("lock", "hidden", "held", "early"):
            m = status[scope]
            ci = bootstrap(d, r[m])
            if scope == "held":
                target = info["slow"]
                method = "three"
                refs = [(k, method) for k in parts if k != "full"] + [("full", "slow"), ("full", "two")]
            else:
                target = info["harm"]
                method = "integrated"
                refs = [(k, method) for k in parts if k != "full"] + [
                    ("full", "monotone"),
                    ("full", "direct"),
                    ("full", "fixed"),
                    ("duration", "direct"),
                ]
            p = parts["full"][method][m]
            target = target[m]
            err = (p - target) ** 2
            for ref, mode in refs:
                q = parts[ref][mode][m]
                base = (q - target) ** 2
                rows.append(
                    dict(
                        scope=scope,
                        split=split,
                        model=method,
                        ref=ref + "_" + mode,
                        n=m.sum(),
                        hits=target.sum(),
                        rate=target.mean(),
                        pred=p.mean(),
                        base=base.mean(),
                        brier=err.mean(),
                        **ci(base - err),
                    )
                )
        for scope in ("held", "lock"):
            m = status[scope]
            ci = bootstrap(d, r[m])
            for ref in ("location", "geometry"):
                p = parts["full"]["win"][m]
                q = parts[ref]["win"][m]
                y = info["win"][m]
                err = (p - y) ** 2
                base = (q - y) ** 2
                rows.append(
                    dict(
                        scope=scope,
                        split=split,
                        model="win",
                        ref=ref,
                        n=m.sum(),
                        rate=y.mean(),
                        pred=p.mean(),
                        base=base.mean(),
                        brier=err.mean(),
                        **ci(base - err),
                    )
                )
    return rows, pred


def alerts(d, r, i, info, status, rows, pred):
    frame = d.iloc[r]
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    time = frame.seconds.to_numpy()

    def first(q, mask):
        z = np.flatnonzero(mask)
        if not len(z):
            return z
        rank = z[np.lexsort((i[z], -q[z], time[z], group[z]))]
        return rank[np.r_[True, np.diff(group[rank]) != 0]]

    # Exploratory late/approaching screen subgroups at the same thresholds.
    for lane in ("late_open", "incoming", "early_open"):
        for pop in ("hidden", "held"):
            use = status[pop] & status[lane]
            kind = "three" if pop == "held" else "integrated"
            target = info["slow" if pop == "held" else "harm"]
            p = pred["strict"]["full"][kind]
            for cut in (0, 0.05, 0.10):
                ix = first(p, use & (p >= cut))
                if len(ix) < 10:
                    continue
                hit = target[ix]
                yes = ix[hit]
                rows.append(
                    dict(
                        scope="opener_" + pop,
                        split="strict",
                        model=lane,
                        cut=cut,
                        n=len(ix),
                        hits=hit.sum(),
                        pred=p[ix].mean(),
                        rate=hit.mean(),
                        named=info["named"][yes].sum(),
                        cover=info["cover"][yes].sum(),
                        wins=info["win"][yes].sum(),
                        killed=(info["death"][yes] <= info["delta"][yes] + 16).sum(),
                        lead=np.median(info["delta"][yes]) / 64 if len(yes) else np.nan,
                        **bootstrap(d, r[ix])(hit - p[ix]),
                    )
                )
                if pop == "held" and lane == "late_open" and cut == 0.05 and len(yes):
                    q = yes[p[yes].argmax()]
                    v = d.iloc[r[q]]
                    print(
                        "late opening",
                        v.pair,
                        v["map"],
                        v["round"],
                        v.seconds,
                        i[q] + 1,
                        p[q],
                        {k: w[q] for k, w in info.items()},
                        flush=True,
                    )
    for scope in ("lock", "hidden", "held", "early", "tail"):
        method = "three" if scope == "held" else "integrated"
        target = info["slow"] if scope == "held" else info["harm"]
        alternatives = ["slow", "two"] if scope == "held" else ["fixed", "direct"]
        if scope == "tail":
            method = "tail"
            target = info["harm"] & (info["delta"] >= 32)
            alternatives = ["integrated"]
        for key, kind in [("full", method), ("location", method)] + [("full", q) for q in alternatives]:
            p = pred["strict"][key][kind]
            m = status["early"] if scope == "tail" else status[scope]
            for cut in (0.03, 0.05, 0.10, 0.20):
                ix = first(p, m & (p >= cut))
                if len(ix) < 10:
                    continue
                hit = target[ix]
                yes = ix[hit]
                rows.append(
                    dict(
                        scope="first_" + scope,
                        split="strict",
                        model=key + "_" + kind,
                        n=len(ix),
                        hits=hit.sum(),
                        rate=hit.mean(),
                        pred=p[ix].mean(),
                        cut=cut,
                        early=(info["delta"][ix] < 64).sum(),
                        half=(info["delta"][yes] >= 32).sum(),
                        later=(info["delta"][yes] >= 64).sum(),
                        cover=info["cover"][yes].sum(),
                        named=info["named"][yes].sum(),
                        killed=(info["death"][yes] <= info["delta"][yes] + 16).sum(),
                        wins=info["win"][yes].sum(),
                        miss_wins=(info["win"][ix] & ~hit).sum(),
                        lead=np.median(info["delta"][yes]) / 64 if len(yes) else np.nan,
                        **bootstrap(d, r[ix])(hit - p[ix]),
                    )
                )
                if cut == 0.05 and key == "full" and kind == method and scope in ("hidden", "held", "tail"):
                    for outcome in (hit, ~hit):
                        select = ix[outcome]
                        if len(select):
                            q = select[p[select].argmax()]
                            row = d.iloc[r[q]]
                            print(
                                "case",
                                scope,
                                row.pair,
                                row["map"],
                                row["round"],
                                row.seconds,
                                i[q] + 1,
                                p[q],
                                {k: v[q] for k, v in info.items() if np.ndim(v) == 1},
                                flush=True,
                            )


def main():
    d, r, i, g, folds, status, info, inputs = data()
    rows, pred = compare(d, r, g, folds, info, status, inputs)
    pairs(d, r, i, info, status, g, folds, rows, pred)
    alerts(d, r, i, info, status, rows, pred)
    pd.DataFrame(rows).to_csv(OUT / "piedmontiteview.csv", index=False, float_format="%.8f")


def pairs(d, r, i, info, status, g, folds, rows, pred):
    # Additional question: at the same alert clocks, who may punish
    # the named player's exposure? Never choose a candidate from labels.
    z, t = read()
    pos = np.full(len(d), -1)
    pos[z["r"]] = np.arange(len(z["r"]))
    j = pos[r]
    assert (j >= 0).all()
    slots = np.array([np.where(q == J)[0] for q in range(10)])[i]
    opp = I[slots]
    valid = z["valid"][j[:, None], slots]
    age = t["time"][j[:, None], slots]
    np.testing.assert_array_equal(age.min(1), info["delta"])
    earliest = (age == info["delta"][:, None]) & (age <= 160)
    y = earliest / earliest.sum(1, keepdims=True).clip(min=1)
    rows0 = np.flatnonzero(status["lock"] | status["held"])
    # Only labeled hits in training. All eligible cases in testing.
    a, b = np.where(valid & ((info["delta"] <= 160) | status["lock"] | status["held"])[:, None])
    h = j[a]
    edge = slots[a, b]
    state = z["state"][h, edge]
    cue = z["cue"][h, edge]
    common = np.c_[np.ones(len(a)), state, cue]
    labels = y[a, b].astype(float)[:, None]
    available = valid[rows0]
    have = available.any(1)
    assert (have | (info["delta"][rows0] > 160)).all()

    def norm(v):
        p = available * v.clip(0.001, 1)
        return p / p.sum(1, keepdims=True).clip(1e-5)

    forecasts = {}
    nearest = norm(z["state"][j[rows0, None], slots[rows0], 0] ** 4)
    for form in ("static", "ahead", "back"):
        x = common
        if form != "static":
            x = np.c_[
                common,
                z["forward" if form == "ahead" else "reverse"][h, edge],
                z["side" if form == "ahead" else "lag"][h, edge],
            ]
        fit = ridge(x, labels, info["delta"][a] <= 160, g[a], folds, 40, True)
        for split, p in fit.items():
            raw = np.zeros_like(age, dtype=float)
            raw[a, b] = p[:, 0]
            forecasts[split, form] = norm(raw[rows0])
    # Compare exposure with actual motion, holding the threatened
    # player still or freezing the opposing team. These are ray probes,
    # not executable paths, and ignore smoke in extrapolated wall rays.
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    ray = grid[r[rows0, None], slots[rows0], 0]
    open_now = ray[:, :, 0, 0, 0].any(1)
    move = ray[:, :, :, 1, 1].any(1)
    hold = ray[:, :, :, 1, 0].any(1)
    groups = dict(
        now=open_now,
        enters=~open_now & (move & ~hold).any(1),
        incoming=~open_now & hold.any(1),
        avoids=~open_now & (hold & ~move).any(1),
        behind=~open_now & ~move.any(1) & ~hold.any(1),
        early_open=~open_now & move[:, 0],
        late_open=~open_now & ~move[:, 0] & move[:, 1:].any(1),
    )
    for name in ("late_open", "incoming", "early_open"):
        status[name] = np.zeros(len(i), bool)
        status[name][rows0] = groups[name]
    for scope in ("hidden", "held"):
        kind = "three" if scope == "held" else "integrated"
        label = info["slow" if scope == "held" else "harm"]
        for name, mask in groups.items():
            cut = rows0[mask & status[scope][rows0]]
            if not len(cut):
                continue
            p = pred["strict"]["full"][kind][cut]
            q = pred["strict"]["location"][kind][cut]
            truth = label[cut]
            rows.append(
                dict(
                    scope="lane_" + scope,
                    split="strict",
                    model=name,
                    ref="location",
                    n=len(cut),
                    hits=truth.sum(),
                    rate=truth.mean(),
                    pred=p.mean(),
                    base_pred=q.mean(),
                    **bootstrap(d, r[cut])((q - truth) ** 2 - (p - truth) ** 2),
                )
            )
        # Skill beyond geometry from adding same-threat allied exposure.
        m = status[scope]
        ally = pred["strict"]["assist"][kind][m]
        other = pred["strict"]["wrong"][kind][m]
        rows.append(
            dict(
                scope=scope,
                split="strict",
                model="assist",
                ref="wrong",
                n=m.sum(),
                hits=label[m].sum(),
                rate=label[m].mean(),
                pred=ally.mean(),
                **bootstrap(d, r[m])((other - label[m]) ** 2 - (ally - label[m]) ** 2),
            )
        )
    winner = forecasts["strict", "ahead"].argmax(1)
    info["threat"] = np.zeros(len(i), int)
    info["threat"][rows0] = opp[rows0, winner] + 1
    info["threat"][rows0[~have]] = 0
    info["actual"] = np.where(earliest.any(1), opp[np.arange(len(i)), earliest.argmax(1)] + 1, 0)
    info["named"] = y[np.arange(len(i)), (info["threat"] - 1) % 5] * (info["threat"] > 0)
    for split in folds:
        for scope in ("lock", "held", "hidden"):
            selected = status[scope][rows0]
            called = info["slow" if scope == "held" else "harm"][rows0]
            prob = pred[split]["full"]["three" if scope == "held" else "integrated"][rows0]
            truth = y[rows0] * called[:, None]

            def err(share, prob=prob, truth=truth, called=called):
                q = share * prob[:, None]
                return ((q - truth) ** 2).sum(1) + (q.sum(1) - called) ** 2

            p = forecasts[split, "ahead"]
            loss = err(p)
            ix = np.flatnonzero(selected & called)
            if not len(ix):
                continue
            ci = bootstrap(d, r[rows0[selected]])
            for key, ctrl in (
                ("nearest", nearest),
                ("static", forecasts[split, "static"]),
                ("back", forecasts[split, "back"]),
            ):
                base = err(ctrl)
                rows.append(
                    dict(
                        scope="pair_" + scope,
                        split=split,
                        model="ahead",
                        ref=key,
                        n=selected.sum(),
                        hits=len(ix),
                        named=truth[ix, p[ix].argmax(1)].sum(),
                        other=truth[ix, ctrl[ix].argmax(1)].sum(),
                        ties=(earliest[rows0[ix]].sum(1) > 1).sum(),
                        brier=loss[selected].mean(),
                        base=base[selected].mean(),
                        **ci(base[selected] - loss[selected]),
                    )
                )


if __name__ == "__main__":
    main()
