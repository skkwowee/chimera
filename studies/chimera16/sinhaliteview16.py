"""Sinhalite. Is the far-site defender about to take fire without backup?

Use Danburite preplant defender clocks, pairing each prospective mover
with the live defender nearest the opposite footprint by route. That
anchor must be closer to the opposite site and at least 900 units from
the mover. Friendly shared telemetry and coarse public site footprints
only. No unseen attacker position, identity or eventual site supplied.
The primary is the strict Brier reduction for isolated harm from correctly
locating teammate step reports vs pooled reports given gun report location.

Isolated means first enemy firearm HP loss for the anchor in 1-10s with
neither a recorded approach nor same-attacker damage by this mover no
later than two seconds after that hit. Earlier and absent hits are
negatives. Approach requires both alive within 700u and the mover 300u
closer to the anchor's original position, checked every 0.5s through 10s.
Link requires the mover to hurt an attacker from that initial tick with
a gun, in [hit, hit+128 ticks]. Approach can precede the hit, and link
includes trades. Neither measures actual protection. Endings or missing
samples do not remove rows. Help is the other branch of harm. No future
branch, shot, injury, destination or survival filter is used in the model.
Labels use positive opposing gun damage, and any cause of death through
two seconds after it. Answered allows any other CT to deal same-attacker
damage (same tick included). Overrun requires pressure and death without
that answer. Reach requires first proximity at 1-10s. Data after a
shortened round or a missing five-second endpoint are unobserved and can
undercount physical proximity. Timely requires arrival before pressure.

Gun pulses are anonymous 125ms bins within 2000 units of demo gunfire,
without simultaneous in-range friendly gunfire (including self). Use last
8Hz poses at or before emissions. Steps use Danburite anonymous bins and
exclude self. Neither is a validated hearing model. Full adds both current
anchor report channels. Gun and step use one channel at the anchor plus
aggregates and the prospective mover's own reports. Late uses the previous
second. Wrong uses a different living CT excluding the mover if possible.
Stage adds activity interactions. Rhythm adds timing. Flip shifts pulses
a half second inside the latest second. Peer replaces timing by another
CT. React interacts preceding pulses with recent anchor motion. Near uses
the closest CT to the anchor. All forecasts are held ridge fits. Positive
gain is Brier reduction vs reference. Strict excludes teams, event and map.
Teams allows same map. Maps excludes map alone. Intervals resample series
for fixed predictions. Once uses one nearest qualifying mover per anchor
per time. First calls are earliest per round with highest score on ties.

Reciprocal comparisons use two opposing-site defenders who qualify in
each direction at the same pause. Require no CT gunfire, injury or
estimated sight in the last second and exactly one of those two with
the given pulse. Muted excludes gun pulses for both. Fresh also requires
no living CT step pulse a second earlier. Rate and control refer to
the defender with the pulse vs the other. Rotate means the OTHER player
moves toward the given defender's site (Danburite criterion). Away is
a plant there within 1-15s. Gain is a raw rate difference or the residual
after subtracting the model gap. First reciprocal uses one match per
round. Path rows describe subsequent rotations and outcomes. Missing
counts hits without pose coverage to the support horizon. Secondary
comparisons exploratory. No inference about communications or intent.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, norm
from danburiteview16 import prepare
from foxgloveview16 import matrix
from history16 import OUT, development
from rotateroute16 import bootstrap


def events(d):
    start = np.zeros(len(d), int)
    for (s, m), ix in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{s}_{m}.npz")["rounds"]
        start[ix] = bounds[d["round"].to_numpy()[ix] - 1, 0]
    tick = start + 64 * d.seconds.to_numpy(int)
    key = d.groupby(["series", "demo", "round"]).seconds.transform(lambda v: v.index.min()).to_numpy(int)
    log = np.load(OUT / "popfire-local.npz")["events"]
    return key, tick, log


def sound(d, key, tick, log):
    # Use only latest 128 ticks. Snapshot indices are five seconds apart.
    shot = log[(log[:, 5] == 2) & (log[:, 4] == 1) & (log[:, 2] >= 0)]
    seq = key.astype(np.int64) * 1000000 + tick
    assert tick.max() < 1000000
    order = seq.argsort()
    ids = np.searchsorted(seq[order], shot[:, 0] * 1000000 + shot[:, 1])
    r = order[ids.clip(max=len(order) - 1)]
    age = tick[r] - shot[:, 1]
    keep = (key[r] == shot[:, 0]) & (age >= 0) & (age < 128)
    r, age, src = r[keep], age[keep], shot[keep, 2]
    # Last available pose at or before emission, within one 125ms bin.
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    q = pose[r, -1 - (age + 7) // 8]
    assert r.size
    ok = q[np.arange(len(r)), src, 5] > 0
    dist = norm(q[:, 5:, :3] - q[np.arange(len(r)), src, None, :3])
    u, j = np.where((dist <= 2000) & ok[:, None] & (q[:, 5:, 5] > 0))
    bits = np.zeros((2, len(d), 5, 16), bool)
    bits[src[u] // 5, r[u], j, age[u] // 8] = True
    print("recent firearm events and pose coverage", len(r), ok.mean())
    return (bits[0] & ~bits[1]).reshape(len(d), 5, 2, 8).sum(-1)


def outcomes(d, h, t, r, j, k, key, tick, log):
    # First incoming gun HP by source. Future source used only to score link.
    hp = log[(log[:, 5] == 0) & (log[:, 4] == 1) & (log[:, 6] > 0) & (log[:, 2] >= 0) & (log[:, 3] >= 0)]
    when = np.full((len(r), 5), 9999)
    reply = when.copy()
    squad = np.full((len(r), 5, 5), 9999, int)
    for a in range(5):
        for name in ("take", "deal"):
            use = hp[(hp[:, 2] == a) & (hp[:, 3] >= 5)] if name == "take" else hp[(hp[:, 3] == a) & (hp[:, 2] >= 5)]
            slot = use[:, 3] - 5 if name == "take" else use[:, 2] - 5
            # Group by round AND CT, then ticks. Keep same-tick replies.
            times = np.sort((use[:, 0] * 5 + slot) * 1000000 + use[:, 1])
            if not len(times):
                continue
            if name == "take":
                base = (key[r] * 5 + k) * 1000000 + tick[r]
                off = np.searchsorted(times, base + 1)
                dt = np.r_[times, 10**15][off] - base
                when[:, a] = dt.clip(max=9999)
            else:
                base = (key[r] * 5 + j) * 1000000 + tick[r]
                off = np.searchsorted(times, base + when[:, a])
                dt = np.r_[times, 10**15][off] - base
                reply[:, a] = dt.clip(max=9999)
                for ct in range(5):
                    base = (key[r] * 5 + ct) * 1000000 + tick[r]
                    off = np.searchsorted(times, base + when[:, a])
                    dt = np.r_[times, 10**15][off] - base
                    squad[:, ct, a] = dt.clip(max=9999)
    hit = when.min(1)
    pressured = (hit >= 64) & (hit <= 640)
    link = pressured & ((when == hit[:, None]) & (reply <= hit[:, None] + 128)).any(1)
    slots = np.arange(len(r))
    np.testing.assert_array_equal(squad[slots, j], reply)
    other = ((when[:, None, :] == hit[:, None, None]) & (squad <= hit[:, None, None] + 128)).any(2)
    other[slots, k] = False
    answered = pressured & other.any(1)
    assert not (link & ~answered).any()
    casualty = log[(log[:, 5] == 1) & (log[:, 3] >= 5)]
    death = np.sort((casualty[:, 0] * 5 + casualty[:, 3] - 5) * 1000000 + casualty[:, 1])
    base = (key[r] * 5 + k) * 1000000 + tick[r]
    dead = (np.r_[death, 10**15][np.searchsorted(death, base + 1)] - base) <= hit + 128
    fields = ["series", "demo", "round", "seconds"]
    index = pd.MultiIndex.from_frame(d[fields])
    arrival = np.full(len(r), 9999)
    available = np.zeros(len(r), int)
    first = h[r, -1, k + 5, :3]
    start = norm(h[r, -1, j + 5, :3] - first)
    for seconds in (5, 10):
        future = d.iloc[r][fields].copy()
        future.seconds += seconds
        row = index.get_indexer(pd.MultiIndex.from_frame(future))
        use = np.flatnonzero(row >= 0)
        v = row[use]
        available[use] = seconds * 64
        helper = h[v, -10:, j[use] + 5]
        anchor = h[v, -10:, k[use] + 5]
        near = norm(helper[:, :, :3] - anchor[:, :, :3]) <= 700
        moved = start[use, None] - norm(helper[:, :, :3] - first[use, None]) >= 300
        joint = near & moved & (helper[:, :, 5] > 0) & (anchor[:, :, 5] > 0)
        lag = (seconds - 5) * 64 + 32 * (1 + joint.argmax(1))
        arrival[use] = np.minimum(arrival[use], np.where(joint.any(1), lag, 9999))
    reach = (arrival >= 64) & (arrival <= 640)
    help_ = pressured & ((arrival <= hit + 128) | link)
    isolated = pressured & ~help_
    won = d.win.to_numpy()[r] == 0
    return (
        dict(
            pressure=pressured,
            isolated=isolated,
            help=help_,
            reach=reach,
            link=link,
            timely=pressured & (arrival < hit),
            lost=isolated & ~won,
            unanswered=pressured & ~answered,
            answered=answered,
            overrun=pressured & ~answered & dead,
            dead=pressured & dead,
        ),
        hit,
        arrival,
        available,
    )


def build():
    d, t, x, f, y = prepare()
    h = development()[1]
    r, j, target = t["r"], t["j"], t["target"]
    with np.load(OUT / "pressgrid-local.npz") as bank:
        dist = bank["dist"]
    live = h[r, -1, 5:, 5] > 0
    far = dist[r, target, -1, 5:, 0]
    near = dist[r, 1 - target, -1, 5:, 0]
    eligible = live & (far < near)
    k = np.where(eligible, far, np.inf).argmin(1)
    a = np.arange(len(r))
    gap = norm(h[r, -1, j + 5, :3] - h[r, -1, k + 5, :3])
    use = eligible[a, k] & (gap >= 900)
    t = {name: v[use] for name, v in t.items()}
    y = {name: v[use] for name, v in y.items()}
    r, j, k, live, far, gap, target = [v[use] for v in (r, j, k, live, far, gap, target)]
    x = x[use]
    a = np.arange(len(r))
    key, tick, log = events(d)
    cues = sound(d, key, tick, log)[r]
    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        lookup = np.full((len(d), 10), -1)
        lookup[z["r"], z["j"]] = np.arange(len(z["r"]))
        where = lookup[r, 5:]
        assert (where[live] >= 0).all()
        pulse = z["bits"][where].reshape(len(r), 5, 2, 8)
        step = pulse.sum(3)
    with np.load(OUT / "pastview-local.npz") as z:
        view = z["possible"][r, -2:, 5:, :5].any((1, 3))
        flash = z["flash"][r, -1, 5:] > 0
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:, 5:].sum(1) > 0
    status = h[r, -1, 5:]
    prior = h[r, -3, 5:]
    loss = (prior[:, :, 5] - status[:, :, 5]) / 100
    actor = status[a, k]
    baseline = np.c_[
        gap / 1000,
        np.exp(-gap / 750),
        far[a, k] / 1000,
        actor[:, 5] / 100,
        actor[:, 7] / 5000,
        view[a, k],
        flash[a, k],
        fire[a, k],
        loss[a, k],
        norm(actor[:, :3] - prior[a, k, :3]) / 250,
    ]
    other = live & (np.arange(5) != j[:, None])
    alternate = np.where(other & (np.arange(5) != k[:, None]), (np.arange(5) - k[:, None]) % 5, 6).argmin(1)
    alternate = np.where(live.sum(1) > 2, alternate, k)
    assert (alternate != j).all() and live[a, alternate].all()

    def features(code, period, slot):
        v = np.log1p(code[:, :, period])
        buddy = v[a, slot]
        personal = v[a, j]
        return np.c_[buddy, buddy > 0, buddy * (gap / 1000), buddy * personal]

    def summary(code):
        return np.c_[np.log1p(code[a, j]), np.log1p((code * other[:, :, None]).sum(1))]

    def project(lag, swap=False):
        shift = h[r, -1 - lag, 5:, :3] - h[r, -3 - lag, 5:, :3]
        u = shift[a, j]
        v = shift[a, alternate if swap else k]
        direction = actor[:, :3] - status[a, j, :3]
        velocity = norm(direction - 2 * (u - v))
        progress = (direction * u).sum(1) / gap
        lead = (direction * v).sum(1) / gap
        return np.c_[
            progress / 200,
            lead / 200,
            (gap - velocity) / 400,
            np.exp(-velocity / 700),
            progress > 100,
            lead > 100,
            velocity < 700,
        ]

    # Anchor's closest friendly alternative. No opponent information.
    localgap = norm(status[:, :, :3] - actor[:, None, :3])
    adjacent = np.where(live & (np.arange(5) != k[:, None]), localgap, np.inf).argmin(1)
    assert (adjacent != k).all()

    def support(slot):
        other = status[a, slot]
        reach = localgap[a, slot]
        distance = norm(prior[a, slot, :3] - actor[:, :3])
        same = norm(prior[a, slot, :3] - prior[a, k, :3])
        face = np.cos(np.deg2rad(other[:, 3] - actor[:, 3]))
        return np.c_[
            np.exp(-reach / 500),
            reach / 1000,
            reach <= 700,
            (distance - reach) / 250,
            (same - reach) / 250,
            face,
            face * np.exp(-reach / 500),
            other[:, 5] / 100,
            other[:, 7] / 5000,
            view[a, slot],
            flash[a, slot],
            fire[a, slot],
            loss[a, slot],
            np.log1p(step[a, slot, 0]),
            np.log1p(cues[a, slot, 0]),
        ]

    def timing(slot, flip=False):
        length = pulse[a, slot, 0]
        if flip:
            length = np.roll(length, 4, axis=1)
        last = length[:, :4].sum(1)
        early = length[:, 4:].sum(1)
        prior = step[a, slot, 1]
        return np.c_[
            length.reshape(len(a), 4, 2).sum(2),
            last > 0,
            early > 0,
            (last > 0) & (early == 0) & (prior == 0),
            (last > 0) & (early > 0),
            last - early,
            (last > 0) & (prior > 0),
            np.log1p(prior),
        ]

    def reaction(slot, age):
        old = h[r, -2 - age, slot + 5]
        new = h[r, -1 - age, slot + 5]
        speed = norm(new[:, :3] - old[:, :3]) / 125
        ang = np.cos(np.deg2rad(old[:, 3] - new[:, 3]))
        trigger = pulse[a, k, 0, 4:].any(1)
        return np.c_[speed, ang, speed * trigger, ang * trigger]

    def modulation(role):
        # Saturation and competing urgency. Assess a recent step at the
        # defender when they are already engaged vs quiet, early vs late.
        danger = np.log1p(step[a, role, 0])[:, None]
        mt = d.seconds.to_numpy()[r] / 100
        shift = norm(actor[:, :3] - prior[a, k, :3]) / 250
        context = np.c_[
            view[a, k],
            flash[a, k],
            fire[a, k],
            loss[a, k],
            np.log1p(cues[a, k, 0]),
            shift,
            mt,
            mt**2,
            mt > 0.5,
            far[a, k] / 1000,
            actor[:, 5] / 100,
            actor[:, 7] / 5000,
            live.sum(1) / 5,
            localgap[a, adjacent] / 1000,
        ]
        return np.c_[danger * context, danger**2, mt**3, mt > 0.6, mt > 0.8]

    features_all = dict(
        rhythm=timing(k),
        flip=timing(k, True),
        peer=timing(alternate),
        react=reaction(k, 0),
        early=reaction(k, 1),
        other=reaction(alternate, 0),
        stage=modulation(k),
        misplaced=modulation(alternate),
        local=support(adjacent),
        remote=support(j),
        context=x[:, f["long"]],
        holder=baseline,
        pool=np.c_[summary(cues), summary(step)],
        step=features(step, 0, k),
        gun=features(cues, 0, k),
        old_step=features(step, 1, k),
        old_gun=features(cues, 1, k),
        peer_step=features(step, 0, alternate),
        peer_gun=features(cues, 0, alternate),
        now=project(0),
        past=project(2),
        wrong=project(0, True),
    )
    basic = "context holder pool now"
    full = basic + " step gun"
    m, forms = matrix(
        features_all,
        dict(
            static="context holder pool step gun",
            base=basic,
            full=full,
            step=basic + " step",
            gun=basic + " gun",
            late=basic + " old_step old_gun",
            wrong=basic + " peer_step peer_gun",
            stale="context holder pool past step gun",
            move_peer="context holder pool wrong step gun",
            near=full + " local",
            remote=full + " remote",
            stage=full + " stage",
            misplaced=full + " misplaced",
            rhythm=full + " stage rhythm",
            flip=full + " stage flip",
            peer=full + " stage peer",
            react=full + " stage rhythm react",
            early=full + " stage rhythm early",
            other=full + " stage rhythm other",
        ),
    )
    truth, hit, arrival, available = outcomes(d, h, t, r, j, k, key, tick, log)
    truth.update(away=y["away"], rotate=y["rotate"], win=y["win"])
    truth.update(fast=hit < 64, sooner=(hit >= 64) & (hit <= 256), later=(hit > 256) & (hit <= 640))
    print("eligible", len(r), len(np.unique(t["slot"])))
    # Choose one approaching option per anchor-clock without outcome information.
    order = np.lexsort((j, gap, k, r))
    only = np.zeros(len(r), bool)
    only[order[np.r_[True, np.diff((r * 5 + k)[order]) != 0]]] = True
    t.update(
        only=only,
        nearest=adjacent,
        localgap=localgap[a, adjacent],
        anchor=k,
        hit=hit,
        arrival=arrival,
        available=available,
        step=step[a, k, 0],
        gun=cues[a, k, 0],
        gap=gap,
        well=~fire[a, k] & ~view[a, k] & (loss[a, k] == 0),
    )
    return d, t, m, forms, truth


def paired(d, t, y, p, split, rows):
    # Reciprocal views A->B and B->A. Compare the two defenders' next
    # injuries at the identical clock. Neither was visibly engaged and
    # exactly one has a recent pulse of the focal kind.
    r, j, k = t["r"], t["j"], t["anchor"]
    lookup = np.full((len(d), 5, 5), -1)
    lookup[r, j, k] = np.arange(len(r))
    counterpart = lookup[r, k, j]
    both = (counterpart >= 0) & t["clear"]
    for typ, signal in dict(
        step=t["step"] > 0, gun=t["gun"] > 0, muted=(t["step"] > 0) & (t["gun"] == 0), fresh=(t["step"] > 0) & t["new"]
    ).items():
        pure = both.copy()
        if typ == "muted":
            pure &= (t["gun"] == 0) & (t["gun"][counterpart] == 0)
        if typ == "fresh":
            pure &= t["new"]
        a = np.flatnonzero(pure & signal & ~signal[counterpart])
        if not len(a):
            continue
        b = counterpart[a]
        np.testing.assert_array_equal(r[a], r[b])
        assert len(np.unique(r[a])) == len(a)
        for scope in ("every", "first"):
            use = (
                np.arange(len(a))
                if scope == "every"
                else first(t["slot"][a], d.seconds.to_numpy()[r[a]], np.zeros(len(a)), a >= 0)
            )
            u, v = a[use], b[use]
            if len(u) < 40:
                continue
            ci = bootstrap(d, r[u])
            for label in ("pressure", "isolated", "unanswered", "overrun", "rotate", "away"):
                if split != "strict" and label != "pressure":
                    continue
                if typ == "fresh" and label not in ("pressure", "overrun"):
                    continue
                left, right = y[label][u].astype(float), y[label][v].astype(float)
                for name in ("raw", "gun", "full"):
                    if split != "strict" and name == "raw":
                        continue
                    q = p[name][label] if name != "raw" else np.zeros(len(r))
                    rows.append(
                        dict(
                            split=split,
                            part=typ + "_" + scope,
                            label=label,
                            model=name,
                            n=len(u),
                            rate=left.mean(),
                            pred=q[u].mean(),
                            control=right.mean(),
                            other=q[v].mean(),
                            **ci(left - right - (q[u] - q[v])),
                        )
                    )
            if split == "strict" and scope == "first":
                for key, subset in dict(anchor=u, opposite=v).items():
                    for view, mask in dict(
                        all=subset >= 0,
                        rotated=y["rotate"][subset],
                        stayed=~y["rotate"][subset],
                        calm=t["quiet"][subset],
                    ).items():
                        w = subset[mask]
                        if len(w) < 10:
                            continue
                        hits = w[y["pressure"][w]]
                        rows.append(
                            dict(
                                split=split,
                                part=typ + "_path",
                                label=view,
                                model=key,
                                n=len(w),
                                rate=y["pressure"][w].mean(),
                                pred=p["full"]["pressure"][w].mean(),
                                hits=len(hits),
                                help=y["help"][w].sum(),
                                link=y["link"][w].sum(),
                                timely=y["timely"][w].sum(),
                                reached=y["reach"][w].sum(),
                                dead=y["dead"][w].sum(),
                                answered=y["answered"][w].sum(),
                                overrun=y["overrun"][w].sum(),
                                rotate=y["rotate"][w].sum(),
                                away=y["away"][w].sum(),
                                won=y["win"][w].sum(),
                                planted_lost=(y["away"][w] & ~y["win"][w]).sum(),
                                lead=np.median(t["hit"][hits]) / 64 if len(hits) else np.nan,
                                hitwin=y["win"][hits].mean() if len(hits) else np.nan,
                                missing=(t["available"][hits] < np.minimum(t["hit"][hits] + 128, 640)).sum(),
                            )
                        )
            if split == "strict" and scope == "first" and typ == "muted":
                for mask in (
                    y["overrun"][u] & y["rotate"][u] & ~y["pressure"][v],
                    ~y["pressure"][u] & y["pressure"][v],
                ):
                    if not mask.any():
                        continue
                    delta = p["full"]["isolated"][u] - p["full"]["isolated"][v]
                    w = np.flatnonzero(mask)[delta[mask].argmax()]
                    h = np.array([u[w], v[w]])
                    meta = d.iloc[r[h[0]]]
                    print(
                        "swap",
                        meta.demo,
                        meta["round"],
                        meta.seconds,
                        "CT anchors",
                        k[h] + 1,
                        "step",
                        t["step"][h],
                        "gap",
                        t["gap"][h[0]],
                        "prob",
                        p["full"]["isolated"][h],
                        "HP",
                        t["hit"][h],
                        "arrival",
                        t["arrival"][h],
                        "win",
                        y["win"][h[0]],
                    )


def study():
    d, t, x, forms, y = build()
    r = t["r"]
    tick = d.seconds.to_numpy()[r]
    rows = []
    print("targets", {k: int(v.sum()) for k, v in y.items()})
    for split, p in forecast(d, t, x, forms, y):
        paired(d, t, y, p, split, rows)
        for scope, mask in dict(
            all=r >= 0,
            quiet=t["quiet"] & t["silent"] & t["well"],
            silent=t["clear"] & t["silent"] & t["many"],
            far=t["gap"] > 1600,
            once=t["only"],
        ).items():
            if split != "strict" and scope not in ("all", "quiet"):
                continue
            ci = bootstrap(d, r[mask])
            for label, truth in y.items():
                if scope != "all" and label not in ("pressure", "isolated", "unanswered", "overrun"):
                    continue
                sq = {name: (model[label][mask] - truth[mask]) ** 2 for name, model in p.items()}
                for name, model in p.items():
                    if label not in ("pressure", "isolated", "unanswered", "overrun") and name not in ("gun", "full"):
                        continue
                    if label != "isolated" and name in (
                        "flip",
                        "peer",
                        "misplaced",
                        "react",
                        "early",
                        "other",
                        "move_peer",
                    ):
                        continue
                    if scope != "all" and name not in ("full", "stage", "rhythm"):
                        continue
                    ref = dict(
                        full="gun",
                        rhythm="stage",
                        flip="rhythm",
                        peer="rhythm",
                        react="rhythm",
                        early="react",
                        other="react",
                    ).get(name, "full")
                    rows.append(
                        dict(
                            split=split,
                            part=scope,
                            label=label,
                            model=name,
                            reference=ref,
                            n=mask.sum(),
                            rate=truth[mask].mean(),
                            pred=model[label][mask].mean(),
                            brier=sq[name].mean(),
                            **ci(sq[ref] - sq[name]),
                        )
                    )
        for label in ("pressure", "isolated", "unanswered", "overrun", "reach"):
            for name in ("base", "full", "rhythm"):
                if name == "base" and label != "isolated":
                    continue
                prob = p[name][label]
                for cut in [0.15, 0.25] if label == "overrun" else [0.35, 0.5, 0.65]:
                    u = first(t["slot"], tick, prob, prob >= cut)
                    if len(u) < 10:
                        continue
                    truth = y[label][u]
                    ok = u[truth]
                    stats = bootstrap(d, r[u])(truth.astype(float))
                    rows.append(
                        dict(
                            split=split,
                            part="first",
                            label=label,
                            model=name,
                            cut=cut,
                            n=len(u),
                            rate=truth.mean(),
                            pred=prob[u].mean(),
                            hits=len(ok),
                            low=stats["low"],
                            high=stats["high"],
                            eligible=np.unique(t["slot"][y[label]]).size,
                            lead=np.median(t["arrival" if label == "reach" else "hit"][ok]) / 64 if len(ok) else np.nan,
                            early=(t["hit"][u] < 64).sum(),
                            help=y["help"][u].sum(),
                            reach=y["reach"][u].sum(),
                            link=y["link"][u].sum(),
                            answered=y["answered"][u].sum(),
                            overrun=y["overrun"][u].sum(),
                            dead=y["dead"][u].sum(),
                            won=y["win"][u].sum(),
                            away=y["away"][u].sum(),
                            rotate=y["rotate"][u].sum(),
                            hitwin=y["win"][ok].mean() if len(ok) else np.nan,
                        )
                    )
                    if split == "strict" and name == "full" and cut == 0.5 and label == "isolated":
                        for group in [truth & ~y["win"][u], ~truth & y["help"][u], ~truth]:
                            cand = u[group & (t["step"][u] > 0)]
                            if not len(cand):
                                continue
                            j = cand[(prob[cand] - p["gun"][label][cand]).argmax()]
                            row = d.iloc[r[j]]
                            print(
                                row.demo,
                                row["round"],
                                row.seconds,
                                "CT helper/anchor",
                                t["j"][j] + 1,
                                t["anchor"][j] + 1,
                                "prob",
                                prob[j],
                                p["gun"][label][j],
                                "step/gun",
                                t["step"][j],
                                t["gun"][j],
                                "gap",
                                t["gap"][j],
                                "hit,arrival",
                                t["hit"][j],
                                t["arrival"][j],
                                {k: int(v[j]) for k, v in y.items()},
                            )
    pd.DataFrame(rows).to_csv(OUT / "sinhaliteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    study()
