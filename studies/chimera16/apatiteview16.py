"""Apatite. Does a new orientation toward a step predict a favorable first fight?

All living players j in development preplant pauses with a nearest living
teammate i. First occupied excess step bin of the previous second is
32..63 ticks old, with no excess in the half second before that second.
Timing is decided using only past cues. Multiple subsequent steps allowed.
Replay estimate: 125ms bins of in-radius player_sound steps minus bins
with a friendly step; no claims about actual perception or sound mixing.
For the earliest qualifying bin aggregate all directions as an anonymous
circular mean. Range uses the Tideview interpolated listener. Use only
the mean direction quantized to 30-degree sectors relative to j's yaw
at bin start. A sensitivity bound, not a recording. No hidden enemy
coordinates or emitter IDs enter the forecasts.
Teammate poses and equipment are shared. Source IDs are used only to
score after the forecast.

Define positive signed outcome if either player deals the first opposing
gun damage and negative if either takes it, within 1..5s after the pause.
Ties, earlier damage, no fight or a shortened round without a qualifying
fight are zero, regardless of what the player does. Strict primary is
MSE reduction for this signed result from adding orientation change
since the report to the step direction, movement and current context.
Also evaluate direction among actual fights as a diagnostic, independent
of the all-window forecast. Support requires the teammate to damage
the first opposing player involved, either first or within two seconds.
This includes trades, and reports need not come from that opponent.
Labels ending in link require that one of the first opponents was an
emitter in the initial bin. Identities are used solely for retrospective
attribution. Clean adds no shot or death of either in the first 63 ticks
to a positive outcome. Safe adds survival to two seconds beyond a positive
outcome. Windows stop at round end. Round outcomes are perspective-correct.

Side reports are sectors 60, 90 or 120 degrees to either side, sampled
with poses at 125ms intervals. The first interval overlaps the emission,
so movements are not necessarily reactions. Net turn is the fraction
turning at least 15 degrees toward that side minus those turning away
over half a second. Compare the leading half-second (prior), another
player's turn (mate), and the time reversal of the prior turn (rebound)
to account for selecting players who have just turned away. Stable quiet
requires listener orientation within 10 degrees of its initial value at
each prior 125ms sample for half a second, and both players with no gunfire,
HP loss or sampled possible sight in the last second through the pause.
Trajectory uses a five degree threshold per interval. These descriptive
checks do not identify perception, intent or causality.

Basic includes pair state, movement, visibility, step counts and clock.
Ref adds sector at cue. Full adds change of alignment with a fixed world
bearing during half a second from cue-bin start. Pre uses the previous
half-second, mirror reverses the turn, other uses the ally's turn, latest
extends to the pause. Both adds ally alignment along the same world
direction, ignoring parallax. Wrong mate substitutes another live player
if present. New means moving from outside to within 45 degrees, already
means remaining inside, off means moving outside, and away means remaining
outside. Signed uses the difference of two clipped marginal estimates.
Factor instead uses fight probability times conditional signed direction,
fitted within each training fold. Sensitivity compares this with directly
regressing the signed outcome at common penalties. Residual is observed
minus ref prediction, not a gain. First alert is earliest per round at
fixed threshold, highest score at ties. Lead is median seconds to damage
on hits (to helper damage for helper_link).

Alignment rows are a post-hoc audit. Select first new alignment per
round at the earliest pause, use smallest pair gap for ties, then
diagnose direction among qualifying fights. Also compare mirrored,
earlier and teammate turns applied to the listener's original sector.
For these rows gain is residual against the reference direction model,
not an improvement in accuracy. The map bounds are min/max residual
after omitting one map at a time without refitting.

Strict holds out both teams, event and map. Teams allows the map and
maps holds only the map out. Series bootstrap uses fixed held forecasts.
Secondary and subgroup checks are exploratory. All timing at 64 ticks/s.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, norm
from foxgloveview16 import matrix
from history16 import OUT, development
from rotateroute16 import bootstrap
from sinhaliteview16 import events


def wrap(a):
    return (a + 180) % 360 - 180


def cosine(a):
    return np.cos(np.deg2rad(a))


def reports(d, h, r, j, bins):
    # Reproduce the acoustic range and excess flags only for requested
    # listeners. Source attribution is passed only to label construction.
    lookup = np.full((len(d), 10), -1)
    lookup[r, j] = np.arange(len(r))
    raw = np.vstack(
        [np.load(OUT / "tideview_local" / f"{s}_{m}.npz")["rows"] for s, m in d.groupby(["series", "demo"]).indices]
    )
    raw = raw[(raw[:, 2] >= 32) & (raw[:, 2] < 64) & np.isin(raw[:, 0], r)]
    sources = np.zeros((len(r), 10), bool)
    angles = np.zeros((len(r), 2))
    for slot in range(10):
        s, src, age = raw[:, :3].astype(int).T
        idx = lookup[s, slot]
        keep = (idx >= 0) & (bins[idx] == age // 8) & (src // 5 != slot // 5)
        s, age, idx = s[keep], age[keep], idx[keep]
        delta = ((age % 32) / 32)[:, None]
        listener = h[s, -2, slot, :3] * (1 - delta) + h[s, -3, slot, :3] * delta
        toward = raw[keep, 4:] - listener
        reach = norm(toward) <= raw[keep, 3]
        a = toward[:, :2] / norm(toward[:, :2]).clip(min=0.01)[:, None]
        sources[idx[reach], src[keep][reach]] = True
        np.add.at(angles, idx[reach], a[reach])
    assert (norm(angles) > 1e-5).all()
    assert sources.any(1).all()
    return np.rad2deg(np.arctan2(angles[:, 1], angles[:, 0])), sources


def labels(d, t, sources):
    key, tick, log = events(d)
    r, i, j = t["r"], t["i"], t["j"]
    hp = log[
        (log[:, 5] == 0)
        & (log[:, 4] == 1)
        & (log[:, 6] > 0)
        & (log[:, 2] >= 0)
        & (log[:, 3] >= 0)
        & (log[:, 2] // 5 != log[:, 3] // 5)
    ]

    def next_(data, col, who, start=1):
        idx = np.sort((data[:, 0] * 10 + data[:, col]) * 1000000 + data[:, 1])
        at = (key[r] * 10 + who) * 1000000 + tick[r]
        return np.minimum(9999, np.r_[idx, 10**16][np.searchsorted(idx, at + start)] - at)

    def damage(who, give):
        a, b = (2, 3) if give else (3, 2)
        return np.column_stack([next_(hp[hp[:, b] == slot], a, who) for slot in range(10)])

    mine, theirs, ally, other = damage(j, True), damage(j, False), damage(i, True), damage(i, False)
    outgoing = np.minimum(mine, ally)
    incoming = np.minimum(theirs, other)
    hit = outgoing.min(1)
    hurt = incoming.min(1)
    lag = np.minimum(hit, hurt)
    valid = (lag >= 64) & (lag <= 320) & (hit != hurt)
    give = valid & (hit < hurt)
    take = valid & (hit > hurt)
    foe = np.minimum(outgoing, incoming) == lag[:, None]
    support = valid & ((ally <= lag[:, None] + 128) & foe).any(1)
    actor = valid & ((mine == lag[:, None]) | (theirs == lag[:, None])).any(1)
    died = log[(log[:, 5] == 1) & (log[:, 3] >= 0)]
    end = np.minimum(next_(died, 3, j), next_(died, 3, i))
    shot = log[(log[:, 5] == 2) & (log[:, 4] == 1) & (log[:, 2] >= 0)]
    firstshot = np.minimum(next_(shot, 2, j), next_(shot, 2, i))
    win = d.win.to_numpy()[r] == (j < 5)
    linked = valid & (foe & sources).any(1)
    give_link = give & (foe & sources).any(1)
    take_link = take & (foe & sources).any(1)
    helper_link = valid & ((ally <= lag[:, None] + 128) & foe & sources).any(1)
    t.update(ally_hit=np.where(foe & sources, ally, 9999).min(1), slot=key[r], lag=lag, fire=firstshot, end=end)
    return dict(
        fight=valid,
        give=give,
        take=take,
        listener=actor,
        support=support,
        reply=actor & support,
        safe=give & (end > lag + 128),
        clean=give & (firstshot >= 64) & (end >= 64),
        death=(end >= 64) & (end <= 320),
        win=win,
        linked=linked,
        give_link=give_link,
        take_link=take_link,
        helper_link=helper_link,
    )


def prepare():
    d, h = development()[:2]
    with np.load(OUT / "jettyview-rays-local.npz") as z:
        r, i, j = z["r"], z["i"], z["j"]
        ray = z["x"][:, 0, :5].astype(float)
    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        loc = np.full((len(d), 10), -1)
        loc[z["r"], z["j"]] = np.arange(len(z["r"]))
        bits = z["bits"].reshape(-1, 16)
    assert (loc[r, i] >= 0).all() and (loc[r, j] >= 0).all()
    heard = bits[loc[r, j]]
    use = heard[:, 4:8].any(1) & ~heard[:, 8:12].any(1)
    r, i, j, ray, heard = [k[use] for k in (r, i, j, ray, heard)]
    b = 7 - heard[:, :8][:, ::-1].argmax(1)
    age = b + 1
    other = bits[loc[r, i]]
    assert np.unique(10 * r + j).size == len(r)
    assert (age >= 5).all() and (age <= 8).all()
    azimuth, sources = reports(d, h, r, j, b)
    poses = np.load(OUT / "poseprior-local.npy", mmap_mode="r")

    def pose(slot, lag):
        return poses[r, -1 - lag, slot]

    j0 = pose(j, age)
    now = pose(j, 0)
    peer = pose(i, 0)
    sector = wrap(30 * np.rint(wrap(azimuth - j0[:, 3]) / 30))

    def turn(slot, k):
        p = pose(slot, age - k)
        return wrap(p[:, 3] - pose(slot, age)[:, 3])

    def reaction(delta):
        start = cosine(sector)
        facing = cosine(sector - delta)
        return np.c_[
            facing - start,
            facing >= np.sqrt(0.5),
            (facing >= np.sqrt(0.5)) & (start < np.sqrt(0.5)),
            (facing < np.sqrt(0.5)) & (start >= np.sqrt(0.5)),
        ]

    post = turn(j, 4)
    prior = -turn(j, -4)
    mate = turn(i, 4)
    # Older control has same half-second duration before first cue bin.
    # Mirror preserves amount of rotation, reverses its sign.
    live = h[r, -1, :, 5] > 0
    side = j[:, None] // 5 == np.arange(10) // 5
    friends = live & side
    gap = norm(now[:, :3] - peer[:, :3])
    assert (friends.sum(1) >= 2).all()
    np.testing.assert_allclose(h[r, -1, j, :6], now)
    with np.load(OUT / "pastview-local.npz") as z:
        sight = z["possible"][r, -3:].any((1, 3))
        flash = z["flash"][r, -1] > 0
    with np.load(OUT / "fireclock-local.npz") as z:
        shot = z["counts"][r, -2:].sum(1) > 0
    hurt = h[r, -3, :, 5] > h[r, -1, :, 5]
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1].transpose(2, 0, 1)
    armed = (item >= 4) & (ammo > 0) & (reload == 0)
    quiet = ~(shot | sight | hurt)
    idx = np.arange(len(r))

    def state(k):
        return np.c_[
            h[r, -1, k, 5] / 100,
            h[r, -1, k, 7] / 5000,
            armed[idx, k],
            flash[idx, k],
            sight[idx, k],
            shot[idx, k],
            hurt[idx, k],
        ]

    def motion(k):
        p = pose(k, age)
        u = pose(k, age + 4)
        v = pose(k, age - 4)
        return np.c_[
            norm(p[:, :3] - u[:, :3]) / 125,
            norm(v[:, :3] - p[:, :3]) / 125,
            cosine(p[:, 3] - u[:, 3]),
            cosine(v[:, 3] - p[:, 3]),
        ]

    def aim(k, v):
        delta = v[:, :2] - k[:, :2]
        return cosine(np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0])) - k[:, 3])

    def count(cue):
        return np.c_[cue[:, :4].sum(1) / 4, cue[:, 4:8].sum(1) / 4, cue[:, 8:12].any(1)]

    shared = (heard[:, :8] & other[:, :8]).any(1)
    clock = d.seconds.to_numpy()[r] / 100
    baseline = np.c_[
        np.ones(len(r)),
        clock,
        j < 5,
        friends.sum(1),
        live.sum(1),
        state(j),
        state(i),
        np.log1p(gap) / 5,
        aim(now, peer),
        aim(peer, now),
        cosine(now[:, 3] - peer[:, 3]),
        motion(i),
        motion(j),
        np.log1p(ray) / 4,
        count(heard),
        count(other),
        shared,
        age / 8,
    ]
    bearing = np.c_[cosine(sector), abs(sector) <= 45, abs(sector) > 135]
    latest = wrap(now[:, 3] - j0[:, 3])
    lead = wrap(j0[:, 3] - pose(i, age)[:, 3])
    teammate = np.c_[cosine(sector + lead), cosine(sector + lead - mate)]
    stale = cosine(sector + lead - turn(i, -4))
    alt = friends & (np.arange(10) != i[:, None]) & (np.arange(10) != j[:, None])
    dist = norm(h[r, -1, :, :3] - now[:, None, :3])
    peer2 = np.where(alt.any(1), np.where(alt, dist, np.inf).argmin(1), i)
    delta = j0[:, 3] - pose(peer2, age)[:, 3] + sector
    other_heading = np.c_[cosine(delta), cosine(delta - turn(peer2, 4))]

    def shift(k):
        u, v = pose(k, age), pose(k, age - 4)
        axis = np.deg2rad(sector + j0[:, 3])
        move = (v[:, :2] - u[:, :2]) / 125
        along = move[:, 0] * np.cos(axis) + move[:, 1] * np.sin(axis)
        return np.c_[along, abs(along), abs(along) < 0.1]

    # Never penalize intercept. Modest extra shrinkage to avoid
    # overfitting small shifts in the constant held factors.
    baseline[:, 1:] /= 2
    blocks = dict(
        base=baseline,
        bearing=bearing,
        post=reaction(post),
        pre=reaction(prior),
        mirror=reaction(-post),
        other=reaction(mate),
        latest=reaction(latest),
        help=teammate,
        push=shift(j),
        side=shift(i),
        start=teammate[:, :1],
        prior_mate=np.c_[teammate[:, 0], stale],
        peer=other_heading,
        mirrored=np.c_[teammate[:, 0], cosine(sector + lead + mate)],
    )
    code = "base bearing"
    forms = dict(
        basic="base",
        ref=code,
        full=code + " post",
        pre=code + " pre",
        mirror=code + " mirror",
        other=code + " other",
        latest=code + " latest",
        both=code + " post help",
        move=code + " post push",
        friend=code + " post side",
        initial_mate=code + " post start",
        previous_mate=code + " post prior_mate",
        wrong_mate=code + " post peer",
        mirror_mate=code + " post mirrored",
        rich=code + " post push side help",
    )
    x, f = matrix(blocks, forms)
    aligned = abs(sector) <= 45
    after = abs(wrap(sector - post)) <= 45
    t = dict(
        r=r,
        i=i,
        j=j,
        age=age,
        gap=gap,
        sector=sector,
        post=post,
        prior=prior,
        mate=mate,
        aligned=aligned,
        after=after,
        quiet=quiet[idx, j] & quiet[idx, i],
        shared=shared,
        listener=quiet[idx, j],
        coface=teammate[:, 1] > 0.7,
        other_mate=alt.any(1),
    )
    t["path"] = np.column_stack([turn(j, k) for k in range(-4, 5)])
    t["stable"] = (abs(t["path"][:, :4]) < 10).all(1)
    y = labels(d, t, sources)
    print("eligible", len(r), "series", d.series.iloc[r].nunique(), "rounds", len(np.unique(t["slot"])))
    print({k: int(v.sum()) for k, v in y.items()})
    return d, t, x, f, y


def grouped(d, t):
    from exactbridge16 import partners

    r = t["r"]
    ids = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, sel, g = np.unique(ids, return_index=True, return_inverse=True)
    m = d["map"].to_numpy()[r[sel]]
    folds = dict(
        strict=list(partners(d, r[sel], 0, "both", True)),
        teams=list(partners(d, r[sel], 0, "both", False)),
        maps=[(m != v, m == v) for v in np.unique(m)],
    )
    return g, folds


def conditional(d, t, x, f, y):
    from varisciteview16 import ridge

    g, folds = grouped(d, t)
    return {
        name: ridge(x[:, idx], y["give"].astype(float)[:, None], y["fight"], g, folds, 40, True)
        for name, idx in f.items()
    }


def audit(d, t, y, rows):
    r = t["r"]
    turned = t["after"] & ~t["aligned"]
    off = t["aligned"] & ~t["after"]
    stayed = t["aligned"] & t["after"]
    away = ~(t["aligned"] | t["after"])
    fresh = abs(t["prior"]) < 10
    for scope, mask in dict(
        all=r >= 0,
        quiet=t["quiet"],
        shared=t["shared"],
        solo=~t["shared"],
        still_before=fresh,
        stable_quiet=t["quiet"] & t["stable"],
    ).items():
        for name, flag in dict(
            all=r >= 0, new=turned, already=stayed, off=off, away=away, both=t["after"] & t["coface"]
        ).items():
            a = mask & flag
            count = y["fight"][a].sum()
            if not count:
                continue
            rows.append(
                dict(
                    scope=scope,
                    split="observed",
                    model=name,
                    label="direction",
                    n=a.sum(),
                    fights=count,
                    give=y["give"][a].sum(),
                    take=y["take"][a].sum(),
                    support=y["support"][a].sum(),
                    reply=y["reply"][a].sum(),
                    linked=y["linked"][a].sum(),
                    linked_give=y["give_link"][a].sum(),
                    linked_support=y["helper_link"][a].sum(),
                    clean=y["clean"][a].sum(),
                    safe=y["safe"][a].sum(),
                    won=y["win"][a].sum(),
                    rate=y["give"][a].sum() / count,
                )
            )
        side = mask & (abs(t["sector"]) >= 60) & (abs(t["sector"]) <= 120)
        if not side.any():
            continue
        ci = bootstrap(d, r[side])
        for name, delta in dict(post=t["post"], prior=t["prior"], other=t["mate"]).items():
            offset = delta[side] * np.sign(t["sector"][side])
            # Direction of net turn, ignoring overshoots of 180+ degrees.
            forward = offset >= 15
            reverse = offset <= -15
            rows.append(
                dict(
                    scope=scope,
                    split="behavior",
                    model=name,
                    label="net_turn",
                    n=len(offset),
                    toward=forward.sum(),
                    away=reverse.sum(),
                    **ci(forward.astype(float) - reverse),
                )
            )

        def balance(a, side=side):
            w = a[side] * np.sign(t["sector"][side])
            return (w >= 15).astype(float) - (w <= -15)

        # Conditioning on a side cue can select players who recently
        # turned away. Reverse pretrend is an explicit rebound control.
        rows.append(
            dict(
                scope=scope,
                split="behavior",
                model="post",
                label="contrast",
                reference="rebound",
                n=side.sum(),
                **ci(balance(t["post"]) + balance(t["prior"])),
            )
        )
        step = wrap(np.diff(t["path"][side], axis=1)) * np.sign(t["sector"][side, None])
        for k, increment in enumerate(step.T):
            signed = (increment >= 5).astype(float) - (increment <= -5)
            rows.append(
                dict(
                    scope=scope,
                    split="trajectory",
                    model="step",
                    label="net_5deg",
                    start_ms=(k - 4) * 125,
                    n=side.sum(),
                    toward=(signed > 0).sum(),
                    away=(signed < 0).sum(),
                    **ci(signed),
                )
            )

        def vote(u):
            return (u >= 5).astype(float) - (u <= -5)

        # Same player and direction, first bin vs later bin pairs.
        for k in (5, 6, 7):
            rows.append(
                dict(
                    scope=scope,
                    split="trajectory",
                    model="step",
                    label="after_vs_initial",
                    start_ms=(k - 4) * 125,
                    n=side.sum(),
                    **ci(vote(step[:, k]) - vote(step[:, 4])),
                )
            )
        for ref in ("prior", "mate"):
            rows.append(
                dict(
                    scope=scope,
                    split="behavior",
                    model="post",
                    label="contrast",
                    reference=ref,
                    n=side.sum(),
                    **ci(balance(t["post"]) - balance(t[ref])),
                )
            )


def evaluate(d, t, y, p, split, q, rows):
    r = t["r"]
    turn = t["after"] & ~t["aligned"]
    clock = d.seconds.to_numpy()[r]
    direct = {name: s["give"] - s["take"] for name, s in p.items()}
    direction = {name: pred[split][:, 0].clip(0, 1) for name, pred in q.items()}
    linked = {name: p[name]["fight"] * (2 * direction[name] - 1) for name in p}
    signed = y["give"].astype(float) - y["take"]
    for part, keep in dict(all=r >= 0, quiet=t["quiet"], new=turn).items():
        if split != "strict" and part != "all":
            continue
        ci = bootstrap(d, r[keep])
        for label in ("signed", "factor", "direction", "fight", "support", "safe", "win", "listener", "death", "reply"):
            if part != "all" and label not in ("signed", "direction", "fight", "support"):
                continue
            mask = keep & y["fight"] if label == "direction" else keep
            interval = bootstrap(d, r[mask]) if label == "direction" else ci
            if label in ("signed", "factor"):
                truth = signed
                preds = direct if label == "signed" else linked
            elif label == "direction":
                truth = y["give"]
                preds = direction
            else:
                truth = y[label]
                preds = {name: v[label] for name, v in p.items()}
            loss = {name: (v[mask] - truth[mask]) ** 2 for name, v in preds.items()}
            for model, v in preds.items():
                if (
                    label not in ("signed", "direction", "fight", "support") or split != "strict" or part != "all"
                ) and model not in ("full", "ref", "rich", "both", "basic"):
                    continue
                ref = "ref" if model == "full" else "full"
                rows.append(
                    dict(
                        scope=part,
                        split=split,
                        label=label,
                        model=model,
                        reference=ref,
                        n=mask.sum(),
                        rate=truth[mask].mean(),
                        pred=v[mask].mean(),
                        loss=loss[model].mean(),
                        **interval(loss[ref] - loss[model]),
                    )
                )
            if label == "factor":
                rows.append(
                    dict(
                        scope=part,
                        split=split,
                        label="factor_control",
                        model="factor_full",
                        reference="signed_full",
                        n=mask.sum(),
                        **interval((direct["full"][mask] - signed[mask]) ** 2 - loss["full"]),
                    )
                )
            if label == "signed":
                rows.append(
                    dict(
                        scope=part,
                        split=split,
                        label="zero_control",
                        model="full",
                        reference="zero",
                        n=mask.sum(),
                        **interval(signed[mask] ** 2 - loss["full"]),
                    )
                )
    linked_signed = y["give_link"].astype(float) - y["take_link"]
    ci = bootstrap(d, r)
    for label in ("linked", "give_link", "take_link", "helper_link", "signed_link"):
        truth = linked_signed if label == "signed_link" else y[label]
        probs = {k: v["give_link"] - v["take_link"] if label == "signed_link" else v[label] for k, v in p.items()}
        l = {k: (pred - truth) ** 2 for k, pred in probs.items()}
        for k, v in probs.items():
            if split != "strict" and k not in ("basic", "full", "both", "rich"):
                continue
            if k.endswith("_mate") and label != "helper_link":
                continue
            ref = "both" if k.endswith("_mate") else "ref" if k == "full" else "full"
            rows.append(
                dict(
                    scope="all",
                    split=split,
                    label=label,
                    model=k,
                    reference=ref,
                    n=len(r),
                    rate=truth.mean(),
                    pred=v.mean(),
                    loss=l[k].mean(),
                    **ci(l[ref] - l[k]),
                )
            )
    for scope, m in dict(shared=t["shared"], solo=~t["shared"], another=t["other_mate"], quiet=t["quiet"]).items():
        ci_sub = bootstrap(d, r[m])
        label = "helper_link"
        losses = {k: (v[label][m] - y[label][m]) ** 2 for k, v in p.items()}
        for name in ("both", "wrong_mate", "initial_mate", "previous_mate", "mirror_mate"):
            ref = "full" if name == "both" else "both"
            rows.append(
                dict(
                    scope=scope,
                    split=split,
                    label=label,
                    model=name,
                    reference=ref,
                    n=m.sum(),
                    rate=y[label][m].mean(),
                    loss=losses[name].mean(),
                    **ci_sub(losses[ref] - losses[name]),
                )
            )
    if split == "strict":
        for name, group in dict(
            new=turn,
            already=t["aligned"] & t["after"],
            off=t["aligned"] & ~t["after"],
            away=~t["aligned"] & ~t["after"],
        ).items():
            for target in ("fight", "direction", "support", "win", "linked"):
                mask = group & y["fight"] if target == "direction" else group
                prob = direction["ref"] if target == "direction" else p["ref"][target]
                truth = y["give"] if target == "direction" else y[target]
                rows.append(
                    dict(
                        scope=name,
                        split=split,
                        label=target,
                        model="residual",
                        reference="ref",
                        n=mask.sum(),
                        hits=truth[mask].sum(),
                        rate=truth[mask].mean(),
                        pred=prob[mask].mean(),
                        **bootstrap(d, r[mask])(truth[mask] - prob[mask]),
                    )
                )
    initial = first(t["slot"], clock, -t["gap"], turn)
    once = np.zeros(len(r), bool)
    once[initial] = True

    def aligned(delta):
        return ~t["aligned"] & (abs(wrap(t["sector"] - delta)) <= 45)

    for name, group in dict(
        once=once,
        new=turn,
        quiet_new=turn & t["quiet"],
        mirror=aligned(-t["post"]),
        pre=aligned(t["prior"]),
        mate=aligned(t["mate"]),
    ).items():
        if split != "strict" and name not in ("once", "new"):
            continue
        mask = group & y["fight"]
        diff = y["give"][mask] - direction["ref"][mask]
        maps = d["map"].to_numpy()[r[mask]]
        drop = [diff[maps != k].mean() for k in np.unique(maps)]
        rows.append(
            dict(
                scope=name,
                split=split,
                label="alignment",
                model="residual",
                reference="ref",
                n=group.sum(),
                fights=mask.sum(),
                give=y["give"][group].sum(),
                rate=y["give"][mask].mean(),
                pred=direction["ref"][mask].mean(),
                pred_full=direction["full"][mask].mean(),
                linked=y["linked"][group].sum(),
                linked_give=y["give_link"][group].sum(),
                won=y["win"][group].sum(),
                lead=np.median(t["lag"][mask]) / 64,
                map_low=min(drop),
                map_high=max(drop),
                **bootstrap(d, r[mask])(diff),
            )
        )
    for model in ("ref", "full", "both"):
        for label, cuts in dict(
            fight=(0.3, 0.4), give=(0.2, 0.25), support=(0.12, 0.18), linked=(0.15, 0.25), helper_link=(0.07, 0.10)
        ).items():
            pred = p[model][label]
            for cut in cuts:
                if label == "helper_link" and model != "both":
                    continue
                if split != "strict" and model == "ref":
                    continue
                a = first(t["slot"], clock, pred, pred >= cut)
                if len(a) < 20:
                    continue
                success = a[y[label][a]]
                v = bootstrap(d, r[a])(y[label][a].astype(float))
                lead = t["ally_hit"] if label == "helper_link" else t["lag"]
                rows.append(
                    dict(
                        scope="first",
                        split=split,
                        label=label,
                        model=model,
                        cut=cut,
                        n=len(a),
                        hits=len(success),
                        rate=v["gain"],
                        low=v["low"],
                        high=v["high"],
                        pred=pred[a].mean(),
                        give=y["give"][a].sum(),
                        take=y["take"][a].sum(),
                        support=y["support"][a].sum(),
                        safe=y["safe"][a].sum(),
                        won=y["win"][a].sum(),
                        linked=y["linked"][a].sum(),
                        linked_give=y["give_link"][a].sum(),
                        clean=y["clean"][a].sum(),
                        lead=np.median(lead[success]) / 64 if len(success) else np.nan,
                    )
                )
                if split == "strict" and label == "helper_link" and cut == 0.07:
                    for mask in (turn & y["clean"] & y["helper_link"], t["aligned"] & y["helper_link"] & y["clean"]):
                        ids = a[mask[a]]
                        if not len(ids):
                            continue
                        k = ids[pred[ids].argmax()]
                        z = d.iloc[r[k]]
                        print(
                            "support",
                            z.demo,
                            z["round"],
                            z.seconds,
                            "slots",
                            t["j"][k] + 1,
                            t["i"][k] + 1,
                            "q",
                            pred[k],
                            "sector turn age",
                            t["sector"][k],
                            t["post"][k],
                            t["age"][k] * 8,
                            "first fire/hit/helper/death",
                            t["fire"][k],
                            t["lag"][k],
                            t["ally_hit"][k],
                            t["end"][k],
                            "win",
                            y["win"][k],
                        )
                if split == "strict" and label == "fight" and model == "full" and cut == 0.3:
                    for case in [y["give"] & y["support"] & y["clean"], y["take"] & y["linked"], ~y["fight"]]:
                        ids = a[case[a] & turn[a]]
                        if not len(ids):
                            continue
                        k = ids[pred[ids].argmax()]
                        z = d.iloc[r[k]]
                        print(
                            z.demo,
                            z["round"],
                            z.seconds,
                            "listener/ally",
                            t["j"][k] + 1,
                            t["i"][k] + 1,
                            "prob",
                            pred[k],
                            "age,sector,turn",
                            t["age"][k] * 8,
                            t["sector"][k],
                            t["post"][k],
                            "fire/HP/death",
                            t["fire"][k],
                            t["lag"][k],
                            t["end"][k],
                            "give/take/support/win/linked",
                            *[y[key][k] for key in ("give", "take", "support", "win", "linked")],
                        )


def controls(d, t, x, f, y, rows):
    # Paired shrinkage sweep on the same full inputs. Compare the
    # factorized model against direct signed ridge at each penalty.
    from varisciteview16 import ridge

    r = t["r"]
    g, folds = grouped(d, t)
    signed = y["give"].astype(float) - y["take"]
    target = np.c_[signed, y["fight"]]
    direct = {}
    fact = {}
    ranks = [25, 100, 400, 1600]
    full = x[:, f["full"]]
    ci = bootstrap(d, r)
    for penalty in ranks:
        z = ridge(full, target, r >= 0, g, folds, penalty, True)
        cond = ridge(full, y["give"].astype(float)[:, None], y["fight"], g, folds, penalty, True)
        for split in folds:
            direct[split, penalty] = z[split][:, 0].clip(-1, 1)
            fact[split, penalty] = z[split][:, 1].clip(0, 1) * (2 * cond[split][:, 0].clip(0, 1) - 1)
    for split in folds:
        for penalty in ranks:
            v = (fact[split, penalty] - signed) ** 2
            u = (direct[split, penalty] - signed) ** 2
            rows.append(
                dict(
                    scope="sensitivity",
                    split=split,
                    label="signed",
                    model="factor",
                    reference="direct",
                    penalty=penalty,
                    n=len(r),
                    loss=v.mean(),
                    ref_loss=u.mean(),
                    **ci(u - v),
                )
            )


def main():
    d, t, x, f, y = prepare()
    rows = []
    audit(d, t, y, rows)
    controls(d, t, x, f, y, rows)
    q = conditional(d, t, x, f, y)
    for split, p in forecast(d, t, x, f, y):
        evaluate(d, t, y, p, split, q, rows)
    pd.DataFrame(rows).to_csv(OUT / "apatiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
