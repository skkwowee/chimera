"""Cobaltite. Does the swing defender move to support a possible listener?

Each quiet Titanite preplant pause has a named CT near each objective. Pick
one OTHER living CT with smallest absolute difference in route distance to
the two objectives, breaking ties by slot. Require that player to have no
potential step bins during the last second. No CT has fired, lost HP or had
sampled possible enemy sight during that second. Shared friendly telemetry,
public CT/T counts, time, site geometry and anonymous proxy pulses only.
No enemy position, identity, carrier or action enters model features except
as the input to the anonymous proxy and possible screen reconstruction.
These are hypothetical cues with optimistic sharing, no inference of intent,
actual perception or comms. Missing audio channels are treated as silence.

Primary: does assigning the last second of step bins to CTs improve held
Brier for new support movement toward one particular anchor by +2s? Approach
requires closing at least 150u to this anchor's fixed original point AND
100u more than toward the other point. Turn requires at least 25 degrees
of yaw improvement toward this anchor's fixed bearing, ending within 60
degrees and improving 20 more than facing the other, at +1.5 AND +2s.
Support movement is either of those, without corresponding movement in
the preceding second (75u gain with 50u relative advantage or 15 degrees
of yaw improvement with 10 degrees advantage, ending within 60 degrees). It need not be intentional, safe, or effective.
Future pose labels from the next five-second sample. Absent or dead is
negative. Prior_interval applies the change test
over -2..0 and before_pulse uses -3..-1. Both reference fixed current
anchor points and heading to the anchor to measure anticipatory motion.
Change and versus_pre subtract those two raw contrasts from the shift
contrast, before_pulse and prior_interval respectively. Only used in descriptive comparisons.
The no-motion control omits extra relative bearings and velocity terms
but retains Titanite team features. Wrong rotates cues among living players.
Slow limits the swing CT to less than 60u prior second movement.

Other outcomes: gun contact with the anchor (either HP direction) at
1-10s, first tick unique opposing player. Early, tied or absent contact
is negative. Help requires the swing CT to deal gun damage to that same
opponent between the anchor's first contact and +2s afterward. Any
allows any other teammate, live requires help while the anchor still
lives. Survivor is contact without a recorded anchor death before
contact +2s. Quiet_lead requires no CT shot, incoming gun HP or death
through tick +63. Solo is death by +2s after contact without any same-
rival reply. Outcome windows are capped at the round end.
Strict training excludes teams, event and map. Teams allows same map.
Maps excludes only map. Series intervals keep the forecasts fixed.

Matched reports compare both anchors at a quiet clock where only defenders
assigned to one site have current step pulses. Compare movements of the
same swing CT on both sides. Newpulse requires no possible step in the prior second
and no possible gun pulse in two seconds for any surviving CT. Still requires no corresponding movement
toward either anchor during the prior second. Once is first per round.
Quiet_lead refers to the team (no new firearm discharge, enemy gun HP to a
CT or CT death before +1s), rather than evidence that movement began late.

At a second clock five seconds later retain only preplant pauses with no
interim CT death, CT shots or incoming gun HP. Roles remain frozen.
Recompute labels starting then, no events earlier than one second qualify.
Updated objective is planting at the original site 1-10s from this pause.
Motion adds anchor and swing trajectories since the initial forecast. State
adds updated roster, gun, view, flash and step history with the last second
of steps pooled. Current adds latest anchor steps, peer rotates the two
reports to the next living CT for each anchor. Anchor keeps current cues
but omits the swing motion update. Product multiplies the held contact
forecast from anchor by conditional probabilities fit only on training
contacts. Rate uses just the training frequency given contact; near adds
CT resources and spacing. Fresh adds projected spacing, personal cue and
alignment weighted by distance, rotate swaps teammates' cue and alignment.
Direct uses the anchor forecast design fit to each joint target directly,
direct_small uses the conditional near design fit to every training row.
Given_contact and actual proximity splits (<500u to any other CT) are
descriptive only. Distance_from contrasts a teammate within 500u versus
none among subsequent contacts, stratified by initial proximity. N and
observed are for near, other_n and other for far. All calls include false positives, first qualifying clock
per round, higher score breaks ties. Lead for correct calls is to first
anchor firearm damage in either direction, in seconds. Parts without a
split column are strict or descriptive. No field implies actual hearing,
coaching intent, or a causal effect of rotating.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, norm
from history16 import OUT, development
from rotateroute16 import bootstrap
from sinhaliteview16 import events, sound
from titaniteview16 import build


def paired(z):
    return np.c_[z, z[np.arange(len(z)) ^ 1]]


def geometry(h, r, j, i):
    n = np.arange(len(r))
    seq = h[r, -9:, i + 5]
    point = h[r, -1, j + 5, :3]
    diff = point - seq[:, -1, :3]
    heading = np.degrees(np.arctan2(diff[:, 1], diff[:, 0]))
    pos = seq[:, :, :3]
    x = seq[:, -1]
    near = norm(diff)

    def error(yaw):
        return abs((heading[:, None] - yaw + 180) % 360 - 180)

    err = error(seq[:, :, 3])
    gap = norm(point[:, None] - pos)
    velocity = norm(np.diff(pos, axis=1))
    approach = (gap[:, :-1] - near[:, None]) / 125
    direction = (err[:, :-1] - err[:, [-1]]) / 90
    recent = velocity[:, -2:].sum(1)
    prior = gap[:, -3] - near
    already = (prior >= 75) & (prior - prior[n ^ 1] >= 50)
    improved = err[:, -3] - err[:, -1]
    already |= (improved >= 15) & (err[:, -1] <= 60) & (improved - improved[n ^ 1] >= 10)
    actor = np.c_[
        x[:, 5] / 100,
        x[:, 7] / 5000,
        near / 1000,
        np.exp(-near / 700),
        err[:, -1] / 180,
        diff[:, 2] / 300,
        np.cos(np.deg2rad(heading - heading[n ^ 1])),
        x[:, 11],
    ]
    move = np.c_[
        velocity[:, -4:] / 125,
        approach[:, [0, 4, 6, 7]],
        direction[:, [0, 4, 6, 7]],
        np.cos(np.deg2rad(seq[:, -4:, 3] - heading[:, None])),
        already,
        recent < 60,
    ]
    return paired(actor), paired(move), recent, already, heading


def contact(d, t):
    key, tick, log = events(d)
    r, j, i = t["r"], t["j"], t["i"]
    hp = log[
        (log[:, 5] == 0)
        & (log[:, 4] == 1)
        & (log[:, 6] > 0)
        & (log[:, 2] >= 0)
        & (log[:, 3] >= 0)
        & (log[:, 2] // 5 != log[:, 3] // 5)
    ]
    first_lag = np.empty((len(r), 5))

    def index(ev, slot):
        return np.sort((ev[:, 0] * 10 + slot) * 1000000 + ev[:, 1])

    def lag(ts, slot, minimum):
        query = (key[r] * 10 + slot) * 1000000 + tick[r]
        return np.minimum(9999, np.r_[ts, 10**15][np.searchsorted(ts, query + minimum)] - query)

    guns = []
    for k in range(5):
        ev = hp[(hp[:, 2] == k) | (hp[:, 3] == k)]
        ts = index(ev, np.maximum(ev[:, 2], ev[:, 3]))
        first_lag[:, k] = lag(ts, j + 5, 1)
        to = hp[hp[:, 3] == k]
        guns.append(index(to, to[:, 2]))
    when = first_lag.min(1)
    candidate = first_lag == when[:, None]
    encounter = (when >= 64) & (when <= 640) & (candidate.sum(1) == 1)
    response = np.full((len(r), 5), 9999.0)
    for k, gun in enumerate(guns):
        use = encounter & candidate[:, k]
        for c in range(5):
            dt = lag(gun, c + 5, when)
            response[use, c] = dt[use]
    response[np.arange(len(r)), j] = 9999
    answer = response[np.arange(len(r)), i]
    any_help = encounter & (response.min(1) <= when + 128)
    direct = encounter & (answer <= when + 128)
    alive = t["death"] * 64 > when + 128
    last = np.minimum(when + 128, t["death"] * 64 - 1)
    shot = (t["fire"] >= 1) & (t["fire"] <= 10)
    guard = direct & (answer <= last)
    assert not (direct & ~any_help).any()
    net = encounter & ~any_help & ~alive
    t.update(lag=when / 64, answer=answer / 64)
    return dict(
        contact=encounter,
        help=direct,
        live=guard,
        survivor=encounter & alive,
        any_help=any_help,
        solo=net,
        fire=shot,
        shot_first=shot & (t["fire"] < t["hit"]),
        contact_lost=encounter & ~t["win"],
    )


def trajectory(d, h, t, heading, already):
    r = t["r"]
    a = np.arange(len(r))
    cols = ["series", "demo", "round", "seconds"]
    target = d.iloc[r][cols].copy()
    target.seconds += 5
    b = pd.MultiIndex.from_frame(d[cols]).get_indexer(pd.MultiIndex.from_frame(target))
    present = b >= 0
    b = np.where(present, b, r)
    i, j = t["i"] + 5, t["j"] + 5
    start = h[r, -1, i]
    np.testing.assert_array_equal(h[b[present], -11, i[present]], start[present])
    origin = h[r, -1, j, :3]
    initial = norm(origin - start[:, :3])

    def interval(positions, valid):
        gap = norm(origin[:, None] - positions[:, :, [0, 1, 2]])
        gain = gap[:, 0] - gap[:, -1]
        cur = abs((heading[:, None] - positions[:, :, 3] + 180) % 360 - 180)
        shift = cur[:, [0]] - cur[:, 1:]
        move = valid & (gain >= 150) & ((gain - gain[a ^ 1]) >= 100)
        turns = (shift >= 25) & (cur[:, 1:] <= 60) & ((shift - shift[a ^ 1]) >= 20)
        return move, valid & turns[:, -2:].all(1)

    late = h[b, -11:-6, i]
    good = present & (late[:, -1, 5] > 0)
    move, turn = interval(late, good)
    before, turned = interval(h[r, -5:, i], np.ones(len(r), bool))
    earlier, earlier_turn = interval(h[r, -7:-2, i], np.ones(len(r), bool))
    changed = (move | turn) & ~already
    t.update(
        coverage=present,
        b=b,
        earlier=earlier | earlier_turn,
        progress=initial - norm(origin - late[:, -1, :3]),
        pre=before | turned,
    )
    return dict(approach=move, turn=turn, shift=move | turn, new=changed, quiet_lead=changed & (t["teamlag"] >= 1))


def setup():
    d, t, x, forms, y = build()
    _, h = development()[:2]
    r, j = t["r"], t["j"]
    a = np.arange(len(r))
    with np.load(OUT / "pressgrid-local.npz") as g:
        dist = g["dist"][r, :, -1, 5:, 0]
    valid = (h[r, -1, 5:, 5] > 0) & (np.arange(5) != j[:, None]) & (np.arange(5) != j[a ^ 1, None])
    gap = abs(dist[:, 0] - dist[:, 1])
    i = np.where(valid, gap, np.inf).argmin(1)
    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        lookup = np.full((len(d), 10), -1)
        lookup[z["r"], z["j"]] = np.arange(len(z["r"]))
        loc = lookup[r, i + 5]
        assert (loc[valid.any(1)] >= 0).all()
        pulse = z["bits"][loc].reshape(len(r), 16)
    use = valid.any(1) & t["quiet"] & ~pulse[:, :8].any(1)
    assert np.all(use == use[a ^ 1]) and np.all(i == i[a ^ 1])
    t = {k: v[use] for k, v in t.items()}
    i = i[use]
    t["i"] = i
    r, j = t["r"], t["j"]
    actor, motion, speed, already, heading = geometry(h, r, j, i)
    t.update(speed=speed, prior_move=already)
    contact_labels = contact(d, t)
    move = trajectory(d, h, t, heading, already)
    post = {k: y[k][use] for k in ["first", "objective", "rotate", "lost"]}
    labels = dict(
        **move,
        **contact_labels,
        **post,
        late_contact=contact_labels["contact"] & (t["lag"] > 2),
        together=contact_labels["contact"] & (t["lag"] > 2) & move["shift"],
        coordinated=contact_labels["any_help"] & (t["lag"] > 2) & move["shift"],
    )
    actor = np.c_[actor, pulse[use, 8:].sum(1)]
    cut = x.shape[1]
    static = np.arange(cut, cut + actor.shape[1])
    dynamic = np.arange(cut, cut + actor.shape[1] + motion.shape[1])
    m = np.c_[x[use], actor, motion]
    variants = {k: np.r_[forms[k], dynamic] for k in ["base", "full", "wrong", "anchor", "others", "old", "tempo"]}
    variants["frozen"] = np.r_[forms["full"], static]
    print(
        "candidate pairs/rounds/series",
        len(r) // 2,
        len(np.unique(t["slot"])),
        d.series.iloc[r].nunique(),
        "coverage",
        t["coverage"].mean(),
    )
    print({k: v.sum() for k, v in labels.items()})
    return d, t, m, variants, labels, h


def help_model(d, h, u, valid, count, firing, present, blind, split, p, labels, rows):
    """Estimate P(reply | future engagement) within training partitions.
    Only the product with held contact forecasts is used to issue calls.
    """
    from exactbridge16 import partners

    r, j, i = u["r"], u["j"], u["i"]
    row = np.arange(len(r))
    other = valid & (np.arange(5) != j[:, None])
    x = h[r, -1, 5:]
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, 5:].transpose(2, 0, 1)
    ready = (item >= 4) & (ammo > 0) & ~blind & (reload == 0)
    recent = present[:, -2:].any(1)

    def layout(pos):
        diff = pos[row, j, None, :3] - pos[:, :, :3]
        width = norm(diff)
        w = other * np.exp(-width / 500)
        return np.c_[w.sum(1), w.max(1), (w > 0.36).sum(1), (w > 0.6).sum(1), w[row, i]], w

    state = np.c_[
        np.ones(len(r)),
        valid.sum(1),
        x[row, j, 5] / 100,
        x[row, j, 7] / 5000,
        ready[row, j],
        recent[row, j],
        firing[row, j, 0] > 0,
        count[row, j, 0] > 0,
        d.seconds.to_numpy()[r] / 100,
    ]
    space, w = layout(x)
    stale, _ = layout(h[r, -11, 5:])
    facing = np.cos(np.deg2rad(x[:, :, 3] - x[row, j, None, 3]))
    last = h[r, -2, 5:]
    projected, _ = layout(np.clip(x - last, -125, 125) + x)

    def add(swapped):
        cue = np.stack([ready, recent, count[:, :, 0] > 0, firing[:, :, 0] > 0, facing > 0.7], axis=2)
        rank = other.cumsum(1) - 1
        idx = np.sort(np.where(other, np.arange(5), 6), axis=1)[row[:, None], (rank + 1) % other.sum(1)[:, None]]
        return np.einsum("ij,ijk->ik", w, cue[row[:, None], idx] if swapped else cue)

    options = dict(
        rate=state[:, :1],
        status=state,
        old=np.c_[state, stale],
        near=np.c_[state, space],
        fresh=np.c_[state, space, projected, add(False)],
        rotate=np.c_[state, space, projected, add(True)],
    )
    g = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, a, idx = np.unique(g, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[a]]
    if split == "maps":
        folds = [(arena != k, arena == k) for k in np.unique(arena)]
    else:
        folds = partners(d, r[a], 0, "both", split == "strict")
    names = ["any_help", "solo", "survivor"]
    target = np.column_stack([labels[z] for z in names]).astype(float)
    hit = labels["contact"]
    preds = {k: np.zeros_like(target) for k in options}
    low = np.zeros_like(target)
    seen = np.zeros(len(r))
    for tr, te in folds:
        fit = tr[idx] & hit
        test = te[idx]
        seen[test] += 1
        xlow = options["near"]
        q = xlow[tr[idx]]
        ridge = np.eye(q.shape[1]) * 25
        ridge[0, 0] = 0
        low[test] = (xlow[test] @ np.linalg.solve(q.T @ q + ridge, q.T @ target[tr[idx]])).clip(0, 1)
        for key, attr in options.items():
            q = attr[fit]
            reg = np.eye(q.shape[1]) * 8
            reg[0, 0] = 0
            coef = np.linalg.solve(q.T @ q + reg, q.T @ target[fit])
            preds[key][test] = (attr[test] @ coef).clip(0, 1)
    assert (seen == 1).all()
    for scope, mask in [("product", r >= 0), ("given_contact", hit)]:
        ci = bootstrap(d, r[mask])
        for col, label in enumerate(names):
            v = target[mask, col]
            scores = {
                k: z[mask, col] * (p["anchor"]["contact"][mask] if scope == "product" else 1) for k, z in preds.items()
            }
            if scope == "product":
                scores["direct"] = p["anchor"][label][mask]
                scores["direct_small"] = low[mask, col]
            for model, ref in [
                ("status", "rate"),
                ("near", "status"),
                ("old", "status"),
                ("fresh", "near"),
                ("rotate", "fresh"),
                ("near", "direct"),
                ("near", "rate"),
                ("rate", "direct"),
                ("near", "direct_small"),
            ]:
                if ref not in scores or (split != "strict" and model not in ("near", "rate")):
                    continue
                q = scores[model]
                loss = (q - v) ** 2
                rows.append(
                    dict(
                        group=scope,
                        label=label,
                        model=model,
                        ref=ref,
                        split=split,
                        n=len(q),
                        positive=v.sum(),
                        estimate=q.mean(),
                        observed=v.mean(),
                        brier=loss.mean(),
                        **ci((scores[ref] - v) ** 2 - loss),
                    )
                )
    if split == "strict":
        close = w.max(1) > np.exp(-1)
        was = stale[:, 1] > np.exp(-1)
        side = np.where(close, 1, -1)
        # Compare raw contact rates only among actual subsequent fights,
        # reweighting each side independently in a paired series bootstrap.
        g = pd.factorize(d.series.to_numpy()[r])[0]
        n = g.max() + 1
        draw = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=3000)
        for old, mask in [("all", hit), ("far", hit & ~was), ("near", hit & was)]:
            for field in ["help", "any_help", "solo", "survivor", "win"]:
                arr = labels[field]
                rates = []
                sizes = []
                reps = []
                for sign in [1, -1]:
                    which = mask & (side == sign)
                    sizes.append(int(which.sum()))
                    count = draw @ np.bincount(g[which], minlength=n)
                    good = draw @ np.bincount(g[which & arr], minlength=n)
                    reps.append(good / count.clip(min=1))
                    rates.append(arr[which].mean())
                low, high = np.quantile(reps[0] - reps[1], [0.025, 0.975])
                rows.append(
                    dict(
                        group="distance_from_" + old,
                        label=field,
                        n=sizes[0],
                        other_n=sizes[1],
                        observed=rates[0],
                        other=rates[1],
                        gain=rates[0] - rates[1],
                        low=low,
                        high=high,
                    )
                )
        for scope, subset in [("close", w.max(1) > np.exp(-1)), ("far", w.max(1) <= np.exp(-1))]:
            k = np.flatnonzero(subset & hit)
            rows.append(
                dict(
                    group="actual_" + scope,
                    label="any_help",
                    n=len(k),
                    positive=labels["any_help"][k].sum(),
                    observed=labels["any_help"][k].mean(),
                    help=labels["help"][k].sum(),
                    died=labels["solo"][k].sum(),
                    won=u["win"][k].sum(),
                    lead=np.median(u["lag"][k]),
                )
            )
        for label, col in [("any_help", 0), ("solo", 1)]:
            for key in ["near", "rate"]:
                q = preds[key][:, col] * p["anchor"]["contact"]
                for cut in [0.05, 0.1] if col == 0 else [0.1, 0.2]:
                    k = first(u["slot"], u["clock"], q, q >= cut)
                    if len(k) < 15:
                        continue
                    ok = k[labels[label][k]]
                    rows.append(
                        dict(
                            group="product_alert",
                            label=label,
                            model=key,
                            n=len(k),
                            positive=len(ok),
                            cut=cut,
                            observed=len(ok) / len(k),
                            estimate=q[k].mean(),
                            miss=len(k) - len(ok),
                            lead=np.median(u["lag"][ok]) if len(ok) else np.nan,
                            contact=hit[k].sum(),
                            help=labels["help"][k].sum(),
                            died=labels["solo"][k].sum(),
                            won=u["win"][k].sum(),
                        )
                    )


def update(d, h, t, m, forms, y, rows):
    # Re-open forecasts at the next regular five-second pause, retaining
    # the original anchors and helper. Nothing beyond the second pause
    # enters the design or eligibility of this experiment.
    keep = t["coverage"] & (t["teamlag"] > 5) & (~h[t["b"], -1, :, 13].any(1))
    u = {k: v[keep] for k, v in t.items()}
    r = u["b"]
    j = u["j"]
    i = u["i"]
    rev = np.arange(len(i)) ^ 1
    assert np.all(r == r[rev])
    assert np.all((h[r, -1, 5:, 5] > 0) == (h[u["r"], -1, 5:, 5] > 0))
    assert np.all(d.seconds.to_numpy()[r] == u["clock"].round() + 5)
    prev = u["r"]
    u["r"] = r
    u["death"] = u["death"] - 5
    u["fire"] = u["fire"] - 5
    u["hit"] = u["hit"] - 5
    z = contact(d, u)
    outcome = {name: z[name] for name in ("contact", "help", "any_help", "survivor", "solo", "shot_first")}
    outcome.update(win=u["win"], objective=y["objective"][keep] & (u["delay"] >= 6))
    valid = h[r, -1, 5:, 5] > 0
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        table = np.full((len(d), 10), -1)
        table[f["r"], f["j"]] = np.arange(len(f["r"]))
        where = table[r, 5:]
        assert np.all(where[valid] >= 0)
        count = f["bits"][where].reshape(len(r), 5, 2, 8).sum(3) * valid[:, :, None]
    key, tick, log = events(d)
    firing = sound(d, key, tick, log)[r] * valid[:, :, None]
    with np.load(OUT / "pastview-local.npz") as f:
        present = f["possible"][r, -4:, 5:, :5].any(-1)
        blind = f["flash"][r, -1, 5:] > 0
    with np.load(OUT / "pressgrid-local.npz") as g:
        route = g["dist"][r, u["site"], -1, 5:, 0]
    ind = np.arange(len(r))
    hold = (h[r, -1, :, 5] > 0).sum(1)

    def pool(v):
        return paired(np.c_[v[ind, j], v[ind, i], v.sum(1), (np.exp(-route / 900) * v).sum(1)])

    more = np.c_[
        hold,
        pool(present[:, -2:].any(1)),
        pool(present[:, :2].any(1)),
        pool(blind),
        pool(firing[:, :, 0]),
        pool(firing[:, :, 1]),
        pool(count[:, :, 1]),
        count[:, :, 0].sum(1),
        count[:, :, 0].max(1),
        (count[:, :, 0] > 0).sum(1),
    ]

    def assign(ids):
        v = count[ind, ids, 0]
        return paired(np.c_[v, v > 0])

    current = assign(j)
    order = valid.cumsum(1) - 1
    other_id = np.sort(np.where(valid, np.arange(5), 99), axis=1)[ind, (order[ind, j] + 1) % valid.sum(1)]
    assert np.all(other_id != j)
    peer = assign(other_id)

    def motion(k):
        a = h[r, -1, k + 5]
        b = h[prev, -1, k + 5]
        p = h[prev, -1, j + 5, :3]
        diff = p - b[:, :3]
        ang = np.degrees(np.arctan2(diff[:, 1], diff[:, 0]))
        velocity = norm(np.diff(h[r, -11:, k + 5, :3], axis=1))
        facing = np.cos(np.deg2rad(a[:, 3] - b[:, 3]))
        return paired(
            np.c_[
                norm(a[:, :3] - b[:, :3]) / 1000,
                velocity.sum(1) / 1000,
                velocity[:, -2:].sum(1) / 250,
                (norm(diff) - norm(a[:, :3] - p)) / 800,
                facing,
                np.where(k == j, 0, np.cos(np.deg2rad(a[:, 3] - ang))),
                route[ind, k] / 1000,
            ]
        )

    updated = motion(i)
    anchor = motion(j)
    base = m[keep][:, forms["full"]]
    setup = dict(base=base, more=more, current=current, peer=peer, reserve=updated, anchor=anchor)
    from foxgloveview16 import matrix

    x, fs = matrix(
        setup,
        dict(
            frozen="base",
            motion="base reserve anchor",
            state="base more reserve anchor",
            anchor="base more anchor current",
            current="base more anchor reserve current",
            peer="base more anchor reserve peer",
            both="base more anchor reserve current peer",
        ),
    )
    print("update", len(r) // 2, {k: v.sum() for k, v in outcome.items()})
    for split, p in forecast(d, u, x, fs, outcome):
        help_model(d, h, u, valid, count, firing, present, blind, split, p, outcome, rows)
        ci = bootstrap(d, r)
        for label, v in outcome.items():
            for name, ref in [
                ("motion", "frozen"),
                ("state", "motion"),
                ("current", "state"),
                ("current", "anchor"),
                ("peer", "state"),
                ("both", "current"),
            ]:
                if split != "strict" and (
                    name != "current" or label not in ["contact", "win", "solo", "any_help", "objective"]
                ):
                    continue
                q = p[name][label]
                loss = (q - v) ** 2
                rows.append(
                    dict(
                        group="update",
                        model=name,
                        ref=ref,
                        split=split,
                        label=label,
                        n=len(v),
                        positive=v.sum(),
                        observed=v.mean(),
                        estimate=q.mean(),
                        brier=loss.mean(),
                        **ci((p[ref][label] - v) ** 2 - loss),
                    )
                )
        if split != "strict":
            continue
        for name in ["frozen", "state", "anchor", "current"]:
            for cut in [0.30, 0.40]:
                q = p[name]["contact"]
                idx = first(u["slot"], u["clock"], q, q >= cut)
                if len(idx) < 15:
                    continue
                val = z["contact"][idx]
                hit = idx[val]
                rows.append(
                    dict(
                        group="updated_alert",
                        label="contact",
                        model=name,
                        cut=cut,
                        n=len(idx),
                        positive=len(hit),
                        miss=len(idx) - len(hit),
                        estimate=q[idx].mean(),
                        observed=val.mean(),
                        lead=np.median(u["lag"][hit]),
                        died=z["solo"][idx].sum(),
                        help=z["help"][idx].sum(),
                        other_help=z["any_help"][idx].sum(),
                        won=u["win"][idx].sum(),
                        plant=outcome["objective"][idx].sum(),
                    )
                )
                if name == "current" and cut == 0.4:
                    for outcome_set in [val, ~val]:
                        subset = idx[outcome_set]
                        if not len(subset):
                            continue
                        k = subset[(q[subset] - p["state"]["contact"][subset]).argmax()]
                        meta = d.iloc[r[k]]
                        print(
                            "update",
                            meta.demo,
                            meta["round"],
                            meta.seconds,
                            j[k] + 1,
                            i[k] + 1,
                            "steps",
                            u["steps"][k],
                            count[k, j[k], 0],
                            "state/full",
                            p["state"]["contact"][k],
                            q[k],
                            "lag",
                            u["lag"][k],
                            u["death"][k],
                            u["win"][k],
                        )


def score(d, t, y, p, split, rows):
    r = t["r"]
    rev = np.arange(len(r)) ^ 1
    # Current reports on one side and none on the other.
    side = (t["team"] > 0) & (t["team"][rev] == 0)
    ref = {
        "full": "base",
        "wrong": "base",
        "anchor": "base",
        "others": "base",
        "tempo": "full",
        "base": "old",
        "frozen": "full",
    }
    for scope, mask in dict(all=r >= 0, one=side | side[rev], slow=t["speed"] < 60).items():
        ci = bootstrap(d, r[mask])
        for label, v in y.items():
            if scope != "all" and (
                split != "strict" or label not in ["new", "turn", "shift", "contact", "solo", "together"]
            ):
                continue
            for name, key in ref.items():
                if name != "full" and (
                    split != "strict"
                    or scope != "all"
                    or label not in ["new", "turn", "approach", "shift", "contact", "solo", "together"]
                ):
                    continue
                q = p[name][label][mask]
                loss = (q - v[mask]) ** 2
                gain = (p[key][label][mask] - v[mask]) ** 2 - loss
                rows.append(
                    dict(
                        group=scope,
                        label=label,
                        split=split,
                        model=name,
                        ref=key,
                        n=mask.sum(),
                        positive=v[mask].sum(),
                        observed=v[mask].mean(),
                        estimate=q.mean(),
                        brier=loss.mean(),
                        **ci(gain),
                    )
                )
    if split != "strict":
        return
    once = first(t["slot"], t["clock"], np.zeros_like(r), side)
    onset = np.zeros(len(r), bool)
    onset[once] = True
    flat = ~t["prior_move"] & ~t["prior_move"][rev]
    for scope, mask in dict(
        one=side,
        still=side & flat,
        slow=side & (t["speed"] < 60),
        once=onset,
        sole=side & (t["steps"] == t["team"]),
        newpulse=side & t["fresh"],
    ).items():
        ci = bootstrap(d, r[mask])
        for label, v in dict(
            **y,
            prior_interval=t["pre"],
            before_pulse=t["earlier"],
            change=y["shift"].astype(float) - t["earlier"],
            versus_pre=y["shift"].astype(float) - t["pre"],
        ).items():
            if scope not in ("one", "still") and label not in [
                "new",
                "turn",
                "shift",
                "contact",
                "solo",
                "any_help",
                "first",
                "objective",
                "prior_interval",
                "before_pulse",
                "change",
                "versus_pre",
            ]:
                continue
            a = v[mask].astype(float)
            b = v[rev[mask]].astype(float)
            for model in ["observed", "base", "full"]:
                if model != "observed" and (
                    scope not in ("one", "still") or label not in ["new", "turn", "shift", "contact", "solo", "first"]
                ):
                    continue
                q = np.zeros(len(r)) if model == "observed" else p[model][label]
                rows.append(
                    dict(
                        group="matched_" + scope,
                        model=model,
                        label=label,
                        n=mask.sum(),
                        positive=a.sum(),
                        observed=a.mean(),
                        other=b.mean(),
                        estimate=q[mask].mean(),
                        other_est=q[rev[mask]].mean(),
                        **ci(a - b - q[mask] + q[rev[mask]]),
                    )
                )
    for name in ["base", "full"]:
        for label, cuts in dict(
            contact=[0.3, 0.4], solo=[0.15, 0.2], new=[0.2, 0.3], shift=[0.35, 0.5], together=[0.1, 0.2]
        ).items():
            for cut in cuts:
                q = p[name][label]
                u = first(t["slot"], t["clock"], q, q >= cut)
                if len(u) < 25:
                    continue
                ok = u[y[label][u]]
                stats = bootstrap(d, r[u])(y[label][u].astype(float))
                rows.append(
                    dict(
                        group="alert",
                        model=name,
                        cut=cut,
                        label=label,
                        n=len(u),
                        positive=len(ok),
                        miss=len(u) - len(ok),
                        observed=len(ok) / len(u),
                        estimate=q[u].mean(),
                        low=stats["low"],
                        high=stats["high"],
                        lead=np.median(t["lag"][ok]) if len(ok) and label not in ("new", "shift") else np.nan,
                        quiet_correct=(t["teamlag"][ok] >= 1).sum(),
                        shift=y["shift"][u].sum(),
                        contact=y["contact"][u].sum(),
                        help=y["help"][u].sum(),
                        other_help=y["any_help"][u].sum(),
                        died=y["solo"][u].sum(),
                        won=t["win"][u].sum(),
                        plant=y["objective"][u].sum(),
                    )
                )
    for outcome in [
        y["help"] & y["together"],
        y["solo"] & y["together"],
        y["solo"] & ~y["shift"],
        ~y["contact"] & y["new"],
    ]:
        idx = np.flatnonzero(outcome & side)
        if not len(idx):
            continue
        k = idx[(p["full"]["contact"][idx] - p["base"]["contact"][idx]).argmax()]
        meta = d.iloc[r[k]]
        print(
            "example",
            meta.demo,
            meta["round"],
            meta.seconds,
            "CT anchor/reserve",
            t["j"][k] + 1,
            t["i"][k] + 1,
            "base/full contact",
            p["base"]["contact"][k],
            p["full"]["contact"][k],
            {
                k1: t[k1][k].item()
                for k1 in [
                    "steps",
                    "team",
                    "gun",
                    "speed",
                    "progress",
                    "teamlag",
                    "lag",
                    "answer",
                    "death",
                    "win",
                    "delay",
                ]
            },
            [a for a in y if y[a][k]],
        )


def main():
    d, t, m, forms, y, h = setup()
    rows = []
    for split, p in forecast(d, t, m, forms, y):
        score(d, t, y, p, split, rows)
    update(d, h, t, m, forms, y, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cobaltiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
