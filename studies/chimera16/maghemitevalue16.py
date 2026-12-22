"""Maghemite. Who moves away after a kill, and which opponents are isolated?

Development only. Aragonite preplant forecasts two seconds after a
gun wound. Use Ramsdellite Split and the same held underlying refits.
Strict excludes both teams, event and map. Teams excludes both teams
and event. Maps excludes map only. Exploratory feature and coefficient
selection included screening many movement, role, site, direction,
weight and timing variants on these same labels. Paired series bootstrap
intervals hold forecasts fixed and exclude selection and refit uncertainty.
First keeps one earliest reading per round in each slice. Equal gives
each round unit total weight. Overlapping readings can share events.

Reset adds Outward and Stranded on T log odds for each living killer
with a living teammate and a most recent opposing gun kill 16 to 128
ticks old inclusive. Use all full quarters since the kill. Freeze all
current surviving rivals at the start of the first complete quarter.
For each living teammate excluding the killer, take the increase in
mean horizontal distance to those points through the forecast clock.
Divide by 220, clip to [0,2], multiply by .8 times the teammate's
Hausmannite site weight. Stranded adds .45 times the squared alternate
site weight for each quiet surviving rival. Sum both terms per killer,
T minus CT. Exclude the two incomplete histories from both adjustments.
Site weights combine route distance decay at 1100 units with absolute
site preference gap. Alternate exchanges the two approach weights.
Quiet means no recorded gunshot over three seconds and no incoming
sampled open line now or one quarter second ago.

Move controls retain Stranded. Killer replaces teammates with the killer.
Wrong rotates which living teammate is left out. Swap_player cycles motion
among living teammates, retaining site weights. Nearest uses just the
closest rival at the start and Fake cycles that rival among survivors.
Killer_space and Peer_space average distance contributions under both
orders of moving the killer and teammate, before clipping. Site controls
retain Outward. Rotated cycles quiet status within living teams.
Support requires any qualifying killer. Episode retains the first
eligible reading per round, most recent qualifying killer and kill tick,
breaking ties by lowest slot. Fresh requires under one second of age.
Paired requires a single qualifying killer at most one second old.
Previous uses an equal duration before that kill. Clip contrasts the first
and last half second following a kill with the half second before, using
one quarter instead on all three if fewer than two are available after.
Drop any straddling quarter. Fix the rival positions at each clip start
and use roles, survival status and site weights known at the forecast.

Advantage tilts the held Braunite First five-second loss count law by
exp(increment times sign of CT minus T losses), scoring the three classes
with summed Brier. Mortality subtracts each teammate's largest Outward
contribution across recent killers from that player's five-second death
log odds. Score summed marginal Brier across all ten players. Shift uses
the first probability move per round and threshold, oriented toward the
gaining side. Ahead and behind count fewer and more losses in five seconds.
Lead refers to the first unambiguous opposing gun kill in two seconds.
Subsequent events serve only as labels. Set BRAUNITE_CACHE to the local
forecast directory. Spectator information cannot establish perceived
danger, coordination, intent, or the causal effect of changing position.
"""

import time

import numpy as np
import pandas as pd
from braunitescore16 import BITS
from ramsdellitevalue16 import (
    IDS,
    OUT,
    PRIOR,
    SIGN,
    STAGE,
    align,
    assess,
    bank,
    build,
    development,
    equal,
    gap,
    gather,
    labels,
    lanes,
    norm,
    perturb,
    reserves,
    rotate,
    sample,
    side,
    signals,
)

FILE = OUT / "maghemitevalue.csv"


def moments(z, trace, missing):
    live = z["live"]
    n = len(live)
    past, _ = align(z)

    _, _, lag, _, near, _ = trace
    _, quiet, _, p = reserves(z)
    alt = (1 - p[:, None]) * z["dist"][:, 0, 0] + p[:, None] * z["dist"][:, 0, 1]
    away = np.exp(-alt / 1100) * abs(2 * p - 1)[:, None]
    ready = (lag >= 16) & (lag <= 128) & live & ~missing[:, None]
    eligible = ready & (side(live)[:, np.arange(10) // 5] > 1)
    age = np.where(eligible, lag, 999)
    latest = age.min(1)
    support = latest < 999
    active = np.flatnonzero(support)
    ids = np.column_stack([z["r"][active], z["tick"][active] - latest[active], age[active].argmin(1)])
    episode = np.zeros(n, bool)
    episode[active[np.unique(ids, axis=0, return_index=True)[1]]] = True
    r, j = np.nonzero(eligible)
    i = np.arange(10)
    ally = (j[:, None] // 5 == i // 5) & (i != j[:, None]) & live[r]
    enemy = (j[:, None] // 5 != i // 5) & live[r]
    h = lag[r, j] // 16
    after = past[r, h]
    now = past[r, 0]
    a = np.arange(len(r))
    kj0 = after[a, j, None]
    kj1 = now[a, j, None]
    assert ((lag[r, j] >= 16 * h) & (h >= 1)).all()

    def change(x, y):
        return norm(x - y) / 220

    initial = change(after, kj0)
    final = change(now, kj1)
    allmove = final - initial
    only_j = change(after, kj1)
    only_i = change(now, kj0)
    killer = (only_j - initial + final - only_i) / 2
    peer = allmove - killer
    travel = change(now, after)
    old_dist = change(after[:, :, None, :], after[:, None, :, :])
    nearby = np.where(enemy[:, None], old_dist, 1e8).argmin(2)
    assert enemy[a[:, None], nearby].all()
    fixed = after[a[:, None], nearby]
    then = change(after, fixed)
    escape = change(now, fixed) - then
    perm = rotate(live)
    shuffled = perm[r[:, None], nearby]
    fake = after[a[:, None], shuffled]
    diff = change(now, fake) - change(after, fake)
    # Only count ally motion. Rivals are held fixed where they stood
    # at the first sampled post-kill pose, including a same-tick pose.
    mass = enemy.sum(1)[:, None]

    def mean_dist(x, b):
        return (change(x[:, :, None], b[:, None]) * enemy[:, None]).sum(2) / mass

    net = mean_dist(now, after) - mean_dist(after, after)
    center = (after * enemy[:, :, None]).sum(1)[:, None] / mass[:, :, None]
    drift = change(now, center) - change(after, center)
    gap_delta = mean_dist(now, now) - mean_dist(after, after)
    foe = mean_dist(after, now) - mean_dist(after, after)
    # Earlier interval of same length ending at or before the kill.
    left = (lag[r, j] + 15) // 16
    fits = h + left <= 8
    old = past[r, (left + h).clip(max=8)]
    end = past[r, left]
    before = mean_dist(end, old) - mean_dist(old, old)
    assert np.all(left[fits] * 16 >= lag[r, j][fits])
    # Last half second or actual observed shorter period.
    short = past[r, h.clip(max=2)]
    late = mean_dist(now, short) - mean_dist(short, short)
    # Match first and last 0.5s post-kill to 0.5s pre-kill.
    # For 16-31 tick kills each interval is one quarter-second.
    width = h.clip(max=2)
    with np.load(OUT / "refugegrid-local.npz") as f:
        off = f["off"]
        wanted = 128 - 16 * (left + width)
        assert wanted.max() <= 128
        take = np.searchsorted(off, wanted)
        np.testing.assert_array_equal(off[take], wanted)
        raw = f["x"][z["ix"][r], take]
    valid = ~((raw[:, :, 5] <= 0) & live[r]).any(1)
    before0 = raw[:, :, :2].astype(float)
    after1 = past[r, h - width]
    prev_clip = mean_dist(end, before0) - mean_dist(before0, before0)
    next_clip = mean_dist(after1, after) - mean_dist(after, after)
    own = near[r]
    far = away[r]

    def positive(x):
        return x.clip(0, 2)

    def role(x, group=ally, weight=own):
        return (positive(x) * group * weight).sum(1)

    outward = 0.8 * role(net)
    stranded = 0.45 * (far**2 * enemy * quiet[r]).sum(1)
    main = outward + stranded
    recent = age[r, j] == latest[r]
    parts = dict(outward=outward, stranded=stranded, reset=main)
    # Keep the site term fixed while changing the moving endpoint or direction.
    swapped = perm[r, j]
    wrong = (ally | (i == j[:, None])) & (i != swapped[:, None])
    living = ally | (i == j[:, None])
    rel = positive(net)
    weights = own * ally
    alt = dict(
        killer=rel[a, j] * own[a, j],
        killer_scaled=rel[a, j] * own[a, j] * ally.sum(1),
        all=role(net, living),
        raw=0.2 * role(net, weight=1.0),
        flip=role(-net),
        opposite=role(net, weight=far),
        walk=role(travel),
        wrong=role(net, wrong),
        fake=role(diff),
        nearest=role(escape),
        center=role(drift),
        swap_player=(rel[a[:, None], perm[r]] * weights).sum(1),
        gap=role(gap_delta),
        foe=role(foe),
        peer_space=role(peer),
        killer_space=role(killer),
        space=role(allmove),
        short=role(late),
        speed=role(net * 4 / h[:, None]),
        quiet=role(net, ally & quiet[r]),
        active=role(net, ally & ~quiet[r]),
        flat=role(np.ones_like(travel) * 0.25),
        previous=role(before) * fits,
        matched=role(net) * fits,
        before=role(prev_clip) * valid,
        start=role(next_clip) * valid,
        finish=role(late) * valid,
        near=role(net, ally & (then < 4)),
        far=role(net, ally & (then >= 4)),
    )
    parts.update({"move_" + k: stranded + 0.8 * v for k, v in alt.items()})
    # Alter opponent allocation, keeping ally motion unchanged.
    alt_site = dict(
        linear=far * 0.25,
        same=own**2,
        live=np.full_like(far, 0.015),
        seen=far**2 * ~quiet[r],
        rotated=far**2 * quiet[r[:, None], perm[r]],
        close=(far > 0.2) * 0.12,
        weighted=far**2 * (z["x"][r, 0, :, 5] / 100),
    )
    for key, v in alt_site.items():
        mask = enemy if key in ("seen", "rotated") else enemy & quiet[r]
        parts["site_" + key] = outward + 0.45 * (v * mask).sum(1)
    parts.update(
        latest=main * recent,
        divide=main / eligible[r].sum(1),
        early=main * (h < 4),
        later=main * (h >= 4),
        ct=main * (j >= 5),
        t=main * (j < 5),
        boosted=main * 1.5,
        half=0.5 * main,
        reverse=-main,
        site_all=outward + 0.45 * (far**2 * enemy).sum(1),
        less_move=stranded + 0.55 * role(net),
        add_killer=main + 0.3 * role(killer),
    )

    def score(v):
        return np.bincount(r, weights=v * SIGN[j], minlength=n)

    vals = {k: score(v) for k, v in parts.items()}
    assert all(np.isfinite(v).all() and not v[~support].any() for v in vals.values())
    masks = dict(
        episode=episode,
        support=support,
        paired=(eligible.sum(1) == 1) & (latest <= 64),
        fresh=episode & (latest < 64),
        older=episode & (latest >= 64),
        single=episode & (eligible.sum(1) == 1),
        multi=episode & (eligible.sum(1) > 1),
        even=episode & (gap(side(live)) == 0),
        blocked=episode & ~z["seen"].any((1, 2, 3)),
    )
    data = (r, j, h, lag[r, j], ally, enemy, net, own, far, quiet[r], outward, stranded)
    masks["first_paired"] = masks["paired"] & episode
    # Max slot protection if two distinct killers support one player.
    slots = {}
    for key, x in dict(
        outward=rel * weights,
        killer=rel * own * (i == j[:, None]),
        flip=positive(-net) * weights,
        wrong=rel * wrong * own,
        walk=positive(travel) * weights,
    ).items():
        v = np.zeros(live.shape, float)
        np.maximum.at(v, r, 0.8 * x)
        slots[key] = v
    return vals, masks, data, slots


def advantage(rows, z, frame, s, idx, options, slots):
    raw = gather(STAGE, z, s)["first"]
    base = raw[:, 36:46]
    survive = {"original": base}
    for key, val in dict(**slots, half=0.5 * slots["outward"], reverse=-slots["outward"]).items():
        # Exact logit adjustment, preserving zero risk for dead slots.
        survive[key] = base / (base + (1 - base) * np.exp(val))
    assess(rows, z, frame, s, "mortality", BITS[idx], survive, ["outward"])
    q = raw[:, :36]
    count = np.arange(36)
    direction = np.sign(count % 6 - count // 6)
    column = np.eye(3)[1 + direction]
    pred = {"original": q @ column}
    for name in ("reset", "outward", "stranded", "half", "reverse", "move_killer", "move_wrong", "site_rotated"):
        tilt = q * np.exp(options[name][:, None] * direction)
        tilt /= tilt.sum(1, keepdims=True)
        pred[name] = tilt @ column
    assess(rows, z, frame, s, "advantage", column[IDS[idx]], pred, ["reset"])
    return pred["original"]


def examples(rows, z, frame, pred, data, idx, law):
    old = pred["split"]
    q = pred["reset"]
    r, j, h, age, ally, enemy, net, own, far, quiet, outward, stranded = data
    y = z["win"]
    adv = np.sign(IDS[idx] % 6 - IDS[idx] // 6)
    for cut in (0.01, 0.025, 0.05, 0.075):
        keep = np.flatnonzero(abs(q - old) >= cut)
        ix = keep[np.unique(z["r"][keep], return_index=True)[1]]
        if not len(ix):
            continue
        up = q[ix] > old[ix]
        hit = up == y[ix]
        price = np.where(up, q[ix], 1 - q[ix])
        prior = np.where(up, old[ix], 1 - old[ix])
        good = adv[ix] * np.where(up, 1, -1)
        lag = z["kill_lag"][ix]
        lead = lag <= 128
        rows.append(
            dict(
                split="strict",
                scope="shift",
                task="win",
                model="reset",
                ref="split",
                cut=cut,
                n=len(ix),
                rounds=len(np.unique(z["r"])),
                hits=hit.sum(),
                miss=(~hit).sum(),
                next_kill=lead.sum(),
                traded=z["trade"][ix].sum(),
                lead_median=np.median(lag[lead]) / 64 if lead.any() else None,
                forecast=price.mean(),
                prior=prior.mean(),
                observed=hit.mean(),
                gain=((prior - hit) ** 2 - (price - hit) ** 2).mean(),
                ahead=(good > 0).sum(),
                behind=(good < 0).sum(),
                expected_ahead=law[ix, np.where(up, 2, 0)].sum(),
                expected_behind=law[ix, np.where(up, 0, 2)].sum(),
            )
        )
        if cut != 0.025:
            continue
        for yes in [True, False]:
            for lead in [True, False]:
                ids = ix[(hit == yes) & (up == lead) & (np.bincount(r, minlength=len(y))[ix] == 1)]
                if not len(ids):
                    continue
                u = ids[np.argmax(abs(q[ids] - old[ids]))]
                a = frame.iloc[u]
                b = np.flatnonzero(r == u)[0]
                print(
                    "case",
                    a.pair,
                    a["map"],
                    a["round"],
                    z["tick"][u],
                    "Split",
                    old[u],
                    "Reset",
                    q[u],
                    "T win",
                    y[u],
                    "live",
                    np.flatnonzero(z["live"][u]),
                    "killer",
                    j[b],
                    "age",
                    age[b],
                    "seconds",
                    h[b] / 4,
                    "outward",
                    outward[b],
                    "stranded",
                    stranded[b],
                    "allies",
                    np.flatnonzero(ally[b]),
                    "change",
                    (net[b, ally[b]] * 220).round(),
                    "weight",
                    own[b, ally[b]].round(3),
                    "remote",
                    np.flatnonzero(quiet[b] & enemy[b]),
                    "other_weight",
                    far[b, quiet[b] & enemy[b]].round(3),
                    "first",
                    z["src"][u],
                    z["dst"][u],
                    z["kill_lag"][u],
                    z["trade"][u],
                )


def main():
    start = time.monotonic()
    z = sample()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    old, _, trace, missing = build(z)
    mesh = bank(z, frame)
    details = lanes(z, mesh)
    opts, _ = signals(z, mesh, details)
    y = z["win"]
    vals, masks, data, fields = moments(z, trace, missing)
    print("features", round(time.monotonic() - start, 1), {k: v.sum() for k, v in masks.items()}, len(data[0]))
    rows = []
    idx, _ = labels(z)
    for s in ("strict", "teams", "maps"):
        pair = gather(PRIOR, z, s)["pair"]
        guard = perturb(pair, opts["guard"])
        split = perturb(guard, old["split"])

        if s == "strict":
            np.testing.assert_allclose(np.mean((y - split) ** 2), 0.1268282167, atol=1e-9, rtol=0)
        pred = {k: perturb(split, v) for k, v in vals.items()}
        pred.update(
            split=split,
            guard=guard,
            pair=pair,
            no_stride=perturb(guard, old["spread"] + vals["reset"]),
            no_spread=perturb(guard, old["stride"] + vals["reset"]),
            alone=perturb(guard, vals["reset"]),
        )
        np.testing.assert_allclose(pred["reset"][~masks["support"]], split[~masks["support"]], atol=1e-7)
        assess(rows, z, frame, s, "win", y, pred, ["reset"])
        equal(rows, z, frame, s, pred, "reset")
        clips = {k: pred["move_" + k] for k in ("before", "start", "finish")}
        clips["stranded"] = pred["stranded"]
        for tag, m in [("clip", masks["support"]), ("clip_episode", masks["episode"])]:
            assess(
                rows,
                dict(r=z["r"][m]),
                frame.iloc[m],
                s,
                tag,
                y[m],
                {k: v[m] for k, v in clips.items()},
                ["start", "finish"],
            )
        for task, mask in masks.items():
            keys = [
                "reset",
                "split",
                "stranded",
                "outward",
                "move_killer",
                "move_wrong",
                "move_fake",
                "move_nearest",
                "move_flip",
                "move_center",
                "site_rotated",
                "site_all",
            ]
            if task in ("paired", "first_paired"):
                keys.append("move_previous")
                np.testing.assert_allclose(pred["move_matched"][mask], pred["reset"][mask])
            assess(
                rows,
                dict(r=z["r"][mask]),
                frame.iloc[mask],
                s,
                task,
                y[mask],
                {k: pred[k][mask] for k in keys},
                ["reset"],
            )
        law = advantage(rows, z, frame, s, idx, vals, fields)
        if s == "strict":
            examples(rows, z, frame, pred, data, idx, law)
        print(
            s, round(time.monotonic() - start, 1), {k: round(float(((p - y) ** 2).mean()), 7) for k, p in pred.items()}
        )
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
