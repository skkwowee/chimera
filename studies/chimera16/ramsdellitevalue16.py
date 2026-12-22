"""Ramsdellite. Does movement after taking space improve the round forecast?

Development only. All Aragonite preplant +2 second pauses. Reconstruct
Hausmannite Guard with its fixed increments on Goethite Pair. Use the
same underlying held refits. Strict excludes both teams, event and map.
Teams permits map. Maps excludes the map alone. First keeps the first
eligible pause per round within each subset. Equal gives each round
unit total scoring weight. Overlapping readings can share events.
Paired 95% intervals resample series holding forecasts fixed. The
movement patterns, thresholds and weights were chosen after extensive
development screens. Intervals omit selection and refit uncertainty.

Split adds Stride and Spread to Guard on T log odds. Stride gives each
living player .065 for horizontal travel above 27.5 units in each of
the last two separate quarter-seconds. Take T minus CT. Spread gives
each living teammate i of a live recent gun killer j credit for growing
separation over the last second. Scale positive horizontal distance
change by 220 units, capped at 2.3, and decay by exp(-ticks/96) since
j's latest opposing gun kill in the previous four seconds. Take the
maximum over j, multiply by .85 and i's Hausmannite site weight. That
weight is exp(-blended route distance/1100) times the absolute gap in
the two attacker approach weights. Sum T minus CT. No extra movement
adjustment at two pauses with a missing historical pose. All controls
refer to the same forecast population.

Separation may include motion before the kill. Respond drops every
quarter-second not entirely after or beginning at that kill. Prior
keeps only complete quarters ending by the kill. Settled and Fresh
keep killers whose latest kill was at least or under one second old.
Static_ally assigns only the killer's part of the distance change,
averaging two possible orders of moving the endpoints and clipping
negative contributions before averaging. Static_killer does the same
for teammate motion. Rotated cycles kill recency among living allies,
Miss exchanges the site weights, Flipped uses convergence and Weight
uses .5 for any recent kill. Move controls retain Spread and alter
Stride. Role controls retain Stride and alter Spread. No_anchor,
No_caught and No_active drop one component of Guard while adding Split.

Recent subsets require a living gun killer and a surviving teammate.
Episode keeps the first eligible reading per round, latest such killer
and kill tick, breaking ties by lowest slot. Both requires equal counts
and no sampled rival line now or 250 ms ago. Shift counts one first
crossing per round and threshold, oriented toward the side gaining
probability. Ahead and behind reflect fewer or more losses over the
next five seconds, expected counts use Braunite First. Advantage
reweights that held 36-way count distribution by exp(increment times
sign of CT losses minus T losses). Score fewer, tied or more losses
with summed three-class Brier. Subsequent events serve only as labels.

Pistol means rounds one and thirteen. Omit rows drop one map from
the strict scores without further refits. Set BRAUNITE_CACHE to the existing local forecast directory. Spectator
proxies do not establish perception, deliberate coordination or causal
effects. A large change in distance can come from either endpoint.
"""

import time

import numpy as np
import pandas as pd
from aragonitebank16 import window
from braunitescore16 import FILE as STAGE
from braunitescore16 import labels
from hausmannitevalue16 import (
    OUT,
    PRIOR,
    SIGN,
    assess,
    bank,
    development,
    equal,
    gap,
    gather,
    lanes,
    norm,
    perturb,
    reserves,
    rotate,
    sample,
    side,
    signals,
)
from tantaliteprice16 import IDS

FILE = OUT / "ramsdellitevalue.csv"


def history(z):
    # Latest opposing gun damage and gun kills over four seconds.
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"] - 256, 256)
    _, tick, i, j, gun, kind, hp = e.T
    age = z["tick"][a] - tick
    assert age.min() >= 0 and age.max() < 256
    duel = (i >= 0) & (j >= 0) & (gun == 1) & (i // 5 != j // 5)
    damage = duel & (kind == 0) & (hp > 0)
    kill = duel & (kind == 1)

    def matrix(flag):
        lag = np.full((len(z["r"]), 10, 10), 999, dtype="i2")
        np.minimum.at(lag, (a[flag], i[flag], j[flag]), age[flag])
        return lag

    d = matrix(damage)
    k = matrix(kill)
    np.testing.assert_array_equal(z["activity"][:, :, 1], np.where(d.min(2) < 128, d.min(2), 200))
    return d, k


def align(z):
    with np.load(OUT / "refugegrid-local.npz") as f:
        off = f["off"]
        wanted = np.arange(128, -1, -16)
        take = np.searchsorted(off, wanted)
        np.testing.assert_array_equal(off[take], wanted)
        past = f["x"][z["ix"][:, None], take]
    np.testing.assert_array_equal(past[:, [0, 1, 2, 4]], z["x"])
    missing = ((past[:, :, :, 5] <= 0) & z["live"][:, None]).any((1, 2))
    assert missing.sum() == 2
    return past[:, :, :, :2].astype(float), missing


def stride(z, past):
    live = z["live"]
    older = past[:, 1:]
    change = past[:, :-1] - older
    speed = norm(change) / 55
    going = speed > 0.5
    speed = speed.clip(max=1)
    runs = going[:, 0] & going[:, 1]
    peer = rotate(live)
    old = np.take_along_axis(going[:, 1], peer, axis=1)
    both = (going[:, 0] + going[:, 1] * 1.0) / 2
    team = side(live)
    size = team[:, np.arange(10) // 5]
    own = runs * live
    diff = own @ SIGN
    moving = going[:, 0] & live
    shots = z["emit"][:, :, 1].any(1)
    hold = speed[:, 0] <= 0.3

    def score(v):
        return 0.065 * ((v * live) @ SIGN)

    plans = dict(
        stride=0.065 * diff,
        prior_stride=score(going[:, 1] & going[:, 2]),
        rewind_stride=score(going[:, 2] & going[:, 3]),
        old_stride=score(going[:, 6] & going[:, 7]),
        still=score(hold),
        current=score(moving),
        separate=score(both),
        product=score(speed[:, 0] * speed[:, 1]),
        steady=score((speed[:, 0] > 0.35) & (speed[:, 1] > 0.35)),
        sprint=score((speed[:, 0] > 0.70) & (speed[:, 1] > 0.70)),
        swapped_stride=score(going[:, 0] & old),
        baseline=score(np.full(live.shape, 0.5)),
        centered=score(runs - 0.5),
        rate=score(runs * 3 / size),
        firing=score(runs & shots),
        idle=score(runs & ~shots),
    )
    return plans, own


def roles(z, past, d, k):
    live = z["live"]
    allies = (np.arange(10)[:, None] // 5 == np.arange(10) // 5) & ~np.eye(10, dtype=bool)
    shared = allies & live[:, :, None] & live[:, None]
    _, quiet, dist, p = reserves(z)
    rival = z["dist"][:, 0]
    alt = (1 - p[:, None]) * rival[:, 0] + p[:, None] * rival[:, 1]
    certainty = abs(2 * p - 1)[:, None]
    near = np.exp(-dist / 1100) * certainty
    far = np.exp(-alt / 1100) * certainty

    def time_score(age):
        return np.where(age < 256, np.exp(-age / 96), 0.0)

    lag = k.min(2)
    recent = time_score(lag)
    dmg = time_score(d.min(2))
    lost = time_score(d.min(1))
    ally = shared * recent[:, None]
    peer = rotate(live)
    prev = np.take_along_axis(recent, peer, axis=1)
    # The first slot of each pair is a teammate. The second is a killer.
    separation = norm(past[:, :5, :, None] - past[:, :5, None])
    last = separation[:, 0]
    initial = separation[:, 4]
    delta = (last - initial) / 220
    progress = delta.clip(0, 2.3)
    n = len(live)
    r = np.arange(n)[:, None, None]
    i = np.arange(10)[:, None]
    j = np.arange(10)
    # For the last second, assign only complete quarter-seconds to
    # either side of the latest kill. Discard the straddling interval.
    post = separation[r, (lag[:, None] // 16).clip(max=4), i, j]
    pre = separation[r, ((lag[:, None] + 15) // 16).clip(max=4), i, j]
    response = ((last - post) / 220).clip(0, 2.3)
    anticipation = ((pre - initial) / 220).clip(0, 2.3)
    paired = norm(past[:, 0, :, None] - past[:, 4, None])
    ally_motion = ((paired - initial) / 220).clip(0, 1.2)
    own_motion = ((last - paired) / 220).clip(0, 1.2)
    # Mirror the decomposition by moving the killer before the teammate.
    alt_ally = ((last - paired.transpose(0, 2, 1)) / 220).clip(0, 1.2)
    alt_killer = ((paired.transpose(0, 2, 1) - initial) / 220).clip(0, 1.2)
    before = norm(past[:, 8, :, None] - past[:, 8, None])
    earlier = ((initial - before) / 220).clip(0, 2.3)
    gap0 = (side(live)[:, 0] - side(live)[:, 1])[:, None]
    pace = norm(past[:, 0] - past[:, 4]) / 220
    status = lag[:, None] >= 64

    def value(movement, match=ally, q=near):
        return 0.85 * (movement * match).max(2) * q

    center = value(progress)
    fields = dict(
        spread=center,
        miss=value(progress, q=far),
        flipped=value((-delta).clip(0, 2.3)),
        static_killer=value((ally_motion + alt_ally) / 2),
        static_ally=value((own_motion + alt_killer) / 2),
        respond=value(response),
        prior=value(anticipation),
        settled=value(progress, ally * status),
        fresh=value(progress, ally * ~status),
        late=value(response, ally * ~status),
        old=value(earlier),
        early=value(((last - separation[:, 1]) / 55).clip(0, 2.3)),
        short=value(((last - separation[:, 2]) / 110).clip(0, 2.3)),
        wide=value(((last - before) / 440).clip(0, 2.3)),
        rotated=value(progress, shared * prev[:, None]),
        attacker=value(progress, shared * dmg[:, None]),
        injured=value(progress, shared * lost[:, None]),
        none=value(0.3 * progress, shared),
        presence=value(np.full_like(last, 0.45)),
        spacing=value((last / 1800).clip(max=1)),
        speed=value(pace[:, :, None]),
        killer_speed=value(pace[:, None]),
        quiet=center * quiet,
        noisy=center * ~quiet,
        even=center * (gap0 == 0),
        different=center * (gap0 != 0),
        plain=value(progress, q=np.ones_like(near)) * 0.25,
        no_conf=value(progress, q=np.exp(-dist / 1100)),
        weight=value(progress, shared * (lag[:, None] < 256)) * 0.5,
        choice=value(progress, shared * recent[:, None] ** 2),
    )
    support = (shared & (lag[:, None] < 256)).any((1, 2))
    fields.update(
        no_role=value(progress, shared * 0.25),
        shooter=value(progress.transpose(0, 2, 1), shared * recent[:, :, None]),
        recency=value(progress, shared * np.where(lag[:, None] < 128, recent[:, None], 0)),
    )
    chosen = (progress * ally).argmax(2)
    return {k: v @ SIGN for k, v in fields.items()}, (center, chosen, lag, support, near, delta)


def build(z):
    d, k = history(z)
    past, missing = align(z)
    paces, runs = stride(z, past)
    extra, trace = roles(z, past, d, k)
    score = paces["stride"] + extra["spread"]
    options = {"move_" + key: v + extra["spread"] for key, v in paces.items() if key != "stride"}
    options.update({"role_" + key: v + paces["stride"] for key, v in extra.items() if key != "spread"})
    options.update(
        stride=paces["stride"],
        spread=extra["spread"],
        split=score,
        half=0.5 * score,
        strong=1.5 * score,
        opposite=-score,
    )
    for v in options.values():
        v[missing] = 0
    return options, runs, trace, missing


def advantage(rows, z, frame, s, idx, options):
    q = gather(STAGE, z, s)["first"][:, :36]
    count = np.arange(36)
    direction = np.sign(count % 6 - count // 6)
    column = np.eye(3)[1 + direction]
    pred = {"original": q @ column}
    for name in ("split", "spread", "stride", "half", "opposite", "role_miss", "role_rotated"):
        tilt = q * np.exp(options[name][:, None] * direction)
        tilt /= tilt.sum(1, keepdims=True)
        pred[name] = tilt @ column
    assess(rows, z, frame, s, "advantage", column[IDS[idx]], pred, ["split"])
    return pred["original"]


def subsets(rows, z, frame, s, pred, trace):
    _, _, age, support, _, _ = trace
    parity = gap(side(z["live"])) == 0
    covered = ~z["seen"].any((1, 2, 3))
    eligible = z["live"] & (side(z["live"])[:, np.arange(10) // 5] > 1)
    alive_age = np.where(eligible, age, 999)
    latest = alive_age.min(1)
    fresh = support & (latest < 64)
    masks = dict(
        both=parity & covered,
        other=~(parity & covered),
        even=parity,
        recent=support,
        none=~support,
        fresh=fresh,
        settled=support & ~fresh,
        carry=z["kit"][:, :, 0].any(1),
    )
    # Earliest eligible pause per distinct last living killer and kill tick.
    j = np.flatnonzero(support)
    ids = np.column_stack([z["r"][j], z["tick"][j] - latest[j], alive_age[j].argmin(1)])
    episode = np.zeros(len(frame), bool)
    episode[j[np.unique(ids, axis=0, return_index=True)[1]]] = True
    masks.update(episode=episode)
    if s == "strict":
        pistol = np.isin(frame["round"].to_numpy(), [1, 13])
        masks.update(pistol=pistol, nonpistol=~pistol)
        masks.update({"omit_" + name: frame["map"].to_numpy() != name for name in sorted(frame["map"].unique())})
    for task, mask in masks.items():
        keys = [
            "guard",
            "pair",
            "split",
            "spread",
            "stride",
            "role_miss",
            "role_rotated",
            "move_swapped_stride",
            "role_respond",
            "role_static_ally",
            "role_static_killer",
            "role_presence",
        ]
        if task.startswith("omit_"):
            keys = ["guard", "split"]
        book = {name: pred[name][mask] for name in keys}
        assess(rows, dict(r=z["r"][mask]), frame.iloc[np.flatnonzero(mask)], s, task, z["win"][mask], book, ["split"])


def examples(rows, z, frame, pred, runs, trace, idx, law):
    old = pred["guard"]
    q = pred["split"]
    center, chosen, lag, support, near, delta = trace
    y = z["win"]
    adv = np.sign(IDS[idx] % 6 - IDS[idx] // 6)
    for cut in (0.025, 0.05, 0.075):
        keep = np.flatnonzero(abs(q - old) >= cut)
        ix = keep[np.unique(z["r"][keep], return_index=True)[1]]
        if not len(ix):
            continue
        up = q[ix] > old[ix]
        hit = up == y[ix]
        price = np.where(up, q[ix], 1 - q[ix])
        prior = np.where(up, old[ix], 1 - old[ix])
        good = adv[ix] * np.where(up, 1, -1)
        rows.append(
            dict(
                split="strict",
                scope="shift",
                task="win",
                model="split",
                ref="guard",
                cut=cut,
                n=len(ix),
                rounds=len(np.unique(z["r"])),
                hits=hit.sum(),
                miss=(~hit).sum(),
                forecast=price.mean(),
                prior=prior.mean(),
                observed=hit.mean(),
                recent=support[ix].sum(),
                gain=((prior - hit) ** 2 - (price - hit) ** 2).mean(),
                ahead=(good > 0).sum(),
                behind=(good < 0).sum(),
                expected_ahead=law[ix, np.where(up, 2, 0)].sum(),
                expected_behind=law[ix, np.where(up, 0, 2)].sum(),
            )
        )
        if cut != 0.05:
            continue
        for yes in [True, False]:
            for lead in [True, False]:
                ids = ix[(hit == yes) & (up == lead)]
                if not len(ids):
                    continue
                u = ids[np.argmax(abs(q[ids] - old[ids]))]
                a = frame.iloc[u]
                print(
                    "case",
                    a.pair,
                    a["map"],
                    a["round"],
                    z["tick"][u],
                    "Guard",
                    old[u],
                    "Split",
                    q[u],
                    "T win",
                    y[u],
                    "live",
                    np.flatnonzero(z["live"][u]),
                    "runs",
                    np.flatnonzero(runs[u]),
                    "age",
                    lag[u],
                    "spread",
                    center[u].round(3),
                    "killer",
                    chosen[u],
                    "change",
                    (220 * delta[u, np.arange(10), chosen[u]]).round(),
                    "near",
                    near[u].round(3),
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
    options, runs, trace, missing = build(z)
    mesh = bank(z, frame)
    details = lanes(z, mesh)
    opts, slots = signals(z, mesh, details)
    idx, _ = labels(z)
    print("features", round(time.monotonic() - start, 1), len(options), "missing", missing.sum())
    rows = []
    y = z["win"]
    for s in ("strict", "teams", "maps"):
        base = gather(PRIOR, z, s)["pair"]
        guard = perturb(base, opts["guard"])
        if s == "strict":
            np.testing.assert_allclose(((guard - y) ** 2).mean(), 0.1273252059, atol=1e-9, rtol=0)
        pred = {k: perturb(guard, v) for k, v in options.items()}
        pred.update(guard=guard, pair=base, alone=perturb(base, options["split"]))
        np.testing.assert_allclose(pred["split"][missing], guard[missing], atol=1e-7)
        for name, remove in (
            ("no_anchor", 1.2 * slots["anchor"]),
            ("no_caught", 0.7 * slots["caught"]),
            ("no_active", 0.6 * slots["active"]),
        ):
            pred[name] = perturb(guard, options["split"] - remove @ SIGN)
        assess(rows, z, frame, s, "win", y, pred, ["split"])
        equal(rows, z, frame, s, pred, "split")
        subsets(rows, z, frame, s, pred, trace)
        law = advantage(rows, z, frame, s, idx, options)
        if s == "strict":
            examples(rows, z, frame, pred, runs, trace, idx, law)
        print(
            s, round(time.monotonic() - start, 1), {k: round(float(((p - y) ** 2).mean()), 7) for k, p in pred.items()}
        )
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
