"""Tantalite. How do access to a dropped C4 and the remaining plant window
change the price of an exchange two seconds after a gun injury?

Development only. Primary compares Rescue against Smithsonite Wide for
T round win at post-freeze, inventory-verified, unresolved C4 releases.
No requirement on subsequent outcomes. Repeated pauses can refer to one
release. First means the first eligible read per round within a subset.
Strict excludes both teams, event and map. Teams keeps the first two
exclusions and Maps excludes map alone. Conditional 95% series bootstrap
on fixed forecasts. All alternative contrasts and thresholds exploratory.

Use the latest reported release through the pause, rejecting same-tick
ambiguity, any pickup through the pause or a current carrier. Require a
matched Tossgrid or Recovergrid release with unique live carrier one tick
earlier. Unavailable poses and freeze releases stay outside this subset.
Only label generation uses pickups later than the pause. The map marker
is the last carrier position projected along facing and recent motion.
It is a proxy for the area of a potential recovery. No item tracking,
awareness or intent is implied. Offset scales are exploratory, informed
by development pickup displacements. All examples use spectator data.

Reproduce Wide on all 13,169 +2s pauses. Keep its prematch split,
training-only feature scaling, 101 held first gun kill and trade branches
and conditional win and plant prices. Rescue appends six aspects of
the release including access by directed path, current smoke-adjusted
lines to a torso over the marker, movement, aiming, remaining clock
and the route from the marker to a potential planting location. Extra
fields are zero before standardization on unlocated and held rows.
Win and 12-second plant models use the whole training sample. Five-second
recovery models are trained and evaluated only on located drops. Short
follow-up without the event stays negative, including round endings.
Labels for the next pickup require a reported acquisition before the
next drop, plant or round end. Direct omits the exchange on identical
inputs. Chain additionally integrates recovery under each exchange,
without imposing ordering between future recoveries and casualties.

History uses release age and whether the carrier died. Race adds the
approach to the marker and denial. Timing adds recovery-to-site and
clock summaries to History. Origin and Reverse remove and invert the
estimated displacement. Straight replaces directed approach paths
with straight distances. No_watch removes local rays. Still removes
movement and facing in the ground features. Recede reverses movement.
Wrong cycles movement and facing among living teammates. Denial
recomputes the effect on nearest arrivals and lines after removing
forecast casualties, Peer cycles these effects among teammates. Reach
is exploratory after the Straight comparison. It appends short-range
pursuit and closest projected passes to Rescue.

Drop requires a located marker. Late means at most 20 seconds left.
Death and Toss distinguish fatal from nonfatal carrier releases.
Both requires equal numbers and no current unblocked opposing line.
First crossing alerts count once per round per rule. Higher and
Lower track probability shifts of at least 15 points from Wide.
Median lead and Two refer to correct alerts, with Two counting
at least two seconds of warning. Marker rows instead report horizontal
distance to the eventual collector's body at pickup in world units,
one first eligible reading per recovered release.
"""

import time

import numpy as np
import pandas as pd
from aragonitefeatures16 import A, B
from gentianvalue16 import geometry as ground
from smithsonitevalue16 import (
    GPU,
    OUT,
    assess,
    complete,
    cues,
    development,
    economy,
    expit,
    force,
    gap,
    gather,
    geometry,
    groups,
    intervention,
    load,
    logistic,
    match,
    norm,
    race,
    rotate,
    select,
    side,
    standard,
    territory,
)

FILE = OUT / "tantalitevalue.csv"


def released(z, frame):
    # Reconstruct the last reported post-freeze drop, including ambiguous reports
    # that could supersede valid but stale earlier releases.
    held = (z["kit"][:, :, 0] > 0).any(1)
    now = np.rint(64 * z["sec"]).astype(int)
    key = np.full(len(now), -1, np.int64)
    for (s, m), ix in frame.groupby(["series", "demo"]).indices.items():
        log = np.load(OUT / "forkdrops_local" / f"{s}_{m}.npy")
        for j in ix[~held[ix]]:
            history = log[(log[:, 0] == frame["round"].iat[j]) & (log[:, 1] <= now[j])]
            if not len(history):
                continue
            last = history[history[:, 1] == history[:, 1].max()]
            if len(last) != 1 or last[0, 6]:
                continue
            t, lag = last[0, 1], last[0, 4]
            if lag > 0 and t + lag <= now[j]:
                continue
            key[j] = z["r"][j] * 10**7 + z["tick"][j] - now[j] + t
    names = []
    for family in ("recover", "toss"):
        with np.load(OUT / f"{family}grid-local.npz") as f:
            np.testing.assert_array_equal(f["lags"], [64, 32, 1, 0])
            names.append({k: f[k] for k in ("r", "tick", "who", "x", "wait", "picker", "pickup_xyz")})
    b = {k: np.concatenate([a[k] for a in names]) for k in names[0]}
    index = pd.Index(b["r"] * 10**7 + b["tick"])
    assert index.is_unique
    ids = index.get_indexer(key)
    sel = np.flatnonzero(ids >= 0)
    assert not held[sel].any()
    loc = ids[sel]
    dt = z["tick"][sel] - b["tick"][loc]
    assert (dt >= 0).all()
    actor = b["who"][loc]
    pose = b["x"][loc, 2, actor]
    assert (pose[:, 5] > 0).all()
    died = b["x"][loc, 3, actor, 5] <= 0
    # A short horizontal displacement in the last carrier's facing direction.
    # Capped translation does not simulate wall collision or the bounce.
    origin = pose[:, :3].astype(float)
    yaw = np.deg2rad(pose[:, 3])
    velocity = pose[:, :2] - b["x"][loc, 1, actor, :2]
    shift = 150 * np.c_[np.cos(yaw), np.sin(yaw)] + 0.5 * velocity.clip(-120, 120)
    shift *= np.minimum(1, (dt / 32))[:, None]
    delta = np.c_[shift, np.zeros(len(dt))]
    point = origin + delta
    reverse = origin - delta
    # From here on, pickups only enter labels and marker-error diagnostics.
    wait = np.where(b["wait"][loc] > 0, b["wait"][loc] - dt, 99999)
    assert (wait > 0).all()
    who = b["picker"][loc]
    got = wait < 99999
    assert z["live"][sel[got], who[got]].all()
    print(
        "total without carrier, located, death, 5s, unique release",
        (~held).sum(),
        len(sel),
        died.sum(),
        (wait <= 320).sum(),
        len(np.unique(loc)),
        flush=True,
    )
    return sel, (origin, point, reverse), dt / 64, died, wait, who, loc, b["pickup_xyz"][loc]


def maps(z, frame, sel, locations):
    # Gentian takes x[:,1] as the present. Feed it the present pose only.
    data = dict(frame=frame, seconds=z["sec"], x=z["x"][:, [0, 0]])
    return np.split(ground(data, np.tile(sel, len(locations)), np.concatenate(locations)), len(locations))


def access(z, sel, point, g, age, died, body, danger, key):
    x = z["x"][sel, 0]
    old = z["x"][sel, 2]
    live = z["live"][sel]
    peer = rotate(live)
    delta = point[:, None] - x[:, :, :3]
    velocity = (x[:, :, :3] - old[:, :, :3]).clip(-125, 125)
    yaw = np.deg2rad(x[:, :, 3])
    direction = np.stack([np.cos(yaw), np.sin(yaw)], 2)
    if key in ("still", "reach_still"):
        velocity *= 0
    if key == "recede":
        velocity *= -1
    if key == "wrong":
        velocity = np.take_along_axis(velocity, peer[:, :, None], axis=1)
        direction = np.take_along_axis(direction, peer[:, :, None], axis=1)
    raw, travel, ray, zone = g[:, :10], g[:, 10:20], g[:, 20:30], g[:, 32:34]
    np.testing.assert_allclose(raw, norm(delta), atol=0.02)
    if key == "straight":
        travel = raw
        zone = g[:, 30:32]
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0) & (z["kit"][sel, :, 12] >= 4)
    aimed = (direction * delta[:, :, :2]).sum(2) / norm(delta[:, :, :2]).clip(1)
    align = np.exp(4 * (aimed.clip(-1, 1) - 1))
    if key in ("still", "reach_still"):
        align *= 0
    if key == "no_watch":
        ray = ray * 0
    move = (raw - norm(delta - velocity)).clip(-120, 120)
    # Rough time to recover and to approach the plant site after recovery.
    arrival = (travel - 38 - 0.65 * move).clip(0) / 220
    nearby = np.exp(-arrival / 2) * live
    closest = np.where(live, arrival, 45).reshape(-1, 2, 5).min(2)
    left = 115 - z["sec"][sel]
    t = closest[:, 0]
    ct = closest[:, 1]
    eta = t[:, None] + zone / 220 + 3.2
    pace = eta.min(1)
    margin = left - pace
    tight = expit(-margin / 2)
    early = expit((12 - pace) / 1.8)
    bias = expit(-gap(eta) / 2)
    site = z["dist"][sel, 0]
    safe = body[sel] * (1 - 0.35 * danger[sel])
    arrival_site = np.exp(-site / 850) * safe[:, None]
    force_site = arrival_site[:, :, :5].sum(2) - arrival_site[:, :, 5:].sum(2)
    contest = bias * force_site[:, 0] + (1 - bias) * force_site[:, 1]
    ready_t = 1 - np.prod(1 - (nearby[:, :5] * safe[:, :5]).clip(0, 1), 1)
    close = expit((ct - t) / 1.25)
    watch = ray * ready * safe * (0.25 + 0.75 * align)
    guard = 1 - np.prod(1 - watch[:, 5:].clip(0, 1), 1)
    tap = nearby * (0.55 * move / 125 + 0.45 * align)
    toward = nearby * expit(move / 30) * align
    flash = x[:, :, 14] > 0
    protected = side(nearby * safe * (1 - 0.5 * flash))
    age_features = np.c_[died, np.log1p(age), np.exp(-age / 2)]
    race_features = np.c_[np.exp(-t / 3), np.exp(-ct / 3), close, ready_t, gap(protected), guard, gap(side(watch))]
    timing = np.c_[
        early,
        tight,
        np.exp(-pace / 9),
        early * contest,
        (1 - close) * np.exp(-left / 20),
        (1 - guard) * ready_t * early,
    ]
    moving = np.c_[side(tap), side(toward), np.max(toward[:, :5], 1)]
    if key in ("reach", "reach_still"):
        # Within a five-second envelope, combine route availability with
        # a straight pursuit, alignment and miss distance at closest pass.
        speed2 = (velocity**2).sum(2)
        step = ((velocity * delta).sum(2) / speed2.clip(1)).clip(0, 3)
        closest_pass = norm(delta - step[:, :, None] * velocity)
        fast = expit((1150 - raw) / 120) * live
        aim = fast * align
        pursuit = fast * np.exp(-closest_pass / 225)
        neck = live * np.exp(-raw / 400)
        course = np.c_[
            np.max(aim[:, :5], 1),
            np.max(pursuit[:, :5], 1),
            np.max(neck[:, :5], 1),
            np.max((move * neck)[:, :5], 1) / 100,
            np.max((align * neck)[:, :5], 1),
            np.max((ray * aim)[:, :5], 1),
        ]
        return np.c_[age_features, race_features, timing, moving, course]
    if key == "history":
        return age_features
    if key == "race":
        return np.c_[age_features, race_features]
    if key == "timing":
        return np.c_[age_features, timing]
    return np.c_[age_features, race_features, timing, moving]


def models(z, frame, sel, points, age, died, body, danger):
    context = np.column_stack(economy(z, body, danger))
    cover = race(z, body, danger, geometry(z, frame), "contest")
    territory_now = select(z, body, danger, territory(z, frame, body, danger))["territory"]
    base = np.c_[context, cover, territory_now]
    forms = {"wide": base}
    grids = maps(z, frame, sel, points)
    for key in [
        "rescue",
        "history",
        "race",
        "timing",
        "still",
        "recede",
        "wrong",
        "straight",
        "no_watch",
        "origin",
        "reverse",
        "reach",
        "reach_still",
    ]:
        i = {"origin": 0, "reverse": 2}.get(key, 1)
        extra = access(z, sel, points[i], grids[i], age, died, body, danger, key)
        data = np.zeros((len(base), extra.shape[1]))
        data[sel] = extra
        forms[key] = np.c_[base, data]
    return forms, grids[1]


def fit(z, cv, f, features, ev, effects, sel, wait):
    dist = complete(f["direct_edges"])
    won = z["win"]
    plant = z["plant"] <= 768
    located = np.zeros(len(won), bool)
    located[sel] = True
    got = np.zeros(len(won), bool)
    got[sel] = wait <= 320
    realized = effects[np.arange(len(ev)), ev]
    books = [{} for _ in range(3)]
    for train, test in zip(*cv, strict=True):
        get = train & located
        for name, data in features.items():
            x = standard(data, train)
            x[:, 26:] *= 0.5
            a = x[train]
            b = x[test]
            u = np.c_[a, realized[train]]
            branch = effects[test]
            law = dist[test]

            def latent(coef, base=b, branch=branch):
                return (base @ coef[:-11])[:, None] + branch @ coef[-11:]

            def store(out, label, p, test=test, law=law):
                out.setdefault(label, np.zeros(len(won)))[test] = (p * law).sum(1)

            pickup = latent(logistic(np.c_[x[get], realized[get]], got[get], penalty=75))
            chance = expit(pickup)
            store(books[2], name, chance)
            for j, y in enumerate([won, plant]):
                v = expit(latent(logistic(u, y[train], penalty=125)))
                store(books[j], name, v)
                if name == "rescue":
                    books[j].setdefault("direct", np.zeros(len(won)))[test] = expit(
                        b @ logistic(a, y[train], penalty=125)
                    )
                    c = logistic(np.c_[u, 3 * got[train]], y[train], penalty=125)
                    score = latent(c[:-1])
                    r = chance * located[test, None]
                    store(books[j], "chain", (1 - r) * expit(score) + r * expit(score + 3 * c[-1]))
            if name == "rescue":
                books[2].setdefault("direct", np.zeros(len(won)))[test] = expit(
                    b @ logistic(x[get], got[get], penalty=75)
                )
    for tab in books:
        assert all(np.isfinite(v).all() and v.min() > 0 and v.max() < 1 for v in tab.values())
    return books


def removals(z, sel, grid, assign):
    # Under the same 101 exchanges remove the first victim and any traded
    # killer. Value the new nearest route and remaining CT coverage.
    live = z["live"][sel]
    path = grid[:, 10:20]
    ray = grid[:, 20:30]
    if assign:
        peer = rotate(live)
        path = np.take_along_axis(path, peer, axis=1)
        ray = np.take_along_axis(ray, peer, axis=1)
    arrival = np.where(live, path / 220, 40)
    slots = np.arange(10)
    loss = (slots == np.repeat(B, 2)[:, None]) | (
        (slots == np.repeat(A, 2)[:, None]) & (np.arange(100)[:, None] % 2 == 1)
    )
    after = np.where(loss[None], 40, arrival[:, None])

    def effect(x):
        start = arrival[:, x].min(1)
        finish = after[:, :, x].min(2)
        return (finish - start[:, None]).clip(0, 5), np.exp(-start[:, None] / 2) - np.exp(-finish / 2)

    a, b = effect(slice(0, 5))
    c, d = effect(slice(5, 10))
    watch = (ray[:, 5:] * live[:, 5:]) @ loss[:, 5:].T
    result = np.stack([a, c, 3 * b, 3 * d, 2 * watch], 2)
    result = np.pad(result, ((0, 0), (0, 1), (0, 0)))
    return result


def losses(z, cv, f, features, ev, effects, sel, wait, grid, books):
    # Keep all underlying features and fit an additional conditional
    # adjustment per exchange. Missing ground context has zero adjustment.
    law = complete(f["direct_edges"])
    actual = effects[np.arange(len(ev)), ev]
    located = np.zeros(len(ev), bool)
    located[sel] = True
    got = np.zeros(len(ev), bool)
    got[sel] = wait <= 320
    ranks = located.cumsum() - 1
    for name in ("denial", "peer"):
        extra = removals(z, sel, grid, name == "peer")
        realized = np.zeros((len(ev), extra.shape[-1]))
        realized[sel] = extra[np.arange(len(sel)), ev[sel]]
        for train, test in zip(*cv, strict=True):
            x = standard(features, train)
            x[:, 26:] *= 0.5
            take = test & located
            candidates = extra[ranks[take]]
            for j, y in enumerate([z["win"], z["plant"] <= 768, got]):
                learn = train & located if j == 2 else train
                coef = logistic(
                    np.c_[x[learn], actual[learn], realized[learn]], y[learn], penalty=75 if j == 2 else 125
                )
                logit = (x[test] @ coef[:-16])[:, None] + effects[test] @ coef[-16:-5]
                logit[located[test]] += candidates @ coef[-5:]
                books[j].setdefault(name, np.zeros(len(ev)))[test] = (expit(logit) * law[test]).sum(1)


def audit(rows, z, frame, sel, grid, points, age, died, wait, who, loc, truth, books):
    at = np.flatnonzero(wait < 99999)
    one = at[np.unique(loc[at], return_index=True)[1]]
    for name, point in zip(("origin", "rescue", "reverse"), points, strict=True):
        d = norm(point[one, :2] - truth[one, :2])
        rows.append(
            dict(
                split="strict",
                scope="marker",
                task="pickup_distance",
                n=len(one),
                model=name,
                median=np.median(d),
                p90=np.quantile(d, 0.90),
            )
        )

    def first(mask):
        ids = np.flatnonzero(mask)
        return ids[np.unique(z["r"][sel[ids]], return_index=True)[1]]

    cases = []
    for event, delta, book in [("pickup5", wait, books[2]), ("plant12", z["plant"][sel], books[1])]:
        horizon = 320 if event == "pickup5" else 768
        old, p = book["wide"][sel], book["rescue"][sel]
        rules = [("alert", cut, p >= cut) for cut in (0.5, 0.75)]
        rules.append(("lower", 0.15, (old - p) >= 0.15))
        rules.append(("higher", 0.15, (p - old) >= 0.15))
        for kind, cut, mask in rules:
            a = first(mask)
            if not len(a):
                continue
            hit = delta[a] <= horizon
            lead = delta[a][hit] / 64
            rows.append(
                dict(
                    split="strict",
                    scope=kind,
                    task=event,
                    n=len(a),
                    eligible=len(np.unique(z["r"][sel])),
                    model="rescue",
                    ref="wide",
                    cut=cut,
                    hits=hit.sum(),
                    miss=(~hit).sum(),
                    observed=hit.mean(),
                    forecast=p[a].mean(),
                    prior=old[a].mean(),
                    median=np.median(lead) if len(lead) else np.nan,
                    two=(lead >= 2).sum(),
                    T_wins=z["win"][sel[a]].sum(),
                )
            )
            if kind == "alert" and cut == 0.75:
                for yes in (True, False):
                    keep = a[hit == yes]
                    if len(keep):
                        cases.append(keep[np.argmax(p[keep] - old[keep])])
            if event == "plant12" and kind == "lower":
                cases.append(a[np.argmax(old[a] - p[a])])
    cases.extend(np.flatnonzero(z["tick"][sel] == 81959))
    for k in cases:
        i = sel[k]
        f = frame.iloc[i]
        t = z["live"][i]
        print(
            "case",
            f.pair,
            f["map"],
            f["round"],
            z["tick"][i],
            "dead",
            died[k],
            "age",
            age[k],
            "live",
            np.flatnonzero(t),
            "range",
            grid[k, 10:20][t].round(),
            "site",
            grid[k, 32:34].round(),
            "win/plant/pick",
            [[round(q[s][i], 4) for s in ("wide", "rescue")] for q in books],
            "outcome",
            z["win"][i],
            z["plant"][i] / 64,
            wait[k] / 64,
            who[k],
            flush=True,
        )


def main():
    started = time.monotonic()
    z = load()
    d = development()[0]
    frame = d.iloc[z["r"]]
    sel, points, age, died, wait, who, loc, truth = released(z, frame)
    known = np.zeros(len(frame), bool)
    known[sel] = True
    parity = gap(side(z["live"])) == 0
    blocked = ~z["seen"][:, 0].any((1, 2))
    late = 115 - z["sec"] <= 20
    death = np.zeros(len(frame), bool)
    death[sel] = died
    pick = np.zeros(len(frame), bool)
    pick[sel] = wait <= 320
    body, danger = force(z, cues(z), "full")
    effects = intervention(z, body, danger)
    ev = match(z)
    forms, grid = models(z, frame, sel, points, age, died, body, danger)
    print("geometry", round(time.monotonic() - started, 1), flush=True)
    rows = []
    for split, cv in groups(d, dict(r=z["r"], frame=frame)):
        forecast = gather(GPU, z, split)
        use = (
            forms
            if split == "strict"
            else {
                k: forms[k]
                for k in (
                    "wide",
                    "rescue",
                    "origin",
                    "still",
                    "wrong",
                    "history",
                    "timing",
                    "reach",
                    "reach_still",
                    "straight",
                )
            }
        )
        books = fit(z, cv, forecast, use, ev, effects, sel, wait)
        losses(z, cv, forecast, forms["rescue"], ev, effects, sel, wait, grid, books)
        if split == "strict":
            audit(rows, z, frame, sel, grid, points, age, died, wait, who, loc, truth, books)
            np.testing.assert_allclose(((books[0]["wide"] - z["win"]) ** 2).mean(), 0.1307463, atol=1e-7, rtol=0)
        print(split, round(time.monotonic() - started, 1), flush=True)
        for target, y, q in zip(("win", "plant12", "pickup5"), (z["win"], z["plant"] <= 768, pick), books, strict=True):
            for label, mask in (
                ("drop", known),
                ("all", known | ~known),
                ("late", known & late),
                ("death", death),
                ("toss", known & ~death),
                ("both", known & parity & blocked),
            ):
                if label == "all" and target == "pickup5":
                    continue
                p = {k: v[mask] for k, v in q.items() if label == "drop" or k in ("wide", "rescue", "chain")}
                if label == "drop":
                    print(
                        target,
                        label,
                        mask.sum(),
                        {k: round(float(((y[mask] - v) ** 2).mean()), 7) for k, v in p.items()},
                        flush=True,
                    )
                pair = ["rescue"]
                if label == "drop":
                    pair.extend(["denial", "reach"])
                assess(rows, dict(r=z["r"][mask]), frame.iloc[mask], split, target + "_" + label, y[mask], p, pair)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
