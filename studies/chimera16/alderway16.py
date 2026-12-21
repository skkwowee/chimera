"""Alderway. Spectator approach estimates on development preplant clocks.

Choose 160 fixed probe nodes on the largest weakly connected navigation
component per map. Start nearest the center, then add whichever remaining
node is farthest from all chosen probes in 3D with double vertical scale.
These aim for geographic coverage and are not an area-uniform sample.
Use directed graph distances from each player's nearest center to each
probe, floored by straight range. Fall back to straight if the snap is
over 180 units away or the path is missing. Round to whole units. A
missing second survivor has range 10,000. Use the current roster even
for prior poses. A path is a map proxy, not observed sight or intent.
A clean run builds alderway-field-local.npz on the development set.

Read returns an absolute index r. Adjustments returns unscaled shifts.
For All_three sum the following three terms, multiply by 4p(1-p),
add to Beechblend Simple T-win p and respect the Yarnflow bounds.

* Arrival. Average exp(-nearest T route/1200) across probes. Multiply
  its DECREASE in the last second by 1.4. Negative for T expansion.
* Lead. Average tanh((nearest CT - nearest T)/500) across probes.
  Multiply the difference (straight version minus navigation) by .125.
* Compact. At each probe, for each CT, compare nearest other CT with
  nearest T via tanh((other CT - T)/800). Average by exp(-distance from
  this CT/650) across probes then equally across CTs. Multiply straight
  minus navigation by .15 if either side has at most three survivors.

Direct replaces Arrival alone with Euclidean distances. Prior_all uses
a second ending one second earlier. Back_all and Wrong_all replace each
T's route change by its negative or a living teammate's change, limited
to 250 units in either direction. Weighted just clips. Velocity compares
movement along the first three route edges at the previous pose with a
reversed or reassigned projection. Trim variants follow inspection of
large probability shifts on Nuke. Event is a separate negative transfer
test. Apply the same shift to plant probability by 15s or conditional T
share of a unique first gun kill in 5s or first or second distinct damage
link by 3s. Keep total event mass fixed for the latter three. Report
sums of squared T and CT errors. Held baselines are Yarnflow, Shoal
mix_time_team and Spruce Reply respectively.

Positive gain reduces Brier. Clock weights observations equally. Review
balances series, rounds and observations. Breakdown uses group means
only to decompose the post-scoring forecast changes. Intervals hold
forecasts fixed, bootstrap series and omit retraining and development
selection uncertainty. Over 10,000 exploratory comparisons, including
screening excluding Dust2, informed these choices. Refits overlap.
Neither independent reserve was accessed."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from birchflow16 import load
from gapradar16 import sites
from history16 import OUT
from islegrid16 import SPLITS
from larchearly16 import LINK
from order16 import weights
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from spruceflow16 import data
from tarnearly16 import compare
from zephyrflow16 import calibrate

SIZE = 160
CACHE = OUT / "alderway-field-local.npz"


def points(xyz, g):
    # Maximin spacing on the largest connected component.
    from scipy.sparse.csgraph import connected_components

    _, labels = connected_components(g, directed=False)
    ok = labels == np.bincount(labels).argmax()
    x = xyz.copy()
    x[:, 2] *= 2
    best = np.where(ok, np.inf, -1.0)
    j = np.argmin(np.where(ok, ((x - x[ok].mean(0)) ** 2).sum(1), np.inf))
    index = []
    for _ in range(SIZE):
        index.append(j)
        best = np.minimum(best, ((x - x[j]) ** 2).sum(1))
        j = best.argmax()
    assert len(set(index)) == SIZE
    return np.array(index)


def extract(z):
    n = z["n"]
    straight = np.empty((n, 2, 10, SIZE), np.uint16)
    length = np.empty_like(straight)
    older = np.empty((n, 10, SIZE), np.uint16)
    forward = np.empty((n, 10, SIZE), np.int8)
    area = np.empty((n, 2, SIZE), np.uint16)
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    for m, ids in z["h"].groupby("map").indices.items():
        tree, g = graph(root / "navs" / f"de_{m}.json")
        x = tree.data.astype("f")
        goals = points(x, g)
        v = x[goals]
        path, pred = dijkstra(g.T, indices=goals, return_predecessors=True)
        path = path.T.astype("f")
        nxt = pred.T
        for j, roots in enumerate(sites(m, x, meta["de_" + m])):
            distance = dijkstra(g.T, indices=roots, min_only=True)[goals]
            area[ids, j] = np.minimum(distance, 9000)
        for start in range(0, len(ids), 256):
            ix = ids[start : start + 256]
            pos = z["poses"][ix][:, [-3, -1], :, :3]
            err, node = tree.query(pos)
            d = np.sqrt(((pos[:, :, :, None, :] - v) ** 2).sum(4))
            route = path[node]
            ok = (err[:, :, :, None] < 180) & np.isfinite(route)
            fixed = np.where(ok, np.maximum(d, route), d)
            straight[ix] = np.rint(d).clip(0, 12000)
            length[ix] = np.rint(fixed).clip(0, 12000)
            start_pose = z["poses"][ix, -5, :, :3]
            error, old_node = tree.query(start_pose)
            direct = np.linalg.norm(start_pose[:, :, None, :] - v, axis=-1)
            raw = path[old_node]
            good = (error[:, :, None] < 180) & np.isfinite(raw)
            older[ix] = np.rint(np.where(good, np.maximum(raw, direct), direct)).clip(0, 12000)
            src = np.broadcast_to(node[:, 0, :, None], (len(ix), 10, SIZE))
            for _ in range(3):
                shift = nxt[src, np.arange(SIZE)]
                src = np.where(shift >= 0, shift, src)
            toward = x[src] - pos[:, 0, :, None, :]
            axis = toward / np.linalg.norm(toward, axis=3, keepdims=True).clip(1e-5)
            moved = pos[:, 1] - pos[:, 0]
            forward[ix] = np.rint((moved[:, :, None] * axis).sum(3) * ok[:, 0]).clip(-127, 127)
        print(m, len(ids), flush=True)
    tmp = OUT / "alderway-build-local.npz"
    np.savez(tmp, r=z["r"], straight=straight, length=length, older=older, forward=forward, area=area)
    tmp.replace(CACHE)


def read():
    z = data()
    if not CACHE.exists():
        extract(z)
    with np.load(CACHE) as h:
        np.testing.assert_array_equal(h["r"], z["r"])
        for k in ("length", "straight", "area", "forward", "older"):
            z[k] = h[k]
    return z


def summarize(distance, live):
    d = np.where(live[:, :, None], distance, 10000.0).astype("f")
    side = np.arange(10) // 5
    ranked = np.sort(d.reshape(len(d), 2, 5, SIZE), axis=2)
    a, b = ranked[:, :, 0], ranked[:, :, 1]
    close = a[:, side, :]
    ally = np.where(d == close, b[:, side, :], close)
    foe = a[:, 1 - side, :]
    best = (d == close) & live[:, :, None]
    w = np.exp(-d / 650) * live[:, :, None]
    h = np.exp(-ally / 650)
    v = np.exp(-foe / 650)

    def avg(q, weight=w):
        return (weight * q).sum(2) / weight.sum(2).clip(1e-6)

    advantage = np.tanh((ally - foe) / 800)
    control = np.exp(-a / 1200)
    return dict(
        lead=np.tanh((a[:, 1] - a[:, 0]) / 500).mean(1),
        rush=control.mean(2),
        close=np.exp(-a / 750).mean(2),
        overlap=np.exp(-b / 1200).mean(2),
        support=avg(h, w * best),
        safety=avg(h - v, w * best),
        mobile=avg(advantage),
        area=control,
    )


def adjustments(z):
    n = z["n"]
    live = z["live"]
    count = z["count"]
    row = np.arange(n)[:, None]
    late = count.min(1) <= 3
    opening = z["time"] <= 25
    old = z["length"][:, 0].astype("f")
    curr = z["length"][:, 1].astype("f")
    flat = z["straight"][:, 1].astype("f")
    prior = summarize(old, live)
    now = summarize(curr, live)
    raw = summarize(flat, live)

    def mean(a):
        return (a * live).reshape(n, 2, 5).sum(2) / count

    def diff(x):
        support = 0.45 * opening * mean(x["support"] - prior["support"])[:, 0]
        safety = 0.45 * opening * mean(x["safety"] - prior["safety"])[:, 0]
        reach = 1.4 * (prior["rush"][:, 0] - x["rush"][:, 0])
        return support, safety, reach

    support, safety, reach = diff(now)
    compact = 0.15 * late * mean(raw["mobile"] - now["mobile"])[:, 1]
    lead = 0.125 * (raw["lead"] - now["lead"])
    out = dict(
        arrival=reach,
        compact=compact,
        lead=lead,
        early=support,
        protected=safety,
        gather=support + compact,
        arrival_compact=reach + compact,
        all_three=reach + compact + lead,
        groups=0.5 * reach + 0.5 * safety + compact,
        activity=reach + lead,
        firm=1.8 * (prior["close"][:, 0] - now["close"][:, 0]),
        alternate=1.4 * (prior["rush"][:, 1] - now["rush"][:, 1]),
        secondary=1.4 * (prior["overlap"][:, 0] - now["overlap"][:, 0]),
        frozen=0.15 * late * mean(raw["mobile"] - prior["mobile"])[:, 1],
        mirrored=0.15 * late * mean(raw["mobile"] - now["mobile"])[:, 0],
        lead_only=0.125 * raw["lead"],
        network_only=-0.125 * now["lead"],
    )

    def land(x):
        q = np.where(live[:, :5, None], x[:, :5], 10000.0).min(1)
        return np.exp(-q / 1200).mean(1)

    def delta(v):
        return 1.4 * (prior["rush"][:, 0] - land(np.maximum(v, 0)))

    earlier = 1.4 * (land(z["older"]) - prior["rush"][:, 0])
    speed = (curr - old).clip(-250, 250)
    swapped = old + speed[row, z["peer"]]
    old_flat = z["straight"][:, 0].astype("f")
    lag_flat = land(old_flat)
    fresh_flat = land(flat)
    forward = z["forward"].astype("f")
    base = lead + compact
    out.update(
        earlier=earlier,
        wrong=delta(swapped),
        back=delta(old - speed),
        bounded=delta(old + speed),
        velocity=delta(old - 2 * forward),
        reverse=delta(old + 2 * forward),
        rotate=delta(old - 2 * forward[row, z["peer"]]),
        prior_all=base + earlier,
        wrong_all=base + delta(swapped),
        back_all=base + delta(old - speed),
        weighted=base + delta(old + speed),
        direct=base + 1.4 * (lag_flat - fresh_flat),
        mid=base + 0.7 * (land(z["older"]) - now["rush"][:, 0]),
        half=0.5 * out["all_three"],
        no_move=base,
        quiet=out["all_three"] * ~z["sight"].any(1),
        opposite=reach + 0.15 * late * mean(raw["mobile"] - now["mobile"])[:, 0] + lead,
        focus=base + delta(old - 2 * forward),
        simple_early=base + support,
        centered=out["all_three"] - 0.005,
        balanced=0.75 * out["all_three"] - 0.005,
    )
    # Test whether the direction of the closest map probe matters.
    dprior = prior["area"][:, 0]
    dcurrent = now["area"][:, 0]
    for name, target in dict(site=z["focus"], alternate_site=1 - z["focus"]).items():
        weight = np.exp(-z["area"][np.arange(n), target].astype("f") / 850)
        aux = 1.4 * ((dprior - dcurrent) * weight).sum(1) / weight.sum(1).clip(1e-6)
        out[name] = base + aux
    # Sensitivity after inspecting the largest changes on stacked maps.
    out.update(
        trim=out["all_three"].clip(-0.05, 0.05),
        small=out["all_three"].clip(-0.025, 0.025),
        trim_direct=out["direct"].clip(-0.05, 0.05),
        limited=base + reach.clip(-0.05, 0.05),
    )
    return out


def probe(z, s, ix, adjust, rows):
    """Check tactical outcomes at the same pauses without using future states."""
    r = z["r"][ix]
    h = z["h"].iloc[ix].reset_index(drop=True)
    n = len(ix)
    labels = load("islegrid", z["r"], "pos")[0][ix]
    plant = np.isin(load("passagegrid", z["r"], "y15")[0][ix], [1, 2])
    second = load("sprucegrid", z["r"], "second")[0][ix]
    opening, reply = load(f"sprucenet-{s}-reply", r, "first", "next_pair")
    kill = load(f"shoalscore-{s}", r, "mix_time_team")[0][:, 1:].reshape(n, 2, 2, 7).sum((1, 3))
    hit = opening[:, :100].reshape(n, 2, 2, 25).sum((1, 3))
    response = reply.reshape(n, 2, 25).sum(2)

    def sides(slot):
        return np.c_[slot < 25, (slot >= 25) & (slot < 50)].astype(float)

    labels = [sides(labels[:, 0]), sides(labels[:, 1]), sides(second)]
    rates = kill, hit, response
    keys = ["arrival", "lead", "compact", "all_three", "direct", "wrong_all", "back_all"]
    trials = {k: adjust[k][ix] for k in keys}
    trials.update(base=np.zeros(n), reverse=-trials["all_three"])
    for policy in ("review", "clock"):
        planted = (load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK)[:, 1]
        bank = {}
        for name, delta in trials.items():
            price = (planted + 4 * planted * (1 - planted) * delta).clip(0, 1)
            losses = dict(plant=(price - plant) ** 2)
            for key, p, y in zip(["kill", "hit", "second"], rates, labels, strict=True):
                total = p.sum(1)
                conditional = p[:, 0] / total.clip(1e-9)
                win = total * (conditional + 4 * conditional * (1 - conditional) * delta).clip(0, 1)
                losses[key] = (win - y[:, 0]) ** 2 + (total - win - y[:, 1]) ** 2
            bank[name] = losses
        compare(rows, s, policy, "event", h, bank, [("base", k) for k in trials if k != "base"], r >= 0)


def run(z, s, ix, adjust, masks, rows):
    r = z["r"][ix]
    h = z["h"].iloc[ix].reset_index(drop=True)
    y = h.win.to_numpy()
    for policy in ("clock", "review"):
        (p,) = load(f"beechblend-{s}-{policy}", r, "simple")
        mass = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK
        deltas = {k: q[ix] for k, q in adjust.items()}
        preds = {k: (p + 4 * p * (1 - p) * v).clip(mass[:, 3], 1 - mass[:, 2]) for k, v in deltas.items()}
        tests = [("simple", k) for k in preds]
        tests.extend(
            [
                (k, "all_three")
                for k in (
                    "arrival",
                    "lead",
                    "compact",
                    "no_move",
                    "wrong_all",
                    "prior_all",
                    "direct",
                    "back_all",
                    "opposite",
                )
            ]
        )
        tests.extend(
            [(k, "arrival") for k in ("earlier", "wrong", "velocity", "reverse", "rotate", "alternate", "secondary")]
        )
        preds["simple"] = p
        np.savez(OUT / f"alderway-{s}-{policy}-local.npz", r=r, **preds)
        bank = {k: dict(win=(v - y) ** 2) for k, v in preds.items()}
        w = weights(h) if policy == "review" else np.full(len(y), 1 / len(y))
        stats = {k: calibrate(y, v, w) for k, v in preds.items()}
        first = len(rows)
        compare(rows, s, policy, "all", h, bank, tests, r >= 0)
        for row in rows[first:]:
            row.update(stats[row["model"]])
            row.update({"ref_" + k: v for k, v in stats[row["ref"]].items()})
        if s == "strict":
            # Post-scoring diagnostics. No held group mean feeds a forecast.
            for fields in [["map"], ["map", "seconds", "t", "ct"]]:
                group = h.assign(t=z["count"][ix, 0], ct=z["count"][ix, 1]).groupby(fields).ngroup().to_numpy()
                for k in ("arrival", "lead", "compact", "all_three", "direct"):
                    delta = preds[k] - p
                    center = np.bincount(group, w * delta) / np.bincount(group, w)
                    raw = 2 * w @ ((y - p) * center[group])
                    inside = 2 * w @ ((y - p) * (delta - center[group]))
                    cost = w @ (delta**2)
                    gain = w @ ((y - p) ** 2 - (y - preds[k]) ** 2)
                    np.testing.assert_allclose(gain, raw + inside - cost, atol=1e-9)
                    rows.append(
                        dict(
                            split=s,
                            policy=policy,
                            scope="within_" + "_".join(fields),
                            task="breakdown",
                            n=len(h),
                            model=k,
                            ref="simple",
                            gain=gain,
                            cross_group=raw,
                            cross_inside=inside,
                            penalty=cost,
                        )
                    )
            for name, sel in masks.items():
                sub = sel[ix]
                if h.series[sub].nunique() < 2:
                    continue
                start = len(rows)
                compare(
                    rows,
                    s,
                    policy,
                    name,
                    h,
                    bank,
                    [
                        ("simple", "arrival"),
                        ("simple", "gather"),
                        ("simple", "arrival_compact"),
                        ("simple", "all_three"),
                        ("simple", "direct"),
                        ("simple", "trim"),
                    ],
                    sub,
                )
                for row in rows[start:]:
                    row["rounds"] = len(h.loc[sub, ["series", "demo", "round"]].drop_duplicates())


def analyze():
    z = read()
    rows = []
    adjust = adjustments(z)
    f = z["h"]["map"]
    masks = dict(
        early=z["time"] <= 25,
        late=z["time"] >= 55,
        full=z["count"].min(1) == 5,
        thin=z["count"].min(1) <= 3,
        drop_dust=~f.eq("dust2").to_numpy(),
        drop_two=~f.isin(["dust2", "inferno"]).to_numpy(),
        drop_floors=~f.isin(["nuke", "vertigo"]).to_numpy(),
    )
    for name in f.unique():
        masks["on_" + name] = f.eq(name).to_numpy()
        masks["off_" + name] = ~f.eq(name).to_numpy()
    for s in SPLITS:
        ix = np.flatnonzero(z["flags"][s][1].any(0))
        run(z, s, ix, adjust, masks, rows)
        probe(z, s, ix, adjust, rows)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "alderway.csv", index=False, float_format="%.10f")
    print(
        t.query("scope=='all' and ref=='simple' and policy=='review'")
        .pivot(index="model", columns="split", values="gain")
        .round(6)
        .sort_values("strict", ascending=False)
        .head(18)
    )


if __name__ == "__main__":
    analyze()
