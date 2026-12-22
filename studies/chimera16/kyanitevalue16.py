"""Kyanite. Pressure before a plant from friendly telemetry only.

Same +16 development clocks as Garnet. Primary strict friendly win
Brier: Race vs Ilmenite Conversion. Both integrate Ilmenite's full
two-second casualty distribution within each possible opposing buy
tier. Race adds urgency and site control varying by hypothetical
remaining numbers. Public counts, plant indicator and timer, current
friendly positions and equipment, friendly movement and firing only.
Use T carrier status on T perspectives and CT kits on CT perspectives.
Never infer missing opponents from the other side's eligibility.
Price coefficients use observed training counts, never held labels.

Focus is the site nearest the living T carrier if known to this side,
otherwise the one nearest the injured player. Use nav travel to two
static radar footprints with a straight-line fallback. Focus is an
estimate, never actual site intent. Use bounded 0.5 second progress
and 220 units/s plus 3.2 seconds as a reach heuristic, not exact
travel times. Posing a move is not evidence of deliberate rotation.
Direct adds site context to Garnet Direct. Static prices the same
site features without changing their slopes by the projected roster.
Clock keeps only urgency changes. Other reverses the site in the
pressure block. Earlier substitutes older friendly movement. Rotate
reassigns carrier route terms cyclically among living Ts only,
leaving the actual held/zone/drawn flags unchanged. All keep
the same casualty, public and baseline terms.

Plant estimates planting within 15 seconds (or already planted) given
each roster. Fit on unplanted clocks; set already planted to one.
Estimate the 15-second endpoint using only public and friendly state.
Integrate observed training associations of this endpoint with
winning. Direct plant uses the same price inputs without conditional
counts. Direct_moves includes the extra friendly helper movement
and activity features used to estimate casualty probabilities.
Via controls only alter estimated planting, holding win prices fixed.
The 16 current postplant observations stay in win scores
but do not count as prospective plant opportunities. A companion site
diagnostic checks focus against the nearest footprint to the recorded
plant among timely plants only. Realized plant time and location are
supervision and scoring only. Retain short rounds throughout.

Nested adjustments fit logistic offsets over held predictions from
three series groups inside each outer training partition. Clocks
overlap. First is per side and round. Strict holds out both clubs,
event and map. Teams drops map exclusion. Maps allows different
maps of the same series. Map_series excludes those series. Series
bootstrap intervals condition on scores and development exploration.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapradar16 import graph, sites
from grovegrid16 import routes
from history16 import DEST
from ilmenitevalue16 import (
    OUT,
    POSSIBLE,
    RATIO,
    SHORT,
    THEM,
    US,
    VALUE,
    build,
    dataset,
    events,
    expand,
    features,
    first,
    hazard,
    logistic,
    mixprob,
    report,
    rest,
    scale,
    survivors,
    update,
)
from scipy.spatial import cKDTree
from scipy.special import expit, logit


def prepare(t, d):
    idx = np.arange(len(t["r"]))
    g = t["g"]
    order = np.arange(len(g)) - t["begin"][g] + 1
    who = np.zeros((len(idx), 5), int)
    who[:, 0] = t["v"]
    who[g, order] = t["person"]
    live = np.arange(5) <= t["size"][:, None]
    with np.load(OUT / "ulmusvalue-local.npz") as f:
        key = pd.MultiIndex.from_arrays([f["r"], f["tick"]])
        ok = ~key.duplicated()
        at = key[ok].get_indexer(pd.MultiIndex.from_arrays([t["r"], t["tick"] + 16]))
        assert (at >= 0).all()
        firstrow = np.flatnonzero(ok)
        np.testing.assert_array_equal(f["fields"], f["fields"][firstrow[key[ok].get_indexer(key)]])
        fields = f["fields"][firstrow[at, None], who] & live[:, :, None]
    assert ((who[live] // 5) == np.broadcast_to(t["side"][:, None], who.shape)[live]).all()
    assert not fields[t["side"] == 1, :, :2].any()
    pos = np.zeros((len(idx), 4, 5, 3), "f")
    pos[:, :, 0] = t["injured"][:, :, :3]
    pos[g, :, order] = t["track"][:, :, :3]
    path = routes(d, t["r"], pos)
    hand, drawn, zone, kit = fields.transpose(2, 0, 1)
    assert hand.sum(1).max() == 1
    gap = path[:, -1]
    owner = hand.argmax(1)
    post = t["injured"][:, -1, 13] > 0
    seconds = 115 - t["clock"] - 0.25
    pressure = np.exp(-np.maximum(seconds, 0) / 18) * (~post)
    side = t["side"]
    sign = 1 - 2 * side

    def scenario(mode):
        holder = owner.copy()
        if mode == "rotate":
            holder = (owner + hand.any(1)) % (t["size"] + 1)
        chosen = gap[idx, holder].argmin(1)
        if mode == "other":
            chosen = 1 - chosen
        near = np.exp(-gap / 680) * live[:, :, None]
        route = gap[idx, :, chosen]
        presence = near[idx, :, chosen]
        alternate = near[idx, :, 1 - chosen]
        a, b = (-2, -4) if mode == "earlier" else (-1, -3)
        speed = ((path[idx, b, :, chosen] - path[idx, a, :, chosen]) / 110).clip(-1, 1)
        s = presence.sum(1)
        other = alternate.max(1)
        move = (presence * speed).sum(1) / (s + 0.3)
        focus = presence[idx, holder]
        # Dead slots never contribute.
        held = hand.any(1)
        arrival = route[idx, holder] / 220 + 3.2
        slack = expit((arrival - seconds) / 2) * held
        attack = np.c_[~held, held * focus, held * speed[idx, holder], (zone & hand).any(1), drawn.any(1), slack]
        defend = np.c_[kit.any(1), (kit * presence).max(1), other]
        status = np.c_[attack * (1 - side[:, None]), defend * side[:, None]]
        place = np.c_[
            status, focus, move * (1 - side), move * side, other * (1 - side), np.log1p(s), np.log1p(s) * side
        ]
        return place, chosen, focus

    cases = {k: scenario(k) for k in ("race", "other", "earlier", "rotate")}
    return cases, pressure, sign, post, seconds


def truth(t, post, site):
    frame = t["frame"]
    raw = np.zeros((len(frame), 4))
    for key, k in frame.groupby(frame.series.astype(str) + "_" + frame.demo).indices.items():
        raw[k] = np.load(DEST / "clock_local" / (key + ".npy"))[frame["round"].to_numpy()[k] - 1]
    delay = raw[:, 0] / 64 - t["clock"] - 0.25
    delay = np.where(np.isnan(delay), np.inf, delay)
    np.testing.assert_array_equal(post, delay <= 0)
    goal = np.full((len(raw), 2), np.inf)
    root = Path.home() / ".awpy"
    info = json.loads((root / "maps/map-data.json").read_text())
    for m, k in frame.groupby("map").indices.items():
        ix = k[np.isfinite(delay[k])]
        tree, _ = graph(root / "navs" / f"de_{m}.json")
        for j, ids in enumerate(sites(m, tree.data, info["de_" + m])):
            goal[ix, j] = cKDTree(tree.data[ids]).query(raw[ix, 1:])[0]
    timely = delay <= 15
    for side in (0, 1):
        take = (t["side"] == side) & timely & ~post
        print("timely", side, take.sum(), "same site", (goal.argmin(1)[take] == site[take]).sum(), flush=True)
    return timely.astype("f")


def basis(x, public, moves, buy, fate, initial, code, tr, te):
    q = buy[tr]
    transform = scale(public, tr)
    xr = transform(public[tr])
    w = np.stack([logistic(xr, 1 - q[:, 0]), logistic(xr, q[:, 2])], 1)
    high, low = np.sort(expit(transform(public[te]) @ w), axis=1).T
    b = np.c_[1 - low, low - high, high]
    mat = scale(x, tr)
    extra = scale(moves, tr)
    lhs, rhs = mat(x[tr]), mat(x[te])
    a = np.c_[lhs, extra(moves[tr])[:, 1:]]
    v = np.c_[rhs, extra(moves[te])[:, 1:]]
    states = (fate[tr, 0] * 3 + fate[tr, 1] + fate[tr, 2]).astype(int)
    branch = 3 * states + fate[tr, 4].astype(int)
    net = rest(a, v, q, fate[tr], states, x[te, 1])
    mass, _ = mixprob(a, v, q, b, fate[tr])
    prob = (mass[:, :, :, None] * net).reshape(len(v), 3, 18)
    law = expand(code[tr])
    score, _ = hazard(a, v, q, branch, initial[tr], code[tr])
    score *= POSSIBLE[initial[te], None, :]
    full = np.zeros((len(v), 3, 36))
    for k in np.unique(initial[te]):
        ids = initial[te] == k
        full[ids] = prob[ids] @ SHORT[k] + (prob[ids] * score[ids]) @ (law[k] - SHORT[k])
    np.testing.assert_allclose(full.sum((1, 2)), 1, atol=1e-5)
    return lhs, rhs, a, v, full


def project(z, tr, te, outer=False):
    x, public, moves, buy, fate, initial, code, end, y, cases, pressure, sign, post, plant = z
    lhs, rhs, a, v, full = basis(x, public, moves, buy, fate, initial, code, tr, te)
    counts = end[tr]
    q = buy[tr]
    t = sign > 0
    sx = scale(cases["race"][0], tr)
    place = {k: sx(c[0])[:, 1:] * 0.45 for k, c in cases.items()}
    extra = place["race"]
    win = y[tr]
    prices = {}

    def mean(val):
        return (val * full).sum((1, 2))

    def price(key, mode):
        # Hypothetical counts enter both main and interaction terms.
        f = cases["race"][2].copy()
        f[te] = cases[mode][2][te]
        use = key in ("race", "static")
        u = np.c_[lhs, extra[tr]] if use else lhs
        h = np.c_[rhs, place[mode][te]] if use else rhs
        if key in ("race", "clock"):
            factors = np.c_[pressure * sign, pressure, pressure * t]
            law = np.c_[1 / (US + 0.5), 1 / (THEM + 0.5), RATIO].astype("f")
            if key == "race":
                factors = np.c_[factors, f, sign * f, (1 - t) * f, pressure * sign * f]
                law = np.c_[law, RATIO, 1 / (US + 0.5), 1 / (THEM + 0.5), np.ones(36)]
        else:
            factors = np.empty((len(y), 0))
            law = np.empty((36, 0))
        train = np.c_[u, q * 4, VALUE[counts], 2 * factors[tr] * law[counts]].astype("f")
        w = logistic(train, win)
        n = u.shape[1]
        base = (h @ w[:n])[:, None] + 4 * w[None, n : n + 3]
        shift = VALUE @ w[n + 3 : n + 9]
        effect = (2 * factors[te] * w[n + 9 :]) @ law.T
        return expit(base[:, :, None] + shift + effect[:, None])

    prices["conversion"] = mean(price("base", "race"))
    prices["race"] = mean(price("race", "race"))
    if outer:
        for key in ("clock", "static"):
            prices[key] = mean(price(key, "race"))
        for key in ("other", "rotate", "earlier"):
            prices[key] = mean(price("race", key))
        w = logistic(np.c_[a, extra[tr], 4 * q], win)
        prices["direct"] = (expit((np.c_[v, extra[te]] @ w[:-3])[:, None] + 4 * w[-3:]) * full.sum(2)).sum(1)

    # Convert to the T perspective to pool objective state pricing.
    ts = np.where(t[:, None], US, THEM)
    cts = np.where(t[:, None], THEM, US)
    u = np.c_[lhs, extra[tr]]
    h = np.c_[rhs, extra[te]]
    n = u.shape[1]
    ix = np.flatnonzero(tr)

    side_order = 6 * ts + cts
    order = side_order[ix, counts]
    design = np.c_[u, 4 * q, VALUE[order]]

    def scenario(w):
        return (
            (h @ w[:n])[:, None, None]
            + 4 * w[None, n : n + 3, None]
            + (VALUE @ w[n + 3 : n + 9])[side_order[te]][:, None]
        )

    keep = ~post[tr]
    wp = logistic(design[keep], plant[tr][keep])
    pp = expit(scenario(wp))
    pp[post[te]] = 1.0
    unconditional = np.c_[u, 4 * q, VALUE[counts], 3 * plant[tr] * sign[tr]].astype("f")
    w = logistic(unconditional, win)
    low = (h @ w[:n])[:, None, None] + 4 * w[None, n : n + 3, None] + (VALUE @ w[n + 3 : n + 9])
    goal = expit(low) * (1 - pp) + expit(low + 3 * w[-1] * sign[te, None, None]) * pp
    prices["plant"] = mean(goal)
    prob = {"plant": mean(pp)}
    if outer:
        # Exploratory controls vary only projected planting, holding conversion fixed.
        for mode in ("other", "rotate", "earlier"):
            test = np.c_[rhs, place[mode][te]]
            eta = (
                (test @ wp[:n])[:, None, None]
                + 4 * wp[None, n : n + 3, None]
                + (VALUE @ wp[n + 3 : n + 9])[side_order[te]][:, None]
            )
            palt = expit(eta)
            palt[post[te]] = 1.0
            prob[mode] = mean(palt)
            prices["via_" + mode] = mean(expit(low) * (1 - palt) + expit(low + 3 * w[-1] * sign[te, None, None]) * palt)
        w = logistic(np.c_[u, 4 * q][keep], plant[tr][keep])
        prob["direct"] = (expit((h @ w[:-3])[:, None] + 4 * w[-3:]) * full.sum(2)).sum(1)
        w = logistic(np.c_[a, extra[tr], 4 * q][keep], plant[tr][keep])
        prob["direct_moves"] = (expit((np.c_[v, extra[te]] @ w[:-3])[:, None] + 4 * w[-3:]) * full.sum(2)).sum(1)
    return prices, prob


def solve(t, z, split):
    series = t["frame"].series.to_numpy()
    y = t["win"].astype(float)
    output = {}
    forecasts = {}

    def design(p):
        b, r, g = [logit(p[k].clip(1e-6, 1 - 1e-6)) for k in ("conversion", "race", "plant")]
        c = np.full(len(b), 0.12)
        return dict(
            cal=(b, np.c_[c, b * 0.12]),
            cal_race=(r, np.c_[c, r * 0.12]),
            blend=(b, np.c_[c, b * 0.12, (r - b) * 0.6, (g - b) * 0.6]),
        )

    for a, b in t["folds"][split]:
        tr, te = a[t["group"]], b[t["group"]]
        assert not np.intersect1d(t["group"][tr], t["group"][te]).size
        if split != "maps":
            assert not np.intersect1d(series[tr], series[te]).size
        p, f = project(z, tr, te, True)
        groups = np.random.default_rng(16).permutation(np.unique(series[tr]))
        inner = {k: np.full(len(y), np.nan) for k in ("race", "conversion", "plant")}
        for part in np.array_split(groups, 3):
            check = tr & np.isin(series, part)
            train = tr & ~check
            assert not np.intersect1d(series[train], series[check]).size
            prior, _ = project(z, train, check)
            for k in inner:
                inner[k][check] = prior[k]
        trained = design({k: v[tr] for k, v in inner.items()})
        for k, (base, x) in design(p).items():
            old, val = trained[k]
            p[k] = expit(base + x @ update(val, y[tr], old))
        for k, v in p.items():
            output.setdefault(k, np.zeros(len(y)))[te] = v
        for k, v in f.items():
            forecasts.setdefault(k, np.zeros(len(y)))[te] = v
    return output, forecasts


def main():
    data = dataset()
    d, _, _, raw = data
    t = build(data, 16)
    stock, public, moves, buy = features(t, d)
    fate, _ = events(t, raw)
    code, end = survivors(t, raw, fate)
    y = t["win"].astype("f")
    initial = ((t["size"] + 1) * 6 + t["other"]).astype(int)
    cases, pressure, sign, post, seconds = prepare(t, d)
    plant = truth(t, post, cases["race"][1])
    z = stock, np.c_[stock, public], moves[0], buy, fate, initial, code, end, y, cases, pressure, sign, post, plant
    init = first(t["r"] * 2 + t["side"], t["tick"], np.zeros(len(y)), np.ones(len(y), bool))
    masks = dict(
        all=np.arange(len(y)),
        first=init,
        later=np.setdiff1d(np.arange(len(y)), init),
        late=np.flatnonzero((seconds <= 30) & ~post),
        T=np.flatnonzero(sign == 1),
        CT=np.flatnonzero(sign == -1),
    )
    series = t["frame"].series.to_numpy()[np.unique(t["group"], return_index=True)[1]]
    t["folds"]["map_series"] = [(a & ~np.isin(series, series[b]), b) for a, b in t["folds"]["maps"]]
    rows = []
    for split in t["folds"]:
        win, forecasts = solve(t, z, split)
        scores = {k: round(float(((v - y) ** 2).mean()), 8) for k, v in win.items()}
        print(split, scores, flush=True)
        ref = dict(strict=0.16381523, teams=0.16211470, maps=0.16394228, map_series=0.16483022)
        assert abs(scores["conversion"] - ref[split]) < 1e-6
        for key, ix in masks.items():
            frame = t["frame"].iloc[ix].reset_index(drop=True)
            pairs = [(k, "race") for k in ("conversion", "static", "clock", "direct", "other", "earlier", "rotate")] + [
                ("conversion", "plant"),
                ("static", "plant"),
                ("conversion", "blend"),
                ("cal", "cal_race"),
            ]
            pairs.extend([("via_" + mode, "plant") for mode in ("other", "earlier", "rotate")])
            report(rows, split, "win", key, frame, y[ix].astype(float), {k: v[ix] for k, v in win.items()}, pairs)
            keep = ix[~post[ix]]
            report(
                rows,
                split,
                "plant15",
                key,
                t["frame"].iloc[keep].reset_index(drop=True),
                plant[keep].astype(float),
                {k: v[keep] for k, v in forecasts.items()},
                [(k, "plant") for k in ("direct", "direct_moves", "other", "earlier", "rotate")],
            )
    pd.DataFrame(rows).to_csv(OUT / "kyanitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
