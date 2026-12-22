"""Ulmus. First opposing firearm casualty one to three seconds after impact.

Development only. Fixed primary: strict eleven-class Brier of the first
opposing firearm death after a Salal wound clock. Unique first deaths
on ticks +64..192 name the victim by slot. Earlier deaths, no death and
ties are null. Keep every injury, even if the current victim dies on the
impact tick, the round ends early or windows overlap. Forecast at the
end of this tick. Separate early competing casualty hazard, subsequent
conditional occurrence and victim identity given delayed occurrence.
Compare Route to Current. Positive gain lowers summed Brier.

Probe firing opportunities for every living shooter against each living
opponent. For every helper or other actor, find the nearest navigation
center within 180 units. Consider centers within a directed route budget
of 400 including the distance to this initial center. Group by 30 degree
world-space bearing and sample the center closest to a 200-unit radial
distance in each group. Freeze opposing position, stance, aim and smoke.
Test the eye-to-head and eye-to-torso lines from these centers and the
actor's current location, applying current smoke along the torso path.
These are approximations only. The replay cannot determine awareness,
intent, whether any path is feasible or the causal effect of a peek.

Current includes health, equipment, speed, role in the injury, current
aim, static sight and firing or damage in the previous half second through
impact. Route adds estimated firing opportunities in both directions.
Weight by exp(-route_distance/225), including alignment and a weighting
in the direction of recent movement. Clock_only uses Route timing with
Current's conditional victim distribution. Slot_only does the reverse.
At Route timing, Rotate cycles new actor features among live teammates,
Reverse flips only the direction weights in the identity head, Threat
uses inbound route terms and Advance uses outbound terms. Duet averages
the predicted victim side with the opposite of a separate killer side
forecast while keeping victim probabilities proportional within each team.
Controls and all analyses beyond the primary comparison are exploratory.

Choice names the top victim only among actual delayed cases and gain
there means accuracy improvement. First takes one alert in each round
at the earliest qualifying injury, breaking clock ties by forecast then
slot. Same shares the same injury across models at the first crossing
under Current or Route. Volume sets a model-specific threshold from all
held round peaks, a retrospective diagnostic. Shooter alerts name a killer
instead of the victim. Lead is in seconds among correct alerts, measured
from impact. Absent includes no opposing gun death, while early includes
all earlier leads, even ties. An unresolved late tie can also miss.

Win is T-side round Brier. The direct comparator uses a current-state
model with team aggregates and route pressure. Rich adds directional role
and resource interactions. Ordered fits prices conditional on ten early
victim slots, ten delayed slots, or residual null. Use observed outcomes
in training only. Predict outcomes for each held state and average with
estimated probabilities. Fit a separate softmax to unique early deaths,
adjusting the early hazard by the training fraction untied. Current_law
uses these same state prices and the Current forecasts for timing and
both victim distributions. Uniform preserves side and time but distributes
losses evenly across living teammates. Switched additionally reverses
the side. Older_slot substitutes only Current's late assignments. All
of these are diagnostics, not evidence of causal player contributions.

Logistic hazards and variable-choice softmax use training-only scaling,
clipped at six and ridge 80. Strict holds out event, teams and map.
Panels overlap. Intervals resample series with forecasts held fixed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from pairpaths16 import graph
from quincecue16 import odds
from redbudcue16 import identity
from salalcue16 import OUT, read
from scipy.sparse.csgraph import dijkstra
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats

SLOTS = np.arange(10)


def outcomes(z):
    with np.load(OUT / "popfire-local.npz") as f:
        t = f["events"]
    t = t[(t[:, 5] < 3) & (t[:, 4] == 1)]
    n = len(z["r"])
    who = np.full(n, -1)
    other = np.full(n, -1)
    tick = np.full(n, 193)
    prior = np.zeros((n, 10, 4), bool)
    for q, (r, cut) in enumerate(zip(z["r"], z["tick"], strict=True)):
        left, right = np.searchsorted(t[:, 0], [r, r + 1])
        _, at, a, b, _, kind, amount = t[left:right].T
        dt = at - cut
        opp = (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        death = opp & (kind == 1) & (dt > 0) & (dt <= 192)
        tick[q] = dt[death].min(initial=193)
        earliest = death & (dt == tick[q])
        if earliest.sum() == 1:
            who[q] = b[earliest].item()
            other[q] = a[earliest].item()
        past = (dt >= -32) & (dt <= 0)
        active = (kind == 2) & (a >= 0) & past
        hurt = (kind == 0) & (amount > 0) & opp & past
        prior[q, a[active], 0] = True
        prior[q, a[active & (dt >= -8)], 1] = True
        prior[q, a[hurt], 2] = True
        prior[q, b[hurt], 3] = True
    unique = who >= 0
    k = np.flatnonzero(unique)
    assert z["live"][k, who[k]].all()
    assert z["live"][k, other[k]].all()
    early = tick < 64
    yes = unique & ~early
    z.update(early=early, yes=yes, outcome=who, other=other, prior=prior, lead=tick, ok=z["live"])
    print("first", n, "ties", ((tick < 193) & ~unique).sum(), "early", early.sum(), "late", yes.sum(), flush=True)


def probe(z):
    live = z["live"]
    cur = z["x"][:, -1]
    move = cur[:, :, :3] - z["x"][:, 2, :, :3]
    move[:, :, 2] = 0
    move *= np.minimum(1, 62.5 / np.linalg.norm(move, axis=2, keepdims=True).clip(min=1))
    z["move"] = move
    high = cur[:, :, :3].copy()
    high[:, :, 2] += 64 - 18 * cur[:, :, 11]
    body = cur[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * cur[:, :, 11]
    yaw, pitch = np.deg2rad(cur[:, :, 3]), np.deg2rad(cur[:, :, 4])
    aim = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    smoke = clouds(z["frame"])
    n = len(cur)
    info = np.zeros((n, 10, 10, 10), "f")
    valid = live[:, :, None] & live[:, None, :] & (SLOTS[:, None] // 5 != SLOTS[None, :] // 5)
    for name, idx in z["frame"].groupby("map").indices.items():
        root = Path.home() / ".awpy"
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        ix, slot = np.where(live[idx])
        ep = idx[ix]
        location = cur[ep, slot, :3]
        dist, node = tree.query(location)
        starts, inv = np.unique(node, return_inverse=True)
        cost = dijkstra(adj, indices=starts, limit=400).astype("f")
        centers = tree.data.astype("f")
        for t in range(0, len(ep), 900):
            ids = np.arange(t, min(t + 900, len(ep)))
            loc = location[ids]
            route = cost[inv[ids]] + dist[ids, None].astype("f")
            use, to = np.where((route <= 400) & (dist[ids, None] <= 180))
            dp = centers[to] - loc[use]
            bins = np.floor((np.arctan2(dp[:, 1], dp[:, 0]) + np.pi) * 6 / np.pi).astype(int) % 12
            group = 12 * use + bins
            radial = np.linalg.norm(dp, axis=1)
            order = np.lexsort((to, abs(radial - 200), group))
            keep = order[np.unique(group[order], return_index=True)[1]]
            u = use[keep]
            end = to[keep]
            origins = np.vstack([loc, centers[end]])
            length = np.r_[np.zeros(len(ids)), route[u, end]]
            h = np.r_[np.arange(len(ids)), u]
            r = ep[ids[h]]
            a = slot[ids[h]]
            picked, target = np.where(valid[r, a])
            v = h[picked]
            row = r[picked]
            actor = a[picked]
            src = origins[picked].copy()
            ds = src - location[ids[v]]
            towards = np.einsum("ij,ij->i", move[row, actor], ds) / np.linalg.norm(ds, axis=1).clip(min=1) / 62.5
            src[:, 2] += 64 - 18 * cur[row, actor, 11]
            mid = body[row, target]
            head = high[row, target]
            opened = clear(scene, src, mid) | clear(scene, src, head)
            q = np.flatnonzero(opened)
            if q.size:
                opened[q] &= ~obscured(smoke, row[q], src[q], mid[q])
            diff = mid - src
            norm = np.linalg.norm(diff, axis=1).clip(min=1)
            angle = np.einsum("ij,ij->i", aim[row, actor], diff) / norm
            align = np.exp(-np.degrees(np.arccos(angle.clip(-1, 1))) / 16)
            now = picked < len(ids)
            g = v * 10 + target
            tmp = np.zeros((len(ids) * 10, 10), "f")
            tmp[g[now], :4] = np.c_[opened, align, opened * align, np.exp(-norm / 750)][now]
            ref = length[picked]
            w = opened * np.exp(-ref / 225)
            tmp[:, 4] = np.bincount(g, weights=w, minlength=len(tmp)) / np.bincount(g, minlength=len(tmp)).clip(min=1)
            for column, val in enumerate(
                (w, w * align, w * np.exp(towards - 1), w * np.exp(-towards - 1), w * align * np.exp(towards - 1)),
                start=5,
            ):
                np.maximum.at(tmp[:, column], g, val)
            info[ep[ids], slot[ids]] = tmp.reshape(len(ids), 10, 10)
        del scene, mesh, tri, cost
    assert np.array_equal(valid, info[:, :, :, 3] > 0)
    assert (info[:, :, :, 5] >= info[:, :, :, 0]).all()
    z.update(geom=info)
    print(
        "probe",
        int(valid.sum()),
        "direct",
        int(info[:, :, :, 0].sum()),
        "routes",
        int((info[:, :, :, 5] > 0).sum()),
        flush=True,
    )


def enriched(z, win):
    # Strong direct control with directional interactions. No forecasts.
    x = z["x"][:, -1]
    valid = z["live"]
    hp = x[:, :, 5] / 100
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0) & valid
    gun = x[:, :, 7] / 4500
    state = z["geom"]

    def diff(v):
        a = v[:, :5, :]
        b = v[:, 5:, :]
        return np.c_[a.max((1, 2)) - b.max((1, 2)), a.sum((1, 2)) - b.sum((1, 2))]

    extra = []
    for k in (1, 2, 5, 6):
        q = state[:, :, :, k]
        extra.extend([diff(q * ready[:, :, None]), diff(q * (1 - hp[:, None, :])), diff(q * gun[:, :, None])])
    for k in ("i", "j"):
        ix = np.arange(len(x))
        t = z[k]
        sign = 1 - 2 * (t >= 5)
        extra.extend(
            [
                sign * ready[ix, t],
                sign * gun[ix, t],
                sign * hp[ix, t],
                sign * state[ix, t, :, 5].max(1),
                sign * state[ix, :, t, 6].max(1),
            ]
        )
    return np.column_stack([win, *extra])


def balance(z, features, win, split, test, probs, timing, rows):
    n = len(test)
    # Ten unique early losses, ten unique delayed losses, residual null.
    early = z["early"] & (z["outcome"] >= 0)
    y = z["frame"].win.to_numpy(float)
    index = np.where(early, z["outcome"], np.where(z["yes"], z["outcome"] + 10, 20))
    pre = z["x"][:, -1]
    sign = 2 * (SLOTS >= 5) - 1
    victim = z["j"][:, None] == SLOTS
    shooter = z["i"][:, None] == SLOTS
    count = z["live"].reshape(n, 2, 5).sum(2)
    margin = count[:, 0] - count[:, 1]
    remaining = np.repeat(count, 5, axis=1)

    def factors(delay):
        val = sign * np.ones_like(remaining)
        return np.stack(
            [
                val,
                val * delay,
                val * shooter,
                val * victim,
                val * victim * delay,
                val * pre[:, :, 5] / 100,
                val * pre[:, :, 7] / 4500,
                val * (remaining == 1),
                val / (1 + abs(margin[:, None])),
                val * z["frame"].seconds.to_numpy()[:, None] / 115,
                val * z["geom"][:, :, :, 5].max(2),
                val * z["geom"][:, :, :, 5].max(1),
            ],
            axis=2,
        )

    states = np.concatenate([factors(0), factors(1), np.zeros((n, 1, 12))], axis=1)
    xp = np.c_[win, states[np.arange(n), index]]
    early_target = {**z, "yes": early}
    killers = {**z, "outcome": z["other"]}
    law = np.zeros((n, 21))
    direct = np.zeros(n)
    rich = np.zeros(n)
    extra = enriched(z, win)
    current_law = np.zeros_like(law)
    payoff = np.zeros_like(law)
    gun = np.zeros((n, 10))
    for a, b in zip(*z["folds"][split], strict=True):
        if not b.any():
            continue
        keep = early[a].sum() / z["early"][a].sum()
        early_mass = timing["route"][b, 0] * keep
        law[b, :10] = early_mass[:, None] * identity(features["route"][1], a, b, early_target)
        law[b, 10:20] = probs["route"][b]
        law[b, 20] = 1 - law[b, :20].sum(1)
        gun[b] = identity(features["route"][1], a, b, killers) * probs["route"][b].sum(1)[:, None]
        direct[b] = odds(win, a, b, y)
        rich[b] = odds(extra, a, b, y)
        current_law[b, :10] = (timing["current"][b, 0] * keep)[:, None] * identity(
            features["current"][1], a, b, early_target
        )
        current_law[b, 10:20] = probs["current"][b]
        current_law[b, 20] = 1 - current_law[b, :20].sum(1)
        # Candidate prices evaluated under EVERY hypothetical state.
        full = np.c_[np.repeat(win[b], 21, axis=0), states[b].reshape(-1, states.shape[2])]
        x = np.r_[xp[a], full]
        mask = np.arange(len(x)) < a.sum()
        target = np.r_[y[a], np.zeros(len(full))]
        payoff[b] = odds(x, mask, ~mask, target).reshape(-1, 21)
    np.testing.assert_allclose(law[test].sum(1), 1)
    combined = (law * payoff).sum(1)
    # Reassign within sides only, or swap the distribution of losses
    # between sides while keeping early vs late event probabilities.
    q = law[:, :20].reshape(n, 2, 2, 5)
    side = q.sum(3)
    alive = z["live"].reshape(n, 2, 5) / count[:, :, None]

    def redistribute(p):
        shifted = alive[:, None, :, :] * p[:, :, :, None]
        return (payoff[:, :20] * shifted.reshape(n, 20)).sum(1) + law[:, 20] * payoff[:, 20]

    uniform = redistribute(side)
    opposite = redistribute(side[:, :, ::-1])
    current = combined + ((probs["clock_only"] - probs["route"]) * payoff[:, 10:20]).sum(1)
    for name, v in [
        ("rich", rich),
        ("current_law", (current_law * payoff).sum(1)),
        ("direct", direct),
        ("uniform", uniform),
        ("switched", opposite),
        ("older_slot", current),
    ]:
        a = (v[test] - y[test]) ** 2
        b = (combined[test] - y[test]) ** 2
        rows.append(
            dict(
                task="win",
                scope="all",
                model="ordered",
                ref=name,
                split=split,
                n=test.sum(),
                events=y[test].sum(),
                rate=y[test].mean(),
                forecast=combined[test].mean(),
                base=a.mean(),
                score=b.mean(),
                gain=(a - b).mean(),
                **stats(z["frame"].iloc[test], a - b),
            )
        )
    p = probs["route"].copy()
    # Conditional identity and gunner models must agree on which side loses.
    for lo in (0, 5):
        sl = slice(lo, lo + 5)
        casualty = p[:, sl].sum(1)
        firing = gun[:, 5 - lo : 10 - lo].sum(1)
        p[:, sl] *= (0.5 + 0.5 * firing / casualty.clip(min=1e-12))[:, None]
    np.testing.assert_allclose(probs["route"].sum(1), p.sum(1))
    probs["duet"] = p
    return gun


def calls(rows, z, split, test, probs, gun):
    y = z["yes"]
    g = z["frame"].groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()

    def first(v, cut):
        k = np.flatnonzero(test & (v >= cut))
        r = k[np.lexsort((z["j"][k], z["i"][k], -v[k], z["tick"][k], g[k]))]
        return r[np.unique(g[r], return_index=True)[1]]

    def alert(p, who, scope, cut, name, ids):
        if not len(ids):
            return
        guess = p.argmax(1)
        match = guess == who
        hit = ids[y[ids] & match[ids]]
        td = z["lead"][hit]
        rows.append(
            dict(
                task="alert",
                scope=scope,
                split=split,
                model=name,
                n=len(ids),
                events=len(hit),
                rate=len(hit) / len(ids),
                threshold=cut,
                forecast=p.max(1)[ids].mean(),
                early=z["early"][ids].sum(),
                wrong=(y & ~match)[ids].sum(),
                absent=(z["lead"][ids] > 192).sum(),
                lead=np.median(td) / 64 if len(td) else np.nan,
                two_seconds=(td >= 128).sum(),
                initial_victim=(guess[hit] == z["j"][hit]).sum(),
                initial_shooter=(guess[hit] == z["i"][hit]).sum(),
            )
        )
        if split == "strict" and name == "route" and scope == "first" and cut == 0.15:
            for q in ids[np.argsort(-p.max(1)[ids])][:6]:
                print(
                    "call",
                    z["r"][q],
                    z["tick"][q],
                    z["i"][q],
                    z["j"][q],
                    guess[q],
                    round(p[q, guess[q]], 4),
                    z["outcome"][q],
                    z["lead"][q],
                    flush=True,
                )

    for level in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30] if split == "strict" else [0.15]:
        base = probs["current"].max(1)
        route = probs["route"].max(1)
        idx = first(np.maximum(base, route), level)
        for name in ("current", "route", "clock_only", "duet"):
            q = probs[name]
            alert(q, z["outcome"], "first", level, name, first(q.max(1), level))
            if split == "strict":
                alert(q, z["outcome"], "same", level, name, idx)
        alert(gun, z["other"], "first", level, "shooter", first(gun.max(1), level))
    if split == "strict":
        for key in ("current", "route", "duet"):
            q = probs[key]
            top = q.max(1)
            peaks = np.zeros(g.max() + 1)
            np.maximum.at(peaks, g[test], top[test])
            for count in (100, 250, 500):
                threshold = np.sort(peaks)[-count]
                ids = first(top, threshold)
                alert(q, z["outcome"], "volume" + str(count), threshold, key, ids)
        for key in ("current", "route", "duet"):
            q = probs[key]
            top = q.max(1)
            correct = y & (q.argmax(1) == z["outcome"])
            for k in range(7):
                mask = test & (top >= k * 0.05)
                if k < 6:
                    mask &= top < (k + 1) * 0.05
                if mask.any():
                    rows.append(
                        dict(
                            task="calibration",
                            scope="all",
                            model=key,
                            split=split,
                            n=mask.sum(),
                            events=correct[mask].sum(),
                            rate=correct[mask].mean(),
                            forecast=top[mask].mean(),
                            threshold=k * 0.05,
                        )
                    )


def design(z):
    c = z["x"][:, -1]
    live = z["live"]
    n = len(c)
    row = np.arange(n)
    i, j = z["i"], z["j"]
    hp = c[:, :, 5] / 100
    value = c[:, :, 7] / 4500
    ready = (c[:, :, 8] > 0) & (c[:, :, 9] == 0) & (c[:, :, 14] <= 0)
    pre = z["prior"]
    speed = np.linalg.norm(z["move"], axis=2)
    sight, align, focus, near, density, reach, held, forward, reverse, _ = np.moveaxis(z["geom"], -1, 0)
    shooter = i[:, None] == SLOTS
    victim = j[:, None] == SLOTS

    def side(v):
        return (live * v).reshape(n, 2, 5).sum(2)

    def ally(v):
        return np.repeat(side(v), 5, axis=1)

    def pair(v):
        return [v.max(2), v.max(1)]

    def all_pairs(v):
        return np.c_[v.max((1, 2)), v.sum((1, 2))]

    def delta(v):
        return v[:, :5].sum(1) - v[:, 5:].sum(1)

    def attacks(v):
        return np.c_[v[:, :5].max((1, 2)), v[:, 5:].max((1, 2))]

    # Every live slot is a candidate. Candidate rows receive both the
    # best own line as shooter and the best inbound threat as victim.
    actor = np.stack(
        [
            shooter,
            victim,
            hp,
            value,
            ready,
            c[:, :, 9],
            c[:, :, 14] > 0,
            speed,
            ally(live),
            ally(hp),
            np.broadcast_to(SLOTS < 5, live.shape),
            *np.moveaxis(pre, -1, 0),
            *pair(sight),
            *pair(align),
            *pair(focus),
            *pair(near),
            *pair(align * near),
            *pair(sight * near),
            *pair(focus * ready[:, :, None]),
            sight.sum(1),
            sight.sum(2),
        ],
        axis=2,
    )
    ti = z["frame"].seconds.to_numpy()
    six = side(live)
    timing = np.c_[
        ti,
        np.exp((ti - 110) / 15),
        six,
        side(hp),
        side(value),
        side(ready),
        i < 5,
        z["died"],
        z["dmg"],
        hp[row, i],
        hp[row, j],
        value[row, i],
        value[row, j],
        ready[row, i],
        ready[row, j],
        speed[row, i],
        speed[row, j],
        c[row, i, 8],
        near[row, i, j],
        sight[row, i, j],
        focus[row, i, j],
        focus[row, j, i],
        side(pre[:, :, 0]),
        side(pre[:, :, 2]),
        all_pairs(sight),
        all_pairs(focus),
        all_pairs(align * near),
        all_pairs(focus * ready[:, :, None]),
    ]
    api = {"current": (timing, actor)}
    summary = np.c_[
        all_pairs(reach),
        all_pairs(held),
        all_pairs(density),
        all_pairs(reach * near),
        all_pairs(reach * (1 - sight)),
        all_pairs(forward),
    ]

    def enhance(turn):
        return np.stack(
            [
                *pair(reach),
                *pair(held),
                *pair(density),
                *pair(reach * near),
                *pair(reach * (1 - sight)),
                *pair(turn),
                reach.sum(1),
                reach.sum(2),
            ],
            2,
        )

    more = enhance(forward)
    full = np.c_[timing, summary]
    api["route"] = (full, np.dstack([actor, more]))
    api["reverse"] = (None, np.dstack([actor, enhance(reverse)]))
    peer = np.tile(SLOTS, (n, 1))
    for low in (0, 5):
        use = live & (low // 5 == (SLOTS // 5))
        for count in range(2, 6):
            u, a = np.where(use & (use.sum(1)[:, None] == count))
            peer[u, a] = np.roll(a.reshape(-1, count), 1, axis=1).ravel()
    api["rotate"] = (None, np.dstack([actor, more[row[:, None], peer]]))
    # Contrast differing degrees of freedom for approaching or holding.
    api["threat"] = (None, np.dstack([actor, more[:, :, 1::2]]))
    api["advance"] = (None, np.dstack([actor, more[:, :, ::2]]))
    margin = delta(live)
    frac = margin / live.sum(1)
    side_sign = 2 * (i < 5) - 1
    win = np.c_[
        timing,
        margin,
        frac,
        (six == 1),
        delta(hp),
        delta(value),
        ti * side_sign,
        z["died"] * side_sign,
        z["dmg"] * side_sign,
        np.exp((ti - 110) / 15) * side_sign,
        attacks(focus),
        attacks(focus * ready[:, :, None]),
        attacks(reach),
        attacks(held),
        attacks(forward),
        attacks(density),
    ]
    return {k: (None if t is None else t.astype(float), x.astype(float)) for k, (t, x) in api.items()}, win.astype(
        float
    )


def fit(z, design, split):
    tr, te = z["folds"][split]
    test = te.any(0)
    assert (te.sum(0) <= 1).all() and not (tr & te).any()
    n = len(test)
    early = z["early"]
    y = z["yes"]
    timing = {}
    actor = {}
    for name, (t, x) in design.items():
        if t is None and split != "strict":
            continue
        p = np.zeros((n, 10))
        q = np.zeros((n, 3))
        for a, b in zip(tr, te, strict=True):
            if not b.any():
                continue
            if t is not None:
                fast = odds(t, a, b, early)
                late = odds(t, a & ~early, b, y)
                q[b] = np.c_[fast, (1 - fast) * late, (1 - fast) * (1 - late)]
            p[b] = identity(x, a, b, z)
        if t is not None:
            timing[name] = q
        actor[name] = p
        print(split, name, flush=True)
    probs = {}
    for name, p in actor.items():
        probs[name] = p * timing.get(name, timing["route"])[:, 1, None]
    probs["clock_only"] = actor["current"] * timing["route"][:, 1, None]
    probs["slot_only"] = actor["route"] * timing["current"][:, 1, None]
    for p in probs.values():
        assert (p[~z["live"]] == 0).all()
    return test, probs, timing


def score(rows, z, split, test, probs):
    who = z["outcome"]
    y = z["yes"]
    target = np.eye(11)[np.where(y, who, 10)]

    def statistics(p):
        mass = p.sum(1)
        v = np.c_[p, 1 - mass]
        risk = ((v - target) ** 2).sum(1)
        nll = -(np.log(v.clip(min=1e-12)) * target).sum(1)
        ok = y & (who == p.argmax(1))
        return risk, nll, (y - mass) ** 2, mass, ok

    loss, nll, marginal, amount, pick = statistics(probs["route"])
    for name, p in probs.items():
        if name == "route":
            continue
        base, ref_log, ref_marginal, total, choice = statistics(p)
        m = test
        records = z["frame"].iloc[m]
        ok = m & y
        err = base - loss
        rows.append(
            dict(
                task="victim",
                split=split,
                scope="all",
                ref=name,
                model="route",
                n=m.sum(),
                events=ok.sum(),
                rate=y[m].mean(),
                forecast=amount[m].mean(),
                base=base[m].mean(),
                score=loss[m].mean(),
                gain=err[m].mean(),
                ref_nll=ref_log[m].mean(),
                nll=nll[m].mean(),
                ref_marginal=ref_marginal[m].mean(),
                marginal=marginal[m].mean(),
                ref_acc=choice[ok].mean(),
                accuracy=pick[ok].mean(),
                **stats(records, err[m]),
            )
        )
        movement = pick[ok].astype(float) - choice[ok]
        rows.append(
            dict(
                task="choice",
                split=split,
                scope="observed",
                ref=name,
                model="route",
                n=ok.sum(),
                base=choice[ok].mean(),
                score=pick[ok].mean(),
                gain=movement.mean(),
                **stats(z["frame"].iloc[ok], movement),
            )
        )
    table = pd.DataFrame(rows)
    print(
        table[(table.split == split) & (table.task == "victim")][
            ["split", "ref", "n", "base", "score", "gain", "series_low", "series_high", "ref_acc", "accuracy"]
        ]
        .round(6)
        .to_string(index=False),
        flush=True,
    )


def main():
    z = read()
    outcomes(z)
    probe(z)
    features, win = design(z)
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        test, probs, timing = fit(z, features, split)
        gun = balance(z, features, win, split, test, probs, timing, rows)
        score(rows, z, split, test, probs)
        calls(rows, z, split, test, probs, gun)
    pd.DataFrame(rows).to_csv(OUT / "ulmuscue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
