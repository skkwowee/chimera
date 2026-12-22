"""Axinite. When a CT retakes, who is in danger of a kill that goes untraded?

Postplant development spectator study. Use every active Fusepulse clock
with at least two CTs and a T alive. Score first unique CT firearm casualty
to a T in the next 5s, untraded by a different CT's firearm within two
further seconds or round end. Competing events, end without a death,
same-tick ties and traded deaths belong to none. This endpoint need not
be the next death overall. Primary strict pooled six-class summed Brier
for projected same-rival cross-cover versus current geometry. Secondary
checks on marginal, reversed and cyclic alternatives and first alerts.
Counterfactual rays and possible visibility are estimates, not perception.
This model requires all ten players' replay telemetry. The estimates are
for retrospective review and do not measure player information or intent.

Static includes HP, count, kit, paths, movement, weapon readiness proxies,
recent shots, steps, damage and current geometry. Project on reachable nav
nodes approximating eight directions plus standing still. Bias by recent
half-second travel and, for CTs, progress toward the planted bomb. Hold
current aim, smoke and flash fixed. Same-rival support tests if another CT
could face the very T posing a threat, averaging over that T's positions.
Marginal drops these interactions. Wrong cycles the second CT's coverage
to other live T slots. Independent multiplies marginals; flat ignores
travel and bomb direction; reverse negates observed travel; walk drops
bomb bias; move_ct and move_t freeze the opposite side. Time updates
only death incidence and actor updates only victim assignment.

Ridge refit per outer fold. Strict holds out teams, event and map.
Teams permits same map. Maps only excludes map. Intervals resample
series of held errors, fixed predictions, without multiplicity adjustment.
Positive gain means lower Brier than Static unless model name specifies
another contrast. For first alarms gain is observed minus forecast.

Secondary pair evaluation starts with P(any unique CT firearm casualty)
and P(which CT | casualty), both from the projected model for all
variants. Each pair is assigned a conditional T-killer probability
and a probability of a trade. At evaluation only, pair_killer conditions
on actual CT victim where two or more Ts were available, pair_trade
conditions on actual pairing. Pair_failure marginalizes all pairs and
is scored on every clock. Integrated_vs_direct compares that result
to the primary direct event model. Victim alone evaluates only observed
untraded casualties. Clock overlap includes +3 and +5 in the same round.

Quiet_masked filters by no recorded discharge in prior half second and
no current unobscured estimated opposing wall ray. Before_fire targets
an untraded CT loss after at least a second free of any recorded firearm
emission, gun HP event or gun death from the pause. Earlier events score
zero. Two-stage models multiply probability of this quiet second and
conditional later risk. All alerts choose the top CT at first threshold
crossing per round. Late means death at least a second later; clean also
requires that much lead to any gun event. Lead is median seconds to
death among hits. Examples print one-based slots and absolute replay ticks.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayberrycue16 import probes
from camelliaview16 import first
from exactbridge16 import partners
from history16 import OUT, development
from rotateroute16 import bootstrap
from scipy.special import softmax
from seleniteview16 import roll
from sight16 import TriangleMesh, rtcore_scene
from startcover16 import clouds
from varisciteview16 import ridge
from zirconoliteview16 import sightlines


def setup():
    d = development()[0]
    with np.load(OUT / "fusepulse-local.npz") as z:
        keep = (z["live"][:, 5:].sum(1) >= 2) & z["live"][:, :5].any(1)
        t = {k: z[k][keep] for k in z.files}
    with np.load(OUT / "fuseupdate-local.npz") as z:
        for k in ("r", "tick"):
            assert np.array_equal(z[k][keep], t[k])
        t["seconds"] = z["clock"][keep]
    assert (t["live"] == (t["x"][:, -1, :, 5] > 0)).all()
    raw = np.load(OUT / "popfire-local.npz")["events"]
    assert (np.diff(raw[:, 0]) >= 0).all()
    n = keep.sum()
    y = np.zeros((n, 5), bool)
    lag = np.full(n, 999)
    trade = np.full(n, 999)
    rival = np.full(n, -1)
    ties = 0
    gun = np.full(n, 999)
    for a, (r, tick) in enumerate(zip(t["r"], t["tick"])):
        lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
        _, ts, i, j, g, k, hp = raw[lo:hi].T
        dt = ts - tick
        gun[a] = dt[(dt > 0) & (g == 1) & (k <= 2)].min(initial=999)
        kill = (k == 1) & (g == 1)
        m = kill & (dt > 0) & (dt <= 320) & (i >= 0) & (i < 5) & (j >= 5)
        if m.any():
            at = dt[m].min()
            ids = np.flatnonzero(m & (dt == at))
            if len(ids) > 1:
                ties += 1
                continue
            b = ids[0]
            assert t["live"][a, j[b]] and t["live"][a, i[b]]
            lag[a] = at
            y[a, j[b] - 5] = True
            rival[a] = i[b]
            back = kill & (i >= 5) & (i != j[b]) & (j == i[b]) & (dt > at) & (dt <= at + 128)
            if back.any():
                trade[a] = dt[back].min() - at
    print(n, len(np.unique(t["r"])), y.sum(), (trade < 999).sum(), ties, flush=True)
    return d, t, y, lag, trade, rival, gun


def simulate(d, t):
    x = t["x"][:, -1]
    n = len(x)
    mixed = d.iloc[t["r"]].reset_index(drop=True).assign(seconds=t["seconds"])
    smoke = clouds(mixed)
    root = Path.home() / ".awpy"
    weights = {k: np.zeros((n, 10, 9), "f") for k in ("route", "flat", "reverse", "walk")}
    lines = np.zeros((n, 5, 5, 9, 9, 6), "f")
    for name, ix in mixed.groupby("map").indices.items():
        live = t["live"][ix]
        spot = probes(root / "navs" / f"de_{name}.json", x[ix], live)
        mag = np.linalg.norm(spot - x[ix, :, None, :3], axis=3)
        line = np.linalg.norm(spot - t["bomb"][ix, None, None, :], axis=3)
        recent = x[ix, :, :3] - t["x"][ix, -3, :, :3]
        tilt = ((spot - x[ix, :, None, :3]) * recent[:, :, None]).sum(3) / mag.clip(min=1) / 125
        still = 1.8 * (np.arange(9) == 0) - mag / 450
        bias = 1.8 * tilt.clip(-1, 1)
        goal = 1.3 * ((line[:, :, :1] - line) / 180).clip(-1, 1) * (np.arange(10) >= 5)[None, :, None]
        for k, z in dict(route=bias + goal, flat=0, reverse=-bias + goal, walk=bias).items():
            weights[k][ix] = softmax(still + z, axis=2)
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        h, b, j = np.where(live[:, 5:, None] & live[:, None, :5])
        for m in range(0, len(h), 1200):
            part = slice(m, m + 1200)
            r = ix[h[part]]
            i = b[part] + 5
            k = j[part]
            lines[r, i - 5, k] = sightlines(scene, smoke, r, spot[h[part], i], spot[h[part], k], x[r, i], x[r, k])
        del mesh, scene, tri
    here = np.zeros_like(weights["route"])
    here[:, :, 0] = 1
    weights["move_ct"] = np.concatenate([here[:, :5], weights["route"][:, 5:]], 1)
    weights["move_t"] = np.concatenate([weights["route"][:, :5], here[:, 5:]], 1)
    return lines, dict(here=here, **weights)


def design(t, lines, weights):
    x = t["x"][:, -1]
    live = t["live"]
    count = live[:, 5:].sum(1)
    a, b = np.where(live[:, 5:])
    i = b + 5
    n = len(x)
    z = x[:, :, :3]
    v = z - t["x"][:, -3, :, :3]
    speed = np.linalg.norm(v, axis=2) / 125
    route = t["route"][:, -1].clip(0, 5000)
    gain = ((t["route"][:, -3] - route) / 125).clip(-1, 1)
    near = np.exp(-route / 660)
    reach = t["line"][:, -1]
    eta = route / 225
    deadline = 40 - t["age"]
    kit = x[:, :, 15] > 0
    slack = deadline[:, None] - eta - np.where(kit, 5, 10)
    viable = live & (slack >= 0)
    defusing = (x[:, :, 12] > 0) & live
    active = live[:, 5:, None] & live[:, None, :5]
    sep = z[:, 5:, None] - z[:, None, :5]
    dist = np.linalg.norm(sep, axis=3)
    gap = np.exp(-dist / 700) * active
    gaze = t["angle"][:, 5:, :5]
    rev = t["angle"][:, :5, 5:].transpose(0, 2, 1)
    mates = np.exp(-np.linalg.norm(z[:, 5:, None] - z[:, None, 5:], axis=3) / 650) * live[:, None, 5:] * (1 - np.eye(5))
    personal = np.c_[
        near[a, i],
        reach[a, i].clip(0, 3000) / 1500,
        gain[a, i],
        speed[a, i],
        x[a, i, 5] / 100,
        x[a, i, 6] / 100,
        x[a, i, 7] / 5500,
        x[a, i, 8] > 0,
        x[a, i, 9:11],
        kit[a, i],
        defusing[a, i],
        viable[a, i],
        x[a, i, 14] > 0,
        mates.max(2)[a, b],
        gap.max(2)[a, b],
        gap.sum(2)[a, b] / 2,
        (np.exp(-gaze / 24) * gap).max(2)[a, b],
        (np.exp(-rev / 24) * gap).max(2)[a, b],
        (t["smoke"][:, 5:, :5] & active).any(2)[a, b],
        t["cues"][a, -1, i, :5].clip(0, 3) / 2,
        t["cues"][a, -3:-1, i, :5].sum(1).clip(0, 4) / 3,
    ]
    team = [
        np.ones(n),
        deadline / 30,
        (kit[:, 5:] & live[:, 5:]).any(1),
        defusing.any(1),
        (viable[:, 5:]).sum(1),
        np.where(live[:, 5:], slack[:, 5:], -1e5).max(1).clip(-10, 30) / 10,
    ]
    for sl in (slice(5), slice(5, 10)):
        for w in (live, x[:, :, 5] / 100, x[:, :, 7] / 5500, near, speed, gain):
            team.append((live * w)[:, sl].sum(1) / 2)
        team.append((near * live)[:, sl].max(1))
        team.append((speed * live)[:, sl].max(1))
    team = np.column_stack(team)
    perm = roll(live)[:, :5]

    def cover(w, wrong=False, independent=False, pairwise=False):
        # Marginalize player A's path. Preserve the very same possible T
        # position for measuring a second CT's ability to cover A.
        wt = w[:, None, :5]
        wc = w[:, 5:]
        seen, outgoing, incoming = [np.einsum("nijkr,nik->nijr", lines[..., h], wc) for h in (1, 2, 3)]
        clear, attack, danger = [(y * wt).sum(3) for y in (seen, outgoing, incoming)]
        marginal = [clear, attack, danger, np.minimum(danger, attack)]
        assist = (outgoing[:, None] * (1 - np.eye(5))[None, :, :, None, None]).max(2)
        if wrong:
            assist = np.take_along_axis(assist, perm[:, None, :, None], 2)
        if independent:
            assist = (assist * wt).sum(3, keepdims=True)
        joint = (incoming * assist * wt).sum(3)
        # Preserve same CT position for concurrent threats.
        guns = np.einsum("nijkr,njr->nijk", lines[..., 3], w[:, :5])
        top = np.sort(guns, axis=2)[:, :, -2:]
        both = ((top[:, :, 0] * top[:, :, 1]) * wc).sum(2)
        if independent:
            both = np.prod(np.sort(danger, axis=2)[:, :, -2:], axis=2)
        withheld = danger - joint
        extra = [joint, withheld, (seen * assist * wt).sum(3)]

        if pairwise:
            return 3 * np.stack(
                [clear, attack, danger, joint, (assist * wt).sum(3), (seen * assist * wt).sum(3)], axis=3
            )

        def digest(bag):
            return np.column_stack([val[a, b] for y in bag for val in (y.max(2), y.sum(2) / 2)]) * 3

        return digest(marginal), np.c_[digest(extra), 4 * both[a, b]]

    plain, pair = cover(weights["here"])
    static = np.c_[personal, plain, pair]
    actors = {"personal": personal, "static": static}
    for name in ("route", "reverse", "flat", "walk", "move_ct", "move_t"):
        marginal, extra = cover(weights[name])
        actors[name] = np.c_[static, marginal, extra]
        if name == "route":
            actors["marginal"] = np.c_[static, marginal]
            for k, opt in (("wrong", {"wrong": True}), ("independent", {"independent": True})):
                actors[k] = np.c_[static, marginal, cover(weights[name], **opt)[1]]
    for name in actors:
        assert np.isfinite(actors[name]).all()
    assert np.isfinite(team).all()
    personal_pairs = np.stack([gap, gap * np.exp(-gaze / 24), gap * np.exp(-rev / 24)], axis=3)
    static_pairs = np.concatenate([personal_pairs, cover(weights["here"], pairwise=True)], axis=3)
    pairdata = {"static": static_pairs}
    for name in ("route", "reverse", "wrong", "marginal"):
        proj = cover(weights["reverse" if name == "reverse" else "route"], wrong=name == "wrong", pairwise=True)
        pairdata[name] = np.concatenate([static_pairs, proj[:, :, :, :3] if name == "marginal" else proj], axis=3)
    return team, actors, a, b, count, pairdata


def forecast(d, t, casualty, untraded, trade, features):
    team, actors, a, b, count, _ = features
    r = t["r"]
    n = len(r)
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, g = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[idx]]
    folds = dict(
        strict=list(partners(d, r[idx], 0, "both", True)),
        teams=list(partners(d, r[idx], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    for lst in folds.values():
        assert np.all(np.sum([test for _, test in lst], 0) == 1)
    targets = np.c_[untraded.any(1), casualty.any(1), trade < 999, d.win.to_numpy()[r] == 0]
    uniform = t["live"][:, 5:] / count[:, None]
    out = {key: {} for key in folds}
    for name, X in actors.items():
        # Direction-only model fits within training events. The team
        # model predicts event mass independently at every forecast.
        sums = np.zeros((n, X.shape[1]))
        np.add.at(sums, a, X)
        maximum = np.zeros_like(sums)
        np.maximum.at(maximum, a, X)
        avg = sums / count[:, None]
        base = np.c_[team, avg, maximum]
        centered = np.c_[np.ones(len(a)), X - avg[a]]
        mass = ridge(base, targets, r >= 0, g, folds, 45, True)
        named = ridge(centered, (untraded - uniform)[a, b, None], untraded.any(1)[a], g[a], folds, 35, True)
        for split in out:
            p = uniform.copy()
            p[a, b] = (p[a, b] + named[split][:, 0]).clip(0.005, 1)
            p /= p.sum(1, keepdims=True)
            rate, death, reply, win = mass[split].clip(0.001, 0.999).T
            out[split][name] = dict(victim=p, untraded=rate, death=death, reply=reply, win=win)
    for models in out.values():
        for name, who, when in (
            ("time", "static", "route"),
            ("actor", "route", "static"),
            ("uniform", "route", "route"),
        ):
            models[name] = {**models[when], "victim": uniform if name == "uniform" else models[who]["victim"]}
        for m in models.values():
            m["joint"] = np.c_[m["victim"] * m["untraded"][:, None], 1 - m["untraded"]]
    return out, g, folds


def main():
    d, t, casualty, lag, trade, rival, gun = setup()
    untraded = casualty & (trade == 999)[:, None]
    features = design(t, *simulate(d, t))
    out, g, folds = forecast(d, t, casualty, untraded, trade, features)
    report(d, t, casualty, lag, trade, rival, untraded, out, gun, features, g, folds)


def report(d, t, casualty, lag, trade, rival, y, out, gun, features, g, folds):
    r = t["r"]
    n = len(r)
    win = d.win.to_numpy()[r] == 0
    rows = []
    targets = dict(
        victim=y, joint=np.c_[y, ~y.any(1)], untraded=y.any(1), death=casualty.any(1), reply=trade < 999, win=win
    )
    for split, models in out.items():
        for k, label in targets.items():
            use = y.any(1) if k == "victim" else np.ones(n, bool)
            ci = bootstrap(d, r[use])

            def loss(p, use=use, label=label):
                return ((p[use] - label[use]) ** 2).reshape(use.sum(), -1).sum(1)

            baseline = loss(models["static"][k])
            for name, m in models.items():
                if name in ("actor", "time", "uniform") and k != "joint":
                    continue
                if split != "strict" and name not in ("route", "static", "marginal", "reverse"):
                    continue
                p = m[k]
                val = loss(p)
                row = dict(split=split, target=k, model=name, n=len(val), brier=val.mean(), **ci(baseline - val))
                if k == "victim":
                    row["top"] = y[np.arange(n), p.argmax(1)][use].mean()
                if label.ndim == 1:
                    row.update(rate=label.mean(), pred=p.mean())
                rows.append(row)
            if split == "strict" and k in ("joint", "victim", "untraded"):
                for ref in ("marginal", "independent", "wrong", "reverse", "flat", "move_ct", "move_t"):
                    val = loss(models["route"][k])
                    rows.append(
                        dict(
                            split=split,
                            target=k,
                            model="route_vs_" + ref,
                            n=len(val),
                            brier=val.mean(),
                            **ci(loss(models[ref][k]) - val),
                        )
                    )
        for name in ("static", "route"):
            p = models[name]["joint"][:, :5]
            score = p.max(1)
            slot = p.argmax(1)
            for cutoff in (0, 0.15, 0.25, 0.35):
                h = first(r, t["tick"], score, score >= cutoff)
                if not len(h):
                    continue
                hit = y[h, slot[h]]
                cover = casualty[h, slot[h]] & ~hit
                wait = lag[h][hit]
                rows.append(
                    dict(
                        split=split,
                        target="first",
                        model=name,
                        n=len(h),
                        cut=cutoff,
                        pred=score[h].mean(),
                        rate=hit.mean(),
                        hits=hit.sum(),
                        traded=cover.sum(),
                        late=(wait >= 64).sum(),
                        lead=np.median(wait) / 64 if len(wait) else np.nan,
                        ct_win=win[h].mean(),
                        **bootstrap(d, r[h])(hit - score[h]),
                    )
                )
                if split == "strict" and name == "route" and cutoff == 0.25:
                    for mask in (hit & (lag[h] >= 64), cover, ~casualty[h].any(1)):
                        if mask.any():
                            m = h[mask]
                            a = m[np.argmax(score[m])]
                            z = d.iloc[r[a]]
                            print(
                                z.event,
                                z.pair,
                                z["map"],
                                z["round"],
                                t["tick"][a],
                                t["age"][a],
                                slot[a] + 6,
                                round(score[a], 3),
                                lag[a],
                                trade[a],
                                rival[a] + 1,
                                win[a],
                            )
    pair_audit(d, t, casualty, trade, rival, out, features, g, folds, rows)
    early(d, t, y, out, gun, lag, rows)
    warning(d, t, y, gun, lag, out, features, g, folds, rows)
    pd.DataFrame(rows).to_csv(OUT / "axiniteview.csv", index=False, float_format="%.8f")


def pair_audit(d, t, casualty, trade, rival, out, features, g, folds, rows):
    """Separate tactical audit. All possible killer-victim combinations
    forecast in advance. Conditional scores inspect only observed events.
    Fix P(CT death) and P(victim | CT death) when varying pair features.
    """
    team, actors, a, b, count, pairdata = features
    r = t["r"]
    n = len(r)
    live = t["live"]
    x = t["x"][:, -1]
    who = live[:, None, :5] & live[:, 5:, None]
    h, i, j = np.where(who)
    pos = casualty[h, i] & (rival[h] == j)
    assert pos.sum() == casualty.sum()
    kicked = casualty.any(1)
    target = casualty[:, :, None] & (rival[:, None, None] == np.arange(5))
    trade_y = trade < 999
    u = live[:, 5:] / count[:, None]
    route = actors["route"]
    sums = np.zeros((n, route.shape[1]))
    np.add.at(sums, a, route)
    anchored = np.c_[np.ones(len(a)), route - (sums / count[:, None])[a]]
    person = ridge(anchored, (casualty - u)[a, b, None], kicked[a], g[a], folds, 35, True)
    joint = {}
    for split in folds:
        p = u.copy()
        p[a, b] = (u[a, b] + person[split][:, 0]).clip(0.005, 1)
        joint[split] = out[split]["route"]["death"][:, None] * p / p.sum(1, keepdims=True)
    remaining = live[:, :5].sum(1)
    uniform = who / remaining[:, None, None]
    kit = np.c_[
        x[h, j, 5] / 100,
        x[h, j, 7] / 5500,
        x[h, j, 8] > 0,
        x[h, j, 9],
        x[h, j, 14] > 0,
        t["cues"][h, -1, j, :3].clip(0, 3) / 2,
    ]
    result = {split: {} for split in folds}
    for name, pairs in pairdata.items():
        # Compare team and actor baseline to current, future and permuted lines.
        actor = np.c_[pairs[h, i, j], kit]
        sums = np.zeros((n, 5, actor.shape[1]))
        np.add.at(sums, (h, i), actor)
        center = np.c_[np.ones(len(h)), actor - sums[h, i] / remaining[h, None]]
        p = ridge(center, (target - uniform)[h, i, j, None], casualty[h, i], g[h], folds, 35, True)
        back = ridge(np.c_[team[h], actor], trade_y[h, None], pos, g[h], folds, 60, True)
        for split in folds:
            prob = uniform.copy()
            prob[h, i, j] = (prob[h, i, j] + p[split][:, 0]).clip(0.005, 1)
            prob /= prob.sum(2, keepdims=True).clip(min=0.001)
            mass = prob * joint[split][:, :, None]
            reply = np.zeros_like(mass)
            reply[h, i, j] = back[split][:, 0].clip(0.005, 0.995)
            ok = (mass * reply).sum((1, 2))
            fail = (mass * (1 - reply)).sum(2)
            result[split][name] = dict(
                ordered=np.c_[mass.reshape(n, -1), 1 - mass.sum((1, 2))],
                killer=prob[kicked, casualty[kicked].argmax(1)],
                trade=reply[target],
                any_trade=ok,
                failure=np.c_[fail, 1 - fail.sum(1)],
            )
    untraded = casualty & ~trade_y[:, None]
    truth = dict(
        ordered=np.c_[target.reshape(n, -1), ~kicked],
        killer=target[kicked, casualty[kicked].argmax(1)],
        trade=trade_y[kicked],
        any_trade=trade_y,
        failure=np.c_[untraded, ~untraded.any(1)],
    )
    # No downstream label enters pair forecasts. Compare integrated
    # forecasts to direct fitting as well as to static conditional models.
    for split, pool in result.items():
        for label, reference in (("failure", "joint"), ("any_trade", "reply")):
            truth_y = truth[label]
            base = ((out[split]["route"][reference] - truth_y) ** 2).reshape(n, -1).sum(1)
            val = ((pool["route"][label] - truth_y) ** 2).reshape(n, -1).sum(1)
            rows.append(
                dict(
                    split=split,
                    target=label,
                    model="integrated_vs_direct",
                    n=n,
                    brier=val.mean(),
                    **bootstrap(d, r)(base - val),
                )
            )
        for ref in ("wrong", "marginal"):
            base = (pool[ref]["trade"] - truth["trade"]) ** 2
            val = (pool["route"]["trade"] - truth["trade"]) ** 2
            rows.append(
                dict(
                    split=split,
                    target="pair_trade",
                    model="route_vs_" + ref,
                    n=len(val),
                    brier=val.mean(),
                    **bootstrap(d, r[kicked])(base - val),
                )
            )
        for label, y in truth.items():
            focus = remaining[kicked] >= 2 if label == "killer" else np.ones(len(y), bool)
            ix = r[kicked] if label in ("killer", "trade") else r
            ci = bootstrap(d, ix[focus])
            base = ((pool["static"][label] - y) ** 2).reshape(len(y), -1).sum(1)
            for name, pack in pool.items():
                if split != "strict" and name != "route":
                    continue
                prob = pack[label]
                val = ((prob - y) ** 2).reshape(len(y), -1).sum(1)
                row = dict(
                    split=split,
                    target="pair_" + label,
                    model=name,
                    n=focus.sum(),
                    brier=val[focus].mean(),
                    **ci((base - val)[focus]),
                )
                if label == "ordered":
                    row["top"] = (prob[kicked, :25].argmax(1) == y[kicked, :25].argmax(1)).mean()
                if label == "killer":
                    row["top"] = (prob.argmax(1) == y.argmax(1))[focus].mean()
                if y.ndim == 1:
                    row.update(pred=prob.mean(), rate=y.mean())
                rows.append(row)


def early(d, t, y, out, gun, lag, rows):
    """Pre-existing quiet and unexposed cohort defined strictly at pause.
    Lead checks count short warnings as misses, including other gunfire.
    """
    r = t["r"]
    s = out["strict"]
    quiet = ~t["cues"][:, -1, :, 0].any(1)
    active = t["live"][:, 5:, None] & t["live"][:, None, :5]
    masked = ~(active & t["wall"][:, 5:, :5] & ~t["smoke"][:, 5:, :5]).any((1, 2))
    lead = t["live"][:, 5:].sum(1) - t["live"][:, :5].sum(1)
    compare = dict(
        first_clock=t["age"] == 3,
        quiet_masked=quiet & masked,
        ct_plus=lead == 1,
        t_plus=lead == -1,
        multiple=t["live"][:, :5].sum(1) >= 2,
    )
    truth = np.c_[y, ~y.any(1)]
    for key, use in compare.items():
        ci = bootstrap(d, r[use])
        base = ((s["static"]["joint"] - truth) ** 2).sum(1)
        for name in ("route", "reverse", "marginal", "flat"):
            val = ((s[name]["joint"] - truth) ** 2).sum(1)
            rows.append(
                dict(
                    split="strict",
                    target=key,
                    model=name,
                    n=use.sum(),
                    brier=val[use].mean(),
                    rate=y[use].any(1).mean(),
                    **ci((base - val)[use]),
                )
            )
    for name in ("route", "static"):
        p = s[name]["joint"][:, :5]
        assigned = p.argmax(1)
        score = p.max(1)
        for cut in (0.1, 0.15, 0.25):
            h = first(r, t["tick"], score, quiet & masked & (score >= cut))
            if not len(h):
                continue
            correct = y[h, assigned[h]]
            late = correct & (lag[h] >= 64)
            clean = late & (gun[h] >= 64)
            rows.append(
                dict(
                    split="strict",
                    target="quiet_masked_first",
                    model=name,
                    cut=cut,
                    n=len(h),
                    hits=correct.sum(),
                    late=late.sum(),
                    clean=clean.sum(),
                    rate=correct.mean(),
                    pred=score[h].mean(),
                    lead=np.median(lag[h][correct]) / 64 if correct.any() else np.nan,
                    **bootstrap(d, r[h])(correct - score[h]),
                )
            )
            if name == "route" and cut == 0.15:
                for check in (clean, ~correct):
                    if check.any():
                        ids = h[check]
                        a = ids[np.argmax(score[ids])]
                        z = d.iloc[r[a]]
                        print(
                            "quiet",
                            z.event,
                            z.pair,
                            z["map"],
                            z["round"],
                            t["tick"][a],
                            t["age"][a],
                            assigned[a] + 6,
                            round(score[a], 3),
                            gun[a],
                            lag[a],
                            correct[h == a],
                            z.win,
                        )


def warning(d, t, y, gun, lag, out, features, g, folds, rows):
    """Separate clean warning refits. All early exchanges are competing
    failures. Every clock eligible unless a prior cue or sight excludes
    it. Calibrate lead with and without a conditional delayed hazard.
    """
    r = t["r"]
    n = len(r)
    team, actors, a, b, count, _ = features
    active = t["live"][:, 5:, None] & t["live"][:, None, :5]
    quiet = ~t["cues"][:, -1, :, 0].any(1)
    masked = ~(active & t["wall"][:, 5:, :5] & ~t["smoke"][:, 5:, :5]).any((1, 2))
    use = quiet & masked
    target = y & ((gun >= 64) & (lag >= 64))[:, None]
    truth = np.c_[target, ~target.any(1)]
    noearly = gun >= 64
    ci = bootstrap(d, r[use])
    result = {s: {} for s in folds}
    for name in ("static", "route", "reverse", "flat"):
        X = actors[name]
        sums = np.zeros((n, X.shape[1]))
        np.add.at(sums, a, X)
        top = np.zeros_like(sums)
        np.maximum.at(top, a, X)
        base = np.c_[team, sums / count[:, None], top]
        rate = ridge(base, np.c_[target.any(1), noearly], use, g, folds, 70, True)
        later = ridge(base, target.any(1)[:, None], use & noearly, g, folds, 70, True)
        for split, pool in result.items():
            direct, silence = rate[split].clip(0.001, 0.999).T
            actor = out[split][name]["victim"]
            pool[name] = actor * direct[:, None]
            pool[name + "_two"] = actor * silence[:, None] * later[split].clip(0.001, 0.999)
    for split, pool in result.items():
        ref = pool["static"]
        base = ((np.c_[ref, 1 - ref.sum(1)] - truth) ** 2).sum(1)
        for name, p in pool.items():
            if split != "strict" and name not in ("route", "route_two"):
                continue
            val = ((np.c_[p, 1 - p.sum(1)] - truth) ** 2).sum(1)
            rows.append(
                dict(
                    split=split,
                    target="before_fire",
                    model=name,
                    n=use.sum(),
                    rate=target.any(1)[use].mean(),
                    pred=p.sum(1)[use].mean(),
                    brier=val[use].mean(),
                    **ci((base - val)[use]),
                )
            )
            if name not in ("route", "route_two", "static"):
                continue
            j = p.argmax(1)
            score = p.max(1)
            for cut in (0.05, 0.1, 0.15):
                h = first(r, t["tick"], score, use & (score >= cut))
                if not len(h):
                    continue
                hit = target[h, j[h]]
                rows.append(
                    dict(
                        split=split,
                        target="before_fire_first",
                        model=name,
                        n=len(h),
                        cut=cut,
                        hits=hit.sum(),
                        rate=hit.mean(),
                        pred=score[h].mean(),
                        lead=np.median(lag[h][hit]) / 64 if hit.any() else np.nan,
                        **bootstrap(d, r[h])(hit - score[h]),
                    )
                )
                if split == "strict" and cut == 0.1 and name == "route":
                    for filter_now in (hit, ~hit):
                        if filter_now.any():
                            ids = h[filter_now]
                            at = ids[np.argmax(score[ids])]
                            z = d.iloc[r[at]]
                            print(
                                "lead",
                                z.event,
                                z.pair,
                                z["map"],
                                z["round"],
                                t["tick"][at],
                                t["age"][at],
                                j[at] + 6,
                                round(score[at], 3),
                                gun[at],
                                lag[at],
                                target[at, j[at]],
                                z.win,
                            )


if __name__ == "__main__":
    main()
