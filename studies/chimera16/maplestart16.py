"""Development-only diagnostics of earlier damage with held clocks.

Inner grouped ridge fits for early damage use only legal training series.
Transferred weights are applied to frozen demo-prefix pulse offsets. No
current round damage enters the prefix. For soft_recent, weight the last
three rounds 1.5 and older rounds 0.5 when T leads or ties, vice versa
when behind. For gap_shift_blend add 0.5 minus the average similarity
of the hit endpoints' side slots at the first sampled clock across rounds.
Similarity is exp(-3D distance / 300), zero if missing a live slot.
Pulse is Juniper's signed excess early firearm damage (T minus CT,
one unique first opposing hit within 3 seconds per sampled pause at
10, 15, 20 or 25 seconds), relative to held Shoal Team forecasts.
Only count links where an endpoint has a potential one-second step cue.
This is an anonymous in-radius proxy, not verified hearing. Apply 0.8
times the weighted sum over completed rounds in this demo divided by
20 plus the current round number. Keep Juniperblend centering, clipping
and inventory adjustments. Delta controls change only the additional
weighting, whole controls change both that and the original pulse.
Delta_every uses every directed link for the additional weight. Every_score
keeps just the score-recency interaction, Every_gap the position term,
Every_boost substitutes zero similarity and Every_swap uses adjacent
same-side slots for similarity. These were selected after inspection.
Score_only predicts the average pulse residual from previous winners
and optionally equipment via training-only models. Gap_no_state
subtracts this proxy from the incremental score by recency term.
Slots may change players at side switches. Comparisons against team means,
swaps and uniform scaling test specificity. Positive gain means lower
Brier. Deletion diagnostics discard the most favorable contributions and
renormalize weights. All choices exploratory with many variants screened,
overlapping development panels and no adjustment for multiple testing.
"""

import numpy as np
import pandas as pd
from birchflow16 import load
from cedarflow16 import read
from history16 import OUT
from juniperstart16 import SIGN, I, J, collapse, source
from larchearly16 import LINK
from lindenstart16 import sample
from order16 import weights
from reefgrid16 import read as roster
from tarnearly16 import compare
from zephyrflow16 import calibrate


def design(g):
    first = g["first"]
    inv = g["idx"]
    early = np.flatnonzero(g["clock"] <= 25)
    active = g["live"]
    q = g["step"]
    event = g["hit"]["y"].sum(1)[early]
    old = g["stale"]
    swap = q[np.arange(len(inv))[:, None], g["peer"]]

    def signed(a):
        return (event * (a[early][:, I] | a[early][:, J])) @ SIGN

    target = np.c_[signed(q), signed(swap), signed(old), event @ SIGN, event.sum(1)]
    with np.load(OUT / "oakgrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], g["r"])
        base = f["base"]
        action = f["action"]
        move = f["move"]

    def dual(a):
        return a.reshape(len(inv), 2, 5, -1)

    def maxima(a):
        return dual(a).max(2).reshape(len(inv), -1)

    def sums(a):
        return dual(a).sum(2).reshape(len(inv), -1)

    def average(a):
        return dual(a).mean(2).reshape(len(inv), -1)

    size = sums(active)
    gear = average(base[:, :, 10])
    hp = average(base[:, :, 8])
    margin = gear[:, 0] - gear[:, 1]
    sec = g["clock"] / 100
    body = np.c_[
        np.ones(len(inv)),
        size / 5,
        hp,
        gear,
        gear**2,
        margin,
        margin**3,
        np.isin(g["rd"], [1, 13]),
        g["rd"] > 12,
        g["lead"] / 12,
        g["critical"],
    ]
    pressure = np.c_[
        average(q),
        average(g["fired"]),
        maxima(base[:, :, [4, 6, 7, 11, 12, 14, 16, 17, 18, 19]]),
        maxima(action[:, :, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]),
        maxima(move[:, :, [0, 3, 5, 6, 9]]),
        average(move[:, :, [0, 5, 6, 7, 9]]),
        maxima(q[:, :, None] * base[:, :, [6, 11, 12, 16, 19]]),
        average(q[:, :, None] * move[:, :, [0, 4, 6, 9]]),
    ]
    actors = np.c_[body, sec, sec**2, pressure]
    # Every submodel uses a shared design and disjoint demo sufficient statistics.
    x = actors[early]
    y = target
    code = g["code"]
    groups = pd.factorize(g["frame"].series.iloc[first])[0]
    nd = code.max() + 1

    def gram(a, b):
        return np.c_[a.T @ a, a.T @ b]

    stats = np.stack([gram(x[code[inv[early]] == j], y[code[inv[early]] == j]) for j in range(nd)])
    i, j = np.where(g["past"])
    rd = g["rd"][first]
    gap = rd[i] - rd[j]
    orient = g["orient"][i, j]

    def lag(v, w=1):
        return np.bincount(i, v[j] * w, minlength=len(first))

    win = g["y"][first] - 0.5
    recent = gap <= 3
    side = lag(win) / (rd + 3)
    club = lag(win, orient) / (rd + 3)
    last = lag(win, gap == 1)
    press = lag(win, recent) / 3
    lastclub = lag(win, (gap == 1) * orient)
    buy = margin[first]
    score = np.c_[side, club, press, last, lastclub, lag(win, recent * orient) / 3]
    econ = np.c_[
        buy,
        buy**2,
        gear[first],
        lag(buy) / (rd + 3),
        lag(buy, recent) / 3,
        lag(buy, gap == 1),
        lag(buy, orient) / (rd + 3),
    ]
    score0 = np.c_[np.ones(len(rd)), rd / 20, rd > 12, score]
    raw = np.c_[score0, econ, lag(g["count"][first]) / (rd + 3)]
    return dict(
        first=first,
        inv=inv,
        early=early,
        at=inv[early],
        index=np.unique(code, return_index=True)[1],
        code=code,
        groups=groups,
        x=x,
        y=y,
        grams=stats,
        i=i,
        j=j,
        rd=rd,
        gap=gap,
        orient=orient,
        body=body,
        pressure=pressure,
        raw=raw,
        score=score0,
        econ=econ,
        actor=actors,
    )


def ridge(x, y, train, ridge=2):
    a = x[train]
    mat = a.T @ a + ridge * np.eye(x.shape[1])
    mat[0, 0] -= ridge
    return np.linalg.solve(mat, a.T @ y[train])


def fit(z, g, d, s):
    tr, te = z["flags"][s]
    n = len(d["rd"])
    result = {}
    first = d["first"]
    early = d["early"]
    inv = d["inv"]
    rd = d["rd"]
    x = d["x"]
    y = d["y"]
    q = load(f"shoalnet-{s}-team", g["r"][te.any(0)], "hit260")[0].astype(float).sum(1)
    ext = np.zeros(len(inv))
    pulse = g["step"][te.any(0)]
    ext[te.any(0)] = (q * (pulse[:, I] | pulse[:, J])) @ SIGN

    def scatter(a):
        b = np.zeros((n, a.shape[1]))
        np.add.at(b, d["at"], a)
        return b

    def past(u, w=1):
        return 0.8 * np.bincount(d["i"], u[d["j"]] * w, minlength=n) / (20 + rd)

    actual = scatter(y)
    frozen = past(actual[:, 0] - scatter(ext[early, None])[:, 0])
    # Held Shoal forecasts are never used for fitting.
    firstwin = g["y"][first]
    sideclock = np.c_[d["body"][first], d["pressure"][first]]
    full = np.c_[sideclock, d["raw"][:, 1:]]
    for tr0, te0 in zip(tr, te, strict=True):
        if not te0.any():
            continue
        train = tr0[first]
        test = te0[first]
        assert (train[inv] == tr0).all() and (test[inv] == te0).all()
        assert not np.intersect1d(d["groups"][train], d["groups"][test]).size
        pred = np.zeros_like(y)
        for j in range(-1, 4):
            leave = d["groups"] % 4 == j
            a = train & ~leave
            b = test if j == -1 else train & leave
            if not b.any():
                continue
            assert (a[d["index"]][d["code"]] == a).all()
            gram = d["grams"][a[d["index"]]].sum(0)
            p = x.shape[1]
            mat = gram[:, :p] + 2 * np.eye(p)
            mat[0, 0] -= 2
            beta = np.linalg.solve(mat, gram[:, p:])
            mask = b[d["at"]]
            pred[mask] = x[mask] @ beta
        residual = actual - scatter(pred)
        signal = past(residual[:, 0])

        def put(key, v, test=test):
            if key not in result:
                result[key] = np.full(n, np.nan)
            result[key][test] = v[test]

        put("frozen", frozen)
        put("ridge", signal)
        put("mass", past(residual[:, 4]))
        put("unfiltered", past(residual[:, 3]))
        put("rotated", past(residual[:, 1]))
        put("old", past(residual[:, 2]))
        put("club", past(residual[:, 0], d["orient"]))
        put("last", past(residual[:, 0], d["gap"] <= 3))
        put("prior", past(residual[:, 0], d["gap"] > 3))
        put("signed", past(actual[:, 0]))
        # Can previous scoreboard updates alone reproduce the apparent
        # lead-by-recency interaction? Learn an average signed residual
        # per earlier round from training outcomes, never from held series.
        previous = 2 * firstwin - 1
        trend = np.where(g["lead"][first] >= 0, 1.0, -1.0)
        time = np.where(d["gap"] <= 3, 1.0, -1.0)

        def interaction(u, trend=trend, time=time):
            return 0.5 * trend * past(u, time)

        shifts = interaction(actual[:, 0] - scatter(ext[early, None])[:, 0])
        for key, context in dict(
            result=np.c_[np.ones(n), previous],
            state=np.c_[d["raw"], previous, previous * d["econ"][:, 0], previous * (rd > 12)],
        ).items():
            proxy = context @ ridge(context, residual[:, 0], train, 0.2)
            modeled = interaction(proxy)
            put("score_only_" + key, frozen + modeled)
            put("score_net_" + key, frozen + shifts - modeled)
            put("score_no_" + key, frozen + shifts - modeled - past(proxy))
        for key, control in dict(score=d["score"], econ=np.c_[np.ones(n), d["econ"]], rich=d["raw"]).items():
            projection = control @ ridge(control, signal, train, 0.2)
            put(key, projection)
            put("clean_" + key, signal - projection)
            put("net_" + key, frozen - projection)
        for key, control in dict(base=d["body"][first], adjusted=sideclock, controlled=full).items():
            for suffix, train0 in [("", train), ("_12", train & (rd <= 12))]:
                obs = np.c_[control, 15 * signal]
                w = ridge(obs, firstwin, train0, 0.8)[-1] * 15
                put(key + suffix, signal * w)
                put(key + suffix + "_transfer", frozen * w)
                put(key + suffix + "_slope", np.full(n, w))
        for tag, coeffs in dict(
            hits=residual[:, 0], raw=actual[:, 0], wrong=residual[:, 1], uncued=residual[:, 3]
        ).items():
            score = g["lead"][first]
            recent = past(coeffs, (d["gap"] <= 3) * 2.0 - 1)
            v = past(coeffs)
            indicator = np.where(score >= 0, 1.0, -1.0)
            scalar = recent * indicator
            cov = np.c_[d["body"][first], d["raw"][:, 1:], indicator, 10 * v, 10 * recent]
            for sub, ll in dict(fitted=train, prefix=train & (rd <= 12)).items():
                w = 10 * ridge(np.c_[cov, 10 * scalar], firstwin, ll, 0.8)[-1]
                fac = np.clip(w, -1, 1)
                held = past(actual[:, 0] - scatter(ext[early, None])[:, 0], (d["gap"] <= 3) * 2.0 - 1) * indicator
                put(sub + "_" + tag, frozen + fac * held)
                put(sub + "_" + tag + "_direct", v + fac * scalar)
                put(sub + "_" + tag + "_slope", np.full(n, w))
        for k in ("score", "raw"):
            u = d[k]
            b = np.c_[sideclock, u[:, 1:]]
            probability = b @ ridge(b, firstwin, train, 0.8)
            prior = sideclock @ ridge(sideclock, firstwin, train, 0.8)
            put("direct_" + k, probability - prior)
    pick = te.any(0)
    return {k: v[inv][pick] for k, v in result.items()}


def score(r, s, policy, offset):
    n, wide, ref = load(f"juniperblend-{s}-{policy}", r, "narrow", "wide", "soft_center")
    flow = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK

    def clip(v):
        return v.clip(flow[:, 3], 1 - flow[:, 2])

    def add(v):
        b = clip(clip(n + v) + wide - n)
        soft = clip(n + 4 * n * (1 - n) * (b - n))
        return clip(soft + 0.04 * soft * (1 - soft))

    np.testing.assert_allclose(add(offset["frozen"]), ref, atol=1e-8)
    return dict(soft_center=ref, without=add(0.0), **{k: add(v) for k, v in offset.items() if not k.endswith("_slope")})


def repeat(z, s):
    use = z["flags"][s][1].any(0)
    g = source(z, s)
    idx = g["idx"]
    first = g["first"]
    n = len(first)

    def prior(v):
        return (g["past"] @ v) * 0.8 / (20 + g["rd"][first])

    y = g["hit"]["y"].sum(1)
    p = g["hit"]["p"].sum(1)
    cue = g["step"]
    busy = (cue[:, I] | cue[:, J]) & (g["clock"][:, None] <= 25)
    excess = (y - p) * busy * SIGN

    def aggregate(v):
        return collapse(g, v.sum(1))

    residual = aggregate(excess)
    frozen = prior(residual)
    i, j = np.where(g["past"])
    rr = g["rd"][first]
    xyz = z["x"][use][first, :, :3]
    ori = z["x"][use][first, :, 3]
    live = g["live"][first]
    gear = g["gear"][first]
    home = np.exp(-g["route"][first] / 850) * live
    masks = {}

    def roll(v):
        return 0.8 * np.bincount(i, v, minlength=n) / (20 + rr)

    place = xyz
    pair = np.linalg.norm(place[i, :, None] - place[j, None, :], axis=3)
    same_side = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    keep = live[i, :, None] & live[j, None, :] & same_side
    distance = np.where(keep, pair, np.inf)
    for scale in (300, 750):
        closest = np.exp(-distance.min(1) / scale)
        masks["any" + str(scale)] = closest
        masks["slot" + str(scale)] = np.exp(-np.diagonal(distance, axis1=1, axis2=2) / scale)
    masks["face"] = (1 + np.cos(np.deg2rad(ori[i] - ori[j]))) / 2
    masks["route"] = np.exp(-abs(home[i] - home[j]) / 0.2)
    masks["gear"] = np.exp(-abs(gear[i] - gear[j]) / 2000)
    masks["matching"] = masks["any750"] * masks["gear"]
    masks["group"] = masks["slot750"] * masks["face"]
    hit_actor = collapse(g, excess @ np.eye(10)[I])
    hit_target = collapse(g, excess @ np.eye(10)[J])
    out = {}
    for key, w in masks.items():
        u = np.roll(w.reshape(-1, 2, 5), 1, axis=2).reshape(-1, 10)
        for name, rating in dict(
            actor=(hit_actor[j] * w).sum(1),
            target=(hit_target[j] * w).sum(1),
            pair=((hit_target[j] + hit_actor[j]) * w).sum(1) / 2,
            swap=((hit_target[j] + hit_actor[j]) * u).sum(1) / 2,
            attack=residual[j] * w[:, :5].mean(1),
            defense=residual[j] * w[:, 5:].mean(1),
        ).items():
            val = roll(rating)
            out[key + "_" + name] = (2 * val)[idx]
            out[key + "_" + name + "_reverse"] = (2 * (frozen - val))[idx]
    # Marginalize earlier wins and losses within each completed demo prefix.
    lead = g["lead"][first]
    side = g["orient"][i, j]
    win = g["y"][first]
    prev = g["past"]
    for tag, key in dict(
        side=win[j],
        club=np.where(side > 0, win[j], 1 - win[j]),
        cheap=(g["starting"][j] > 0),
        comeback=(lead[j] < 0),
        recent=rr[i] - rr[j] <= 3,
    ).items():
        firstgroup = key > 0
        a = np.bincount(i, firstgroup.astype(float), minlength=n)
        b = rr - 1 - a
        va = roll(residual[j] * firstgroup)
        vb = frozen - va
        out[tag + "_equal"] = ((rr - 1) * (va / (1 + a) + vb / (1 + b)) / 2)[idx]
        out[tag + "_win"] = (2 * va)[idx]
        out[tag + "_loss"] = (2 * vb)[idx]
        out[tag + "_similar"] = np.where(lead >= 0, 2 * va, 2 * vb)[idx]
    for length in (1, 2, 3, 4, 5, 6, 9):
        a = roll(residual[j] * (rr[i] - rr[j] <= length))
        b = frozen - a
        for name, condition in dict(
            ahead=lead > 0,
            behind=lead < 0,
            draw=lead == 0,
            slim=lead >= -2,
            known=rr <= 12,
            recent=lead >= 0,
            side=prev @ (win - 0.5) >= 0,
            gear=g["starting"] >= 0,
            last=roll((win[j] - 0.5) * side * (rr[i] - rr[j] == 1)) > 0,
            flow=roll((win[j] - 0.5) * side * (rr[i] - rr[j] <= 3)) >= 0,
            wrong=lead < 0,
            score=np.clip(0.5 + lead / 8, 0, 1),
            balance=(lead == 0) * 0.5 + (lead > 0),
        ).items():
            v = 2 * (condition * a + (1 - condition) * b)
            out[f"shift_{name}{length}"] = v[idx]
    # Interactions with recent contact evidence, controlling for score and match phase.
    older = rr[i] - rr[j] > 3
    modulation = np.where(lead >= 0, 1.0, -1.0) * roll(residual[j] * np.where(older, -1.0, 1.0))
    recent = frozen + 0.5 * modulation
    assert np.allclose(recent[idx], 0.5 * (out["recent_similar"] + frozen[idx]))
    for name, w in dict(
        active=~g["critical"][first],
        early=rr <= 12,
        late=rr > 12,
        short=rr <= 18,
        scale=np.clip((rr - 1) / 5.0, 0, 1),
        level=abs(lead) <= 2,
        spread=abs(lead) > 2,
        matching=abs(g["starting"]) <= 0.2,
        same=rr <= 14,
    ).items():
        out["active_" + name] = (frozen + 0.5 * modulation * w)[idx]
    for name, w in dict(
        stale=(rr[i] - rr[j]) > 1,
        hold=(rr[j] <= 12),
        same=side > 0,
        momentum=side,
        decay=2 * 2 ** (-(rr[i] - rr[j] - 1) / 3) - 1,
    ).items():
        rate = roll(residual[j] * np.where(older, -1.0, 1.0) * w)
        out["lag_" + name] = (frozen + 0.5 * np.where(lead >= 0, 1.0, -1.0) * rate)[idx]
    for key, selector in dict(group=excess, high=y * busy * SIGN, expected=p * busy * SIGN).items():
        x = aggregate(selector)
        dy = np.where(lead >= 0, 1.0, -1.0) * roll(x[j] * np.where(older, -1.0, 1.0))
        out[key + "_new"] = (frozen + 0.5 * dy)[idx]
        t = prior(np.maximum(x, 0))
        c = prior(np.minimum(x, 0))
        out[key + "_t"] = t[idx]
        out[key + "_ct"] = c[idx]
        out[key + "_sign"] = prior(np.sign(x))[idx]
    altered = np.where(lead[i] >= 0, 1.0, -1.0) * np.where(older, -1.0, 1.0)
    for name, rating in (
        ("face", masks["face"]),
        ("gap", masks["slot300"]),
        ("role", masks["any750"]),
        ("load", masks["gear"]),
    ):
        event = ((hit_target[j] + hit_actor[j]) * rating).sum(1) / 2
        for key, v in dict(trusted=event, shift=residual[j] - event).items():
            out[f"{name}_{key}"] = (frozen + roll(v * altered))[idx]
            out[f"{name}_{key}_blend"] = (recent + roll(2 * v - residual[j]) * 0.5)[idx]
    # Reassign the potential step flag or remove its restriction on
    # exposure. Hold Juniper's historical pulse fixed for delta variants.
    for label, flags in dict(
        swapped=cue[np.arange(len(idx))[:, None], g["peer"]], stale=g["stale"], every=np.ones_like(cue), quiet=~cue
    ).items():
        mask = (flags[:, I] | flags[:, J]) if label != "quiet" else (flags[:, I] & flags[:, J])
        weight = (g["clock"][:, None] <= 25) * mask
        b = (y - p) * SIGN * weight
        endpoints = collapse(g, b @ (np.eye(10)[I] + np.eye(10)[J])) / 2
        change = 0.5 * (1.0 + altered) * endpoints[j].sum(1) - (masks["slot300"] * endpoints[j]).sum(1)
        correction = roll(change)
        out["delta_" + label] = (frozen + correction)[idx]
        out["whole_" + label] = (prior(aggregate(b)) + correction)[idx]
        if label == "every":
            proxy = endpoints[j].sum(1)
            out["every_score"] = (frozen + roll(0.5 * altered * proxy))[idx]
            out["every_gap"] = (frozen + correction - roll(0.5 * altered * proxy))[idx]
            out["every_boost"] = (frozen + roll(0.5 * (1 + altered) * proxy))[idx]
            out["every_swap"] = (
                frozen
                + correction
                + roll(
                    (
                        (masks["slot300"] - np.roll(masks["slot300"].reshape(-1, 2, 5), 1, axis=2).reshape(-1, 10))
                        * endpoints[j]
                    ).sum(1)
                )
            )[idx]
    # Explicit independent chronological reconstruction of pulse weights.
    # Never compare slot positions at a frame later than the current clock.
    restored = np.zeros(n)
    for demo in np.unique(g["code"]):
        records = []
        balance = 0
        rev = None
        order = np.flatnonzero(g["code"] == demo)
        for k in order[np.argsort(rr[order])]:
            assert len(records) == rr[k] - 1
            if rev is not None:
                balance *= g["orient"][k, rev]
            assert balance == lead[k]
            total = 0.0
            for a in records:
                earlier = (k != a) and (rr[k] > rr[a])
                assert earlier
                sim = np.exp(-np.linalg.norm(xyz[k] - xyz[a], axis=1) / 300) * live[k] * live[a]
                mult = 1.5 + 0.5 * (1 if balance >= 0 else -1) * (1 if rr[k] - rr[a] <= 3 else -1)
                total += mult * residual[a] - 0.5 * (sim @ (hit_actor[a] + hit_target[a]))
            restored[k] = total * 0.8 / (20 + rr[k])
            records.append(k)
            balance += 2 * win[k] - 1
            rev = k
    np.testing.assert_allclose(restored[idx], out["gap_shift_blend"], atol=1e-8)
    adjust = np.where(rr > 12, -1.0, 1.0)
    weight = np.clip(1 - abs(g["starting"]), 0, 1)
    totals = prev @ np.abs(residual)
    for name, r in dict(
        gate=weight,
        value=1 - weight,
        score=lead / 12,
        reverse=adjust,
        late=(rr > 12).astype(float),
        safety=g["critical"][first].astype(float),
        draw=(abs(lead) < 3).astype(float),
        hard=np.sign(lead),
        fresh=np.exp(-totals / 3),
        wins=prev @ (win - 0.5) / (1 + rr),
    ).items():
        out[name + "_high"] = (frozen * (1 + 0.5 * r))[idx]
        out[name + "_low"] = (frozen * (1 - 0.5 * r))[idx]
    assert np.allclose(frozen[idx], out["group_t"] + out["group_ct"])
    return out


def compare_all(g, s, policy, b, rows):
    f = g["frame"]
    y = g["y"]
    loss = {k: dict(win=(p - y) ** 2) for k, p in b.items()}
    tests = list(sample(g).items())
    if s == "strict" and policy == "clock":
        for name in sorted(f["map"].unique()):
            tests.append(("omit_" + name, f["map"].to_numpy() != name))
    for scope, mask in tests:
        if f.series[mask].nunique() < 2:
            continue
        if s != "strict" and scope not in ("all", "r1_12", "r13_24"):
            continue
        if policy == "review" and scope not in ("all", "r1_12", "r13_24", "r1_14", "other_map"):
            continue
        cuts = [
            ("soft_center", "delta_every"),
            ("soft_center", "gap_shift_blend"),
            ("soft_recent", "gap_shift_blend"),
            ("without", "soft_center"),
            ("score", "soft_center"),
            ("soft_center", "recent_similar"),
            ("soft_center", "soft_recent"),
            ("soft_center", "face_pair"),
        ]
        if scope == "all":
            cuts += [
                (k, "gap_shift_blend")
                for k in (
                    "gap_swap_blend",
                    "gap_team_blend",
                    "gap_any_blend",
                    "gap750",
                    "gap_free",
                    "face_trusted_blend",
                )
            ]
            cuts += [
                (k, "delta_every")
                for k in (
                    "every_score",
                    "every_gap",
                    "every_boost",
                    "every_swap",
                    "delta_swapped",
                    "delta_stale",
                    "soft_recent",
                )
            ]
            cuts += [
                (p + q, "gap_shift_blend") for p in ("delta_", "whole_") for q in ("every", "swapped", "stale", "quiet")
            ]
            cuts += [
                (k, "gap_shift_blend")
                for k in (
                    "gap_no_lead",
                    "gap_no_result",
                    "gap_no_state",
                    "gap_all_links_plus_shift",
                    "gap_opposite",
                    "gap_no_scale",
                )
            ]
            selected = [
                "score_only_result",
                "score_only_state",
                "score_net_result",
                "score_net_state",
                "score_no_result",
                "score_no_state",
                "gap_no_lead",
                "gap_no_result",
                "gap_no_state",
                "gap_all_links_plus_shift",
                "gap_opposite",
                "gap_no_scale",
                "fitted_hits",
                "fitted_hits_direct",
                "fitted_wrong",
                "fitted_uncued",
                "fitted_raw",
                "prefix_hits",
                "prefix_wrong",
                "prefix_raw",
                "prefix_uncued",
                "face_trusted_blend",
                "gap_shift",
                "gap_swap_blend",
                "gap_team_blend",
                "gap_any_blend",
                "gap750",
                "gap_free",
                "active_active",
                "frozen",
                "ridge",
                "mass",
                "unfiltered",
                "signed",
                "rotated",
                "old",
                "club",
                "controlled",
                "base",
                "base_12",
                "controlled_12",
                "direct_score",
                "direct_raw",
                "net_score",
                "net_rich",
                "base_transfer",
                "controlled_transfer",
                "controlled_12_transfer",
                "shift_flow4",
                "shift_recent2",
                "shift_recent4",
                "shift_recent5",
                "shift_balance3",
                "shift_ahead3",
                "shift_score3",
                "shift_wrong3",
                "face_swap",
                "slot300_pair_reverse",
                "slot300_swap_reverse",
                "side_equal",
                "club_equal",
                "clean_score",
                "score",
                "rich",
                "prior",
                "last",
            ]
            cuts += [("soft_center", k) for k in selected]
            cuts += [
                ("without", k)
                for k in (
                    "ridge",
                    "score",
                    "rich",
                    "net_score",
                    "net_rich",
                    "signed",
                    "direct_raw",
                    "controlled",
                    "clean_score",
                )
            ]
        cuts = list(dict.fromkeys(cuts))
        temp = []
        compare(temp, s, policy, scope, f, loss, cuts, mask)
        w = weights(f[mask]) if policy == "review" else np.full(mask.sum(), 1 / mask.sum())
        cal = {k: calibrate(y[mask], b[k][mask], w) for k in set(t for pair in cuts for t in pair)}
        demo = g["code"][g["idx"][mask]]
        group = pd.factorize(f.series[mask])[0]

        def audit(delta, idx, w=w):
            v = np.bincount(idx, w * delta)
            count = np.bincount(idx, w)
            best = np.argsort(-v)

            def remove(n):
                remaining = best[n:]
                if count[remaining].sum() <= 1e-10:
                    return np.nan
                return v[remaining].sum() / count[remaining].sum()

            return (v > 0).sum(), remove(1), remove(3), remove(5), v.max()

        for a in temp:
            m = a["model"]
            ref = a["ref"]
            q = loss[ref]["win"][mask] - loss[m]["win"][mask]
            d = cal[m]
            c = cal[ref]
            up, drop1, drop3, drop5, peak = audit(q, demo)
            sg = audit(q, group)
            rows.append(
                dict(
                    split=s,
                    policy=policy,
                    scope=scope,
                    n=mask.sum(),
                    series=a["series_n"],
                    demos=len(np.unique(demo)),
                    ref=ref,
                    model=m,
                    base=a["base"],
                    score=a["score"],
                    gain=a["gain"],
                    low=a["series_low"],
                    high=a["series_high"],
                    up=a["series_up"],
                    demo_up=up,
                    remove1=drop1,
                    remove3=drop3,
                    remove5=drop5,
                    remove3_series=sg[2],
                    top_contribution=peak,
                    ref_bias=c["bias"],
                    bias=d["bias"],
                    ref_ece=c["ece10"],
                    ece=d["ece10"],
                )
            )


def main():
    z = read()
    z["ids"] = roster()[z["r"]]
    g = source(z, "strict")
    data = design(g)
    rows = []
    for s in z["flags"]:
        pred = fit(z, g, data, s)
        pred.update(repeat(z, s))
        pred["soft_recent"] = 0.5 * (pred["recent_similar"] + pred["frozen"])
        for label, match in dict(
            gap_swap_blend=pred["slot300_swap"],
            gap_team_blend=0.5 * (pred["slot300_attack"] + pred["slot300_defense"]),
            gap_any_blend=pred["any300_pair"],
            gap750=pred["slot750_pair"],
            gap_free=0.0,
        ).items():
            pred[label] = pred["soft_recent"] + 0.5 * (pred["frozen"] - match)
        shift = pred["gap_shift_blend"] - pred["soft_recent"]
        pred["gap_no_lead"] = pred["frozen"] + shift
        pred["gap_no_result"] = pred["score_net_result"] + shift
        pred["gap_no_state"] = pred["score_net_state"] + shift
        pred["gap_all_links_plus_shift"] = pred["fitted_uncued_direct"] + shift
        pred["gap_opposite"] = pred["soft_recent"] - shift
        pred["gap_no_scale"] = pred["soft_recent"] - 0.5 * pred["slot300_pair"]
        f = source(z, s)
        for policy in ("clock", "review"):
            b = score(f["r"], s, policy, pred)
            np.savez(OUT / f"maplestart-{s}-{policy}-local.npz", r=f["r"], **b)
            compare_all(f, s, policy, b, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "maplestart.csv", index=False, float_format="%.9f")
    print(
        table[
            (table.scope == "all") & (table.policy == "clock") & table.model.isin(["delta_every", "gap_shift_blend"])
        ][["split", "ref", "model", "gain", "low", "high", "remove3", "remove5"]]
    )


if __name__ == "__main__":
    main()
