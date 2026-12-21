"""Potential partner response at the next incoming gun hit. Development only.

Undirected nearest teammate pairs at ordinary preplant snapshots.
Shared friendly telemetry and approximate, unmatched step-message occupancy
are replay proxies for available information. Neither listening nor intent
is observed. Activity in the first 63 ticks counts against the warning.
Conditional analyses use only qualifying later hits and must not be read
as prospective precision. A short remaining round can prevent any reply.
Distance slices are exploratory and were added after seeing initial results.
"""

import numpy as np
import pandas as pd
from bayview16 import fit
from defuseaudit16 import round_limits
from groveview16 import clock
from history16 import OUT, development
from jettyview16 import pairs
from rotateroute16 import bootstrap


def inputs(d, h):
    r, a, b, _, loc, z = pairs(d, h)
    key = r * 100 + np.minimum(a, b) * 10 + np.maximum(a, b)
    ids, count = np.unique(key, return_counts=True)
    r, i, j = ids // 100, ids // 10 % 10, ids % 10
    assert np.all((i < j) & (i // 5 == j // 5) & (count <= 2))
    mutual = count == 2
    row = np.arange(len(r))
    slots = (i // 5)[:, None] * 5 + np.arange(5)
    idx = loc[r[:, None], slots]
    live = idx >= 0
    others = live & (slots != i[:, None]) & (slots != j[:, None])
    me = loc[r, i]
    mate = loc[r, j]
    q = z["quiet"][me] & z["quiet"][mate]
    state = h[r, -1, i]
    peer = h[r, -1, j]
    gap = np.linalg.norm(state[:, :3] - peer[:, :3], axis=1)
    close = np.exp(-gap / 400)
    gear = np.load(OUT / "readystate-local.npy", mmap_mode="r")
    opponent = (h[r, -1, :, 5] > 0).sum(1) - live.sum(1)
    sec = d.seconds.to_numpy()[r] / 100
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        np.testing.assert_array_equal(f["j"], z["i"])
        bins = f["bits"].sum(2) / 4

    def project(delta):
        return np.linalg.norm(delta, axis=-1)

    with np.load(OUT / "mapopen-local.npz") as f:
        lookup = np.full((len(d), 10), -1)
        lookup[f["r"], f["j"]] = np.arange(len(f["r"]))
        assert np.all(lookup[r, i] >= 0) and np.all(lookup[r, j] >= 0)
        ray = f["x"]

    def role(s, k):
        player = h[r, -1, s]
        item = gear[r, -1, s]
        probes = ray[lookup[r, s]]
        return np.c_[
            player[:, 5:8] / [100, 100, 5000],
            player[:, 11],
            abs(player[:, 4]) / 45,
            item[:, 1].clip(0, 30) / 30,
            item[:, 2],
            item[:, 0] < 4,
            item[:, 0] == 2,
            z["armed"][k],
            z["quiet"][k],
            z["shot"][k],
            z["older"][k],
            z["loud"][k],
            z["earlier"][k],
            z["turn"][k] / 90,
            z["brake"][k],
            probes[:, 1:4] / [32, 32, 12],
            probes[:, 5] / 32,
        ]

    def combine(a, b):
        return np.c_[np.minimum(a, b), np.maximum(a, b)]

    roleinfo = combine(role(i, me), role(j, mate))
    team = np.c_[
        np.ones(len(r)),
        i < 5,
        sec,
        sec**2,
        sec < 0.2,
        sec > 0.8,
        live.sum(1),
        opponent,
        opponent == 1,
        mutual,
        gap / 1000,
        close,
        gap < 250,
        gap > 500,
        (others * z["shot"][idx]).sum(1),
        (others * z["quiet"][idx]).sum(1),
        (others * z["armed"][idx]).sum(1),
    ]

    # Carry recent motion through current positions. Compare genuine
    # synchrony with the previous second and switched same-side slots.
    def moving(a, b, age):
        now = h[r, -1 - age, a]
        other = h[r, -1 - age, b]
        delta = now[:, :2] - other[:, :2]
        first = now[:, :2] - h[r, -3 - age, a, :2]
        second = other[:, :2] - h[r, -3 - age, b, :2]
        ga = np.deg2rad(now[:, 3])
        gb = np.deg2rad(other[:, 3])
        own = np.c_[np.cos(ga), np.sin(ga)]
        ally = np.c_[np.cos(gb), np.sin(gb)]
        cos = np.cos(ga - gb)
        opening = (project(delta) - project(delta - first + second)) / 500
        forward = np.exp(-project(delta + first - second) / 400)
        aim = np.exp(-project(delta + 650 * (own - ally)) / 500)
        return np.c_[
            combine(project(first) / 250, project(second) / 250),
            opening,
            abs(opening),
            cos,
            close * cos,
            (first * second).sum(1) / 62500,
            forward,
            aim,
            aim * cos,
            close * opening,
            close * forward,
            combine((own * first).sum(1) / 250, (ally * second).sum(1) / 250),
        ]

    def rotate(v):
        order = (v[:, None] % 5 + np.arange(1, 6)) % 5
        return slots[row, order[row, live[row[:, None], order].argmax(1)]]

    si, sj = rotate(i), rotate(j)

    def sound(a, b, k):
        left = bins[a, k : k + 2]
        right = bins[b, k : k + 2]
        return np.c_[
            combine(left, right),
            left * right,
            (left > 0) & (right > 0),
            close[:, None] * (left + right),
            left[:, 0] * right[:, 1] + left[:, 1] * right[:, 0],
            q[:, None] * (left + right),
        ]

    blocks = dict(
        base=np.c_[team, roleinfo],
        motion=moving(i, j, 0),
        stale=moving(i, j, 2),
        swap=moving(si, sj, 0),
        team=(bins[idx] * live[:, :, None]).sum(1),
        sound=sound(me, mate, 0),
        lag=sound(me, mate, 2),
        wrong=sound(loc[r, si], loc[r, sj], 0),
    )
    start = 0
    ids = {}
    for name, v in blocks.items():
        ids[name] = np.arange(start, start + v.shape[1])
        start += v.shape[1]

    def plan(*names):
        return np.concatenate([ids["base"], *[ids[k] for k in names]])

    forms = dict(base=plan(), team=plan("motion", "team"))
    for k in ["motion", "stale", "swap"]:
        forms[k] = plan(k)
    for k in ["sound", "lag", "wrong"]:
        forms[k] = plan("motion", "team", k)
    t = dict(
        r=r,
        i=i,
        j=j,
        gap=gap,
        mutual=mutual,
        both_quiet=q,
        ibins=(4 * bins[me, 0]).astype(int),
        jbins=(4 * bins[mate, 0]).astype(int),
        iready=z["armed"][me],
        jready=z["armed"][mate],
        seq=seq,
        team_size=live.sum(1),
        opp=opponent,
        iquiet=z["quiet"][me],
        jquiet=z["quiet"][mate],
        old_i=(4 * bins[me, 1]).astype(int),
        old_j=(4 * bins[mate, 1]).astype(int),
    )
    x = np.column_stack(list(blocks.values()))
    assert np.isfinite(x).all()

    # Pair orientation is arbitrary. Use only signed contrasts for the
    # conditional assignment task, no slot or demo indicator.
    def stance(slot, k):
        other = np.where(slot == i, j, i)
        body = h[r, -1, slot]
        old = h[r, -3, slot]
        move = body[:, :2] - old[:, :2]
        delta = body[:, :2] - h[r, -1, other, :2]
        heading = np.deg2rad(body[:, 3])
        unit = np.c_[np.cos(heading), np.sin(heading)]
        advance = (unit * move).sum(1) / 250
        velocity = project(move) / 250
        outward = (unit * delta).sum(1) / project(delta).clip(min=1)
        facing = (move * delta).sum(1) / project(delta).clip(min=1) / 250
        # Look for being in front of other friendly players.
        position = h[r[:, None], -1, slots]
        prior = h[r[:, None], -3, slots]
        offset = body[:, None, :2] - position[:, :, :2]
        near = project(offset)
        normal = offset / near.clip(min=1)[:, :, None]
        angle = np.deg2rad(position[:, :, 3])
        gaze = np.stack((np.cos(angle), np.sin(angle)), 2)
        other_move = position[:, :, :2] - prior[:, :, :2]
        valid = live & (slots != slot[:, None])
        weight = np.exp(-near / 700) * valid

        def orient(v):
            return (weight * (normal * v).sum(2)).sum(1)

        return np.c_[
            role(slot, k),
            advance,
            velocity,
            outward,
            facing,
            velocity * close,
            outward * close,
            weight.sum(1),
            weight.max(1),
            orient(gaze),
            orient(unit[:, None]),
            orient(other_move) / 250,
            orient(move[:, None]) / 250,
        ]

    def cues(k, age):
        a, b = bins[k, age : age + 2].T
        return np.c_[a, b, a > 0, b > 0, a * b, close * a, close * b, a * z["quiet"][k]]

    extra = [
        stance(i, me) - stance(j, mate),
        cues(me, 0) - cues(mate, 0),
        cues(me, 2) - cues(mate, 2),
        cues(loc[r, si], 0) - cues(loc[r, sj], 0),
    ]
    return t, x, forms, extra


def labels(d, t):
    r, i, j = t["r"], t["i"], t["j"]
    g = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rep = np.full(g.max() + 1, len(d))
    np.minimum.at(rep, g, np.arange(len(d)))
    base = rep[g[r]]
    tick = clock(d)[r]
    log = np.load(OUT / "popfire-local.npz")["events"]
    rid, at, a, b, gun, kind, hp = log.T
    opp = (a >= 0) & (b >= 0) & (a // 5 != b // 5)
    hurt = (kind == 0) & (hp > 0) & opp
    hit = hurt & (gun == 1)
    fire = (kind == 2) & (gun == 1) & (a >= 0)
    dead = (kind == 1) & (b >= 0)
    stamp = 10**8

    def code(slot):
        return (rid * 10 + slot) * stamp + at

    def offset(times, slot):
        q = (base * 10 + slot) * stamp + tick
        delay = np.r_[times, np.iinfo(np.int64).max][np.searchsorted(times, q, side="right")] - q
        return np.where(delay <= 512, delay, 999)

    incoming = np.sort(code(b)[hit])
    activity = np.sort(np.r_[code(b)[hurt], code(a)[hurt], code(a)[fire], code(b)[dead], code(a)[dead & opp]])
    ilag, jlag = offset(incoming, i), offset(incoming, j)
    earliest = np.minimum(offset(activity, i), offset(activity, j))
    impact = np.minimum(ilag, jlag)
    victim = np.where(ilag == jlag, -1, np.where(ilag < jlag, i, j))
    partner = np.where(victim >= 0, np.where(victim == i, j, i), -1)
    src = np.full(len(i), -1)
    reply = np.full(len(i), 999)
    answer = reply.copy()
    aid = reply.copy()
    died = reply.copy()
    responder = src.copy()
    killed = reply.copy()
    trade = reply.copy()
    prior = np.zeros(len(i), bool)
    same = prior.copy()
    shooter_dead = reply.copy()
    self_defense = reply.copy()
    for key, idx in pd.Series(base).groupby(base).indices.items():
        lo, hi = np.searchsorted(rid, [key, key + 1])
        z = log[lo:hi]
        for k in idx[victim[idx] >= 0]:
            anchor = tick[k] + impact[k]
            start, stop = np.searchsorted(z[:, 1], [anchor - 63, anchor + 129])
            _, when, p, q, armed, typ, damage = z[start:stop].T
            delay = when - anchor
            v, m = victim[k], partner[k]
            hp = (typ == 0) & (damage > 0) & (armed == 1) & (p >= 0) & (q >= 0) & (p // 5 != q // 5)
            enemy = np.unique(p[hp & (q == v) & (delay == 0)])
            assert len(enemy) > 0
            if len(enemy) != 1:
                continue
            s = src[k] = enemy[0]
            shot = (p == m) & (typ == 2) & (armed == 1)
            prior[k] = np.any(shot & (delay <= 0))
            reply[k] = delay[shot & (delay > 0)].min(initial=999)
            help_hit = hp & (p != v) & (q == s)
            same[k] = np.any(help_hit & (delay <= 0))
            aid[k] = delay[help_hit & (delay > 0)].min(initial=999)
            if aid[k] < 999:
                players = np.unique(p[help_hit & (delay == aid[k])])
                responder[k] = players[0] if len(players) == 1 else -2
            answer[k] = delay[help_hit & (p == m) & (delay > 0)].min(initial=999)
            loss = (typ == 1) & (delay >= 0)
            died[k] = delay[loss & (q == v)].min(initial=999)
            shooter_dead[k] = delay[loss & (q == s)].min(initial=999)
            self_defense[k] = delay[hp & (p == v) & (q == s) & (delay >= 0)].min(initial=999)
            killed[k] = delay[loss & (q == v) & (p == s)].min(initial=999)
            trade[k] = delay[loss & (q == s) & (p == m) & (delay > killed[k])].min(initial=999)
    # Death at any time from pause to impact, including more than one
    # second earlier, precludes a partner response.
    fall = np.sort(code(b)[dead])
    query = (base * 10 + partner) * stamp + tick
    until = np.r_[fall, np.iinfo(np.int64).max][np.searchsorted(fall, query, side="right")] - query
    mate_dead = np.where((src >= 0) & (until <= impact + 128), until - impact, 999)
    valid = (src >= 0) & (earliest >= 64)
    full = valid & (impact + 128 <= round_limits(d)[r])
    down = valid & (died <= 128)
    alone = valid & (answer == 999)
    shot = valid & (reply <= 128) & ~prior
    y = dict(
        hurt=valid,
        alone=alone,
        back=valid & ~alone,
        joined=valid & (reply <= 128),
        down=down,
        orphan=down & (aid == 999),
        traded=valid & (trade < 999),
        nobody=valid & (aid == 999),
        saved=valid & ~down & (answer < 999),
        early=earliest < 64,
        fresh=shot,
        shot=valid & (reply <= 128) & ~prior & (reply > 8),
        shot_only=shot & alone,
        isolated=down & (aid == 999) & ~same & (shooter_dead > 128),
        common=valid & (answer <= 64),
        fullrisk=alone & full,
    )
    assert (aid <= answer).all()
    u = dict(
        earliest=earliest,
        impact=impact,
        victim=victim,
        partner=partner,
        src=src,
        answer=answer,
        aid=aid,
        mate_dead=mate_dead,
        self_defense=self_defense,
        responder=responder,
        died=died,
        reply=reply,
        prior=prior,
        same=same,
        killed=killed,
        trade=trade,
        full=full,
        shooter_dead=shooter_dead,
    )
    return y, u


def stage(d, t, x, spec, y, direct):
    from exactbridge16 import partners

    r = t["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(demo, return_index=True, return_inverse=True)
    chunks = [np.flatnonzero(g == k) for k in range(len(ix))]
    folds = list(partners(d, r[ix], 0, "both", True))

    def conditional(mask, keys):
        labels = np.column_stack([y[k] for k in keys]).astype(float)
        blocks = [k[mask[k]] for k in chunks]
        gram = np.stack([x[k].T @ x[k] for k in blocks])
        rhs = np.stack([x[k].T @ labels[k] for k in blocks])
        scores = {name: np.full(labels.shape, np.nan) for name in spec}
        for train, test in folds:
            take = np.concatenate([chunks[i] for i in np.flatnonzero(test)])
            mat = gram[train].sum(0)
            totals = rhs[train].sum(0)
            for name, cols in spec.items():
                reg = np.eye(len(cols)) * 20
                reg[0, 0] = 0
                coeff = np.linalg.solve(mat[np.ix_(cols, cols)] + reg, totals[cols])
                scores[name][take] = (x[np.ix_(take, cols)] @ coeff).clip(0, 1)
        assert all(np.isfinite(v).all() for v in scores.values())
        return {k: dict(zip(keys, v.T, strict=True)) for k, v in scores.items()}

    lead = conditional(~y["early"], ["hurt"])
    given = conditional(
        y["hurt"],
        ["back", "joined", "down", "orphan", "traded", "nobody", "fresh", "common", "isolated", "shot", "shot_only"],
    )
    fact = {}
    for name in spec:
        hurt = (1 - direct[name]["early"]) * lead[name]["hurt"]
        fact[name] = {k: v * hurt for k, v in given[name].items()}
        fact[name]["hurt"] = hurt
        fact[name]["alone"] = hurt - fact[name]["back"]
    return given, fact


def take(t, mask, score):
    k = np.flatnonzero(mask)
    order = k[np.lexsort((t["j"][k], t["i"][k], -score[k], t["r"][k]))]
    return order[np.unique(t["seq"][order], return_index=True)[1]]


def evaluate(d, t, y, u, direct, given, fact, rows):
    r = t["r"]
    seq = t["seq"]
    quiet = t["both_quiet"]
    cuts = dict(hurt=0.35, alone=0.30, nobody=0.30, joined=0.15, back=0.05, orphan=0.20, down=0.25, isolated=0.18)

    def assess(scope, mask, scores, pairs):
        ci = bootstrap(d, r[mask])
        for key in cuts:
            for a, b in pairs:
                if key not in scores[a] or key not in scores[b]:
                    continue
                label = y[key][mask]
                v = scores[a][key][mask]
                w = scores[b][key][mask]
                err = (v - label) ** 2
                base = (w - label) ** 2
                rows.append(
                    dict(
                        scope=scope,
                        target=key,
                        model=a,
                        ref=b,
                        n=len(label),
                        observed=label.sum(),
                        rate=label.mean(),
                        estimate=v.mean(),
                        brier=err.mean(),
                        baseline=base.mean(),
                        **ci(base - err),
                    )
                )

    controls = [
        ("motion", "base"),
        ("motion", "stale"),
        ("motion", "swap"),
        ("team", "motion"),
        ("sound", "team"),
        ("sound", "wrong"),
        ("sound", "lag"),
    ]
    for name, mask in dict(
        all=r >= 0, quiet=quiet, near=quiet & (t["gap"] <= 900), far=quiet & (t["gap"] > 900)
    ).items():
        assess(name, mask, direct, controls)
        assess("factor_" + name, mask, dict(fact, raw=direct["sound"]), controls + [("sound", "raw")])
    for name, mask in dict(
        given=y["hurt"],
        complete=quiet & u["full"],
        opportunity=quiet & u["full"] & ~u["same"] & (u["shooter_dead"] > 0) & (u["mate_dead"] > 0),
    ).items():
        assess(name, mask, given, controls)
    for name, mask in dict(
        quiet=quiet, all=r >= 0, near=quiet & (t["gap"] <= 900), far=quiet & (t["gap"] > 900)
    ).items():
        for key, cut in cuts.items():
            for model, source in [("direct", direct), ("factor", fact)]:
                score = source["sound"][key]
                a = take(t, mask & (score >= cut), score)
                if not len(a):
                    continue
                win = a[y[key][a]]
                ci = bootstrap(d, r[a])
                gap = ci(y[key][a] - score[a])
                rows.append(
                    dict(
                        scope="first_" + name,
                        target=key,
                        model=model,
                        cut=cut,
                        rounds=len(np.unique(seq[mask])),
                        possible=len(np.unique(seq[mask & y[key]])),
                        n=len(a),
                        observed=len(win),
                        false=len(a) - len(win),
                        rate=y[key][a].mean(),
                        estimate=score[a].mean(),
                        brier=np.mean((y[key][a] - score[a]) ** 2),
                        series=gap["series"],
                        cal_low=gap["low"],
                        cal_high=gap["high"],
                        lead=np.median(u["earliest"][win]) / 64 if len(win) else np.nan,
                        delay=np.median(u["impact"][win]) / 64 if len(win) else np.nan,
                        full=u["full"][win].sum(),
                        prior=u["same"][win].sum(),
                        never=(u["earliest"][a] == 999).sum(),
                        **{k: v[a].sum() for k, v in y.items()},
                    )
                )


def audit(d, t, y, u, direct, given, fact, rows, deltas):
    from exactbridge16 import partners

    # Centered conditional ridge. Reversing a pair reverses the sign
    # exactly. Raw labels are used only on training hits.
    r = t["r"]
    event = t["seq"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(demo, return_index=True, return_inverse=True)
    x = np.column_stack(deltas)
    cuts = np.cumsum([0] + [z.shape[1] for z in deltas])
    forms = {"base": np.arange(cuts[1])}
    for k, name in enumerate(["actual", "old", "wrong"], 1):
        forms[name] = np.r_[forms["base"], cuts[k] : cuts[k + 1]]
    select = y["hurt"]
    truth = u["victim"] == t["i"]
    blocks = [np.flatnonzero((g == k) & select) for k in range(len(ix))]
    gram = np.stack([x[b].T @ x[b] for b in blocks])
    rhs = np.stack([x[b].T @ (truth[b].astype(float) - 0.5) for b in blocks])
    p = {key: np.full(len(r), np.nan) for key in forms}
    for train, test in partners(d, r[ix], 0, "both", True):
        mask = test[g]
        mat = gram[train].sum(0)
        goal = rhs[train].sum(0)
        for key, cols in forms.items():
            coeff = np.linalg.solve(mat[np.ix_(cols, cols)] + 20 * np.eye(len(cols)), goal[cols])
            p[key][mask] = (0.5 + x[mask][:, cols] @ coeff).clip(0, 1)
    assert all(np.isfinite(z).all() for z in p.values())
    quiet = t["both_quiet"]
    diff = (t["ibins"] > 0) ^ (t["jbins"] > 0)
    p["pulse"] = np.where(t["ibins"] == t["jbins"], 0.5, (t["ibins"] > t["jbins"]).astype(float))
    nearby = t["gap"] <= 900
    masks = dict(
        all=select,
        quiet=select & quiet,
        one=select & quiet & diff,
        close=select & quiet & nearby,
        far_one=select & quiet & ~nearby & diff,
        close_one=select & quiet & nearby & diff,
        mutual=select & quiet & t["mutual"],
        mutual_one=select & quiet & t["mutual"] & diff,
        close_mutual=select & quiet & t["mutual"] & nearby & diff,
    )
    # Diagnostic first eligible event per round, with one listener.
    first_hit = take(t, masks["one"], np.zeros(len(r)))
    masks["first_event"] = np.zeros(len(r), bool)
    masks["first_event"][first_hit] = True

    def point(prob):
        return np.where(prob == 0.5, 0.5, ((prob > 0.5) == truth).astype(float))

    for name, mask in masks.items():
        ci = bootstrap(d, r[mask])
        for model, ref in [
            ("actual", "base"),
            ("actual", "old"),
            ("actual", "wrong"),
            ("actual", "pulse"),
            ("pulse", "base"),
        ]:
            a = point(p[model])[mask]
            b = point(p[ref])[mask]
            rows.append(
                dict(
                    scope="ranking_" + name,
                    target="victim",
                    model=model,
                    ref=ref,
                    n=len(a),
                    rate=a.mean(),
                    baseline=b.mean(),
                    observed=a.sum(),
                    rounds=len(np.unique(event[mask])),
                    **ci(a - b),
                )
            )
            if model == "actual" and ref != "pulse":
                a = (p[model][mask] - truth[mask]) ** 2
                b = (p[ref][mask] - truth[mask]) ** 2
                rows.append(
                    dict(
                        scope="conditional_" + name,
                        target="victim",
                        model=model,
                        ref=ref,
                        n=len(a),
                        brier=a.mean(),
                        baseline=b.mean(),
                        **ci(b - a),
                    )
                )
    score = direct["sound"]["hurt"]
    y_i = select & truth
    y_j = select & ~truth
    a = p["actual"]
    choice = np.where(a >= 0.5, t["i"], t["j"])
    named = score * np.maximum(a, 1 - a)
    for name, mask in dict(
        quiet=quiet,
        near=quiet & nearby,
        one=quiet & diff,
        far_one=quiet & diff & ~nearby,
        close_one=quiet & diff & nearby,
    ).items():
        ci = bootstrap(d, r[mask])
        for ref in ["base", "old", "wrong"]:

            def loss(v):
                return (score * v - y_i) ** 2 + (score * (1 - v) - y_j) ** 2 + (score - select) ** 2

            va = loss(a)[mask]
            vb = loss(p[ref])[mask]
            rows.append(
                dict(
                    scope="joint_" + name,
                    target="victim",
                    model="actual",
                    ref=ref,
                    n=len(va),
                    brier=va.mean(),
                    baseline=vb.mean(),
                    **ci(vb - va),
                )
            )
        for cut in [0.15, 0.20, 0.25, 0.30]:
            k = take(t, mask & (named >= cut), named)
            if not len(k):
                continue
            correct = select[k] & (u["victim"][k] == choice[k])
            good = k[correct]
            ci = bootstrap(d, r[k])
            base = select[k] & (u["victim"][k] == np.where(p["base"][k] >= 0.5, t["i"][k], t["j"][k]))
            rows.append(
                dict(
                    scope="named_" + name,
                    target="victim",
                    model="actual",
                    ref="base",
                    n=len(k),
                    cut=cut,
                    rate=correct.mean(),
                    estimate=named[k].mean(),
                    observed=len(good),
                    false=len(k) - len(good),
                    baseline=base.mean(),
                    delay=np.median(u["impact"][good]) / 64,
                    lead=np.median(u["earliest"][good]) / 64,
                    **{key: v[k].sum() for key, v in y.items()},
                    **ci(correct.astype(float) - base),
                )
            )
    return dict(if_i=a, named=named, pick=choice)


def run():
    d, h = development()[:2]
    t, x, spec, deltas = inputs(d, h)
    y, u = labels(d, t)
    probs = fit(d, t["r"], x, np.column_stack(list(y.values())), spec)
    direct = {k: dict(zip(y, v.T, strict=True)) for k, v in probs.items()}
    given, fact = stage(d, t, x, spec, y, direct)
    rows = []
    evaluate(d, t, y, u, direct, given, fact, rows)
    scores = audit(d, t, y, u, direct, given, fact, rows, deltas)
    pd.DataFrame(rows).to_csv(OUT / "tarnview.csv", index=False, float_format="%.9g")
    extra = {"factor_" + k: v for k, v in fact["sound"].items()}
    extra.update(scores)
    extra.update({"given_" + k: v for k, v in given["sound"].items()})
    np.savez_compressed(
        OUT / "tarnview-local.npz", **t, **u, **extra, **{k: probs["sound"][:, j] for j, k in enumerate(y)}
    )


if __name__ == "__main__":
    run()
