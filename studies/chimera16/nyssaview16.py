"""Nyssa, estimating a second source of incoming gun damage.

Development only. Primary fixed before scoring. At injury +16 ticks score
split vs counts for the injured player taking gun damage from a different
opponent over the next 128 ticks. Grouped ridge excludes test teams, event
and map. Positive gains favor candidate Brier, with pointwise 95% series
bootstrap intervals on held forecasts. Models are exploratory except the primary. Repeated injuries and
landmarks overlap. Early round endings count as no further danger.

Use Meranti's qualifying episodes, sight, friendly positions, weapon state,
injury, movement and anonymous pulse proxies. Assume sharing of estimated
visual reports between living friends. The proxies cannot establish actual perception.
Pair identity matches only visible observations, with no opponent ID as
a feature. Multiple sources over time can occur without crossfire.
The forecasts never receive a label for which rival fired the injury shot.

Counts controls for per-observer report volume. Split adds distinct rivals
and horizontal bearing separation at the injured player across reports,
including remote sightings. Shift uses 16 ticks earlier, Shuffle assigns
independent target aliases per friendly observer. Nearby adds ranges and
movement of nearby friends and those reporting contacts. Close uses
contacts within 1200 units of the injured player. Full adds Split to Nearby.
Approach adds movement relative to reported points.
Wrong substitutes another living reporter, with self fallback for solo
helpers. Reverse flips motion direction, which can be absorbed by linear
fits, leaving only nonlinear directional contrasts. Base includes a weakly
scaled own contact count. Own adds a stronger count and a doubles indicator.
Cue names refer to Meranti's blocks. Counts' controls apply at cutoff
and 16 ticks earlier.

Exploratory tests inspect three personal screen estimates 8 ticks apart.
Volume adds count history and current facing (visible yaw in 45 degree
bins within 30 degrees of looking toward the observer). Look uses that
coarse facing proxy alone over Full. This need not match rendered poses.
Track adds unique identities and changes from matching visible models,
a replay ceiling. False randomly relabels every frame. Jump instead
checks changes in world position between singleton observations (>120,
>300 units and clipped displacement). Peerjump uses the nearest living
friend and Lagjump shifts by 16 ticks. Strong adds personal tracking,
coarse facing and possible teammate coverage to Full.

Other means a gun hit from another opponent, Repeat the initial shooter,
Switch when Other precedes Repeat, Both means each hits after cutoff,
Late requires no gun HP before 64 ticks and Other by 128. Lost is death,
Fatal and Traded are joint events of Other with death or any ally gun
damage before the injured player dies, respectively. Neither requires
the same target. Won is final side victory.

Rule uses one first qualifier per side-round per rule. Changed requires
at least two distinct contacts and at most one per frame. Keep requires the same contact
across >=2 frames. Clean requires no new HP loss after initial injury
and no rival death since first screen. All requires one contact in each
frame. Seen_origin, alive_origin, seen_new are retrospective counts of
initial attacker seen at first frame, alive at cutoff and first Other
source on final screen. Rule compares outcomes with Volume.
Impact is at injury only. Rolling takes the first qualifying 8-tick
landmark from injury through +32. Change mirrors Changed. Double means
two or more currently on screen. Either includes any two distinct rivals
across three samples. Gain on Impact and Rolling repeats the rate for
its series interval.

Alert takes first qualifying side-round, highest score then lowest slot at
ties. Lead median in seconds, quick <=16 ticks, second >=64. Gain here
means observed minus predicted. Observed rows compare subgroup outcomes against Counts.
The fixed landmark risk samples require a living victim and a living
teammate in an ongoing round, excluding entirely absent pose frames. Shared view cannot establish
communication. No counterfactual or causal conclusions.
"""

import numpy as np
import pandas as pd
from bayview16 import fit
from history16 import OUT, development
from merantiview16 import logs, prepare
from refugegrid16 import read
from rotateroute16 import bootstrap
from zephyrview16 import AGES


def labels(z, t, y):
    events = np.load(OUT / "popfire-local.npz")["events"]
    r, _, i, j, gun, kind, amt = events.T
    data = events[(gun == 1) & (kind == 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (amt > 0)]
    n = len(t["r"])
    hits = np.full((n, 10), 999, int)
    for k, (r, j, clock) in enumerate(zip(t["r"], t["j"], t["clock"], strict=True)):
        lo, hi = np.searchsorted(data[:, 0], [r, r + 1])
        _, tick, src, dst = data[lo:hi, :4].T
        valid = (tick > clock) & (tick <= clock + 128) & (dst == j)
        np.minimum.at(hits[k], src[valid], tick[valid] - clock)
    same = hits[np.arange(n), z["i"][t["e"]]]
    hits[np.arange(n), z["i"][t["e"]]] = 999
    other = hits.min(1)
    first = np.minimum(same, other)
    assert (first >= t["harm"]).all()
    lags = dict(other=other, repeat=same, any=first, lost=t["dead"])
    objectives = {name: v < 999 for name, v in lags.items()}
    objectives.update(
        switch=other < same,
        both=np.maximum(same, other) < 999,
        late=(other < 999) & (first >= 64),
        fatal=(other < 999) & y["lost"],
        traded=(other < 999) & y["help"],
        won=y["won"],
    )
    return objectives, lags


def screens(z, vis, ep, t, age):
    j, e = t["j"], t["e"]
    row = np.arange(len(e))
    ix = ep.searchsorted(e)
    np.testing.assert_array_equal(ep[ix], e)
    now = z["x"][e, z["off"].searchsorted(age)]
    before = z["x"][e, z["off"].searchsorted(age - 16)]
    v = now[:, :, :2] - before[:, :, :2]
    slot = np.arange(10)
    friendly = (slot // 5 == j[:, None] // 5) & (now[:, :, 5] > 0)
    peers = friendly & (slot != j[:, None])
    me = now[row, j, :2]
    rng = np.random.default_rng(931)
    alias = np.argsort(rng.random((len(j), 10, 10)), axis=-1)
    alias[row, j] = slot

    def norm(a):
        return np.linalg.norm(a, axis=-1)

    gap = norm(me[:, None] - now[:, :, :2])
    near = np.exp(-gap / 600) * peers
    next_ally = np.zeros((len(j), 10), int)
    for k in range(10):
        cycle = (np.arange(1, 11) + k) % 10
        next_ally[:, k] = cycle[peers[:, cycle].argmax(1)]
    next_ally[row, j] = j

    def board(off):
        mask = vis[AGES.searchsorted(off), ix] & friendly[:, :, None]
        # Sparse lookup only at reported targets. Targets absent from every
        # friendly screen receive zero weight in every predictor.
        coord = np.zeros((len(j), 10, 2))
        a, b = np.where(mask.any(1))
        coord[a, b] = z["x"][e[a], z["off"].searchsorted(off), b, :2]
        return mask, coord

    def count(mask):
        each = mask.sum(2)
        return np.c_[
            each.sum(1) / 4, each[row, j], each.max(1), (each > 0).sum(1), (each >= 2).sum(1), (near * each).sum(1)
        ]

    def split(mask, coord, shuffle=False):
        if shuffle:
            # Preserve each observer's count and assign random aliases,
            # merging duplicate aliases by first-observer order.
            pos = coord
            m = np.take_along_axis(mask, alias, axis=-1)
            source = np.take_along_axis(alias, m.argmax(1)[:, None, :], axis=1)[:, 0]
            coord = pos[row[:, None], source]
            mask = m
        seen = mask.any(1)
        mine = mask[row, j]
        others = (mask & peers[:, :, None]).any(1)
        delta = coord - me[:, None]
        u = delta / norm(delta).clip(min=1)[:, :, None]
        both = seen[:, :, None] & seen[:, None, :] & (~np.eye(10, dtype=bool))
        cosine = (u @ u.transpose(0, 2, 1)).clip(-1, 1)
        spread = np.where(both, 1 - cosine, 0).max((1, 2))
        return np.c_[
            seen.sum(1),
            (seen.sum(1) > 1),
            (others & ~mine).sum(1),
            (mine & others).sum(1),
            mask.sum(1).max(1),
            spread,
            spread > 0.5,
            spread > 1,
        ]

    cur, xy = board(age)
    prev, old = board(age - 16)

    def close(mask, coord, threshold):
        return split(mask & (norm(coord - me[:, None]) < threshold)[:, None, :], coord)

    dist = norm(xy - me[:, None])
    visible = cur.any(1)
    weight = np.exp(-dist / 900) * visible
    speed = norm(v)

    def motion(direction, change=False):
        m = cur[row[:, None], next_ally] if change else cur
        delta = xy[:, None] - now[:, :, None, :2]
        bearing = delta / norm(delta).clip(min=1)[:, :, :, None]
        step = (bearing * direction[:, :, None]).sum(-1) / 50
        a = peers[:, :, None] * m
        person = step[row, j] * weight
        return np.c_[
            person.sum(1),
            person.max(1),
            person.min(1),
            (step * a).sum((1, 2)),
            (step * a * near[:, :, None]).sum((1, 2)),
            (a * (step > 0.25)).sum((1, 2)),
            (near * speed * m.any(2)).sum(1) / 50,
            (a * (step > 0.25) * (person[:, None] < -0.02)).sum((1, 2)),
        ]

    between, mid = board(age - 8)

    def selfcount(mask):
        return mask[row, j].sum(1)

    mine = selfcount(cur)
    earlier = selfcount(prev)
    peer = cur[row, t["i"]].sum(1)
    other = np.where(peers, cur.sum(2), 0).max(1)

    def personal(mask):
        mine = selfcount(mask)
        return np.c_[mine, mine >= 2]

    def ratio(k):
        return np.stack([v[row, k] for v in [prev, between, cur]], 1)

    def memory(k):
        a = ratio(k)
        size = a.sum(2)
        distinct = a.any(1).sum(1)
        return np.c_[
            size[:, 1],
            distinct,
            distinct > 1,
            size.max(1) > 1,
            (size > 1).sum(1),
            (a[:, 2] & ~a[:, 0]).sum(1),
            (a[:, 0] & ~a[:, 2]).sum(1),
            (a[:, 0] & a[:, 2]).sum(1),
        ]

    def action(mask):
        current = mask[row, j]
        backup = (mask & peers[:, :, None]).any(1)
        coverage = (current & backup).sum(1)
        paired = (mask & current[:, None, :]).any(2) & peers
        return np.c_[
            coverage,
            current.sum(1) - coverage,
            (paired * near).sum(1),
            paired.sum(1),
            (paired * near * speed).sum(1) / 50,
            (coverage > 0) & (current.sum(1) > 1),
        ]

    def headings(off, mask, coord):
        # Use coarsely quantized facing of potentially seen bodies only.
        a, b = np.where(mask[row, j])
        viewer = z["x"][e, z["off"].searchsorted(off), j, :2]
        yaw = z["x"][e[a], z["off"].searchsorted(off), b, 3]
        delta = viewer[a] - coord[a, b]
        towards = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))

        def summary(yaw):
            forward = np.cos(np.deg2rad(towards - yaw))
            bounds = forward > np.cos(np.deg2rad(30))
            selected = np.bincount(a, bounds, minlength=len(row))
            close = np.bincount(a, bounds * np.exp(-norm(delta) / 700), minlength=len(row))
            return np.c_[selected, selected >= 2, close]

        return summary(np.round(yaw / 45) * 45), summary(np.round(yaw / 45) * 45 + 90)

    look, rotated = headings(age, cur, xy)
    priorlook, _ = headings(age - 16, prev, old)
    personal_history = memory(j)
    main = np.c_[personal(cur), personal(prev)]
    flags = np.c_[mine, earlier, peer, other, personal_history[:, 1], look[:, 0], action(cur)[:, 0]]

    # Track an apparent switch without identifiers. A personal observation
    # of a single rival at each of two frames has moved substantially.
    # This is a position contrast, not guaranteed to be a different player.
    def history(bundle, viewer):
        counts = np.column_stack([mask[row, viewer].sum(1) for mask, _ in bundle])
        xy = np.stack([(coord * mask[row, viewer, :, None]).sum(1) for mask, coord in bundle], 1)
        lone = counts == 1
        distances = norm(xy[:, :, None] - xy[:, None, :]) * lone[:, :, None] * lone[:, None, :]
        jump = distances.max((1, 2))
        return np.c_[
            counts, (counts >= 2).sum(1), lone.sum(1), counts.max(1), jump > 120, jump > 300, np.minimum(jump / 500, 1)
        ]

    stories = [(prev, old), (between, mid), (cur, xy)]
    jump = history(stories, j)
    otherjump = history(stories, t["i"])
    lag = history([board(age - 32), board(age - 24), (prev, old)], j)
    a = ratio(j)
    aliases = np.stack(
        [
            np.take_along_axis(mask[row, j], np.argsort(rng.random((len(j), 10)), axis=1), axis=-1)
            for mask, _ in stories
        ],
        1,
    )

    def track(a):
        distinct = a.any(1).sum(1)
        return np.c_[
            distinct, distinct > 1, (a[:, 2] & ~a[:, 0]).sum(1), (a[:, 0] & ~a[:, 2]).sum(1), (a[:, 0] & a[:, 2]).sum(1)
        ]

    return dict(
        volume=jump[:, :6],
        jump=jump[:, 6:],
        lagjump=lag[:, 6:],
        peerjump=otherjump[:, 6:],
        track=track(a),
        false=track(aliases),
        flags=flags,
        own=personal(cur),
        earlier=personal(prev),
        personal=main,
        peer=np.c_[peer, peer > 1],
        reports=np.c_[count(cur & peers[:, :, None]), count(prev & peers[:, :, None])],
        memory=personal_history,
        seat=memory(t["i"]),
        cover=action(cur),
        look=look,
        rotated=rotated,
        priorlook=priorlook,
        counts=np.c_[count(cur), count(prev)],
        split=split(cur, xy),
        shift=split(prev, old),
        shuffle=split(cur, xy, True),
        close=close(cur, xy, 1200),
        nearby=np.c_[
            weight.max(1),
            weight.sum(1),
            (weight * cur[row, j]).sum(1),
            (speed * near).sum(1) / 50,
            (near * cur.any(2)).max(1),
            speed[row, j] / 50,
            (cur.any(2) * peers * speed).sum(1) / 50,
        ],
        approach=motion(v),
        wrong=motion(v, True),
        reverse=motion(-v),
        stale=motion(before[:, :, :2] - z["x"][e, z["off"].searchsorted(age - 32), :, :2]),
    )


def model(d, t, x, forms, blocks, y):
    cols = {}
    start = x.shape[1]
    for key, b in blocks.items():
        cols[key] = np.arange(start, start + b.shape[1])
        start += b.shape[1]
    matrix = np.column_stack([x] + [b / 2 for b in blocks.values()])
    assert np.isfinite(matrix).all()
    ctrl = forms["extra"]
    count = np.r_[ctrl, cols["counts"]]
    detailed = np.r_[count, cols["split"]]
    near = np.r_[count, cols["nearby"]]
    full = np.r_[near, cols["split"]]
    sets = dict(base=ctrl, counts=count, split=detailed, nearby=near, full=full)
    for name in ["shift", "shuffle", "close"]:
        sets[name] = np.r_[count, cols[name]]
    for name in ["approach", "wrong", "reverse", "stale"]:
        sets[name] = np.r_[full, cols[name]]
    for name in ["rich", "controls", "prior_ally", "mix", "gun", "step"]:
        sets["cue_" + name] = np.r_[forms[name], cols["counts"], cols["split"], cols["nearby"]]
    for name in ["personal", "own", "earlier", "peer", "reports"]:
        sets[name] = np.r_[ctrl, cols[name]]
    for name in ["memory", "seat", "cover", "look", "rotated", "priorlook"]:
        sets[name] = np.r_[full, cols[name]]
    sets["strong"] = np.r_[sets["memory"], cols["look"], cols["cover"]]
    sets["volume"] = np.r_[full, cols["volume"], cols["look"]]
    for name in ["track", "jump", "lagjump", "peerjump", "false"]:
        sets[name] = np.r_[sets["volume"], cols[name]]
    return fit(d, t["r"], matrix, np.column_stack(list(y.values())), sets)


def first(t, mask, score):
    order = np.lexsort((t["j"], -score, t["clock"]))
    key = t["r"] * 2 + t["side"]
    eligible = order[mask[order]]
    return eligible[np.unique(key[eligible], return_index=True)[1]]


def audit(d, t, y, p, blocks, rows, age):
    r = t["r"]
    every = r >= 0
    firsts = first(t, every, np.zeros(len(r)))
    scopes = dict(
        all=every,
        no_repeat=~t["injury"],
        single_only=blocks["volume"][:, 5] <= 1,
        first=np.isin(np.arange(len(r)), firsts),
        full=t["full"],
        seen=t["seen"],
        blind=~t["seen"],
        quiet=t["noshot"],
        single=blocks["split"][:, 0] == 1,
        many=blocks["split"][:, 0] >= 2,
    )
    for scope, test in scopes.items():
        if age != 16 and scope != "all":
            continue
        ci = bootstrap(d, r[test])
        for k, (target, y0) in enumerate(y.items()):
            if scope != "all" and target not in ["other", "lost", "won"]:
                continue
            a = y0[test]
            score = {key: (a - v[test, k]) ** 2 for key, v in p.items()}
            comparisons = [("split", "counts"), ("full", "nearby"), ("approach", "full"), ("full", "cue_controls")]
            if target == "other" or (scope == "all" and target in ["won", "lost", "late"]):
                comparisons.extend(
                    [
                        ("jump", "volume"),
                        ("track", "volume"),
                        ("track", "false"),
                        ("track", "jump"),
                        ("jump", "peerjump"),
                        ("jump", "lagjump"),
                        ("volume", "full"),
                    ]
                )
            if scope == "all" and target in ["other", "won", "repeat", "lost", "late"]:
                comparisons.extend(
                    [
                        ("own", "base"),
                        ("own", "earlier"),
                        ("own", "peer"),
                        ("reports", "base"),
                        ("counts", "personal"),
                        ("counts", "reports"),
                        ("memory", "full"),
                        ("memory", "seat"),
                        ("look", "full"),
                        ("look", "priorlook"),
                        ("look", "rotated"),
                        ("cover", "full"),
                        ("strong", "full"),
                    ]
                )
            if scope == "all":
                comparisons.extend(
                    [
                        ("counts", "base"),
                        ("split", "shuffle"),
                        ("split", "shift"),
                        ("close", "counts"),
                        ("nearby", "counts"),
                        ("approach", "wrong"),
                        ("approach", "stale"),
                        ("approach", "reverse"),
                        ("cue_mix", "cue_rich"),
                        ("cue_gun", "cue_rich"),
                        ("cue_step", "cue_rich"),
                        ("full", "cue_prior_ally"),
                    ]
                )
            for name, ref in comparisons:
                if age == 32 and target not in ["other", "lost", "won"]:
                    continue
                if target not in ["other", "lost", "won"] and name not in ["split", "counts", "jump", "track"]:
                    continue
                if scope != "all" and target != "other":
                    continue

                rows.append(
                    dict(
                        test="risk",
                        scope=scope,
                        age=age,
                        target=target,
                        name=name,
                        ref=ref,
                        n=len(a),
                        events=a.sum(),
                        rate=a.mean(),
                        estimate=p[name][test, k].mean(),
                        brier=score[name].mean(),
                        base=score[ref].mean(),
                        **ci(score[ref] - score[name]),
                    )
                )


def calls(d, t, y, p, blocks, lags, rows, age):
    r = t["r"]
    firsts = first(t, r >= 0, np.zeros(len(r)))
    for name in ["counts", "split", "strong", "jump", "track"]:
        for target, cuts in dict(other=[0.10, 0.20, 0.30, 0.40], lost=[0.40, 0.60, 0.80]).items():
            k = list(y).index(target)
            score = p[name][:, k]
            event = y[target]
            denom = len(np.unique((2 * r + t["side"])[event]))
            for cut in cuts:
                k1 = first(t, score >= cut, score)
                if len(k1) < 5:
                    continue
                a = event[k1]
                leads = lags[target][k1[a]]
                rows.append(
                    dict(
                        test="alert",
                        age=age,
                        target=target,
                        name=name,
                        cut=cut,
                        n=len(a),
                        events=a.sum(),
                        rate=a.mean(),
                        estimate=score[k1].mean(),
                        opportunities=len(firsts),
                        eligible_events=denom,
                        false=(~a).sum(),
                        lost=y["lost"][k1].sum(),
                        multi=y["both"][k1].sum(),
                        any=y["any"][k1].sum(),
                        other=y["other"][k1].sum(),
                        won=y["won"][k1].mean(),
                        quick=(leads <= 16).sum(),
                        second=(leads >= 64).sum(),
                        lead=np.median(leads) / 64 if len(leads) else np.nan,
                        **bootstrap(d, r[k1])(a - score[k1]),
                    )
                )
                if name == "jump" and age == 16 and target == "other" and cut == 0.30:
                    single = (blocks["volume"][k1, 5] == 1) & (blocks["jump"][k1, 0] > 0)
                    for mask in [
                        a & single & (lags[target][k1] >= 64),
                        a & single & y["lost"][k1],
                        ~a & single & ~y["any"][k1],
                    ]:
                        if mask.any():
                            i = k1[mask][0]
                            print(
                                "example",
                                t["e"][i],
                                r[i],
                                t["j"][i],
                                score[i],
                                blocks["jump"][i],
                                lags[target][i],
                                t["dead"][i],
                            )


def outcomes(d, t, y, p, blocks, rows, age):
    r = t["r"]
    angle = blocks["split"][:, 5]
    count = blocks["split"][:, 0]
    mine, earlier, peer, other, distinct, look, cover = blocks["flags"].T
    single = blocks["volume"][:, 5] == 1
    repeated = blocks["volume"][:, 4] >= 2
    changed = blocks["jump"][:, 0] > 0
    swapped = single & (distinct >= 2)
    if age != 16:
        return
    for scope, take in dict(
        swapped=swapped,
        same_seen=single & repeated & ~swapped,
        swapped_clean=swapped & ~t["injury"],
        jump=single & changed,
        fixed=single & repeated & ~changed,
        jump_clean=single & changed & ~t["injury"],
        personal=mine >= 2,
        friend=(mine < 2) & (other >= 2),
        breakaway=(mine < 2) & (earlier >= 2),
        stay=(mine >= 2) & (earlier >= 2),
        arrived=(mine >= 2) & (earlier < 2),
        sequential=(mine < 2) & (distinct >= 2),
        single=mine == 1,
        covered=(mine >= 2) & (cover >= 1),
        alone=(mine >= 2) & (cover < 1),
        head_on=(mine >= 2) & (look >= 2),
        elsewhere=(mine >= 2) & (look < 2),
        none=count == 0,
        one=count == 1,
        more=count > 1,
        narrow=(count > 1) & (angle <= 0.5),
        wide=angle > 0.5,
        flank=angle > 1,
        same_only=y["repeat"] & ~y["other"],
        other_only=y["other"] & ~y["repeat"],
        both=y["both"],
        safe=~y["any"],
    ).items():
        if take.sum() < 5:
            continue
        for target in ["other", "lost", "won"]:
            true = y[target][take]
            estimate = p["counts"][take, list(y).index(target)]
            rows.append(
                dict(
                    test="observed",
                    age=age,
                    target=target,
                    scope=scope,
                    n=len(true),
                    events=true.sum(),
                    rate=true.mean(),
                    estimate=estimate.mean(),
                    **bootstrap(d, r[take])(true - estimate),
                )
            )


def drill(d, z, ep, vis, t, y, p, blocks, lags, rows, age):
    """Strict visual handover diagnostics. No information here used to fit."""
    e, j, r = t["e"], t["j"], t["r"]
    row = np.arange(len(j))
    curr = AGES.searchsorted(age)
    ix = ep.searchsorted(e)
    reports = vis[curr - 2 : curr + 1, ix, j].transpose(1, 0, 2)
    rival = np.arange(10) // 5 != j[:, None] // 5
    hp = z["x"][e, z["off"].searchsorted(age), :, 5]
    old = z["x"][e, z["off"].searchsorted(age - 16), :, 5]
    fallen = (rival & (hp <= 0) & (old > 0)).any(1)
    healthy = ~t["injury"]
    count = reports.sum(2)
    many = reports.any(1).sum(1) >= 2
    single = (count.max(1) == 1) & (count.sum(1) >= 2)
    changed = single & many
    keep = single & ~many
    jumped = single & (blocks["jump"][:, 0] > 0)
    always = count.min(1) == 1
    still = count[:, -1] == 1
    personal = count[:, -1] >= 2
    two = blocks["flags"][:, 5] >= 2
    cover = blocks["flags"][:, 6] > 0
    scope = dict(
        changed=changed,
        keep=keep,
        changed_no_fall=changed & ~fallen,
        keep_no_fall=keep & ~fallen,
        changed_fall=changed & fallen,
        keep_fall=keep & fallen,
        changed_all=changed & always,
        keep_all=keep & always,
        changed_clean=changed & ~fallen & healthy,
        keep_clean=keep & ~fallen & healthy,
        stable_last=keep & still,
        change_last=changed & still,
        jumped=jumped,
        jump_no_fall=jumped & ~fallen,
        personal=personal,
        both_facing=personal & two,
        alone=personal & two & ~cover,
        backup=personal & two & cover,
        two_or_changed=personal | changed,
    )
    # Retrospective audit. Who caused later HP loss and had they been
    # potentially visible on j's last screen? Never an input or filter.
    origin = z["i"][e]
    killed = hp[row, origin] <= 0
    original_seen = reports[row, 0, origin]
    late_damager = np.zeros(len(r), bool)
    after = np.load(OUT / "popfire-local.npz")["events"]
    for n in np.flatnonzero(y["other"]):
        a, b = np.searchsorted(after[:, 0], [r[n], r[n] + 1])
        _, time, src, to, gun, kind, val = after[a:b].T
        ok = (
            (time == t["clock"][n] + lags["other"][n])
            & (to == j[n])
            & (src >= 0)
            & (src != origin[n])
            & (gun == 1)
            & (kind == 0)
            & (val > 0)
            & (src // 5 != j[n] // 5)
        )
        assert ok.any()
        late_damager[n] = reports[n, -1, src[ok]].any()
    for name, eligible in scope.items():
        k = first(t, eligible, np.zeros(len(r)))
        if len(k) < 5:
            continue
        for task in ["other", "lost"]:
            event = y[task][k]
            lead = lags[task][k[event]]
            pred = p["volume"][k, list(y).index(task)]
            rows.append(
                dict(
                    test="rule",
                    scope=name,
                    age=age,
                    target=task,
                    n=len(k),
                    events=event.sum(),
                    rate=event.mean(),
                    estimate=pred.mean(),
                    opportunities=len(np.unique(2 * r + t["side"])),
                    false=(~event).sum(),
                    lost=y["lost"][k].sum(),
                    other=y["other"][k].sum(),
                    any=y["any"][k].sum(),
                    alive_origin=(~killed[k]).sum(),
                    seen_origin=original_seen[k].sum(),
                    seen_new=late_damager[k].sum(),
                    won=y["won"][k].mean(),
                    quick=(lead <= 16).sum(),
                    second=(lead >= 64).sum(),
                    lead=np.median(lead) / 64 if len(lead) else np.nan,
                    **bootstrap(d, r[k])(event - pred),
                )
            )
        if age == 16 and name in ["changed", "both_facing", "jumped"]:
            for mask in [y["other"][k] & (lags["other"][k] >= 64), y["other"][k] & y["lost"][k], ~y["any"][k]]:
                if mask.any():
                    a = k[mask][0]
                    print(
                        name,
                        e[a],
                        r[a],
                        j[a],
                        count[a],
                        blocks["jump"][a],
                        lags["other"][a],
                        lags["lost"][a],
                        y["won"][a],
                    )


def clock_rules(d, z, ep, vis, rows):
    """Earliest rule per side-round across all five 8-tick pauses, 0..32."""
    events = np.load(OUT / "popfire-local.npz")["events"]
    r, tick, src, dst, gun, kind, amt = events.T
    opponent = (kind == 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1) & (amt > 0)
    log = events[opponent | (kind == 1)]
    candidates = []
    for age in range(0, 33, 8):
        now = z["off"].searchsorted(age)
        alive = z["x"][ep, now, :, 5] > 0
        party = np.arange(10) // 5 == z["j"][ep, None] // 5
        valid = alive[np.arange(len(ep)), z["j"][ep]] & ((alive & party).sum(1) >= 2) & (z["remaining"][ep] > age)
        valid &= (np.abs(z["x"][ep, : now + 1]).sum((2, 3)) > 0).all(1)
        a = np.flatnonzero(valid)
        e = ep[a]
        j = z["j"][e]
        cur = AGES.searchsorted(age)
        mask = vis[cur - 2 : cur + 1, a, j].transpose(1, 0, 2)
        count = mask.sum(2)
        many = mask.any(1).sum(1) >= 2
        strict = (count.max(1) == 1) & many
        # Previously visible positions only, mapped to common world axes.
        pts = np.zeros((len(j), 3, 2))
        k, time, b = np.where(mask)
        np.add.at(pts, (k, time), z["x"][e[k], z["off"].searchsorted(age + (time - 2) * 8), b, :2])
        gap = np.linalg.norm(pts[:, :, None] - pts[:, None, :], axis=-1)
        far = ((gap > 120) & (count[:, :, None] == 1) & (count[:, None, :] == 1)).any((1, 2))
        candidates.append(
            pd.DataFrame(
                dict(
                    e=e,
                    j=j,
                    r=z["r"][e],
                    side=j // 5,
                    clock=z["tick"][e] + age,
                    age=age,
                    change=strict,
                    jump=far & (count.max(1) == 1),
                    double=count[:, -1] >= 2,
                    either=many,
                    baseline=True,
                )
            )
        )
    tab = pd.concat(candidates, ignore_index=True)
    t = {k: tab[k].to_numpy() for k in tab}
    r = t["r"]
    all_rows = np.ones(len(r), bool)
    opportunities = len(first(t, all_rows, r * 0))
    for rule in ["baseline", "change", "jump", "double", "either"]:
        for scene, limit in [("impact", 0), ("rolling", 32)]:
            if rule == "baseline" and limit > 0:
                continue
            k = first(t, t[rule] & (t["age"] <= limit), r * 0)
            if len(k) < 5:
                continue
            timing = np.full((len(k), 3), 999)
            for ix, n in enumerate(k):
                a, b = np.searchsorted(log[:, 0], [r[n], r[n] + 1])
                _, when, actor, victim, _, action, _ = log[a:b].T
                dt = when - t["clock"][n]
                valid = (dt > 0) & (dt <= 128) & (victim == t["j"][n])
                gun = valid & (action == 0)
                other = gun & (actor != z["i"][t["e"][n]])
                for key, m in enumerate([other, gun, valid & (action == 1)]):
                    if m.any():
                        timing[ix, key] = dt[m].min()
            for col, target in enumerate(["other", "any", "lost"]):
                actual = timing[:, col] < 999
                lead = timing[actual, col]
                rows.append(
                    dict(
                        test=scene,
                        scope=rule,
                        target=target,
                        n=len(k),
                        events=actual.sum(),
                        rate=actual.mean(),
                        opportunities=opportunities,
                        false=(~actual).sum(),
                        lost=(timing[:, 2] < 999).sum(),
                        any=(timing[:, 1] < 999).sum(),
                        other=(timing[:, 0] < 999).sum(),
                        won=(d.win.to_numpy()[r[k]] == (t["j"][k] < 5)).mean(),
                        quick=(lead <= 16).sum(),
                        second=(lead >= 64).sum(),
                        lead=np.median(lead) / 64 if len(lead) else np.nan,
                        **bootstrap(d, r[k])(actual),
                    )
                )


def audit_inputs(d, z, ep, raw, vis, sound, t, x, blocks, age):
    """Freeze perception estimates, perturb hidden poses and erase the future."""
    # Check one row every 11 injuries to bound copy costs.
    choose = np.arange(0, len(ep), 11)
    idx = ep[choose]
    g = dict(z)
    g["x"] = z["x"].copy()
    g["i"] = np.full_like(z["i"], -1)
    g["remaining"] = np.minimum(z["remaining"], age + 1)
    friendly = np.arange(10) // 5 == z["j"][idx, None] // 5
    for k, off in enumerate(z["off"]):
        if off > age:
            g["x"][idx, k] = 0
            continue
        known = np.zeros_like(friendly)
        if off in AGES:
            v = vis[AGES.searchsorted(off), choose]
            known = (v & friendly[:, :, None]).any(1)
        a, b = np.where(~known & ~friendly)
        g["x"][idx[a], k, b, :5] *= -1
    earlier = raw[choose].copy()
    earlier[:, :, :, age + 32 :] = 0
    earlier[:, :, 3:] = 0
    heard = sound[choose].copy()
    heard[:, :, :, 4 + age // 8 :] = False
    shown = vis[:, choose].copy()
    shown[age < AGES] = False
    u, _, a, _ = prepare(d, g, idx, earlier, shown, heard, age)
    alt = screens(g, shown, idx, u, age)
    take = np.isin(t["e"], idx)
    np.testing.assert_array_equal(u["e"], t["e"][take])
    np.testing.assert_array_equal(a, x[take])
    # Random placebo aliases must be generated on the same row order.
    placebo = screens(z, vis[:, choose], idx, u, age)
    for key, b in alt.items():
        baseline = placebo[key] if key in ["false", "shuffle"] else blocks[key][take]
        np.testing.assert_array_equal(b, baseline, err_msg=key)


def main():
    d = development()[0]
    z = read()
    with np.load(OUT / "zephyrview-rays-local.npz") as f:
        ep, vis = f["ep"], f["visible"]
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        np.testing.assert_array_equal(f["ep"], ep)
        sound = f["sound"]
    raw = logs(z, ep)
    rows = []
    for age in [16, 32]:
        t, given, x, forms = prepare(d, z, ep, raw, vis, sound, age)
        blocks = screens(z, vis, ep, t, age)
        audit_inputs(d, z, ep, raw, vis, sound, t, x, blocks, age)
        y, lags = labels(z, t, given)
        p = model(d, t, x, forms, blocks, y)
        audit(d, t, y, p, blocks, rows, age)
        calls(d, t, y, p, blocks, lags, rows, age)
        outcomes(d, t, y, p, blocks, rows, age)
        drill(d, z, ep, vis, t, y, p, blocks, lags, rows, age)
    clock_rules(d, z, ep, vis, rows)
    pd.DataFrame(rows).to_csv(OUT / "nyssaview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
