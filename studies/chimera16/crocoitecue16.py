"""Crocoite. Which earlier cues predict whether two teammates separate?

Development only, spectator information. Reproduce Raspite's active
trios. A fresh preplant gun injury starts an eight-tick grid through
+56, reset on newer injuries. Require an opponent firing in the last
eight ticks with the two nearest living targets in yaw both within
ten degrees. Remove closely repeated readings as in Carminite. Also
include Raspite's supplementary sample with an inactive opponent
and both teammates aimed within ten degrees of that opponent. That
sample requires initial overlap and shares matches with the first.

Measure the starting horizontal gap between the two targets divided
by the sum of the visual radii for ten units at each player's range.
Overlap requires at most one such width and intersecting torso-to-eye
elevations from the opponent. Covered requires both also aimed within
ten degrees toward the opponent and estimated screens, including
camera, map, smoke and flash checks. Clear excludes teammate cylinder
obstruction as in Fornacite. Forecast separation beyond one width
with all three still alive in an open round eight ticks later. Also
score a same-discharge double hit within 16 ticks, return gun damage
to the opponent within 16, pair survival through +40 or round end,
and the pair winning. No later survival filter in forecasts.

Base includes side, time, live counts, equipment, group HP totals,
range, movement, individual centering and actor state. Test explicit
starting angle separately from local HP and jointly, then add
projected motion using all three players. Cue adds the prior 32
ticks of gunfire, step messages and directed injuries including the
reading tick. Early omits the most recent eight. Stale uses 32 ticks
ending eight ticks ago. Swap substitutes reports from other players
on the respective teams. Drop steps for Fire, drop gunfire and hurt
for Step. Pair_step and Rival_step add the respective steps to Fire.
Wrong_step and Old_step replace only the step channels in Cue.
Zero includes no message or an unavailable channel. Reports
are demo events. Intent, perception and audible ranges are unknown.
Timing and wrong-player tests control only the added channels.
Compare staged forecasts of separation given survival against direct.
Use ridge logistic fits on all available development trios. Strict
excludes both teams, tournament and map. Teams permits map and Maps
only excludes map. Positive Brier gain means lower error with 5000
paired whole-series draws at fixed forecasts.

Among initially overlapping pairs compare Fornacite lateral exits
versus persistence at +8, conditioning on continued play and all
three living. Require movement perpendicular to initial sightlines
alone sufficient for a lateral exit. Match separate rounds on side,
live counts and equipment within 1500 units per living player on
each team. Add starting gap within 0.25 widths, opponent HP within
25 or both. Relaxed matches require only side, live-count difference,
angle and opponent HP. Pair also limits the pair's combined HP gap
to 50. Prior adds agreement on initial clearance. Average within
each supported exit, then equally across those exits. Redraw series
and rematch within bootstrap draws. In these observed movement
contrasts only, Double is the later discharge hit on both during
ticks 9 through 16 and Reply covers ticks 9 through 24. Omit intervals if fewer than
five supported observations per arm or fewer than 4500 valid draws.

Compare measured movement associations to predictions from the
initial reading. These comparisons cannot estimate effects or be
used as player advice. First calls use earliest qualifying case in
a round with highest probability on ties. Absolute replay ticks at
64 Hz, team slots one-based. Exploratory.
"""

import numpy as np
import pandas as pd
from raspitecue16 import (
    OUT,
    bearing,
    body,
    bootstrap,
    events,
    expit,
    eye,
    first,
    folds,
    line,
    load,
    logits,
    move,
    norm,
    prepare,
    sample,
    sample_masks,
    scale,
    transition,
    window,
    wrap,
)

FILE = OUT / "crocoitecue.csv"


def population(d, z):
    clip, labels, q, x, old, win = prepare(d, z)
    n = len(clip["r"])
    active, here, _, after, targets = sample([], d, z)
    a = np.arange(len(here))
    v, j, f = [active[k] for k in ("v", "j", "f")]
    _, overlap = line(here[a, v], here[a, j], here[a, f])
    for k in ("v", "j", "f", "r", "t"):
        np.testing.assert_array_equal(active[k][~overlap], q[k][n:])
    events(z, active, targets)
    transition(active, here, after, dict(cover=np.zeros(len(here), bool), clear10=np.zeros(len(here), bool)))

    def join(key):
        return np.r_[labels[key], targets[key][~overlap]]

    r, t, v, j, f = [q[k] for k in ("r", "t", "v", "j", "f")]
    a, e = window(z["raw"], r, t, 16)
    _, at, src, dst, g, k, h = e.T
    harm = (src == v[a]) & (g == 1) & (k == 0) & (h > 0)
    flags = np.zeros((len(r), 17), np.uint8)
    for use, bit in (((src == v[a]) & (g == 1) & (k == 2), 4), (harm & (dst == j[a]), 1), (harm & (dst == f[a]), 2)):
        np.bitwise_or.at(flags, (a[use], at[use] - t[a[use]]), bit)
    double = (flags == 7).any(1)
    np.testing.assert_array_equal(double[:n], labels["double16"])
    truth = dict(
        win=win,
        safe=join("safe"),
        counter=join("counter"),
        double=double,
        live=np.r_[clip["live"], active["live"][~overlap]],
        spread=np.r_[
            clip["live"] & (clip["later_ratio"] > 1), active["live"][~overlap] & (active["later_ratio"][~overlap] > 1)
        ],
    )
    assert (truth["spread"] <= truth["live"]).all()
    return clip, labels, q, x, old, truth


def cues(z, q):
    r, t, v, j, f = [q[k] for k in ("r", "t", "v", "j", "f")]
    a, e = window(z["raw"], r, t - 40, 40)
    _, at, s, b, g, k, h = e.T
    age = t[a] - at
    assert np.all((age >= 0) & (age < 40))
    shot = (g == 1) & (k == 2)
    harm = (g == 1) & (k == 0) & (h > 0) & (s >= 0) & (b >= 0) & (s // 5 != b // 5)
    step = (k == 3) & (s >= 0)

    def matrix(lo, hi, swap=False):
        use = (age >= lo) & (age < hi)

        def count(flag):
            return np.bincount(a[flag & use], minlength=len(r))

        if swap:
            roster = np.arange(10)[None, :]
            teammate = (roster // 5 == j[:, None] // 5) & (roster != j[:, None]) & (roster != f[:, None])
            main, mate = np.argsort(~teammate, axis=1, kind="stable")[:, :2].T
            rival = (v + 1) % 5 + 5 * (v // 5)
        else:
            main, mate, rival = j, f, v
        values = []
        sounds = []
        for slot in (main, mate, rival):
            who = s == slot[a]
            values.extend(
                [count(who & shot), count(who & shot & (age < lo + 8)), count(who & harm), count((b == slot[a]) & harm)]
            )
            sounds.extend([count(who & step), count(who & step & (age < lo + 8))])
        for target in (main, mate):
            values.extend(
                [count(harm & (s == rival[a]) & (b == target[a])), count(harm & (s == target[a]) & (b == rival[a]))]
            )
        return np.column_stack(values), np.column_stack(sounds)

    fire, sound = matrix(0, 32)
    stale = matrix(8, 40)
    early = matrix(8, 32)
    swap = matrix(0, 32, True)
    return dict(
        cue=np.c_[fire, sound],
        fire=fire,
        step=sound,
        stale=np.column_stack(stale),
        early=np.column_stack(early),
        swap=np.column_stack(swap),
        pair_step=np.c_[fire, sound[:, :4]],
        rival_step=np.c_[fire, sound[:, 4:]],
        wrong_step=np.c_[fire, swap[1]],
        old_step=np.c_[fire, stale[1]],
    )


def design(z, q, x, old):
    r, t, v, j, f = [q[k] for k in ("r", "t", "v", "j", "f")]
    u = np.arange(len(r))
    alive = x[:, :, 5] > 0
    team = np.arange(10)[None, :] // 5 == j[:, None] // 5

    def totals(mask):
        count = mask.sum(1)
        return np.c_[count, (mask * x[:, :, 5]).sum(1), (mask * x[:, :, 7]).sum(1) / count, (mask * x[:, :, 6]).sum(1)]

    us = totals(team & alive)
    them = totals(~team & alive)
    actor, main, mate = x[u, v], x[u, j], x[u, f]
    gap, _ = line(actor, main, mate)
    stride = x[:, :, :3] - old[:, :, :3]

    def player(k):
        p = x[u, k]
        return np.c_[p[:, 6:12], p[:, 14], norm(stride[u, k])]

    def state(k):
        ray = body(actor) - eye(x[u, k])
        aim = abs(wrap(bearing(ray) - x[u, k, 3]))
        risk = abs(wrap(bearing(body(x[u, k]) - eye(actor)) - actor[:, 3]))
        return np.c_[player(k), np.log1p(norm(ray)), risk, risk <= 2, aim.clip(max=25), np.exp(-aim / 3), aim <= 10]

    base = np.c_[
        j // 5, us, them, (t - z["start"][r]) / 64, t >= z["plant"][r], q["active"], player(v), state(j), state(f)
    ]
    hp = x[u[:, None], np.c_[v, j, f], 5]
    health = np.c_[hp, hp <= 30, hp <= 50]
    both = np.c_[base, gap, health]
    projected, _ = line(move(actor, stride[u, v]), move(main, stride[u, j]), move(mate, stride[u, f]))
    motion = np.c_[both, projected, projected[:, 1] - gap[:, 1]]
    forms = dict(base=base, angle=np.c_[base, gap], health=np.c_[base, health], both=both, motion=motion)
    messages = cues(z, q)
    forms.update({name: np.c_[motion, info] for name, info in messages.items()})
    balance = dict(
        us=us[:, 0],
        them=them[:, 0],
        gear=us[:, 2],
        enemy=them[:, 2],
        pressure=hp[:, 0],
        pair_hp=hp[:, 1:].sum(1),
        gap=gap[:, 1],
        degrees=gap[:, 0],
        projection=projected[:, 1],
        shot=messages["fire"][:, 8],
        pair_shots=messages["fire"][:, 0] + messages["fire"][:, 4],
        steps=messages["step"][:, 0] + messages["step"][:, 2],
    )
    return forms, balance


def refit(models, y, group, cv, strict):
    p = {}
    names = list(y)
    truth = np.column_stack(list(y.values())).astype(float)
    for model, matrix in models.items():
        if not strict and model not in ("base", "both", "motion", "cue", "fire"):
            continue
        forecast = np.full_like(truth, np.nan)
        stage = np.full(len(truth), np.nan)
        for tr, te in cv:
            train, test = tr[group], te[group]
            assert np.isnan(forecast[test]).all() and not (train & test).any()
            left, right = scale(matrix, train, test)
            forecast[test] = expit(right @ logits(left, truth[train], steps=12))
            if model in ("motion", "cue"):
                beta = logits(left[y["live"][train]], y["spread"][train & y["live"], None].astype(float), steps=12)
                stage[test] = forecast[test, names.index("live")] * expit(right @ beta)[:, 0]
        assert np.isfinite(forecast).all()
        p[model] = dict(zip(names, forecast.T, strict=True))
        if model in ("motion", "cue"):
            assert np.isfinite(stage).all()
            p[model]["stage"] = stage
    return p


def assess(rows, d, q, y, clip, masks, p, split):
    tests = [
        ("angle", "base"),
        ("health", "base"),
        ("both", "angle"),
        ("both", "health"),
        ("both", "base"),
        ("motion", "both"),
        ("cue", "motion"),
        ("cue", "fire"),
        ("cue", "stale"),
        ("cue", "early"),
        ("cue", "swap"),
        ("fire", "motion"),
        ("step", "motion"),
        ("early", "motion"),
        ("cue", "wrong_step"),
        ("cue", "old_step"),
        ("cue", "rival_step"),
        ("cue", "pair_step"),
        ("pair_step", "fire"),
        ("rival_step", "fire"),
    ]
    n = len(clip["r"])
    active = q["active"]
    which = np.arange(len(active))
    scopes = dict(
        all=active,
        overlap=active & (which < n),
        quiet=~active,
        covered=np.isin(which, np.flatnonzero(masks["active_covered"])),
        first=np.isin(which, np.flatnonzero(masks["active_first_covered"])),
    )
    for scope, mask in scopes.items():
        if split != "strict" and scope in ("quiet", "first"):
            continue
        ci = bootstrap(d, q["r"][mask])

        def score(key, model, ref, head=None, mask=mask, scope=scope, ci=ci):
            obs = y[key][mask]
            prob = p[model][head or key][mask]
            baseline = p[ref][key][mask]
            loss = (obs - prob) ** 2
            old = (obs - baseline) ** 2
            rows.append(
                dict(
                    kind="score",
                    scope=scope,
                    split=split,
                    model=model,
                    ref=ref,
                    target=head or key,
                    n=mask.sum(),
                    observed=obs.mean(),
                    pred=prob.mean(),
                    score=loss.mean(),
                    base=old.mean(),
                    **ci(old - loss),
                )
            )

        for model, ref in tests:
            if model not in p or ref not in p:
                continue
            if scope == "first" and (model, ref) not in (("cue", "motion"), ("motion", "both")):
                continue
            for target in y:
                score(target, model, ref)
        for model in ("motion", "cue"):
            score("spread", model, model, "stage")
        if scope == "overlap":
            for target in ("counter", "double", "spread", "win"):
                print(
                    split,
                    target,
                    {
                        key: round(float(((val[target][mask] - y[target][mask]) ** 2).mean()), 6)
                        for key, val in p.items()
                    },
                    flush=True,
                )


def analyze(rows, d, q, y, features, mask, scope):
    exits = np.flatnonzero(mask & q["away"])
    hold = np.flatnonzero(mask & q["remain"])
    r = q["r"]
    for name, idx in (("exit", exits), ("hold", hold)):
        rows.append(
            dict(
                kind="counts",
                scope=scope,
                model=name,
                n=len(idx),
                rounds=len(np.unique(r[idx])),
                **{key: value[idx].sum() for key, value in y.items() if key != "residual"},
            )
        )
    if not len(exits) or not len(hold):
        return

    def close(name, distance):
        return abs(features[name][exits, None] - features[name][hold]) <= distance

    side = (q["j"][exits, None] // 5 == q["j"][hold] // 5) & (r[exits, None] != r[hold])
    counts = side & close("us", 0) & close("them", 0)
    economy = counts & close("gear", 1500) & close("enemy", 1500)
    hp = close("pressure", 25)
    angle = close("gap", 0.25)
    both = hp & angle
    diff = features["us"] - features["them"]
    relaxed = side & (diff[exits, None] == diff[hold]) & both
    rules = dict(
        raw=np.ones_like(side),
        economy=economy,
        angle=economy & angle,
        hp=economy & hp,
        both=economy & both,
        pair=economy & both & close("pair_hp", 50),
        prior=economy & both & (q["clear10"][exits, None] == q["clear10"][hold]),
        relaxed=relaxed,
    )
    for rule, links in rules.items():
        if scope not in ("active_covered", "active_all") and rule not in ("raw", "both", "relaxed"):
            continue
        i, k = links.any(1), links.any(0)
        l, b = exits[i], hold[k]
        links = links[i][:, k].astype(float)
        meta = dict(scope=scope, model=rule, n=len(l), comparison=len(b), exits=len(exits), holds=len(hold))
        if not len(l):
            rows.append(dict(kind="no_support", **meta))
            continue
        prior = (links / links.sum(1, keepdims=True)).mean(0)
        meta.update(effective=1 / (prior @ prior))
        if scope in ("active_covered", "active_all") and rule in ("raw", "both", "relaxed", "economy"):
            for key, val in features.items():
                left = val[l].mean()
                right = prior @ val[b]
                rows.append(dict(kind="balance", target=key, observed=left, base=right, gain=left - right, **meta))
        g, series = pd.factorize(d.series.iloc[r[np.r_[l, b]]])
        n = len(series)
        draws = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        w = draws[:, g[: len(l)]].astype(float)
        v = draws[:, g[len(l) :]].astype(float)
        reach = v @ links.T
        w *= reach > 0
        v *= (w / reach.clip(min=1)) @ links
        mass = w.sum(1)
        valid = mass > 0
        assert np.allclose(v.sum(1), mass)
        for key, val in y.items():
            if rule not in ("raw", "both", "relaxed") and key not in ("win", "residual"):
                continue
            left = val[l].mean()
            right = prior @ val[b]
            if min(len(l), len(b)) >= 5 and valid.sum() >= 4500:
                delta = (w @ val[l] - v @ val[b])[valid] / mass[valid]
                low, high = np.quantile(delta, [0.025, 0.975])
            else:
                low, high = np.nan, np.nan
            rows.append(
                dict(
                    kind="contrast",
                    target=key,
                    observed=left,
                    base=right,
                    gain=left - right,
                    low=low,
                    high=high,
                    series=n,
                    draws=valid.sum(),
                    **meta,
                )
            )


def examples(rows, d, q, y, p, stats):
    r, t = q["r"], q["t"]
    for scope, mask in dict(overlap=q["active"], covered=q["active"] & q["cover"]).items():
        for target in ("counter", "spread"):
            for cut in (0.25, 0.5, 0.7):
                prob = p["cue"][target][: len(r)]
                ix = first(r, t, prob, mask & (prob >= cut))
                if not len(ix):
                    continue
                hits = ix[y[target][ix]]
                rows.append(
                    dict(
                        kind="call",
                        scope=scope,
                        model="cue",
                        target=target,
                        cut=cut,
                        n=len(ix),
                        hits=len(hits),
                        miss=len(ix) - len(hits),
                        observed=len(hits) / len(ix),
                        pred=prob[ix].mean(),
                        rounds=len(np.unique(r[mask])),
                        lead=(0.125 if target == "spread" else np.median(q["hit_tick"][hits]) / 64)
                        if len(hits)
                        else np.nan,
                    )
                )
    mask = q["active"] & q["cover"]
    for target in ("counter", "spread"):
        change = p["cue"][target][: len(r)] - p["motion"][target][: len(r)]
        for pos in (True, False):
            idx = np.flatnonzero(mask & (y[target][: len(r)] == pos))
            i = idx[change[idx].argmax()]
            game = d.iloc[r[i]]
            print(
                target,
                pos,
                game.pair,
                game.series,
                game["map"],
                game["round"],
                t[i],
                "CT" if q["j"][i] >= 5 else "T",
                q["j"][i] % 5 + 1,
                q["f"][i] % 5 + 1,
                "rival",
                q["v"][i] % 5 + 1,
                {name: round(p[name][target][i].item(), 3) for name in ("motion", "cue")},
                {name: round(stats[name][i].item(), 3) for name in ("gap", "pressure", "shot", "pair_shots", "steps")},
                q["hit_tick"][i],
                int(y["win"][i]),
                flush=True,
            )


def main():
    d, z = load()
    rows = []
    clip, labels, q, x, old, y = population(d, z)
    masks = sample_masks(clip)
    models, stats = design(z, q, x, old)
    n = len(clip["r"])
    print(n, len(x), flush=True)
    group, plan = folds(d, q["r"])
    for split, cv in plan.items():
        p = refit(models, y, group, cv, split == "strict")
        assess(rows, d, q, y, clip, masks, p, split)
        if split == "strict":
            examples(rows, d, clip, y, p, stats)
            stats.update(expected=p["cue"]["win"], initial_clear=clip["clear10"].astype(float))
            outcomes = {key: labels[key] for key in ("win", "double", "reply", "safe", "clear")}
            outcomes["residual"] = labels["win"] - p["cue"]["win"][:n]
            for scope in (
                "active_all",
                "active_covered",
                "active_first_covered",
                "active_clear",
                "quiet_covered",
                "active_shared",
            ):
                analyze(rows, d, clip, outcomes, stats, masks[scope], scope)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
