"""Paired follow-up after a teammate death. Development only.

All ordered pairs of surviving helpers x and y at Cedarviewlink's first
8-tick grid after a teammate death, conditional on killer still alive
at pause. Each pair is scored before either response. Public roster and
shared friendly cues assumed. No hidden enemy inputs. A link is receiving
or dealing gun HP with the original killer by death+128 or round end.
This is a retrospective label. React denotes y's first gunfire after
x's link, with Y silent after pause up to that point. There is no
assumption of actual hearing, communication, intent or causation. Blind
uses Y only, no estimated sight at -16,-8,0 and no shots -23..0. Both
applies the same filter to X. Anonymous pulses follow Cedarview: other
players' step messages within 1100 or gunshots within 2000 units absent
any in-range friendly source in that bin. Static terrain probes toward
last reported target or teammate gaze ignore collisions on approach.

Tandem requires X link strictly before Y link, regardless of intervening
events. Fresh adds that Y has not fired through X's link. Cover requires
X link before Y trades the killer, even if Y contacted the killer earlier.
Alone means X dies linked without trading and no other helper links.
Scope is pair weighted unless noted. Adjacent deaths can overlap.

P predicts the joint outcome directly. Gate multiplies the frozen held
Cedarviewlink fire-mixture link probability for X by a conditional fit
using training X links only, applied to every test pair. Exclude both
teams, tournament and map. No held predictions trained on held outcomes
are fitted as inputs. Ridge models add Y state, projection, pair geometry
and cue activity to X and team context. Wrong substitutes the next Y
within death or self if no alternatives. Swap substitutes only pair
geometry, Rotate reverses sampled corridor indices for overlap. Prior
uses the third eight-tick pulse bin instead of the latest. Lag and
Reverse replace projected movement only.

Independent multiplies both individual link scores and splits order
evenly. Order learns X-first probability given two untied links in
training only, symmetrizing the reverse score. Balanced uses the same
ordering over the sum of Gate scores for both directions. Rank checks
held order accuracy retrospectively when both linked. Near refers to
distance to the deceased, Solo to the higher individual link score.
Pick instead fixes X and selects among at least two initially blind
Y helpers, comparing to nearest to X or the death marker, among others.

Positive gains favor model over reference. Alert uses highest score at
the earliest qualifying round pause. A counts hits, B mean forecast.
Half and Second count leads over 32 and 64 ticks to outcome, Onset over
32 to X link. First score fixes the highest Gate React pair at first
eligible pause. Timing is a retrospective contrast at the earliest
unique firearm contact among living helpers (+33..88), pairing nearest
blind Y when X contacts killer vs unrelated opponent, counting first
shots in adjacent half seconds. Matched pairs use projected overlap or
nearby angle instead, requiring held X link score >=.2. Adjust includes
Y aim and individual risk. Greedy matching uses distinct rounds within
series, map and side. Balance is imperfect and precision limited.

Coverage takes one record per death for 2+ helpers and unique earliest
link. Following conditions on that first helper dying to the original
killer within one second of teammate death with both another ally and
killer alive at that tick. Track those allies for one second or until
round end. Fresh means none of those survivors fired between pause and
the first helper death. Series bootstrap intervals hold models and
matches fixed. All comparisons exploratory.
"""

import numpy as np
import pandas as pd
from bayview16 import fit
from cedarview16 import first
from cedarviewlink16 import conditional
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from zephyrview16 import eye, unit


def load():
    d = development()[0]
    with np.load(OUT / "cedarviewlink-local.npz") as f:
        t = dict(f)
    _, g = np.unique(t["e"], return_inverse=True)
    by_event = np.searchsorted(g, g)[:, None] + np.arange(4)
    x, k = np.where(
        (by_event < np.searchsorted(g, g, side="right")[:, None]) & (by_event != np.arange(len(g))[:, None])
    )
    y = by_event[x, k]
    assert (x != y).all() and (g[x] == g[y]).all()
    peer = np.where(x == np.roll(x, -1), np.arange(len(x)) + 1, np.searchsorted(x, x))
    assert (x[peer] == x).all()
    u = dict(
        x=x,
        y=y,
        r=t["r"][x],
        e=t["e"][x],
        clock=t["clock"][x],
        choice=peer != np.arange(len(peer)),
        blind=t["blind"][y],
        both=t["blind"][x] & t["blind"][y],
    )
    tx, ty = t["delay"][x], t["delay"][y]
    lag = ty - tx
    f = t["fire"][y]
    wait = t["wait"][y]
    count = np.bincount(g, t["link"])[g[x]]
    tandem = (tx < ty) & (ty < 999)
    cover = (tx < wait) & (wait < 999)
    react = (tx < f) & (f < 999)
    lost = t["lost"][x]
    alone = lost & (count == 1)
    advanced = t["selfdeath"][x] < wait
    z = dict(
        tandem=tandem,
        react=react,
        cover=cover,
        alone=alone,
        orphan=lost & (ty == 999),
        clean=cover & ~t["dead"][y],
        after=cover & advanced,
        linked=t["link"][x],
        join=(tx < ty) & (ty < 999) & (lag <= 32),
        fresh=tandem & (f > tx),
        double=tandem & t["dead"][x] & t["dead"][y],
        back=tandem & (t["from_killer"][x] < 999),
        fast=react & (f - tx <= 32),
        call=tandem & (tx > 16) & (ty > 32),
        both_fire=(t["fire"][x] < f) & (f < 999),
    )
    for key, value in z.items():
        if key != "both_fire":
            assert not value[tx == 999].any()
    u.update(z)
    return d, t, g, u, z, peer


def design(t, g, u, peer):
    x, y = u["x"], u["y"]
    alt = y[peer]
    with np.load(OUT / "cedarviewlink-rays-local.npz") as f:
        for key in ("e", "i", "clock"):
            np.testing.assert_array_equal(t[key], f[key])
        ray = f["lanes"][:, :, :9]
        align = np.exp(-f["err"][:, :9] / 15)
    with np.load(OUT / "cedarview-cues-local.npz") as f:
        np.testing.assert_array_equal(f["e"][g], t["e"])
        sound = f["heard"][g, t["i"]]
        shots = f["shot"][g, t["i"]]
    z = read()
    pose = z["x"][t["e"], z["off"].searchsorted(t["age"]), t["i"]]
    prev = z["x"][t["e"], z["off"].searchsorted(t["age"] - 8), t["i"]]
    loc = eye(pose)
    vel = loc - eye(prev)
    danger = unit(t["aim"] - loc)

    def pool(v):
        return np.bincount(g, v)[g[x]]

    def norm(v):
        return np.linalg.norm(v, axis=1)

    def between(b):
        return (danger[x] * danger[b]).sum(1)

    u["gap"] = norm(loc[x] - loc[y])
    u["cross"] = np.rad2deg(np.arccos(between(y).clip(-1, 1)))
    shared = np.c_[
        np.ones(len(x)),
        t["i"][x] < 5,
        t["known"][x],
        t["allies"][x],
        t["foes"][x],
        pool(t["seen"]),
        pool(t["active"]),
        pool(t["ready"]),
        pool(t["step24"]),
        pool(t["gun24"]),
    ]
    near = np.exp(-t["gap"] / 500)

    def own(k):
        return np.c_[
            near[k],
            t["hp"][k] / 100,
            t["ready"][k],
            t["flash"][k],
            t["speed"][k] / 250,
            t["active"][k],
            t["quiet"][k],
            t["seen"][k],
            t["shared"][k],
            t["blind"][k],
            t["error"][k] / 180,
            t["gain"][k] / 60,
            t["turn"][k] / 60,
            t["wall"][k],
            t["arc"][k],
            shots[k].sum(1),
        ]

    def motion(k, b):
        lanes = ray[k, b : b + 2]
        return np.c_[lanes.mean(2), lanes.any(2), (lanes * align[k, None]).max(2)]

    def pair(k, b, flip=False):
        l = ray[x, 1]
        r = ray[k, b]
        if flip:
            r = r[:, ::-1]
        together = l & r
        confidence = (together * align[x] * align[k]).max(1)
        return np.c_[
            together.mean(1),
            together.any(1),
            confidence,
            (l & ~r).mean(1),
            ((~l) & r).mean(1),
            near[x] * near[k],
            between(k),
            np.exp(-norm(loc[x] - loc[k]) / 500),
            (unit(vel[x]) * unit(vel[k])).sum(1),
            t["seen"][x] * near[k],
            t["active"][x] * near[k],
            t["active"][k] * t["ready"][x],
            (l.any(1) & r.any(1)),
        ]

    def pulse(k, b):
        cue = sound[k, :, b]
        return np.c_[
            cue, cue * near[k, None], cue * t["forward"][k, None], cue * near[x, None], cue * t["active"][x, None]
        ]

    u["overlap"] = (ray[x, 1] & ray[y, 1]).mean(1)
    u["shared_now"] = (ray[x, 0] & ray[y, 0]).mean(1)
    u["delayed"] = (ray[x, 0] & ray[y, 1]).mean(1)
    base = np.c_[shared, own(x), motion(x, 1), pulse(x, 0)]
    mats = [base]
    forms = dict(base=np.arange(base.shape[1]))

    def add(key, parent, w):
        start = sum(m.shape[1] for m in mats)
        forms[key] = np.r_[forms[parent], start : start + w.shape[1]]
        mats.append(w)

    add("state", "base", own(y))
    add("moving", "state", motion(y, 1))
    add("pair", "moving", pair(y, 1))
    add("swap", "moving", pair(alt, 1))
    add("rotate", "moving", pair(y, 1, True))
    add("p", "pair", pulse(y, 0))
    add("prior", "pair", pulse(y, 2))
    add("other", "pair", pulse(alt, 0))
    add("lag", "state", np.c_[motion(y, 5), pair(y, 5), pulse(y, 0)])
    add("reverse", "state", np.c_[motion(y, 3), pair(y, 3), pulse(y, 0)])
    add("wrong", "base", np.c_[own(alt), motion(alt, 1), pair(alt, 1), pulse(alt, 0)])
    return np.column_stack(mats), forms


def solve():
    d, t, g, u, y, peer = load()
    m, forms = design(t, g, u, peer)
    target = np.column_stack(list(y.values())).astype(float)
    raw = fit(d, u["r"], m, target, forms)
    p = {name: dict(zip(y, values.T, strict=True)) for name, values in raw.items()}
    q = conditional(d, u["r"], m, forms, target, u["linked"], [*forms.keys(), "freq"])
    first_prob = t["fire_link"][u["x"]]
    keys = [name for name in y if name not in ("both_fire", "linked")]
    for model, values in q.items():
        name = "gate" if model == "p" else "gate_" + model
        p[name] = {k: first_prob * v for k, v in zip(y, values.T, strict=True) if k in keys}
    for model in ("p", "gate", "gate_wrong", "gate_base"):
        u.update({model + "_" + k: v for k, v in p[model].items()})
    u["independent"] = t["fire_link"][u["x"]] * t["fire_link"][u["y"]] / 2
    u["start"] = first_prob
    orders(d, t, u, m, forms, y, p)
    np.savez_compressed(OUT / "sumacview-local.npz", **u)
    return d, t, u, y, p


def results(d, t, u, y, p, rows):
    x, z = u["x"], u["y"]
    p["independent"] = {"tandem": u["independent"]}
    pairs = [
        ("gate", "p"),
        ("gate", "gate_base"),
        ("gate", "gate_state"),
        ("gate", "gate_wrong"),
        ("gate", "gate_pair"),
        ("gate", "gate_other"),
        ("gate", "gate_prior"),
        ("gate", "gate_lag"),
        ("gate", "gate_reverse"),
        ("gate_pair", "gate_rotate"),
        ("gate_pair", "gate_swap"),
        ("gate_pair", "gate_moving"),
        ("gate", "independent"),
    ]
    scope = u["blind"]
    ids = np.flatnonzero(scope)
    first_ix = ids[first(u["r"][ids], u["clock"][ids], p["gate"]["react"][ids])]
    for name, k in dict(
        blind=ids, both=np.flatnonzero(u["both"]), first=first_ix, choice=np.flatnonzero(scope & u["choice"])
    ).items():
        boot = bootstrap(d, u["r"][k])
        for model, ref in pairs:
            if name in ("first", "both") and ref not in ("p", "gate_wrong", "independent"):
                continue
            if name == "choice" and ref not in ("gate_wrong", "gate_other", "gate_swap"):
                continue
            for label in ("react", "tandem", "cover", "alone", "fresh"):
                if label not in p[ref]:
                    continue
                if label == "alone" and name not in ("first",):
                    continue
                a = (p[model][label][k] - y[label][k]) ** 2
                b = (p[ref][label][k] - y[label][k]) ** 2
                rows.append(
                    dict(
                        test="score",
                        scope=name,
                        label=label,
                        n=len(k),
                        model=model,
                        ref=ref,
                        rate=y[label][k].mean(),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )
    for label, cuts, delay in [
        ("react", [0.1, 0.15, 0.2, 0.25], t["fire"][z]),
        ("tandem", [0.075, 0.10, 0.15], t["delay"][z]),
        ("fresh", [0.10], t["delay"][z]),
        ("cover", [0.04, 0.075], t["wait"][z]),
        ("alone", [0.15, 0.2], t["selfdeath"][x]),
        ("call", [0.075], t["delay"][z]),
    ]:
        for name, valid in dict(blind=scope, both=u["both"]).items():
            for model in ("gate", "p"):
                values = p[model][label]
                for cut in cuts:
                    ix = np.flatnonzero(valid & (values >= cut))
                    if len(ix) < 20:
                        continue
                    k = ix[first(u["r"][ix], u["clock"][ix], values[ix])]
                    h = k[y[label][k]]
                    lead = delay[h]
                    rows.append(
                        dict(
                            test="alert",
                            scope=name,
                            model=model,
                            cut=cut,
                            label=label,
                            n=len(k),
                            rate=len(h) / len(k),
                            a=len(h),
                            b=values[k].mean(),
                            lead=np.median(lead) / 64 if len(h) else np.nan,
                            half=(lead > 32).sum(),
                            second=(lead > 64).sum(),
                            onset=(t["delay"][x[h]] > 32).sum(),
                            won=t["won"][x[k]].mean(),
                            tandem=u["tandem"][k].sum(),
                            cover=u["cover"][k].sum(),
                            alone=u["alone"][k].sum(),
                            **boot_for(d, u, k, y[label][k] - values[k]),
                        )
                    )


def boot_for(d, u, k, delta):
    return bootstrap(d, u["r"][k])(delta)


def compare(d, u, rows, test, scope, left, right, variables):
    if len(left) < 8:
        return
    boot = bootstrap(d, u["r"][left])
    for label, val in variables.items():
        a, b = val[left].astype(float), val[right].astype(float)
        rows.append(dict(test=test, scope=scope, label=label, n=len(a), a=a.mean(), b=b.mean(), **boot(a - b)))


def assignment(d, t, u, y, p, rows):
    # X already chosen; compare which second helper would share contact.
    # No outcome, even X's link, enters the selection or score ordering.
    x, z = u["x"], u["y"]
    valid = np.flatnonzero(u["blind"])

    def pick(v):
        return valid[first(x[valid], np.zeros(len(valid)), v[valid])]

    choices = np.bincount(x[valid], minlength=len(t["r"]))
    for label in ("react", "tandem", "cover"):
        top = pick(p["gate"][label])
        selected = choices[x[top]] > 1
        for name, reference in dict(
            near=-u["gap"],
            marker=-t["gap"][z],
            solo=t["fire_link"][z],
            wrong=p["gate_wrong"][label],
            direct=p["p"][label],
        ).items():
            other = pick(reference)
            np.testing.assert_array_equal(x[top], x[other])
            for scope, mask in dict(all=selected, linked=selected & u["linked"][top]).items():
                a = top[mask]
                b = other[mask]
                vals = y[label].astype(float)
                rows.append(
                    dict(
                        test="pick",
                        model="gate",
                        ref=name,
                        label=label,
                        scope=scope,
                        n=len(a),
                        a=vals[a].mean(),
                        b=vals[b].mean(),
                        differ=(a != b).sum(),
                        **boot_for(d, u, a, vals[a] - vals[b]),
                    )
                )


def timing(d, t, u, rows):
    # Choose the earliest uniquely contacting helper. Match a clock
    # where X's first contact was with the killer to one involving a
    # different opponent, comparing Y's shot incidence on either side.
    x, z = u["x"], u["y"]
    _, g = np.unique(t["e"], return_inverse=True)
    start = np.full(g.max() + 1, 999)
    np.minimum.at(start, g, t["exchange"])
    tied = np.bincount(g, weights=(t["exchange"] == start[g]))[g[x]] > 1
    when = t["exchange"][x]
    at = (when == start[g[x]]) & ~tied & u["blind"] & (when > 32) & (when <= 88)
    # Nearest eligible friendly in each case, never the actual responder.
    eligible = np.flatnonzero(at)
    chosen = eligible[first(u["e"][eligible], when[eligible], -u["gap"][eligible])]
    same = when == t["delay"][x]
    before = (t["fire"][z] <= when) & (t["fire"][z] > when - 32)
    post = (t["fire"][z] > when) & (t["fire"][z] <= when + 32)
    diff = post.astype(float) - before
    code = d.groupby(["series", "map"]).ngroup().to_numpy()[u["r"]] * 2 + (t["i"][x] < 5)
    primary = chosen[same[chosen]]
    control = chosen[~same[chosen]]
    i, j = np.where(code[primary, None] == code[control])
    a, b = primary[i], control[j]
    m = np.c_[
        when / 13, u["gap"] / 450, t["speed"][z] / 150, t["gap"][z] / 600, t["fire_link"][z] / 0.23, t["ready"][z]
    ]
    dist = np.linalg.norm(m[a] - m[b], axis=1)
    used = set()
    pick = []
    for q in np.argsort(dist, kind="stable"):
        if dist[q] > 2.5:
            break
        ra, rb = u["r"][a[q]], u["r"][b[q]]
        if ra == rb or ra in used or rb in used:
            continue
        used.update((ra, rb))
        pick.append(q)
    fields = dict(
        before=before,
        post=post,
        change=diff,
        delay=when,
        gap=u["gap"],
        motion=t["speed"][z],
        prior=t["fire_link"][z],
        shot=t["engaged"][z],
        same=t["link"][z],
        trade=t["trade"][z],
        win=t["won"][z],
    )
    for desc, lim in [("loose", 2.5), ("tight", 1.7)]:
        use = np.asarray(pick)[dist[pick] <= lim]
        compare(d, u, rows, "timing", desc, a[use], b[use], fields)


def orders(d, t, u, m, forms, y, p):
    """Two-stage pair model, forcing X and Y order scores to sum to one.

    Train ordering on untied double links in training only. Multiply
    by product of held single-role risks or by symmetrized predicted
    paired risk. Use actual double links solely for retrospective QA.
    """
    x, z = u["x"], u["y"]
    code = x * 10 + t["i"][z]
    flip = np.searchsorted(code, z * 10 + t["i"][x])
    np.testing.assert_array_equal(flip[flip], np.arange(len(x)))
    np.testing.assert_array_equal(x[flip], z)
    both = y["tandem"] | y["tandem"][flip]
    assert both.sum() == 2 * y["tandem"].sum()
    values = y["tandem"][:, None].astype(float)
    rank = conditional(d, u["r"], m, forms, values, both, ["p", "moving", "state", "wrong"])
    prob = p["gate"]["tandem"]
    anypair = np.minimum(1, prob + prob[flip])
    u["either"] = both
    u["either_score"] = anypair
    for name, raw in rank.items():
        q = 0.5 + 0.5 * (raw[:, 0] - raw[flip, 0])
        np.testing.assert_allclose(q + q[flip], 1)
        p["order_" + name] = {"tandem": q * u["independent"] * 2}
        if name == "p":
            u["who_first"] = q
            u["order_tandem"] = p["order_p"]["tandem"]
            u["balanced"] = anypair * q
            p["balanced"] = {"tandem": u["balanced"]}
    for name in ("near", "active"):
        a = t["gap"][x] if name == "near" else ~t["active"][x]
        b = a[flip]
        p["order_" + name] = {"tandem": u["independent"] * (1 + 0.5 * ((a < b).astype(float) - (a > b)))}


def ordered_results(d, t, u, y, p, rows):
    x, z = u["x"], u["y"]
    for scope, ok in dict(blind=u["blind"], both=u["both"], all=x >= 0).items():
        k = np.flatnonzero(ok)
        boot = bootstrap(d, u["r"][k])
        for model, ref in (
            ("order_p", "independent"),
            ("order_p", "gate"),
            ("order_p", "order_moving"),
            ("order_p", "order_wrong"),
            ("order_p", "order_active"),
            ("order_p", "order_near"),
            ("balanced", "order_p"),
            ("balanced", "gate"),
        ):
            a = (p[model]["tandem"][k] - y["tandem"][k]) ** 2
            b = (p[ref]["tandem"][k] - y["tandem"][k]) ** 2
            rows.append(
                dict(
                    test="score",
                    scope=scope,
                    model=model,
                    ref=ref,
                    label="tandem",
                    n=len(k),
                    rate=y["tandem"][k].mean(),
                    a=a.mean(),
                    b=b.mean(),
                    **boot(b - a),
                )
            )
        # One orientation per unordered pair, including Y blind.
        unique = ok & ((x < z) | ((scope == "blind") & ~t["blind"][x]))
        h = np.flatnonzero(unique & u["either"])
        left = u["who_first"][h]
        right = y["tandem"][h]
        score = np.where(left > 0.5, right, np.where(left < 0.5, ~right, 0.5)).astype(float)
        for name, value in dict(
            chance=np.full(len(h), 0.5),
            near=t["gap"][x[h]] < t["gap"][z[h]],
            active=np.where(t["active"][x[h]] == t["active"][z[h]], 0.5, t["active"][x[h]]),
            solo=t["fire_link"][x[h]] > t["fire_link"][z[h]],
        ).items():
            other = 0.5 + (0.5 - value.astype(float)) * (1 - 2 * right.astype(float))
            rows.append(
                dict(
                    test="rank",
                    scope=scope,
                    label="tandem",
                    model="order_p",
                    ref=name,
                    n=len(h),
                    a=score.mean(),
                    b=other.mean(),
                    **boot_for(d, u, h, score - other),
                )
            )
        for model, estimate in dict(
            order=u["order_tandem"], independent=u["independent"], balanced=u["balanced"], either=u["either_score"]
        ).items():
            for cut in (0.10, 0.15):
                ix = np.flatnonzero(ok & (estimate >= cut))
                if not len(ix):
                    continue
                h = ix[first(u["r"][ix], u["clock"][ix], estimate[ix])]
                truth = u["either"] if model == "either" else u["tandem"]
                hit = h[truth[h]]
                lag = np.maximum(t["delay"][x[hit]], t["delay"][z[hit]])
                rows.append(
                    dict(
                        test="alert",
                        scope=scope,
                        label="either" if model == "either" else "tandem",
                        model=model,
                        cut=cut,
                        n=len(h),
                        rate=len(hit) / len(h),
                        a=len(hit),
                        b=estimate[h].mean(),
                        lead=np.median(lag) / 64 if len(hit) else np.nan,
                        half=(lag > 32).sum(),
                        second=(lag > 64).sum(),
                        **boot_for(d, u, h, truth[h] - estimate[h]),
                    )
                )


def matched(d, t, u, p, rows):
    """Match a forecastable pair with and without a cover opportunity."""
    x, z = u["x"], u["y"]
    group = d.groupby(["series", "map"]).ngroup().to_numpy()[u["r"]]
    code = (group * 2 + (t["i"][x] < 5)) * 2 + t["known"][x]
    valid = u["blind"] & (u["start"] >= 0.20)
    m = np.column_stack(
        [
            u["gap"] / 260,
            t["gap"][z] / 375,
            u["start"] / 0.16,
            t["speed"][z] / 130,
            t["ready"][z],
            t["hp"][z] / 60,
            t["kit_won"][x] / 0.21,
        ]
    )
    fields = dict(
        gap=u["gap"],
        speed=t["speed"][z],
        health=t["hp"][z],
        aim=t["error"][z],
        start=u["start"],
        prior=t["fire_link"][z],
        react=u["react"],
        tandem=u["tandem"],
        cover=u["cover"],
        alone=u["alone"],
        lost=t["lost"][x],
        danger=t["lost"][z],
        won=t["won"][x],
        residual=u["tandem"] - p["gate_moving"]["tandem"],
    )
    for name, scope, role in [
        ("open", t["arc"][z] == 0, t["opening"][z]),
        ("shared", t["arc16"][x] > 0, u["overlap"] > 0),
        ("adjust", t["arc16"][x] > 0, u["overlap"] > 0),
        ("narrow", u["gap"] <= 450, u["cross"] < 25),
    ]:
        on = np.flatnonzero(valid & scope & role)
        off = np.flatnonzero(valid & scope & ~role)
        i, j = np.where(code[on, None] == code[off])
        a, b = on[i], off[j]
        factors = m
        if name == "adjust":
            factors = np.c_[m, t["error"][z] / 45, t["fire_link"][z] / 0.12, t["gap"][x] / 300]
        dist = np.linalg.norm(factors[a] - factors[b], axis=1)
        picked = set()
        pairs = []
        for k in np.argsort(dist, kind="stable"):
            if dist[k] > 2.3:
                break
            ra, rb = u["r"][a[k]], u["r"][b[k]]
            if ra == rb or ra in picked or rb in picked:
                continue
            pairs.append(k)
            picked.update((ra, rb))
        for caliper in (1.5, 2.3):
            ix = np.asarray(pairs)[dist[pairs] <= caliper]
            compare(d, u, rows, "matched", name + str(caliper), a[ix], b[ix], fields)


def coverage(d, t, u, rows):
    # One original death, at least two helpers, one unique first link.
    x, z = u["x"], u["y"]
    _, g = np.unique(t["e"], return_inverse=True)
    start = np.full(g.max() + 1, 999)
    np.minimum.at(start, g, t["delay"])
    tied = np.bincount(g, weights=t["delay"] == start[g])[g[x]] > 1
    use = (start[g[x]] == t["delay"][x]) & ~tied & u["linked"]

    def one(v):
        return np.bincount(g[x], weights=v & use) > 0

    firstx = np.flatnonzero(use)
    ix = firstx[np.unique(g[x[firstx]], return_index=True)[1]]
    for name, flag in dict(
        all=use,
        lost=t["lost"][x],
        hit_first=t["from_killer"][x] < t["answer"][x],
        dealt_first=t["answer"][x] < t["from_killer"][x],
        trade=t["trade"][x],
        no_trade=~t["trade"][x],
        late=t["delay"][x] > 64,
    ).items():
        sel = ix[flag[ix]]
        events = g[x[sel]]
        variables = {
            key: one(u[key])[events] for key in ("react", "tandem", "fresh", "join", "cover", "after", "alone")
        }
        variables["other_fire"] = one(t["engaged"][z])[events]
        variables["won"] = t["won"][x[sel]]
        boot = bootstrap(d, u["r"][sel])
        for key, w in variables.items():
            rows.append(
                dict(
                    test="coverage",
                    scope=name,
                    label=key,
                    n=len(sel),
                    a=int(w.sum()),
                    rate=w.mean(),
                    **boot(w.astype(float)),
                )
            )


def after_death(d, t, u, rows):
    """Retrospective time-at-risk audit, not an input to forecasts.

    At X's death by the original killer, require killer and at least one
    other ally alive at that tick with >=64 ticks to original deadline.
    Check actual events through +64, including repeat shots and second
    contacts. Never condition on either side surviving future ticks.
    """
    x = u["x"]
    ev = np.load(OUT / "popfire-local.npz")["events"]
    dead = ev[(ev[:, 5] == 1) & (ev[:, 3] >= 0)]
    fall = np.full((len(d), 10), 10**8)
    killer = np.full((len(d), 10), -1)
    fall[dead[:, 0], dead[:, 3]] = dead[:, 1]
    killer[dead[:, 0], dead[:, 3]] = dead[:, 2]
    _, g = np.unique(t["e"], return_inverse=True)
    start = np.full(g.max() + 1, 999)
    np.minimum.at(start, g, t["delay"])
    tied = np.bincount(g, weights=t["delay"] == start[g]) > 1
    ix = np.unique(x)
    ix = ix[(start[g[ix]] == t["delay"][ix]) & ~tied[g[ix]] & t["other"][ix] & t["lost"][ix]]
    out = []
    keep = []
    for w in ix:
        r, j = t["r"][w], t["j"][w]
        src = killer[r, j]
        death = fall[r, t["i"][w]]
        if death > t["death"][w] + 64 or fall[r, src] <= death:
            continue
        allies = (np.arange(10) // 5 == j // 5) & (fall[r] > death)
        if not allies.any():
            continue
        a, b = np.searchsorted(ev[:, 0], [r, r + 1])
        _, tick, att, vic, gun, kind, hp = ev[a:b].T
        after = (tick > death) & (tick <= death + 64)
        fire = (gun == 1) & (kind == 2) & (att >= 0) & allies[att]
        damage = (gun == 1) & (kind == 0) & (hp > 0) & (att >= 0) & (vic >= 0)
        deal = damage & allies[att] & (vic == src)
        hurt = damage & (att == src) & allies[vic]
        result = (gun == 1) & (kind == 1) & (vic == src) & (att >= 0) & allies[att] & (fall[r, att] > tick)
        earlier = (tick > t["clock"][w]) & (tick <= death)
        out.append(
            dict(
                recent=(fire & earlier).any(),
                fire=(fire & after).any(),
                touched=((deal | hurt) & after).any(),
                exchange=((deal | hurt) & (after | earlier)).any(),
                answer=(deal & after).any(),
                hurt=(hurt & after).any(),
                trade=(result & after).any(),
                won=t["won"][w],
            )
        )
        keep.append(w)
    q = pd.DataFrame(out)
    for scope, mask in dict(all=np.ones(len(q), bool), fresh=~q.recent.to_numpy(), prior=q.recent.to_numpy()).items():
        boot = bootstrap(d, t["r"][np.asarray(keep)[mask]])
        for name in q:
            val = q[name].to_numpy()[mask]
            rows.append(
                dict(
                    test="following",
                    scope=scope,
                    n=len(val),
                    label=name,
                    a=val.sum(),
                    rate=val.mean(),
                    **boot(val.astype(float)),
                )
            )


def main():
    d, t, u, y, p = solve()
    rows = []
    results(d, t, u, y, p, rows)
    assignment(d, t, u, y, p, rows)
    timing(d, t, u, rows)
    ordered_results(d, t, u, y, p, rows)
    matched(d, t, u, p, rows)
    coverage(d, t, u, rows)
    after_death(d, t, u, rows)
    pd.DataFrame(rows).to_csv(OUT / "sumacview.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
