"""Vanadinite. Which follow-up shots beat the rival's next discharge?

Development, spectator analysis only. Start from all gun hits in
development rounds. Use one anchor per shooter, rival and tick after
32 ticks with no gun damage by this shooter to this rival. Require a
shooter discharge on that tick, both players alive and the round open
after it. Exclude a rival discharge on the same tick since order is
unresolved. Keep the rival's last discharge within eight ticks or a
different teammate they gun-damaged within 32 ticks who remains alive.
Support uses the latest such living teammate (lowest slot on ties).
Otherwise the shooter is the focal player. Fresh support means no prior
shooter discharge within 32 ticks. Multiple contests may share a round.

Within 16 ticks after a nonlethal hit, Beat means the same shooter
gun-kills the rival on a logged discharge tick strictly before the next rival firearm discharge.
Tie means a discharge on that kill tick. Late means the rival discharged
first. A rival can fire at anyone. A missing return does not establish
that a shot was prevented. Also score any earlier team gun kill, rival
discharge by 2 or 8 ticks, shooter discharge by 8, rival gun damage to
the focal within 16, survival to 32 ticks or round end and round win.
Use 64 ticks per second. Some associations are mechanical, especially
conditioning on death or survival. These observations cannot identify
an intervention, intent, audibility or an unseen enemy in player advice.

The last observed interval is a cadence proxy. Project the rival's
next discharge using the last gap minus age of its most recent shot.
Reject gaps outside 2..12 ticks and overdue projections. Compare
forecasts using prior state and recency, the rival's latest interval,
the shooter's cadence, both clocks and explicit time remaining. Controls
use a fixed six ticks, the previous interval, or swap shooter and rival
gaps while retaining their own recency. No actual future shot details
or weapon identities enter features. Health proxy subtracts logged
damage through reading from 100 and clips to 0..100. Prior gun cadence
may encode equipment and recoil. This is not engine timing.

Recency includes age thresholds and counts. History also uses exact
age indicators. Both adds the last two rival gaps and previous shooter
gap. Race adds remaining-time indicators and the ordering relative
to the shooter's last gap. Stage forecasts Beat by multiplying the
probability of shooting first by the conditional probability of Beat
among those shooting first, training only. For safe and win, average
scenarios for Beat, firing first without Beat and all other cases.
A follow-up Cycle tests the last two intervals for return timing.
When successive gaps differ by at most one tick, add indicators for
whether the rival is due now and when the next shot falls relative to
the two-tick deadline. Rotate shifts this extra phase by one tick.
Contrasts compare earlier or later predicted discharges and repeat
using residuals from the held Both model. These descriptive comparisons
are not causal. Primary compare Race against History for Beat. Also compare
predicted rival discharge within two ticks and combined survival. Check
overlap with Pyromorphite's threatened subset by shooter, rival, round
and hit tick, retaining Vanadinite's focal definition. These nested
subsets are descriptive and not independent replications. Strict excludes both teams, tournament and map. Teams
permits the map. Maps excludes only map. Brier reductions use 5000
whole series resamples at fixed forecasts. Replay times are absolute
and slots one-based. Exploratory comparisons.
"""

import numpy as np
import pandas as pd
from pyromorphiteview16 import OUT, align, assemble, bootstrap, first, folds, load, logits, read, scale, target, window
from scipy.special import expit

FILE = OUT / "vanadiniteview.csv"


def code(r, t, j, v):
    return ((r * 10 + j) * 10 + v) * 10**7 + t


def extract(d, z, rows):
    raw = z["raw"]
    rr, tick, src, dst, gun, event, hp = raw.T
    valid = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1) & (event == 0) & (hp > 0)
    _, idx = np.unique(code(rr[valid], tick[valid], src[valid], dst[valid]), return_index=True)
    r, t, j, v = [x[valid][idx] for x in (rr, tick, src, dst)]
    n = len(r)
    # Window edges include t-64 and t+32.
    a, e = window(raw, r, t - 65, 97)
    _, at, s, b, g, k, h = e.T
    dt = at - t[a]
    shot = (g == 1) & (k == 2)
    damage = (g == 1) & (k == 0) & (h > 0) & (s >= 0) & (b >= 0) & (s // 5 != b // 5)
    prior = (dt < 0) & (dt >= -32)

    def count(mask):
        return np.bincount(a[mask], minlength=n)

    def any_case(mask):
        return count(mask) > 0

    def since(mask):
        out = np.full(n, 999)
        np.minimum.at(out, a[mask], -dt[mask])
        return out

    def delay(mask):
        out = np.full(n, 999)
        use = mask & (dt > 0)
        np.minimum.at(out, a[use], dt[use])
        return out

    outgoing = s == j[a]
    opposing = s == v[a]
    same = outgoing & (b == v[a])
    active = (z["fall"][r, j] > t) & (z["fall"][r, v] > t) & (z["end"][r] > t)
    trigger = any_case(shot & outgoing & (dt == 0))
    prior_damage = any_case(damage & same & prior)
    unordered = any_case(shot & opposing & (dt == 0))
    recent = since(shot & opposing & (dt < 0)) <= 8
    candidate = damage & opposing & prior & (b != j[a]) & (z["fall"][r[a], b.clip(min=0)] > t[a])
    last = since(candidate)
    support = last <= 32
    who = np.full(n, 10)
    at_last = candidate & (-dt == last[a])
    np.minimum.at(who, a[at_last], b[at_last])
    focal = np.where(support, who, j)
    assert ((focal >= 0) & (focal < 10) & (focal // 5 == j // 5)).all()
    eligible = active & trigger & ~prior_damage & ~unordered & (recent | support)
    rows.append(
        dict(
            kind="selection",
            scope="all",
            n=n,
            opening=(~prior_damage).sum(),
            active=active.sum(),
            tied=unordered.sum(),
            retained=eligible.sum(),
        )
    )

    def cadence(flag):
        before = shot & flag & (dt < 0)
        newest = since(before)
        second = since(before & (-dt > newest[a]))
        third = since(before & (-dt > second[a]))
        return newest, second, third

    ar, ap, _ = cadence(outgoing)
    vr, vp, vo = cadence(opposing)
    ag = ar
    vg = vp - vr
    earlier = vo - vp
    late_actor = ar >= 33
    # Per-victim cumulative damage strictly through the anchor tick.
    injury = (dst >= 0) & (event == 0) & (hp > 0)
    key = (rr[injury] * 10 + dst[injury]) * 10**7 + tick[injury]
    order = np.argsort(key)
    key = key[order]
    total = np.r_[0, hp[injury][order].cumsum()]

    def health(person):
        base = (r * 10 + person) * 10**7
        lower = key.searchsorted(base)
        upper = key.searchsorted(base + t, side="right")
        return (100 - total[upper] + total[lower]).clip(0, 100)

    own_hp = health(j)
    rival_hp = health(v)
    f_hp = health(focal)
    dealt = damage & same & (dt == 0)
    points = np.bincount(a[dealt], h[dealt], minlength=n)
    by = z["by"][r, v]
    death = z["fall"][r, v] - t
    gun_kill = any_case(shot & (dt == death[a]) & (s == by[a]) & (s >= 0))
    raw_kill = (by == j) & (death <= 16) & (death > 0)
    fatal = raw_kill & gun_kill
    rows[0]["unpaired"] = (eligible & raw_kill & ~gun_kill).sum()
    rival_shot = delay(shot & opposing)
    ours = delay(shot & outgoing)
    beat = fatal & (death < rival_shot)
    tie = fatal & (death == rival_shot)
    late = fatal & (death > rival_shot)
    np.testing.assert_array_equal(beat | tie | late, fatal)
    assert (ours[eligible & fatal] <= death[eligible & fatal]).all()
    team = gun_kill & (by >= 0) & (by // 5 == j // 5) & (death <= 16) & (death > 0) & (death < rival_shot)
    loss = z["fall"][r, focal] - t
    actor_loss = z["fall"][r, j] - t
    active_f = loss > 32
    harm = delay(opposing & damage & (b == focal[a]))
    faster = (ours < rival_shot) & (ours <= 16)
    assert (beat[eligible] <= faster[eligible]).all()
    y = dict(
        beat=beat,
        tie=tie,
        late=late,
        fatal=fatal,
        team=team,
        return2=rival_shot <= 2,
        return8=rival_shot <= 8,
        fast=ours <= 8,
        first=faster,
        hurt=harm <= 16,
        safe=active_f,
        saved=active_f & beat,
        shooter_safe=actor_loss > 32,
        win=d.win.to_numpy()[r] != j // 5,
    )
    live = z["fall"][r] > t[:, None]
    us = j[:, None] // 5 == np.arange(10)[None, :] // 5
    base = np.c_[
        j // 5,
        (t - z["start"][r]) / 64,
        t >= z["plant"][r],
        (live & us).sum(1),
        (live & ~us).sum(1),
        own_hp,
        rival_hp,
        f_hp,
        points,
        rival_hp <= points,
        rival_hp <= 25,
        rival_hp <= 40,
        support,
        last.clip(max=40),
        late_actor,
        recent,
        count(opposing & shot & prior),
        count(outgoing & shot & prior),
        count(opposing & damage & prior),
        count(outgoing & damage & prior),
        count(opposing & damage & prior & (b == j[a])),
        count(prior & damage & (b == v[a])),
        vr.clip(max=32),
        np.exp(-vr / 6),
        vr <= 2,
        vr <= 4,
        vr <= 6,
        ar.clip(max=32),
        np.exp(-ar / 6),
        ar <= 4,
        ar <= 6,
    ]
    q = dict(
        r=r,
        t=t,
        j=j,
        v=v,
        f=focal,
        support=support,
        fresh=late_actor,
        recent=recent,
        ag=ag,
        vg=vg,
        earlier=earlier,
        age=vr,
        our=ours,
        rival=rival_shot,
        die=death,
        rival_hp=rival_hp,
        hit_hp=points,
        loss=loss,
        actor_prior=ap - ar,
    )

    def subset(values):
        return {k: v[eligible] for k, v in values.items()}

    return subset(q), subset(y), base[eligible]


def pulse(q, x):
    ag, vg, prior, old, age = [q[k] for k in ("ag", "vg", "actor_prior", "earlier", "age")]

    def usable(gap):
        return (gap >= 2) & (gap <= 12)

    def interval(gap):
        return np.c_[usable(gap), gap[:, None] == np.arange(2, 13)]

    current = usable(vg)
    actor = usable(ag)
    valid = current & (vg > age)
    both = actor & valid
    due = vg - age
    history = np.c_[x, interval(ag), age[:, None] == np.arange(1, 9)]
    own = np.c_[history, interval(prior), actor & usable(prior) & (abs(prior - ag) <= 1)]
    rival = np.c_[history, interval(vg), interval(old), current & usable(old) & (abs(old - vg) <= 1)]
    clocks = np.c_[own, interval(vg), interval(old), current & usable(old) & (abs(old - vg) <= 1)]

    def project(v, a):
        remain = v - age
        ok = usable(v) & (remain > 0)
        known = ok & usable(a)
        return np.c_[
            ok,
            ok & (remain <= 1),
            ok & (remain <= 2),
            ok & (remain <= 3),
            ok & (remain <= 4),
            ok & (remain <= 6),
            known,
            known & (a < remain),
            known & (a == remain),
            known & (a <= remain + 1),
            known & (a >= remain + 2),
            known * (remain - a).clip(-6, 6),
        ]

    forms = dict(
        recency=x,
        history=history,
        own=own,
        rival=rival,
        both=clocks,
        race=np.c_[clocks, project(vg, ag)],
        stale=np.c_[clocks, project(old, ag)],
        fixed=np.c_[clocks, project(np.full(len(age), 6), ag)],
        swap=np.c_[clocks, project(ag, vg)],
    )

    def phase(shift):
        pair = current & usable(old) & (abs(old - vg) <= 1)
        mean = np.where(pair, (vg + old) / 2, vg)
        rem = mean - age + shift
        return np.c_[
            current & (rem == 0),
            current & ((rem >= 0) & (rem <= 2)),
            pair & (rem == 0.5),
            pair & (rem == 1.5),
            pair & (rem == 2.5),
            pair & (rem == 3.5),
            pair & (rem >= 0) & (rem <= 2),
            current & (rem == 1),
            current & (rem == 2),
            current & (rem == 3),
        ]

    forms.update(cycle=np.c_[forms["race"], phase(0)], rotate=np.c_[forms["race"], phase(1)])
    q.update(
        due=due,
        valid=valid,
        both=both,
        actor=actor,
        early=valid & (due <= 2),
        later=valid & (due >= 3),
        ahead=both & (ag < due),
        behind=both & (ag > due),
        stable=valid & usable(old) & (abs(old - vg) <= 1),
    )
    assert all(np.isfinite(z).all() for z in forms.values())
    return forms


def link(rows, d, q):
    # Keep the exact Pyromorphite threat rule and candidate clocks here.
    source, _, contact, m, out, _, _ = assemble()
    meta, z = load()
    np.testing.assert_array_equal(source.series, d.series)
    np.testing.assert_array_equal(meta.series, d.series)
    truth = target(z, contact, m, out)
    landmark, _, response = align([], d, z, read(), contact, m, truth)
    keys = code(q["r"], q["t"], q["j"], q["v"])
    assert (np.diff(keys) > 0).all()
    included = (~landmark["fire"]) & landmark["hit"] & landmark["threat"] & ~landmark["tie"] & ~response["lethal"]
    for name, mask in (("contact", included), ("contact_fresh", included & landmark["fresh"])):
        seq = code(landmark["r"][mask], landmark["at"][mask], landmark["j"][mask], contact["who"][landmark["u"][mask]])
        q[name] = np.isin(keys, seq)
        rows.append(dict(kind="selection", scope=name, n=len(seq), unique=len(np.unique(seq)), retained=q[name].sum()))


def refit(x, y, group, cv, strict):
    headings = list(y)
    outputs = np.column_stack(list(y.values())).astype(float)
    forms = {
        name: value for name, value in x.items() if strict or name in ("history", "both", "race", "fixed", "cycle")
    }
    p = {name: np.full_like(outputs, np.nan) for name in [*forms, "stage"]}
    branch = np.eye(3) * 8
    state = y["first"].astype(int) + y["beat"].astype(int)
    first_idx = headings.index("first")
    beat_idx = headings.index("beat")
    for a, b in cv:
        tr, te = a[group], b[group]
        assert np.isnan(p["race"][te]).all() and not (tr & te).any()
        for key, features in forms.items():
            left, right = scale(features, tr, te)
            p[key][te] = expit(right @ logits(left, outputs[tr], steps=14))
            if key != "race":
                continue
            condition = y["first"][tr]
            paid = expit(right @ logits(left[condition], outputs[tr & y["first"]][:, [beat_idx]], steps=14))[:, 0]
            prob = p[key][te, first_idx]
            beat = prob * paid
            weights = np.c_[1 - prob, prob - beat, beat]
            np.testing.assert_allclose(weights.sum(1), 1)
            assert (weights >= 0).all()
            indices = [headings.index(name) for name in ("safe", "win")]
            beta = logits(np.c_[left, branch[state[tr]]], outputs[tr][:, indices], steps=14)
            scenarios = expit((right @ beta[:-3])[:, None, :] + 8 * beta[-3:][None, :, :])
            p["stage"][te] = p[key][te]
            p["stage"][te, beat_idx] = beat
            p["stage"][np.ix_(te, indices)] = (weights[:, :, None] * scenarios).sum(1)
    assert all(np.isfinite(v).all() for v in p.values())
    return {name: dict(zip(headings, val.T, strict=True)) for name, val in p.items()}


def groups(q):
    i = np.arange(len(q["r"]))
    earliest = np.isin(i, first(q["r"], q["t"], np.zeros(len(i)), i >= 0))
    return dict(
        all=i >= 0,
        first=earliest,
        support=q["support"],
        fresh=q["support"] & q["fresh"],
        recent=q["recent"],
        fresh_actor=q["fresh"],
        valid=q["valid"],
        both=q["both"],
        ahead=q["ahead"],
        behind=q["behind"],
        early=q["early"],
        later=q["later"],
        stable=q["stable"],
        overdue=(q["vg"] >= 2) & (q["vg"] <= 12) & (q["due"] <= 0),
        low=q["rival_hp"] <= q["hit_hp"],
        contact=q["contact"],
        contact_fresh=q["contact_fresh"],
    )


def stats(rows, d, q, y, m, residual=None):
    for scope, mask in m.items():
        if residual is not None or not mask.any():
            continue
        known = mask & q["valid"] & (q["rival"] <= 8)
        err = q["rival"][known] - q["due"][known]
        rows.append(
            dict(
                kind="counts",
                scope=scope,
                n=mask.sum(),
                rounds=len(np.unique(q["r"][mask])),
                **{key: value[mask].sum() for key, value in y.items()},
                known=known.sum(),
                exact=(err == 0).sum(),
                close=(abs(err) <= 1).sum(),
            )
        )
    for x, ref in (("early", "later"), ("ahead", "behind")):
        use = m[x] | m[ref]
        g, level = pd.factorize(d.series.iloc[q["r"][use]])
        n = len(level)
        draws = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)

        def mean(data, arm, g=g, draws=draws):
            total = np.bincount(g, arm)
            score = np.bincount(g, arm * data)
            mass = draws @ total
            return score.sum() / total.sum(), (draws @ score) / np.where(mass > 0, mass, np.nan)

        for key in ("return2", "beat", "fatal", "first", "hurt", "safe", "win"):
            measured = y[key][use].astype(float)
            if residual is not None:
                measured -= residual[key][use]
            a, b = mean(measured, m[x][use])
            c, e = mean(measured, m[ref][use])
            lo, hi = np.nanquantile(b - e, [0.025, 0.975])
            rows.append(
                dict(
                    kind="contrast" if residual is None else "residual",
                    scope=x,
                    ref=ref,
                    n=m[x].sum(),
                    comparison=m[ref].sum(),
                    target=key,
                    observed=a,
                    base=c,
                    gain=a - c,
                    low=lo,
                    high=hi,
                    series=n,
                )
            )


def assess(rows, d, q, y, p, m, split):
    tests = [
        ("cycle", "race"),
        ("cycle", "history"),
        ("cycle", "rotate"),
        ("history", "recency"),
        ("rival", "history"),
        ("own", "history"),
        ("both", "history"),
        ("race", "history"),
        ("race", "both"),
        ("race", "fixed"),
        ("race", "stale"),
        ("race", "swap"),
        ("stage", "race"),
    ]
    for scope in (
        "all",
        "first",
        "support",
        "fresh",
        "recent",
        "valid",
        "both",
        "stable",
        "low",
        "contact",
        "contact_fresh",
    ):
        mask = m[scope]
        if mask.sum() < 20 or (split != "strict" and scope not in ("all", "support", "both")):
            continue
        ci = bootstrap(d, q["r"][mask])
        for model, ref in tests:
            if model not in p or ref not in p:
                continue
            if scope not in ("all", "support", "both") and (model, ref) not in (
                ("race", "history"),
                ("race", "both"),
                ("cycle", "history"),
            ):
                continue
            for key in ("beat", "fatal", "team", "return2", "return8", "fast", "first", "hurt", "saved", "safe", "win"):
                if model == "stage" and key not in ("beat", "safe", "win"):
                    continue
                if scope != "all" and key not in ("beat", "return2", "safe", "first", "win"):
                    continue
                obs = y[key][mask]
                prob = p[model][key][mask]
                old = p[ref][key][mask]
                loss = (prob - obs) ** 2
                base = (old - obs) ** 2
                rows.append(
                    dict(
                        kind="score",
                        scope=scope,
                        split=split,
                        model=model,
                        ref=ref,
                        target=key,
                        n=mask.sum(),
                        rounds=len(np.unique(q["r"][mask])),
                        observed=obs.mean(),
                        pred=prob.mean(),
                        score=loss.mean(),
                        base=base.mean(),
                        **ci(base - loss),
                    )
                )
    for target_name in ("beat", "return2", "safe", "win"):
        print(
            split,
            target_name,
            {model: round(float(((v[target_name] - y[target_name]) ** 2).mean()), 6) for model, v in p.items()},
            flush=True,
        )


def calls(rows, d, q, y, p):
    r, t = q["r"], q["t"]
    for key, cuts in (("beat", (0.05, 0.10, 0.20)), ("return2", (0.5, 0.75))):
        for model in ("history", "race", "cycle", "stage"):
            if key == "return2" and model == "stage":
                continue
            prob = p[model][key]
            for cut in cuts:
                ix = first(r, t, prob, prob >= cut)
                if not len(ix):
                    continue
                hits = ix[y[key][ix]]
                time = q["die"] if key == "beat" else q["rival"]
                rows.append(
                    dict(
                        kind="call",
                        scope="all",
                        model=model,
                        target=key,
                        cut=cut,
                        n=len(ix),
                        rounds=len(np.unique(r)),
                        hits=len(hits),
                        miss=len(ix) - len(hits),
                        observed=len(hits) / len(ix),
                        pred=prob[ix].mean(),
                        lead=np.median(time[hits]) / 64 if len(hits) else np.nan,
                    )
                )
    for tag, mask in dict(
        help=q["support"] & y["beat"],
        late=q["support"] & y["late"] & ~y["safe"],
        cadence=q["valid"] & q["support"] & y["beat"],
        fresh=q["contact_fresh"] & y["beat"],
        reply=q["contact_fresh"] & y["hurt"],
    ).items():
        if not mask.any():
            continue
        ix = np.flatnonzero(mask)
        h = ix[p["race"]["beat"][ix].argmax()]
        game = d.iloc[r[h]]
        print(
            "example",
            tag,
            game.pair,
            game["map"],
            game["round"],
            t[h],
            "CT" if q["j"][h] >= 5 else "T",
            "shooter",
            q["j"][h] % 5 + 1,
            "focal",
            q["f"][h] % 5 + 1,
            "rival",
            q["v"][h] % 5 + 1,
            "beat",
            round(float(p["race"]["beat"][h]), 3),
            {k: int(q[k][h]) for k in ("ag", "age", "vg", "our", "rival", "die", "loss")},
            {k: int(y[k][h]) for k in ("hurt", "safe", "win")},
            flush=True,
        )


def main():
    d, z = load()
    rows = []
    q, y, base = extract(d, z, rows)
    print(rows, flush=True)
    x = pulse(q, base)
    link(rows, d, q)
    m = groups(q)
    stats(rows, d, q, y, m)
    print({k: int(v.sum()) for k, v in m.items()}, flush=True)
    group, plan = folds(d, q["r"])
    for split, cv in plan.items():
        p = refit(x, y, group, cv, split == "strict")
        assess(rows, d, q, y, p, m, split)
        if split == "strict":
            calls(rows, d, q, y, p)
            stats(rows, d, q, y, m, p["both"])
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
