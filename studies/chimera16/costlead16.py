"""One named CS2 preplant warning per round, development only.

Urgency is the existing edgejoint16 chance of dealing the first opposing
firearm damage in the next three seconds, marginalized to a pair or victim.
Timed rescales it by a sequential hazard: no earlier firearm hit on ticks
1..63, then first damage by tick 192. Delayed also refits the conditional
pair and direction models solely on timely events. A miss includes being
right too late. Tick 64 counts as one second. We also audit silence until
tick 64 (no earlier discharge by anyone), a stricter end point. Ties get
credit for a correct name, plus a separate unique-edge-only count.

A policy can see the current scoreboard and its own earlier forecasts,
never later clocks. Opening scope allows only clocks with no previous
opposing firearm damage this round. A first threshold crossing uses
cutoffs set from fitted training-round maximum scores, so realized coverage
may drift. For exact equal budgets a separate retrospective ranking uses
only the same single 20s snapshot in each eligible round. No max over
future test windows is a prediction feature. Fit excludes held teams,
event and map. Series bootstrap is paired on all eligible rounds with
frozen forecasts and decisions. Results are exploratory.

Confidence is the model's mean score for its chosen names: urgent
targets any lead, timed/delayed target >=64 ticks only. Rate and its
interval use timely correct names per call. Gain compares timely correct
calls per eligible round versus urgent, including abstentions. Available
counts rounds with a timely first hit at any eligible sampled clock, a
retrospective ceiling. Same hit requires both policies captured the same
first damage tick with a correct name and sufficient lead. The clocks
are spaced five seconds apart so their three-second windows are disjoint.
The stricter spoken count also requires no gun discharge at ticks 1..63.
It does not guarantee that a fight was not already in progress.
"""

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitwave16 import data
from edgeaim16 import direction, target
from edgehazard16 import design
from edgejoint16 import combine, reduce
from edgepick16 import fit, pool, read, sides
from exactbridge16 import partners
from history16 import OUT, development
from leanwarn16 import first
from scipy.special import expit, softmax


def clocks(d, r, t):
    grouping = d.groupby(["series", "demo", "round"])
    rd = grouping.ngroup().to_numpy()[r]
    key = grouping.seconds.transform(lambda s: s.index.min()).to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    starts = np.empty(len(d), int)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        limits = np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz")["rounds"]
        starts[ix] = limits[d["round"].to_numpy(int)[ix] - 1, 0]
    tick = starts[r] + 64 * sec
    log = np.load(OUT / "popfire-local.npz")["events"]
    anchor, when, a, b, gun, kind, hp = log.T
    hit = (kind == 0) & (gun > 0) & (hp > 0) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
    initial = np.full(len(d), 10**9, int)
    np.minimum.at(initial, anchor[hit], when[hit])
    opening = initial[key] > tick
    np.testing.assert_array_equal(np.minimum(initial[key] - tick, 193)[opening], t["first"][opening])
    fire = np.load(OUT / "nextfire-local.npy")[r]
    silent = np.where(fire > 0, fire, 193).min(1) >= 64
    return dict(sec=sec, rd=rd, opening=opening, silent=silent, series=d.series.to_numpy()[r])


def estimates(d, z, t, clock):
    r = z["r"]
    g, _ = data()
    np.testing.assert_array_equal(g["r"], r)
    pair = pool(z)
    x = np.concatenate([pair[k] for k in ["base", "velocity", "side"]], 2)
    dx = direction(z, g)["side"]
    hx = design(d, z)["side"]
    valid = sides(z["valid"])[0]
    one, k, act = target(t)
    any_hit = t["first"] <= 192
    early = t["first"] < 64
    late = any_hit & ~early
    truth = sum(sides(t["y"]))
    specs = {}
    with np.load(OUT / "edgejoint-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        reference = f["full"]
    done = np.zeros(len(r), int)
    for it, (a, b) in enumerate(partners(d, r, 0, "both", True)):
        done[b] += 1
        use = a | b

        def hazard(rows, y, use=use):
            reg = fitlog(hx[rows], y[rows])
            return reg.predict_proba(hx[use])[:, 1]

        risk = hazard(a, any_hit)
        delayed = (1 - hazard(a, early)) * hazard(a & ~early, late)

        def names(rows, use=use):
            beta = fit(x[rows], valid[rows], truth[rows])
            q = softmax(np.where(valid[use], x[use] @ beta, -np.inf), axis=1)
            train = rows & one
            who = fitlog(dx[train, k[train]].astype(float), act[train], 0.15)
            p = expit(dx[use] @ who.coef_[0] + who.intercept_[0])
            return q, p

        ordinary = names(a & any_hit)
        later = names(a & late)
        for model, prob in dict(
            urgent=combine(risk, *ordinary), timed=combine(delayed, *ordinary), delayed=combine(delayed, *later)
        ).items():
            if model == "urgent":
                np.testing.assert_allclose(prob[b[use]], reference[b], atol=2e-6)
            for task in ("pair", "victim"):
                q = reduce(prob, task)[:, :-1]
                peak = q.max(1)
                spec = specs.setdefault(
                    (model, task), dict(score=np.zeros(len(r)), name=np.zeros(len(r), int), cuts={})
                )
                spec["score"][b] = peak[b[use]]
                spec["name"][b] = q[b[use]].argmax(1)
                for scope, m in (("all", a), ("opening", a & clock["opening"])):
                    # Median and upper quartile of training per-round maxima.
                    train = peak[m[use]]
                    inv = np.unique(clock["rd"][m], return_inverse=True)[1]
                    top = np.zeros(inv.max() + 1)
                    np.maximum.at(top, inv, train)
                    for budget in (0.25, 0.50):
                        cut = spec["cuts"].setdefault((scope, budget), np.zeros(len(r)))
                        cut[b] = np.quantile(top, 1 - budget)
        if it % 15 == 0:
            print("fold", it, flush=True)
    assert (done == 1).all()
    return specs


def paired(series, call, win, ref, busy):
    code = pd.factorize(series)[0]
    n = code.max() + 1
    draws = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)
    diff = win.astype(int) - ref

    def means(x, y):
        s = draws @ np.bincount(code, x)
        w = draws @ np.bincount(code, y)
        return np.quantile(s[w > 0] / w[w > 0], [0.025, 0.975])

    lo, hi = means(win, call)
    a, b = means(diff, np.ones(len(code)))
    mine = draws @ np.bincount(code, call)
    other = draws @ np.bincount(code, busy)
    valid = (mine > 0) & (other > 0)
    delta = (draws @ np.bincount(code, win))[valid] / mine[valid] - (draws @ np.bincount(code, ref))[valid] / other[
        valid
    ]
    l, h = np.quantile(delta, [0.025, 0.975])
    return dict(
        low=lo,
        high=hi,
        gain=diff.mean(),
        gain_low=a,
        gain_high=b,
        series=n,
        rate_gain=win.sum() / call.sum() - ref.sum() / busy.sum(),
        rate_low=l,
        rate_high=h,
    )


def audits(clock, t, specs):
    sec, rd, initial, silent, series = (clock[k] for k in ["sec", "rd", "opening", "silent", "series"])
    lag = t["first"]
    present = lag <= 192
    timely = present & (lag >= 64)
    distinct = t["top"].sum(1) == 1
    ordered = np.lexsort((sec, rd))
    assert ((np.diff(rd[ordered]) > 0) | (np.diff(sec[ordered]) >= 5)).all()
    out = []
    for task in ("pair", "victim"):
        named = reduce(np.c_[t["y"], ~present], task)[:, :-1] > 0
        for scope, risk in (("all", rd >= 0), ("opening", initial)):
            for rule, budget in (("chronological", 0.25), ("chronological", 0.5), ("fixed20", 150), ("fixed20", 300)):
                m = risk if rule == "chronological" else risk & (sec == 20)
                ids = first(m, rd, sec)
                rounds = rd[ids]
                assert np.all(rounds[:-1] < rounds[1:])
                opportunities = np.unique(rd[m & timely]).size
                for model in ("urgent", "timed", "delayed"):
                    info = specs[model, task]
                    q = info["score"]
                    if rule == "chronological":
                        cut = info["cuts"][scope, budget]
                        alerts = first(m & (q >= cut), rd, sec)
                        threshold = cut[alerts].mean()
                    else:
                        assert m.sum() == len(ids)
                        alerts = ids[np.argsort(-q[ids], kind="stable")[:budget]]
                        threshold = q[alerts].min()
                        assert len(alerts) == budget
                    j = np.searchsorted(rounds, rd[alerts])
                    assert np.unique(j).size == len(j)
                    call = np.zeros(len(rounds), bool)
                    call[j] = True
                    choice = info["name"][alerts]
                    correct = named[alerts, choice]
                    good = correct & timely[alerts]
                    late = correct & ~timely[alerts]
                    other = present[alerts] & ~correct
                    absent = ~present[alerts]
                    assert (good | late | other | absent).all()
                    success = np.zeros_like(call)
                    success[j] = good
                    when = np.zeros(len(rounds), int)
                    when[j] = sec[alerts]
                    if model == "urgent":
                        baseline = success.copy()
                        busy = call.copy()
                        time = when.copy()
                    one = alerts[good]
                    hit = alerts[correct]
                    comparable = named[alerts, specs["urgent", task]["name"][alerts]] & timely[alerts]
                    other_names = named[alerts, specs["delayed", task]["name"][alerts]] & timely[alerts]
                    y = success
                    out.append(
                        dict(
                            scope=scope,
                            task=task,
                            rule=rule,
                            budget=budget,
                            model=model,
                            rounds=len(rounds),
                            calls=len(alerts),
                            cut=threshold,
                            confidence=q[alerts].mean(),
                            hits=len(hit),
                            hit_rate=correct.mean(),
                            timely=good.sum(),
                            rate=good.mean(),
                            unique=(distinct[alerts] & good).sum(),
                            spoken=silent[one].sum(),
                            median_hit=np.median(lag[hit]) / 64 if len(hit) else np.nan,
                            median_lead=np.median(lag[one]) / 64 if len(one) else np.nan,
                            two_seconds=(lag[one] >= 128).sum(),
                            late=late.sum(),
                            wrong=other.sum(),
                            no_hit=absent.sum(),
                            miss=(~good).sum(),
                            available=opportunities,
                            captured=y.sum() / opportunities,
                            first_in_round=initial[one].sum(),
                            same_round=(busy & call).sum(),
                            earlier=(busy & call & (when < time)).sum(),
                            later=(busy & call & (when > time)).sum(),
                            same_hit=(baseline & success & (time == when)).sum(),
                            gained=(success & ~baseline).sum(),
                            lost=(baseline & ~success).sum(),
                            urgent_names_same_clock=comparable.sum(),
                            delayed_names_same_clock=other_names.sum(),
                            **paired(series[ids], call, success, baseline, busy),
                        )
                    )
    return pd.DataFrame(out)


def main():
    d = development()[0]
    z, t = read()
    clock = clocks(d, z["r"], t)
    specs = estimates(d, z, t, clock)
    df = audits(clock, t, specs)
    df.to_csv(OUT / "costlead.csv", index=False, float_format="%.9g")
    print(df.query("rule=='chronological' and budget==0.5").iloc[:, :15].to_string(index=False))


if __name__ == "__main__":
    main()
