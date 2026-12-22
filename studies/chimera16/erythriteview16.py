"""Erythrite. Does accounting for time to fire help predict useful shots?

Development only. Use Linarite's first estimated contact after an
ally takes damage. Read eight or sixteen ticks later among helpers
still alive in active rounds who have not fired. Do not condition on
future screens, discharge, survival or round state. One episode per
helper per round. Readings overlap. Only anonymous estimated screens,
helper, friendly and public inputs. Contact identity and actual outcomes
are spectator labels. Estimated screens need not reflect perception.

Follow the first firearm discharge over 32 ticks after reading. The
three intervals are 1..8, 9..16 and 17..32 ticks, where a tick is
1/64 s. Early is 1..8, late 9..32, long 17..32. Impact requires positive
gun damage to the original contact on that first discharge tick.
Secure requires impact and survival through 32 ticks or round end.
Silent death requires helper death without any discharge. Trade
additionally to impact requires a first-tick gun kill of the rival
who had already shot the injured teammate dead since the wound.

Stage estimates the hazard of a first discharge in each interval,
then the hazard of death or round end among those who did not shoot,
using only those still waiting at the start. For each interval multiply
the probability of a first shot there by fitted accuracy conditional
on firing there. This yields six fire paths (three intervals times
impact or miss) and one no-shot path. Condition survival on path,
trade on a timed impact and round result on path and survival.
Integrate every possible path at forecast time. All heads are pooled
ridge logistic fits with common slopes across times, categorical
scenario offsets and training-only scaling. Conditional labels used
for estimation in training only. Never select a scenario from the
observed future for scoring. Hold forecasts fixed for intervals.

Primary stage against a single direct fit for late impact and secure
at +8. Also evaluate all first impacts, death without firing, trade
and win. Both use Linarite horizontal inputs. Flat uses direct timing
times one common accuracy. Untimed omits timing from conditional
accuracy only. All_wait treats those who died or whose round ended
as still eligible when estimating later first-fire hazards, and uses
no competing exit. Marginal partitions direct firing probability
according to normalized direct bin forecasts. Compare vertical
corrections, snapshots retaining magnitudes and movement, and
reflected horizontal errors. Mixed uses
the horizontal heads for timing and accuracy, vertical for survival
and win. These are forecasts, not interventions or evidence of cause.

Follow-up after the pooled late-forecast test. Vary adds linear time
interactions with current centering and horizontal tracking to the
fire hazard. Use the identical terms in Vary_wait omitting exits.
Vary_both adds time interactions in accuracy too. Angle and Track
interact time with the four 3D centering features or nine horizontal
tracking features separately. Mirror uses the reflected horizontal
errors throughout and the full interactions. Clock compares
directly estimated no-shot exits in all three intervals against
the shared survival head for nonshooters. It integrates conditional
training frequencies of death among exits within each interval.
No timing interactions use actual held event times.

Strict excludes both teams, event and map. Teams permits the map.
Maps excludes the map only. Paired Brier reductions, 5000 series
resamples. Single alerts within each landmark use the earliest reading
per round above threshold, highest probability on ties. Leads are
seconds to first shot on hits. Replay times are absolute ticks, team
slots one-based. All contrasts exploratory, with sparse trade paths.
"""

import numpy as np
import pandas as pd
from linariteview16 import OUT, bootstrap, build, contacts, events, first, folds, load, logits, read, scale, views
from scipy.special import expit

FILE = OUT / "erythriteview.csv"
TIMES = np.eye(3)
# Paths 0..2 are misses, 3..5 hits, and 6 no shot.
PATH = np.c_[np.vstack([TIMES, TIMES, np.zeros((1, 3))]), np.r_[np.zeros(3), np.ones(3), 0]]
RESULT = np.c_[np.tile(PATH, (2, 1)), np.repeat([0, 1], 7)]


def outcomes(y):
    assert (y["trade"] <= y["impact"]).all()
    truth = {
        k: y[k]
        for k in (
            "shot",
            "early_shot",
            "late_shot",
            "middle_shot",
            "long_shot",
            "impact",
            "early",
            "late",
            "long",
            "trade",
            "safe",
            "win",
        )
    }
    truth.update(
        secure=y["impact"] & y["safe"], silent_death=~y["shot"] & ~y["safe"], late_secure=y["late"] & y["safe"]
    )
    return truth


def heads(x, y, truth, tr, te, controls, varied):
    train, test = scale(x, tr, te)
    labels = np.column_stack([v[tr] for v in truth.values()]).astype(float)
    direct = expit(test @ logits(train, labels, steps=14))
    out = dict(direct=dict(zip(truth, direct.T, strict=True)))

    fire = np.column_stack([y[k][tr] for k in ("early_shot", "middle_shot", "long_shot")])
    at_risk = np.c_[np.ones(len(fire), bool), y["waiting8"][tr], y["waiting16"][tr]]
    assert (fire <= at_risk).all()
    assert not ((fire[:, :-1] & at_risk[:, 1:]).any())
    active = fire.any(1)
    hit, safe, win, trade = [y[k][tr].astype(int) for k in ("impact", "safe", "win", "trade")]
    time = fire.argmax(1)
    path = np.where(active, time + 3 * hit, 6)
    result = path + 7 * safe

    def scenario(ids, assigned, table, outcome):
        # All risk sets, interval and path assignments belong to training rows.
        extra = table * 6.0
        features = np.c_[train[ids], extra[assigned]]
        beta = logits(features, outcome[:, None].astype(float), steps=14)[:, 0]
        signal = test @ beta[: train.shape[1]]
        return expit(signal[:, None] + (extra @ beta[train.shape[1] :])[None, :])

    def varying(ids, assigned, outcome, varied=varied):
        # +1, 0 and -1 allow opposite early and late effects.
        extra = TIMES * 6
        tick = np.array([1.0, 0.0, -1.0])
        design = np.c_[train[ids], extra[assigned], train[ids][:, varied] * tick[assigned, None]]
        beta = logits(design, outcome[:, None].astype(float), steps=14)[:, 0]
        common = test @ beta[: train.shape[1]]
        change = test[:, varied] @ beta[-len(varied) :]
        offset = extra @ beta[train.shape[1] : train.shape[1] + 3]
        return expit(common[:, None] + offset[None, :] + change[:, None] * tick[None, :])

    a, k = np.where(at_risk)
    out["fire"] = scenario(a, k, TIMES, fire[a, k])
    if len(varied):
        out["vary"] = varying(a, k, fire[a, k])
    a, k = np.where(at_risk[:, :2] & ~fire[:, :2])
    out["exit"] = scenario(a, k, TIMES[:2, :2], ~at_risk[a, k + 1])
    all_rows = np.arange(len(path))
    out["accuracy"] = scenario(active, time[active], TIMES, hit[active])
    out["survive"] = scenario(all_rows, path, PATH, safe)
    out["win"] = scenario(all_rows, result, RESULT, win)
    out["trade"] = scenario(hit > 0, time[hit > 0], TIMES, trade[hit > 0])
    if controls:
        a, k = np.where((np.cumsum(fire, axis=1) - fire) == 0)
        out["all_wait"] = scenario(a, k, TIMES, fire[a, k])
        out["vary_wait"] = varying(a, k, fire[a, k])
        a, k = np.where(at_risk)
        out["angle"] = varying(a, k, fire[a, k], varied[:4])
        out["track"] = varying(a, k, fire[a, k], varied[4:])
        out["vary_accuracy"] = varying(active, time[active], hit[active])
        waiting = np.c_[at_risk[:, 1:], y["waiting32"][tr]]
        a, k = np.where(at_risk & ~fire)
        left = ~waiting[a, k]
        out["clock"] = scenario(a, k, TIMES, left)
        count = np.bincount(k[left], minlength=3)
        exits = np.bincount(k[left], 1 - safe[a[left]], minlength=3)
        out["fatal_rate"] = (exits + 0.5) / (count + 1)
        out["common"] = expit(test @ logits(train[active], hit[active, None].astype(float), steps=14))
    return out


def stage(h, survival=None, *, all_wait=False, untimed=False, direct_time=False, clock=False):
    g = survival if survival is not None else h
    hazard = h["all_wait"] if all_wait else h["fire"]
    exit_p = np.zeros_like(h["exit"]) if all_wait else h["exit"]
    accuracy = h["common"] if untimed else h["accuracy"]
    waiting = (1 - hazard[:, :2]) * (1 - exit_p)
    fired = hazard * np.c_[np.ones(len(hazard)), np.cumprod(waiting, axis=1)]
    if direct_time:
        # Compare explicit hazards against direct timing heads calibrated
        # to the same total chance of firing as the overall direct shot fit.
        f = h["direct"]
        marginal = np.c_[f["early_shot"], f["middle_shot"], f["long_shot"]]
        fired = marginal * (f["shot"] / marginal.sum(1))[:, None]
    impact = fired * accuracy
    path = np.c_[fired - impact, impact, 1 - fired.sum(1)]
    assert (path >= -1e-10).all()
    np.testing.assert_allclose(path.sum(1), 1)
    alive = path * g["survive"]
    if clock:
        # Sum no-fire exits before the next interval and conditional deaths.
        departed = np.c_[np.ones(len(hazard)), np.cumprod(waiting, axis=1)] * (1 - hazard)
        probability = h["clock"].copy()
        probability[:, :2] = h["exit"]
        died = (departed * probability * h["fatal_rate"]).sum(1)
        assert (died <= path[:, 6] + 1e-9).all()
        alive[:, 6] = path[:, 6] - died
    win = (np.c_[path - alive, alive] * g["win"]).sum(1)
    return dict(
        shot=fired.sum(1),
        early_shot=fired[:, 0],
        middle_shot=fired[:, 1],
        late_shot=fired[:, 1:].sum(1),
        long_shot=fired[:, 2],
        impact=impact.sum(1),
        early=impact[:, 0],
        late=impact[:, 1:].sum(1),
        long=impact[:, 2],
        trade=(impact * h["trade"]).sum(1),
        safe=alive.sum(1),
        win=win,
        secure=alive[:, 3:6].sum(1),
        silent_death=path[:, 6] - alive[:, 6],
        late_secure=alive[:, 4:6].sum(1),
    )


def forecast(x, y, truth, group, cv, strict):
    n = len(group)
    out = {}
    # Linarite's last four Base features measure current 3D centering.
    # Horizontal appends nine trajectory terms. Train includes a constant.
    count = x["base"].shape[1]
    varied = np.r_[np.arange(count - 3, count + 1), np.arange(-9, 0)]
    np.testing.assert_allclose(x["horizontal"][:, :count], x["base"])
    for train, test in cv:
        tr, te = train[group], test[group]
        assert not (tr & te).any()
        models = {}
        for name in ("horizontal", "vertical", "snapshot", "flip_h"):
            if name == "flip_h" and not strict:
                continue
            models[name] = heads(
                x[name], y, truth, tr, te, name == "horizontal", varied if name in ("horizontal", "flip_h") else []
            )
        h, v = models["horizontal"], models["vertical"]
        flat = {
            k: h["direct"][s] * h["common"][:, 0]
            for k, s in (("impact", "shot"), ("early", "early_shot"), ("late", "late_shot"), ("long", "long_shot"))
        }
        fits = dict(
            direct=h["direct"],
            stage=stage(h),
            mixed=stage(h, v),
            all_wait=stage(h, all_wait=True),
            untimed=stage(h, untimed=True),
            flat=flat,
            marginal=stage(h, direct_time=True),
        )
        varied_h = dict(h, fire=h["vary"], all_wait=h["vary_wait"])
        fits.update(
            vary=stage(varied_h),
            vary_wait=stage(varied_h, all_wait=True),
            vary_both=stage(dict(varied_h, accuracy=h["vary_accuracy"])),
            clock=stage(h, clock=True),
        )
        fits["angle"] = stage(dict(h, fire=h["angle"]))
        fits["track"] = stage(dict(h, fire=h["track"]))
        if strict:
            mirrored = models["flip_h"]
            fits["mirror"] = stage(dict(mirrored, fire=mirrored["vary"]))
        for name, g in models.items():
            if name != "horizontal":
                fits[name] = g["direct"]
                fits[name + "_stage"] = stage(g)
        for name, heads_ in fits.items():
            model = out.setdefault(name, {})
            for key, pred in heads_.items():
                if key not in model:
                    model[key] = np.full(n, np.nan)
                assert np.isnan(model[key][te]).all()
                model[key][te] = pred
    for model in out.values():
        assert all(((value >= 0) & (value <= 1)).all() for value in model.values())
    return out


def counts(rows, q, y, m, delay):
    at_risk = np.c_[m["all"], y["waiting8"], y["waiting16"]]
    fire = np.c_[y["early_shot"], y["middle_shot"], y["long_shot"]]
    paths = {}
    for k, name in enumerate(("early", "middle", "long")):
        discharged = fire[:, k]
        waiting = at_risk[:, k]
        exits = waiting & ~discharged
        if k < 2:
            exits &= ~at_risk[:, k + 1]
        paths[name + "_fire"] = discharged
        paths[name + "_hit"] = discharged & y["impact"]
        paths[name + "_miss"] = discharged & ~y["impact"]
        if k < 2:
            paths[name + "_exit"] = exits
        paths[name + "_risk"] = waiting
    paths.update(no_fire=~y["shot"], first=m["first"], all=m["all"])
    for name, mask in paths.items():
        rows.append(
            dict(
                kind="path",
                delay=delay,
                scope=name,
                n=mask.sum(),
                rounds=len(np.unique(q["r"][mask])),
                **{k: v[mask].sum() for k, v in outcomes(y).items()},
            )
        )


def assess(rows, d, q, m, y, p, delay, split):
    comparisons = {
        ("stage", "direct"): list(y),
        ("clock", "stage"): ["silent_death", "safe", "win"],
        ("clock", "direct"): ["silent_death", "safe", "win"],
        ("marginal", "direct"): ["late_shot", "impact", "late", "secure", "safe", "win"],
        ("vary", "stage"): ["early_shot", "late_shot", "impact", "early", "late", "secure", "win"],
        ("vary", "vary_wait"): ["late_shot", "late", "secure"],
        ("vary", "angle"): ["early_shot", "late_shot", "late", "secure"],
        ("vary", "track"): ["early_shot", "late_shot", "late", "secure"],
        ("vary", "mirror"): ["early_shot", "late_shot", "late", "secure"],
        ("angle", "stage"): ["early_shot", "late_shot", "late", "secure"],
        ("track", "stage"): ["early_shot", "late_shot", "late", "secure"],
        ("vary", "direct"): ["early_shot", "late_shot", "impact", "early", "late", "secure", "win"],
        ("vary_both", "vary"): ["early", "late", "secure", "impact"],
        ("vary_both", "direct"): ["early", "late", "secure", "impact", "win"],
        ("stage", "all_wait"): ["late_shot", "long_shot", "late", "long", "secure", "silent_death", "safe", "win"],
        ("stage", "marginal"): ["shot", "early_shot", "late_shot", "late", "impact", "secure", "safe", "win"],
        ("stage", "untimed"): ["early", "impact", "late", "long", "secure", "trade", "win"],
        ("stage", "flat"): ["early", "impact", "late", "long"],
        ("mixed", "stage"): ["safe", "win", "silent_death", "secure", "late_secure"],
        ("mixed", "direct"): ["safe", "win", "silent_death", "secure", "late_secure"],
        ("vertical_stage", "vertical"): ["safe", "win", "secure", "late", "silent_death"],
        ("snapshot_stage", "snapshot"): ["safe", "win", "secure", "late", "impact", "trade"],
    }
    for ref in ("snapshot", "vertical", "flip_h"):
        comparisons[("stage", ref + "_stage")] = [
            "impact",
            "late",
            "secure",
            "late_secure",
            "safe",
            "silent_death",
            "trade",
            "win",
        ]
        comparisons[("direct", ref)] = ["impact", "late", "secure", "safe", "silent_death", "win"]
    comparisons[("vertical", "snapshot")] = ["safe", "silent_death", "win", "secure"]
    comparisons[("vertical_stage", "snapshot_stage")] = ["safe", "silent_death", "win", "secure"]
    for scope in ("all", "first", "visible", "quiet", "t", "ct"):
        if scope != "all" and (split != "strict" or delay > 8):
            continue
        mask = m[scope]
        ci = bootstrap(d, q["r"][mask])
        for (model, ref), keys in comparisons.items():
            if ref not in p:
                continue
            if scope != "all" and (model, ref) not in (
                ("stage", "direct"),
                ("stage", "snapshot_stage"),
                ("vary", "stage"),
            ):
                continue
            for key in keys:
                if scope != "all" and key not in ("late", "impact", "secure", "safe", "win"):
                    continue
                actual = y[key][mask]
                prob = p[model][key][mask]
                old = p[ref][key][mask]
                loss = (prob - actual) ** 2
                base = (old - actual) ** 2
                rows.append(
                    dict(
                        kind="score",
                        scope=scope,
                        delay=delay,
                        split=split,
                        target=key,
                        model=model,
                        ref=ref,
                        n=mask.sum(),
                        rounds=len(np.unique(q["r"][mask])),
                        observed=actual.mean(),
                        pred=prob.mean(),
                        old_pred=old.mean(),
                        score=loss.mean(),
                        base=base.mean(),
                        **ci(base - loss),
                    )
                )
    for key in ("late", "impact", "secure", "safe", "win"):
        print(
            delay,
            split,
            key,
            round(y[key].mean(), 4),
            {
                k: round(float(((p[k][key] - y[key]) ** 2).mean()), 6)
                for k in ("direct", "stage", "vary", "vary_both", "clock", "marginal")
            },
            flush=True,
        )


def alerts(rows, d, q, y, p, delay):
    r, now = q["r"], q["now"]
    for key, cuts in (("late", (0.10, 0.15, 0.20)), ("secure", (0.20, 0.35, 0.50)), ("impact", (0.35,))):
        for model in ("stage", "direct", "snapshot_stage", "mixed", "vary", "marginal"):
            if model == "mixed" and key != "secure":
                continue
            prob = p[model][key]
            for cut in cuts:
                ids = first(r, now, prob, prob >= cut)
                if not len(ids):
                    continue
                positive = ids[y[key][ids]]
                negative = ids[~y[key][ids]]
                rows.append(
                    dict(
                        kind="call",
                        delay=delay,
                        target=key,
                        model=model,
                        n=len(ids),
                        rounds=len(np.unique(r)),
                        cut=cut,
                        pred=prob[ids].mean(),
                        observed=y[key][ids].mean(),
                        hits=len(positive),
                        miss=len(negative),
                        lead=np.median(q["lag"][positive]) / 64 if len(positive) else np.nan,
                        early_shot=y["early_shot"][ids].sum(),
                        late_shot=y["late_shot"][ids].sum(),
                        hit_died=(y["impact"] & ~y["safe"])[ids].sum(),
                        no_shot=(~y["shot"])[ids].sum(),
                        fired_missed=(y["shot"] & ~y["impact"])[ids].sum(),
                        win=y["win"][ids].sum(),
                    )
                )
                if model != "stage" or delay != 8 or (key, cut) not in (("late", 0.15), ("secure", 0.35)):
                    continue
                for label, valid in dict(
                    hit=y[key],
                    miss=y["late_shot"] & ~y["impact"],
                    early=y["early_shot"] & ~y[key],
                    died=y["impact"] & ~y["safe"] & ~y[key],
                ).items():
                    choose = ids[valid[ids]]
                    if not len(choose):
                        continue
                    i = choose[prob[choose].argmax()]
                    game = d.iloc[r[i]]
                    print(
                        "example",
                        key,
                        label,
                        game.pair,
                        game["map"],
                        game["round"],
                        now[i],
                        "CT" if q["j"][i] >= 5 else "T",
                        q["j"][i] % 5 + 1,
                        {k: round(float(p[k][key][i]), 3) for k in ("stage", "direct")},
                        "lag",
                        q["lag"][i],
                        "fall",
                        q["fall"][i] - delay if q["fall"][i] - delay <= 32 else ">32",
                        {k: int(y[k][i]) for k in ("safe", "win", "impact", "trade")},
                        flush=True,
                    )


def main():
    rows = []
    d, z = load()
    b = read()
    view, wall = views(d, z, b)
    t = events(z, b, contacts(d, z, b, view, rows))
    panels = build(d, z, b, t, view, wall, rows)
    for delay, q, y, x, m in panels:
        y["waiting32"] = ~y["shot"] & y["safe"] & (q["end"] > delay + 32)
        counts(rows, q, y, m, delay)
        truth = outcomes(y)
        group, plan = folds(d, q["r"])
        for split, cv in plan.items():
            p = forecast(x, y, truth, group, cv, split == "strict")
            assess(rows, d, q, m, truth, p, delay, split)
            if split == "strict":
                alerts(rows, d, q, truth, p, delay)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
