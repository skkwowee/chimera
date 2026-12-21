"""What changes for a distant player after a teammate wins or loses the opener?

Development-only retrospective. Inspired by f0rest on delayed information in
https://dignitas.gg/articles/news/CSGO/14633/improve-your-rotations-a-csgo-guide-with-f0rest
and the CT defaults / stacks contrast in
https://blog.scope.gg/realizing-the-advantage-en/ . These CS:GO suggestions
motivate a CS2 measurement. There is no speech, intent or heard-audio label.

At the end of the death tick choose one player per side nearest the other site by
directed map route, >1100 straight units from both duelists, >300 route
units nearer that other site and neither shooting nor taking damage in
the last second including the opening tick. The focus site is whichever
is closer to the fighting CT one tick before the death (within 1500). Sites are radar
approximations. Paths use a Euclidean fallback off the mesh. Site progress
is half the change of (other minus focus) distance clipped to plausible
movement. Positive means shifting toward the fight-side site. Also measure
direct progress to the fighting CT's frozen position and total displacement.

Compare loss vs gain of first player, greedy 1:1 nearest matches without
replacement within map, site and development split using only opening
features. Primary movement outcomes require survival. At two seconds also
count deaths as nondepartures. The quiet sensitivity excludes another
death or plant by two seconds. Within this sensitivity, rematch two-second
departures vs others within the same opening result to describe round wins.
Crowd means at least two other Ts within 1200 straight units of the fighting
CT. The crowd comparison holds the opening result fixed. Noise and sight
comparisons additionally require the same count of nearby other Ts. Noise
is an emission by one of these Ts during the previous two seconds through
the kill. Sight is a surviving CT with a clear static ray, no modeled smoke
and <45 degrees error to any other T, even one further away.

Forecast rows report single-sample means in left; pairs counts rounds.
Logistic models predict a surviving remote CT moving >=120 route-shift
units in the next two seconds. Physical additionally requires >=120 net
displacement. Still is <80 displacement over the prior two seconds and
<40 over the last half-second. The win task instead forecasts CT win at
+2 seconds among nine survivors pre-plant. Core gets five-fold held-series
predictions, extra gets the model trained only on core. Gains are reference
Brier minus candidate Brier. Intervals resample series on fixed predictions
or fixed pairs (both margins jointly). Exploratory, uncorrected for multiple
comparisons. Spectator information only. No causal or policy claim.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from popnoise16 import ci
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from tossvalue16 import paths


def events(r, tick):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
        assert len(z["done"]) == 83
    quiet = np.ones((len(r), 10), bool)
    steps = np.zeros((len(r), 10, 2), bool)
    fires = np.zeros_like(steps)
    for a, key in enumerate(r):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, t, i, j, g, kind, hp = log[lo:hi].T
        lag = t - tick[a]
        shot = (kind == 2) & (g == 1) & (i >= 0)
        hurt = (kind == 0) & (hp > 0) & (j >= 0)
        step = (kind == 3) & (i >= 0)
        before = (lag > -64) & (lag <= 0)
        quiet[a, i[shot & before]] = False
        quiet[a, j[hurt & before]] = False
        for b in (0, 1):
            use = (lag > 128 * (b - 1)) & (lag <= 128 * b)
            steps[a, i[step & use], b] = True
            fires[a, i[shot & use], b] = True
    with np.load(OUT / "demosound-local.npz") as z:
        audio = z["available"][r].astype(bool)
    return quiet, steps, fires, audio


def match(use, positive, group, state):
    """Fixed pre-event calipers. No downstream movement in match cost."""
    p = np.flatnonzero(use & positive)
    q = np.flatnonzero(use & ~positive)
    a, b = np.where(group[p, None] == group[None, q])
    p, q = p[a], q[b]
    gap = np.abs(state[p] - state[q])
    ok = (gap[:, :4] <= 1).all(1) & (gap[:, 7] <= 1) & (gap[:, 5] <= 1)
    p, q = p[ok], q[ok]
    cost = gap[ok].sum(1)
    take = []
    seen = set()
    for k in np.argsort(cost, kind="stable"):
        if p[k] in seen or q[k] in seen:
            continue
        seen.update((p[k], q[k]))
        take.append(k)
    return p[take], q[take]


def norm(x):
    return np.linalg.norm(x, axis=-1)


def forecast(use, y, series, core, features, emit, slow=None, label="ct_forecast"):
    """Fixed logistic comparisons. Hold out series in core, then transfer core to extra."""
    a, b = np.flatnonzero(use & core), np.flatnonzero(use & ~core)
    assert not np.intersect1d(series[a], series[b]).size
    folds = [(a[t], a[h]) for t, h in GroupKFold(n_splits=5).split(a, groups=series[a])]
    folds.append((a, b))
    pred = {}
    for name, values in features.items():
        pred[name] = np.zeros(len(y))
        assert np.isfinite(values[use]).all()
        for train, test in folds:
            scale = StandardScaler().fit(values[train])
            fit = LogisticRegression(C=0.08, max_iter=300).fit(scale.transform(values[train]), y[train])
            pred[name][test] = fit.predict_proba(scale.transform(values[test]))[:, 1]
    q = np.flatnonzero(use)
    for name, p in pred.items():
        loss = (p - y) ** 2
        vals = dict(brier=loss, predicted=p, actual=y)
        for ref in ("base", "result", "motion", "duel_team"):
            if ref in pred and ref != name:
                vals["gain_vs_" + ref] = (pred[ref] - y) ** 2 - loss
        emit((q, q), label, name, vals)
        if slow is not None:
            emit((q, q), "still_forecast", name, vals, slow)
            if name in ("result", "motion", "full", "duel_team"):
                for band, m in (("high", p >= 0.5), ("low", p < 0.2)):
                    emit((q, q), label, name + "_" + band, dict(predicted=p, actual=y), m)
            if name == "motion":
                emit((q, q), "still_forecast", "motion_over_quarter", dict(predicted=p, actual=y), slow & (p >= 0.25))
                emit((q, q), "still_forecast", "motion_under_tenth", dict(predicted=p, actual=y), slow & (p < 0.10))
    return pred


def study(d, n, z):
    r, tick, clock, k, v, x, valid, off = [
        z[key] for key in ("r", "tick", "clock", "killer", "victim", "x", "present", "offsets")
    ]
    np.testing.assert_array_equal(off, [-128, -64, -32, -16, -8, -1, 0, 8, 16, 32, 64, 128, 192, 320])
    quiet, steps, fires, audio = events(r, tick)
    f = d.iloc[r]
    series = f.series.to_numpy()
    i = np.arange(len(r))
    group = f.groupby(["map", r >= n]).ngroup().to_numpy()
    xyz = x[:, :, :, :3]
    pos = xyz[:, 5]
    ct = np.maximum(k, v)
    dueldist = np.minimum(*(norm(pos - pos[i, j, None]) for j in (k, v)))
    path = paths(d, r, xyz)
    current = path[:, :, 5]
    focus = current[i, :, ct].argmin(1)
    group = group * 2 + focus
    here = current[i, focus]
    other = current[i, 1 - focus]
    nearby = np.exp(-here / 850)
    attack = nearby[:, :5].sum(1)
    guard = nearby[:, 5:].sum(1)
    gear = x[:, 5, :, 7].reshape(-1, 2, 5).sum(2)
    balance = gear[:, 0] - gear[:, 1]
    clean = valid[:, 11].all(1) & ((x[:, 11, :, 5] > 0).sum(1) == 9) & ~x[:, 11, :, 13].any(1)
    eligible = valid[:, [0, 1, 2, 5, 6]].all((1, 2)) & ~x[:, 6, :, 13].any(1) & (here[i, ct] <= 1500)
    result = []
    for side, team in enumerate(("T", "CT")):
        loss = v // 5 == side
        won = f.win.to_numpy(bool) == (side == 0)
        pool = quiet & (dueldist > 1100) & (here - other > 300) & (np.arange(10) // 5 == side)
        s = np.where(pool, other, np.inf).argmin(1)
        use = eligible & pool.any(1)
        live = valid[i, :, s] & (x[i, :, s, 5] > 0)
        p = xyz[i, :, s]
        lean = (path[i, 1 - focus, :, s] - path[i, focus, :, s]) * 0.5
        marker = norm(p - pos[i, ct, None])
        pre = (lean[:, 6] - lean[:, 0]).clip(-500, 500)
        disp = norm(p[:, 6] - p[:, 0])
        slow = (disp < 80) & (norm(p[:, 6] - p[:, 2]) < 40)
        advance = (lean[:, 11] - lean[:, 6]).clip(-500, 500)
        depart = (advance >= 120) & live[:, 11]
        pre_step, post_step = steps[i, s].T
        state = np.c_[
            clock / 25,
            other[i, s] / 650,
            disp / 225,
            pre / 260,
            here[i, s] / 700,
            attack / 0.65,
            guard / 0.65,
            balance / 11000,
            gear.sum(1) / 20000,
            here[i, ct] / 700,
            dueldist[i, s] / 900,
            pre_step * 0.6,
        ]
        assert np.isfinite(state).all()

        def emit(pair, comparison, scope, values, mask=None, pool_only=False, team=team):
            a, b = pair
            if mask is not None:
                good = mask[a] & mask[b]
                a, b = a[good], b[good]
            splits = {"all": np.ones(len(a), bool)}
            if not pool_only:
                splits.update(core=r[a] < n, extra=r[a] >= n)
            for split, which in splits.items():
                l, h = a[which], b[which]
                if len(l) < 10:
                    continue
                assert np.all(group[l] == group[h])
                for name, y in values.items():
                    y = np.asarray(y, dtype=float)
                    single = comparison.endswith("_forecast")
                    right = y[h] if not single else np.zeros(len(h))
                    m, lo, hi = ci(series[l], series[h], y[l], right)
                    result.append(
                        dict(
                            team=team,
                            comparison=comparison,
                            scope=scope,
                            split=split,
                            metric=name,
                            pairs=len(l),
                            series=m,
                            left=y[l].mean(),
                            right=right.mean() if not single else np.nan,
                            difference=y[l].mean() - right.mean() if not single else np.nan,
                            lo=lo,
                            hi=hi,
                        )
                    )

        pair = match(use, loss, group, state)
        print(team, "eligible", use.sum(), "loss", sum(use & loss), "matches", len(pair[0]))
        comp = "loss_vs_gain"
        emit(
            pair,
            comp,
            "opening",
            dict(
                prior_progress=pre,
                prior_travel=disp,
                clock=clock,
                t_pressure=attack,
                ct_guard=guard,
                gear_balance=balance,
                duel_range=dueldist[i, s],
                other_site=other[i, s],
                prior_shift=(lean[:, 6] - 2 * lean[:, 1] + lean[:, 0]).clip(-500, 500),
                departure_2s=depart,
                alive_2s=live[:, 11],
                round_win=won,
            ),
        )
        emit(
            pair, comp, "steps", dict(pre_step=pre_step, post_step=post_step, change=post_step * 1.0 - pre_step), audio
        )
        for frame in (9, 10, 11, 12, 13):
            seconds = off[frame] / 64
            delta = (lean[:, frame] - lean[:, 6]).clip(-250 * seconds, 250 * seconds)
            vals = dict(progress=delta, travel=norm(p[:, frame] - p[:, 6]), to_duel=marker[:, 6] - marker[:, frame])
            if frame == 11:
                vals.update(
                    change=delta - pre,
                    departure=depart,
                    fire=fires[i, s, 1],
                    travel_change=vals["travel"] - disp,
                    duel_change=vals["to_duel"] - (marker[:, 0] - marker[:, 6]),
                )
            emit(pair, comp, f"{seconds:g}s", vals, live[:, frame])
            if frame == 11:
                emit(pair, comp, "quiet_2s", vals, clean & live[:, 11])
                emit(pair, comp, "still_2s", vals, slow & live[:, 11])
                emit(
                    pair,
                    comp,
                    "same_site_2s",
                    vals,
                    live[:, 11] & (here[i, np.minimum(k, v)] < other[i, np.minimum(k, v)]),
                )
                for name, ix in f.groupby("map").indices.items():
                    emit(
                        pair,
                        comp,
                        "map_" + name,
                        dict(progress=delta, departure=depart),
                        live[:, 11] & np.isin(i, ix),
                        True,
                    )
        for outcome, which in (("loss", loss), ("gain", ~loss)):
            departpair = match(use & clean & live[:, 11] & which, depart, group, state)
            emit(
                departpair,
                "depart_vs_stay",
                outcome + "_quiet_2s",
                dict(round_win=won, prior_progress=pre, t_pressure=attack, ct_guard=guard, gear_balance=balance),
            )
        if team == "CT":
            with np.load(OUT / "exactfield-local.npz") as e:
                now = e["age"] == 0
                np.testing.assert_array_equal(e["g"][now], i)
                np.testing.assert_array_equal(e["r"][now], r)
                line = e["wall"][now] & ~e["smoke"][now] & (e["angle"][now] < 45)
            # Opponents other than the one fighting CT. Surviving CTs only.
            ts = np.arange(5) != np.minimum(k, v)[:, None]
            spot = line[:, 5:, :5].any(1) & ts
            noise = (steps[:, :5, 0] | fires[:, :5, 0]) & ts
            local = norm(pos[:, :5] - pos[i, ct, None]) < 1200
            extra = ts & local
            extra_noisy = (extra & noise).any(1)
            other_pressure = np.exp(-other[:, :5] / 850).sum(1)
            push = (path[i, focus, 0, :5] - here[:, :5]).clip(-500, 500)
            base = np.c_[
                np.eye(f["map"].nunique())[pd.factorize(f["map"])[0]],
                focus,
                clock,
                here[i, s],
                other[i, s],
                here[i, ct],
                disp,
                pre,
                lean[:, 6] - lean[:, 2],
                norm(p[:, 6] - p[:, 2]),
                balance,
                gear.sum(1),
                guard,
                dueldist[i, s],
                pre_step,
                audio,
                x[i, 5, s, 10],
                x[i, 5, s, 5],
            ]
            cues = np.c_[
                spot.sum(1),
                (spot & local).sum(1),
                noise.sum(1),
                (noise & local).sum(1),
                fires[:, :5, 0].sum(1),
                (fires[:, :5, 0] & extra).sum(1),
            ]
            mass = np.c_[attack, other_pressure, extra.sum(1), here[i, np.minimum(k, v)]]
            motion = np.c_[mass, push.mean(1), (push * nearby[:, :5]).sum(1), np.sum(push > 150, axis=1)]
            start = np.c_[base, loss]
            companions = (np.arange(5, 10) != ct[:, None]) & (np.arange(5, 10) != s[:, None])
            ct_push = (path[i, focus, 0, 5:] - here[:, 5:]).clip(-500, 500)
            mates = np.c_[
                (np.exp(-other[:, 5:] / 850) * companions).sum(1),
                (ct_push * companions).sum(1),
                ((here[:, 5:] > other[:, 5:]) & companions).sum(1),
                (steps[:, 5:, 0] & companions).sum(1),
            ]
            context = np.c_[start, motion]
            duelist = np.minimum(k, v)
            duel_team = np.c_[start, mates, here[i, duelist], other[i, duelist], push[i, duelist]]
            # Hold all defender summaries and both duelists fixed as predictors.
            # Additional attackers are the only added variables.
            support = np.c_[
                (nearby[:, :5] * ts).sum(1),
                (np.exp(-other[:, :5] / 850) * ts).sum(1),
                extra.sum(1),
                (push * ts).sum(1) / 4,
                (push * nearby[:, :5] * ts).sum(1),
                ((push > 150) & ts).sum(1),
            ]
            pred = forecast(
                use,
                depart,
                series,
                r < n,
                dict(
                    base=base,
                    result=start,
                    lines=np.c_[start, cues[:, :2]],
                    emissions=np.c_[start, cues[:, 2:]],
                    reports=np.c_[start, cues],
                    positions=np.c_[start, mass],
                    motion=context,
                    without_result=np.c_[base, motion],
                    full=np.c_[context, cues],
                    duel_team=duel_team,
                    support=np.c_[duel_team, support],
                ),
                emit,
                slow,
            )
            # Labels on all clocks where nine survivors and no plant still hold.
            forecast(
                use & clean,
                won,
                series,
                r < n,
                dict(
                    base=context,
                    after=np.c_[context, depart],
                    movement=np.c_[context, depart, advance, norm(p[:, 11] - p[:, 6]), post_step],
                ),
                emit,
                label="win_forecast",
            )
            strict = depart & (norm(p[:, 11] - p[:, 6]) >= 120)
            forecast(use, strict, series, r < n, dict(base=start, motion=context), emit, label="physical_forecast")
            for name, mask, threshold in (("still", slow, 0.25), ("moving", ~slow, 0.5)):
                choice = use & mask & (r >= n) & (pred["motion"] >= threshold)
                print(name, "extra", choice.sum(), depart[choice].sum())
                for target in (True, False):
                    rows = np.flatnonzero(choice & (depart == target))
                    if len(rows):
                        h = rows[pred["motion"][rows].argmax()]
                        print(
                            f.demo.iloc[h],
                            f["round"].iloc[h],
                            "tick",
                            tick[h],
                            "r",
                            r[h],
                            "CT",
                            s[h],
                            "seconds",
                            round(clock[h], 2),
                            "killer",
                            k[h],
                            "victim",
                            v[h],
                            "result_p",
                            round(pred["result"][h], 3),
                            "p",
                            round(pred["motion"][h], 3),
                            "prior",
                            round(pre[h]),
                            "prior_travel",
                            round(disp[h]),
                            "to_duel",
                            round(marker[h, 6] - marker[h, 11]),
                            "advance",
                            round(advance[h]),
                            "travel",
                            round(norm(p[h, 11] - p[h, 6])),
                            "other_T",
                            extra[h].sum(),
                            "loss",
                            loss[h],
                            "won",
                            won[h],
                        )
            for comp, mask, positive in (
                ("crowd_vs_thin", use, extra.sum(1) >= 2),
                ("noise_vs_quiet", use & audio & extra.any(1), extra_noisy),
                ("line_vs_none", use, spot.any(1)),
            ):
                controls = state.copy()
                # Concentration itself varies in the first comparison.
                if comp == "crowd_vs_thin":
                    controls[:, 5] = 0
                else:
                    controls = np.c_[controls, extra.sum(1), push.mean(1) / 150]
                key = group * 2 + loss
                if comp != "crowd_vs_thin":
                    key = key * 5 + extra.sum(1)
                pair = match(mask, positive, key, controls)
                vals = dict(
                    departure=depart,
                    physical=strict,
                    prior_progress=pre,
                    pressure=attack,
                    others=extra.sum(1),
                    gear_balance=balance,
                    advance=advance,
                    win=won,
                )
                emit(pair, comp, "2s", vals, live[:, 11])
                emit(pair, comp, "still_2s", dict(departure=depart, progress=advance), slow & live[:, 11])
                emit(pair, comp, "quiet_2s", dict(departure=depart, win=won), clean & live[:, 11])
    return pd.DataFrame(result)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "exactgrid-local.npz") as z:
        out = study(d, n, z)
    out.to_csv(OUT / "exactshift.csv", index=False, float_format="%.6f")
    print(out.query("split=='extra' and team=='CT' and metric=='brier'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
