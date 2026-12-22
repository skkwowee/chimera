"""Esseneite. Does a new wound signal a counter after a trade?

Development only. Consider every unique opposing firearm kill at a tick.
Keep the shooter alive with one or more enemies left and an active round.
A trade means their victim gun-killed at least one teammate in the last
96 ticks strictly before this kill. Counter means another opposing gun
kill of the shooter after the reading by 96 ticks after the original kill.
Death includes other causes. Also predict another gun kill by the shooter
and round win. Read at kill tick and separately at +16, actively updating
the controls. Early ends and deaths are excluded at +16. The longer lead
at +0 and the later risk set must not be compared as identical tasks.

Main contrast is a 32-tick injury signal through the kill beyond health,
numbers, side, public clock, prior friendly equipment and shots at +0.
Then test a separate injury signal *after* the kill on the delayed clock.
Use friendly indicators only. Include teammate and stale injury controls.
Recent means at least one positive opposing gun injury received by the
shooter. The opponent causing it, whether that player is still alive and
whether they later kill the shooter are retrospective spectator labels.
Do not interpret reports as perception or these associations as causal.
No enemy position, health or inferred attacker identity in forecasts.

Approximate health starts at the last regular development snapshot or
100 at freeze. Subtract each subsequent hurt amount through reading,
allowing half a point per message for integer rounding. Clip live health
to 1-100. Audit this reconstruction on later sampled live poses with the
current sample hidden. Snapshot equipment and ammunition can be stale.
The HP model includes thresholds and the living teammates' total health.
The timing model splits incoming reports by proximity to the reading.

Matched comparisons restrict to wounded shooters with common support
by ten-point estimated health bands, side, trade, plant and team counts
capped at three. Overlap weights are held fixed in series resampling.
Trigger rules call once per round at the first survived post-kill wound
through their specified tick caps. Coverage refers to rounds with an
eligible kill and event_hits counts overlapping kills before deduplication.
Stack adds inner four-group series cross-fitted counter and additional
kill probabilities to the direct +16 round win model. Risk and Again
add each branch alone. Calibrate instead adds the corresponding inner
win forecast to test whether reassessing the direct risk suffices.

Pooled models learn from all eligible kills. Refit separately within
trades. Strict excludes tournament, both teams and map. Teams permits
map. Maps excludes map alone. Tantalite ridge logistic, train scales.
Gain is reference minus new Brier. Intervals resample series 5000 times
with predictions fixed. Residual rows give observed minus predicted.
Calls use the earliest qualifying kill per round with median seconds to
counter on hits. Examples give absolute tick and one-based friendly slots.
Multiple overlapping windows and hypotheses, exploratory only.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development
from omphaciteview16 import bootstrap, first, folds, logits, scale, window
from scipy.special import expit

FILE = OUT / "esseneiteview.csv"


def load():
    d, h, _, _ = development()
    raw = np.load(OUT / "popfire-local.npz")["events"]
    start = np.zeros(len(d), int)
    end = start.copy()
    plant = np.full(len(d), np.inf)
    idx = d.groupby(["series", "demo", "round"])["seconds"].transform("idxmin").to_numpy()
    for (s, m), ix in d.groupby(["series", "demo"]).indices.items():
        rounds = d["round"].to_numpy()[ix] - 1
        start[ix], end[ix] = np.load(OUT / "smokecenters_local" / f"{s}_{m}.npz")["rounds"][rounds].T
        plant[ix] = start[ix] + np.load(DEST / "clock_local" / f"{s}_{m}.npy")[rounds, 0]
    rr, t, s, v, g, k, p = raw.T
    death = (k == 1) & (v >= 0)
    gun = death & (s >= 0) & (g == 1) & (s // 5 != v // 5)
    fall = np.full((len(d), 10), 10**9)
    fall[rr[death], v[death]] = t[death]
    by = np.full_like(fall, -1)
    by[rr[gun], v[gun]] = s[gun]
    stamp = start + (d.seconds.to_numpy() * 64).astype(int)
    np.testing.assert_array_equal(fall[idx] > stamp[:, None], h[:, -1, :, 5] > 0)
    index = idx * 10**7 + stamp
    assert (np.diff(index) > 0).all()
    events = raw[gun, :4]
    hurt = raw[(k == 0) & (v >= 0)]
    return d, dict(
        start=start,
        end=end,
        plant=plant,
        raw=raw,
        hurt=hurt,
        fall=fall,
        by=by,
        events=events,
        stamp=stamp,
        idx=idx,
        index=index,
        state=h[:, -1, :, 5:9],
    )


def snapshot(z, r, tick, blind=False):
    """Only past or current HP observations and subsequent hurt records."""
    ix = np.searchsorted(z["index"], r * 10**7 + tick, side="left" if blind else "right") - 1
    known = (ix >= 0) & (z["idx"][ix] == r)
    previous = np.where(known, z["stamp"][ix], z["start"][r])
    assert (previous <= tick).all()
    hp = np.where(known[:, None], z["state"][ix, :, 0], 100.0).astype(float)
    records = z["hurt"]
    key = records[:, 0] * 10**7 + records[:, 1]
    lo = np.searchsorted(key, r * 10**7 + previous, side="right")
    hi = np.searchsorted(key, r * 10**7 + tick, side="right")
    n = hi - lo
    a = np.repeat(np.arange(len(r)), n)
    y = records[np.arange(len(a)) + (hi - n.cumsum())[a]]
    np.subtract.at(hp, (a, y[:, 3]), y[:, 6] + 0.5)
    live = z["fall"][r] > tick[:, None]
    return np.where(live, np.rint(hp).clip(1, 100), 0), known, ix, tick - previous


def audit(z, rows):
    tick = z["stamp"]
    est, _, _, gap = snapshot(z, z["idx"], tick, True)
    truth = z["state"][:, :, 0]
    live = truth > 0
    assert (gap > 0).all()
    for name, mask in dict(all=live, wounded=live & (truth < 100)).items():
        err = abs(est[mask] - truth[mask])
        rows.append(
            dict(
                kind="audit",
                scope=name,
                n=len(err),
                mae=err.mean(),
                within2=(err <= 2).mean(),
                p99=np.quantile(err, 0.99),
                worst=err.max(),
            )
        )
        print(name, "HP audit", len(err), err.mean(), np.quantile(err, 0.99), err.max(), flush=True)


def cases(z, delay):
    r, tick, i, j = z["events"].T
    now = tick + delay
    a = np.arange(len(r))
    _, key, count = np.unique(r * 10**7 + tick, return_inverse=True, return_counts=True)
    live = z["fall"][r] > now[:, None]
    enemy = live & (np.arange(10)[None, :] // 5 != i[:, None] // 5)
    keep = (count[key] == 1) & live[a, i] & enemy.any(1) & (z["end"][r] > now)
    r, tick, i, j, now, live = [v[keep] for v in (r, tick, i, j, now, live)]
    fall = z["fall"][r]
    by = z["by"][r]
    lag = np.where((by == j[:, None]) & (fall < tick[:, None]), tick[:, None] - fall, 9999).min(1)
    trade = lag <= 96
    side = i // 5
    mates = live & (np.arange(10)[None, :] // 5 == side[:, None]) & (np.arange(10)[None, :] != i[:, None])
    return dict(r=r, tick=tick, i=i, j=j, now=now, live=live, lag=lag, trade=trade, side=side, mates=mates)


def outcomes(d, z, t):
    r, i, tick, now = [t[k] for k in ("r", "i", "tick", "now")]
    loss = z["fall"][r, i] - now
    die = z["fall"][r, i] <= tick + 96
    counter = die & (z["by"][r, i] >= 0)
    assert (loss > 0).all()
    nxt = (z["by"][r] == i[:, None]) & (z["fall"][r] > now[:, None]) & (z["fall"][r] <= tick[:, None] + 96)
    t.update(loss=loss)
    return dict(counter=counter, death=die, again=nxt.any(1), win=d.win.to_numpy()[r] != i // 5)


def activity(z, t, delay):
    r, i, j, tick, now, mates = [t[k] for k in ("r", "i", "j", "tick", "now", "mates")]
    n = len(r)
    a, e = window(z["raw"], r, now - 128, 128)
    _, when, s, v, g, k, p = e.T
    age = tick[a] - when
    aimed = (s >= 0) & (v >= 0) & (s // 5 != v // 5) & (g == 1) & (k == 0) & (p > 0)
    hurt = aimed & (v == i[a])
    buddy = aimed & mates[a, v]
    fired = (s >= 0) & (g == 1) & (k == 2)

    def count(flag):
        return np.bincount(a[flag], minlength=n)

    def any_event(flag):
        return count(flag) > 0

    at = (age >= 0) & (age < 32)
    shot = fired & (s == i[a])
    friend = fired & mates[a, s]
    recent = any_event(hurt & at)
    lag = any_event(hurt & (age >= 32) & (age < 64))
    peer = any_event(buddy & at)
    after = any_event(hurt & (age < 0))
    latest = any_event(hurt & (age >= 0) & (age < 8))
    active = any_event(hurt & at & (s != j[a]) & (z["fall"][r[a], s] > tick[a]))
    victim = any_event(hurt & at & (s == j[a]))
    other = any_event(hurt & at & (s != j[a]))
    t.update(
        recent=recent,
        stale=lag,
        peer=peer,
        after=after,
        latest=latest,
        living_source=active,
        defeated=victim & ~other,
        only_other=other & ~victim,
        same_killer=any_event(hurt & at & (s == z["by"][r[a], i[a]])),
    )
    fire = np.c_[
        count(shot & at).clip(max=10),
        count(friend & at).clip(max=20),
        count(shot & (age >= 32)).clip(max=18),
        count(friend & (age >= 32)).clip(max=35),
        any_event(shot & (age > 0) & (age < 12)),
        any_event(friend & at),
    ]
    if delay:
        fire = np.c_[fire, count(shot & (age < 0)), count(friend & (age < 0)), any_event(friend & (age < 0))]
    return fire, dict(
        recent=recent,
        stale=lag,
        peer=peer,
        after=after,
        prior=any_event(hurt & (age >= 0) & (age < delay)),
        wrong=any_event(buddy & (age < 0)),
        timing=np.c_[latest, any_event(hurt & (age == 0)), count(hurt & at).clip(max=3)],
    )


def features(z, t, delay):
    r, i, tick, now, trade, mates = [t[k] for k in ("r", "i", "tick", "now", "trade", "mates")]
    w = np.arange(len(r))
    hp, known, ix, gap = snapshot(z, r, now)
    gear = z["state"][ix]
    here = hp[w, i]
    team = (mates * hp).sum(1)
    own = mates.sum(1) + 1
    other = t["live"].sum(1) - own
    plant = np.where(now >= z["plant"][r], now - z["plant"][r], 0) / 64
    planted = now >= z["plant"][r]
    time = (now - z["start"][r]) / 64
    fire, cue = activity(z, t, delay)
    since = np.where(trade, t["lag"], 96)
    phase = np.c_[
        i // 5,
        own,
        other,
        own - other,
        own == 1,
        other == 1,
        time,
        planted,
        plant,
        planted * (i // 5),
        known,
        gap.clip(max=320),
        gear[w, i, 1:] * known[:, None],
        (mates * gear[:, :, 2]).sum(1) * known,
    ]
    status = np.c_[phase, trade, since, fire]
    h = np.c_[status, here, here == 100, here <= 25, here <= 50, team]
    recent = cue["recent"]
    fresh = np.c_[h, recent]
    x = dict(status=status, hp=h, recent=fresh)
    if not delay:
        x.update(lag=np.c_[h, cue["stale"]], peer=np.c_[h, cue["peer"]], timing=np.c_[fresh, cue["timing"]])
    else:
        x.update(after=np.c_[fresh, cue["after"]], prior=np.c_[fresh, cue["prior"]], wrong=np.c_[fresh, cue["wrong"]])
    first_in_round = np.isin(w, np.unique(r, return_index=True)[1])
    first_trade = np.flatnonzero(trade)
    first_trade = first_trade[np.unique(r[first_trade], return_index=True)[1]]
    t.update(hp=here, own=own, other=other, planted=planted)
    masks = dict(
        all=r >= 0,
        trade=trade,
        ordinary=~trade,
        first=first_in_round,
        first_trade=np.isin(w, first_trade),
        t=(i < 5),
        ct=(i >= 5),
        plant=planted,
        pre=~planted,
        wounded=here < 100,
        low=here <= 50,
        full=here == 100,
        injured=recent,
        latest=t["latest"],
        stale=~recent & (here < 100),
        living_source=t["living_source"],
        defeated=t["defeated"],
        other_only=t["only_other"],
        no_recent=~recent,
    )
    if delay:
        masks.update(
            after=t["after"],
            no_after=~t["after"],
            new=t["after"] & ~recent,
            sustained=t["after"] & recent,
            ended=~t["after"] & recent,
        )
    for name in (
        "injured",
        "living_source",
        "latest",
        "stale",
        "defeated",
        "other_only",
        "wounded",
        "low",
        "full",
        "no_recent",
        "after",
        "no_after",
        "new",
        "sustained",
        "ended",
    ):
        if name in masks:
            masks["trade_" + name] = trade & masks[name]
    assert all(np.isfinite(v).all() for v in x.values())
    return x, masks


def fit(x, truth, cv, group):
    p = {k: np.full_like(truth, np.nan) for k in x}
    for a, b in cv:
        tr, te = a[group], b[group]
        assert not (tr & te).any() and np.isnan(p["hp"][te]).all()
        for name, v in x.items():
            left, right = scale(v, tr, te)
            p[name][te] = expit(right @ logits(left, truth[tr], steps=14))
    assert all(np.isfinite(v).all() for v in p.values())
    return p


def calls(rows, d, t, y, masks, p, delay):
    for scope in ("all", "trade"):
        mask = masks[scope]
        for key in ("hp", "recent") if not delay else ("recent", "after"):
            q = p[key][:, 0]
            for cut in (0.15, 0.2, 0.25, 0.35, 0.5):
                idx = first(t["r"], t["now"], q, mask & (q >= cut))
                if not len(idx):
                    continue
                hit = idx[y["counter"][idx]]
                rows.append(
                    dict(
                        kind="call",
                        delay=delay,
                        scope=scope,
                        split="strict",
                        model=key,
                        target="counter",
                        cut=cut,
                        rounds=len(np.unique(t["r"][mask])),
                        n=len(idx),
                        hits=len(hit),
                        miss=len(idx) - len(hit),
                        observed=len(hit) / len(idx),
                        pred=q[idx].mean(),
                        lead=np.median(t["loss"][hit]) / 64 if len(hit) else np.nan,
                        win=y["win"][idx].sum(),
                        injured=t["recent"][idx].sum(),
                        after=t["after"][idx].sum(),
                    )
                )
                if scope != "trade" or key != "after" or cut != 0.25:
                    continue
                for label, select in dict(hit=y["counter"], miss=~y["counter"]).items():
                    candidates = idx[select[idx] & t["after"][idx]]
                    if not len(candidates):
                        continue
                    k = candidates[np.argmax(q[candidates])]
                    ex = d.iloc[t["r"][k]]
                    print(
                        "replay",
                        label,
                        ex.pair,
                        ex["map"],
                        ex["round"],
                        int(t["now"][k]),
                        "CT" if t["i"][k] >= 5 else "T",
                        t["i"][k] % 5 + 1,
                        {name: round(float(v[k, 0]), 4) for name, v in p.items()},
                        {name: int(t[name][k]) for name in ("hp", "lag", "own", "other", "recent", "after")},
                        "loss",
                        int(t["loss"][k]) if y["death"][k] else None,
                        "win",
                        int(y["win"][k]),
                        flush=True,
                    )


def evaluate(rows, d, t, y, masks, p, split, delay, family):
    truth = np.column_stack(list(y.values())).astype(float)
    errors = {k: (q - truth) ** 2 for k, q in p.items()}
    print("results", delay, family, split, {k: round(float(v[:, 0].mean()), 6) for k, v in errors.items()}, flush=True)
    contrasts = [("hp", "status"), ("recent", "hp")]
    if delay:
        contrasts.extend([("after", "recent"), ("after", "prior"), ("after", "wrong")])
    else:
        contrasts.extend([("recent", "lag"), ("recent", "peer"), ("timing", "recent")])
    for scope, m in masks.items():
        n = m.sum()
        if n < 1:
            continue
        meta = dict(delay=delay, scope=scope, family=family, n=n, rounds=len(np.unique(t["r"][m])), split=split)
        ci = bootstrap(d, t["r"][m])
        if split == "strict" and family == "pooled":
            hit = m & y["counter"]
            rows.append(
                dict(
                    kind="groups",
                    **meta,
                    **{k: v[m].sum() for k, v in y.items()},
                    injured=t["recent"][m].sum(),
                    after=t["after"][m].sum(),
                    hp=t["hp"][m].mean(),
                    living=t["living_source"][m].sum(),
                    same_source=t["same_killer"][hit].sum(),
                    lead=np.median(t["loss"][hit]) / 64 if hit.any() else np.nan,
                )
            )
            ref = "recent" if delay else "hp"
            for col, key in ((0, "counter"), (3, "win")):
                q = p[ref][m, col]
                z = y[key][m]
                rows.append(
                    dict(kind="residual", **meta, target=key, model=ref, observed=z.mean(), pred=q.mean(), **ci(z - q))
                )
        if scope not in (
            "all",
            "trade",
            "ordinary",
            "first",
            "first_trade",
            "wounded",
            "trade_wounded",
            "low",
            "t",
            "ct",
            "pre",
            "plant",
        ):
            continue
        if split != "strict" and scope not in ("all", "trade"):
            continue
        for model, ref in contrasts:
            if model not in p or ref not in p:
                continue
            if scope not in ("all", "trade") and (model, ref) not in (("recent", "hp"), ("after", "recent")):
                continue
            for col, key in enumerate(y):
                if scope not in ("all", "trade") and key not in ("counter", "win"):
                    continue
                loss = errors[model][m, col]
                base = errors[ref][m, col]
                rows.append(
                    dict(
                        kind="score",
                        **meta,
                        target=key,
                        model=model,
                        ref=ref,
                        score=loss.mean(),
                        base=base.mean(),
                        pred=p[model][m, col].mean(),
                        observed=truth[m, col].mean(),
                        **ci(base - loss),
                    )
                )


def matched(d, t, y, rows, delay):
    """Overlap-weighted wound contrast with the same coarse health and counts."""
    r = t["r"]
    code = np.column_stack(
        [t["side"], t["trade"], t["planted"], (t["hp"] - 1) // 10, np.minimum(t["own"], 3), np.minimum(t["other"], 3)]
    )
    for name, subset in dict(all=t["hp"] < 100, trade=(t["hp"] < 100) & t["trade"]).items():
        group = np.unique(code[subset], axis=0, return_inverse=True)[1]
        injury = t["after" if delay else "recent"][subset]
        n = np.bincount(group)
        a = np.bincount(group, injury)
        weight = np.where(injury, 1 - a[group] / n[group], a[group] / n[group])
        active = weight > 0
        series = pd.factorize(d.series.iloc[r[subset]])[0]
        count = series.max() + 1
        boot = np.random.default_rng(16).multinomial(count, np.ones(count) / count, size=5000)
        for key in ("counter", "win"):
            val = y[key][subset]

            def rate(mask, weight=weight, series=series, val=val, boot=boot):
                wt = weight * mask
                mass = np.bincount(series, wt)
                total = np.bincount(series, wt * val)
                return total.sum() / mass.sum(), (boot @ total) / (boot @ mass).clip(min=1e-9)

            new, sampled = rate(injury)
            old, reference = rate(~injury)
            lo, hi = np.quantile(sampled - reference, [0.025, 0.975])
            rows.append(
                dict(
                    kind="matched",
                    delay=delay,
                    scope=name,
                    target=key,
                    n=active.sum(),
                    injured=(active & injury).sum(),
                    eligible=injury.sum(),
                    observed=new,
                    base=old,
                    gain=new - old,
                    low=lo,
                    high=hi,
                    series=count,
                )
            )


def triggers(rows, d, z, t, y):
    """No fitted scores. Fire once at the first survived post-kill wound."""
    r, i, tick = t["r"], t["i"], t["tick"]
    a, e = window(z["raw"], r, tick, 64)
    _, at, s, v, g, k, p = e.T
    received = (v == i[a]) & (s >= 0) & (s // 5 != v // 5) & (g == 1) & (k == 0) & (p > 0)
    first_hit = np.full(len(i), 999)
    np.minimum.at(first_hit, a[received], at[received] - tick[a[received]])
    now = tick + first_hit
    live = z["fall"][r] > now[:, None]
    active = (live & (np.arange(10)[None, :] // 5 != i[:, None] // 5)).any(1)
    eligible = (t["loss"] > first_hit) & (now < z["end"][r]) & active
    for name, scope in dict(all=r >= 0, trade=t["trade"]).items():
        for cap in (8, 16, 32, 64):
            trigger = scope & eligible & (first_hit <= cap)
            # Restrict to one alert per round even if multiple overlapping kills qualify.
            idx = first(r, now, tick, trigger)
            hit = idx[y["counter"][idx]]
            rows.append(
                dict(
                    kind="trigger",
                    scope=name,
                    target="counter",
                    cut=cap,
                    n=len(idx),
                    rounds=len(np.unique(r[scope])),
                    eligible=scope.sum(),
                    possible=(scope & y["counter"]).sum(),
                    events=trigger.sum(),
                    event_hits=(trigger & y["counter"]).sum(),
                    hits=len(hit),
                    miss=len(idx) - len(hit),
                    observed=len(hit) / len(idx),
                    lead=np.median((t["loss"][hit] - first_hit[hit]) / 64),
                    wait=np.median(first_hit[idx]) / 64,
                    win=y["win"][idx].sum(),
                )
            )


def stacked(d, t, y, x, p, cv, group, rows, masks, split):
    """Cross-fit counter, continuation and win probabilities in outer folds."""
    series = pd.factorize(d.series.iloc[t["r"]])[0] % 4
    model = "after"
    truth = np.column_stack([y["counter"], y["again"], y["win"]]).astype(float)
    target = y["win"].astype(float)[:, None]
    sub = dict(stack=[0, 1], risk=[0], again=[1], calibrate=[2])
    forecasts = {k: np.full(len(target), np.nan) for k in sub}
    direct = x[model]
    for a, b in cv:
        tr, te = a[group], b[group]
        branch = np.zeros_like(truth)
        branch[te] = p[model][te][:, [0, 2, 3]]
        for k in np.unique(series[tr]):
            use = tr & (series != k)
            pred = tr & (series == k)
            lft, rgt = scale(direct, use, pred)
            branch[pred] = expit(rgt @ logits(lft, truth[use], steps=14))
        for name, indices in sub.items():
            lft, rgt = scale(np.c_[direct, branch[:, indices]], tr, te)
            forecasts[name][te] = expit(rgt @ logits(lft, target[tr], steps=14)).ravel()
    forecasts[model] = p[model][:, 3]
    assert all(np.isfinite(q).all() for q in forecasts.values())
    for name in ("all", "trade", "first", "first_trade", "after", "trade_after"):
        m = masks[name]
        ci = bootstrap(d, t["r"][m])
        for key, ref in (
            ("stack", model),
            ("risk", model),
            ("again", model),
            ("calibrate", model),
            ("stack", "calibrate"),
            ("stack", "risk"),
        ):
            old = (forecasts[ref][m] - target[m, 0]) ** 2
            loss = (forecasts[key][m] - target[m, 0]) ** 2
            rows.append(
                dict(
                    kind="stage",
                    delay=16,
                    scope=name,
                    family="pooled",
                    split=split,
                    n=m.sum(),
                    model=key,
                    ref=ref,
                    target="win",
                    score=loss.mean(),
                    base=old.mean(),
                    pred=forecasts[key][m].mean(),
                    observed=target[m].mean(),
                    **ci(old - loss),
                )
            )


def main():
    d, z = load()
    rows = []
    audit(z, rows)
    for delay in (0, 16):
        t = cases(z, delay)
        y = outcomes(d, z, t)
        x, masks = features(z, t, delay)
        truth = np.column_stack(list(y.values())).astype(float)
        matched(d, t, y, rows, delay)
        if not delay:
            triggers(rows, d, z, t, y)
        for family, m in (("pooled", masks["all"]), ("refit", masks["trade"])):
            group, plan = folds(d, t["r"][m])
            for split, cv in plan.items():
                designs = {k: v[m] for k, v in x.items() if split == "strict" or k in ("hp", "recent", "after")}
                p = fit(designs, truth[m], cv, group)
                if split == "strict" and family == "pooled":
                    calls(rows, d, t, y, masks, p, delay)
                if delay and family == "pooled":
                    stacked(d, t, y, x, p, cv, group, rows, masks, split)
                views = masks if family == "pooled" else {"trade": np.ones(m.sum(), bool)}
                evaluate(
                    rows,
                    d,
                    {k: v[m] for k, v in t.items()},
                    {k: v[m] for k, v in y.items()},
                    views,
                    p,
                    split,
                    delay,
                    family,
                )
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
