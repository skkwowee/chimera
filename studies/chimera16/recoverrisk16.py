"""Forecast death drops and fast C4 pickups on *every* preplant holder clock.

Forecast before seeing a kill. Positive if the current holder drops the C4
on their death tick in (0,3] seconds, with the pickup branch requiring a
subsequent pickup within five more seconds, before another drop, plant or
round end. Death after planting, a handoff, and a round-ending death without
a recorded drop are negatives. A round ending before pickup counts as no
fast recovery. Neither branch estimates the effect of an intervention.

Use gapopener's held distribution at inference only. Fit recovery on training
drops, estimate the chance of a drop given the carrier is the first casualty,
and model drops after other first events separately. Integrate both branches
over all held clocks. The direct control learns all three exclusive outcomes
in one multinomial model. The lead sensitivity counts deaths before one
second as misses. All clocks remain in the denominator.
Measured steps in range, firing, and sampled sight do not establish perception.

Models share a current live-carrier flag. The nearest control uses closest
T path alone. Race adds nearest CT, allies adds all teammates instead.
Team uses nearest and total path-based proximity on each side. Forward,
backward and static add equally many straight-line proximity fields.
Duplicate repeats the four existing route terms, controlling for reduced
effective shrinkage from adding highly correlated fields.
All recovery ablations share the same forecast probability of a drop.
Alert rows use first score crossing per round, except top100, which ranks
clocks retrospectively without looking at labels. Percentile intervals
resample whole series with held predictions fixed.
"""

import argparse

import numpy as np
import pandas as pd
from competition16 import degrees
from gapcall16 import choose
from gapcascade16 import opening
from gapdouble16 import setup
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from radarwin16 import mass
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler


def labels(d, h, r, c):
    sec = d.seconds.to_numpy(int)
    rnd = d["round"].to_numpy(int)
    carrier = np.full(len(d), -1)
    carrier[r] = c
    drop = np.full((len(d), 8), -1, int)
    tick = np.zeros(len(d), int)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        key = f"{series}_{demo}"
        records = np.load(OUT / "forkdrops_local" / (key + ".npy"))
        bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
        tick[ix] = bounds[rnd[ix] - 1, 0] + 64 * sec[ix]
        for row in records[records[:, 3] == 1]:
            k, t, i = row[:3]
            delta = t - 64 * sec[ix]
            j = ix[(rnd[ix] == k) & (carrier[ix] == i) & (delta > 0) & (delta <= 192)]
            assert len(j) <= 1 and (drop[j, 3] == -1).all()
            drop[j] = row
    v = drop[r]
    found = v[:, 3] == 1
    delay = v[:, 4]
    assert not (v[found, 6] > 0).any()
    pickup = (delay > 0) & (delay <= 320)
    assert (v[pickup, 5] != c[pickup]).all() and (v[pickup, 7] > delay[pickup]).all()
    with np.load(OUT / "outcomes-local.npz") as f:
        when = f["when"][r, c]
        killer = f["who"][r, c]
    np.testing.assert_array_equal(when[found], (v[:, 1] - 64 * sec[r])[found])
    first = opening(h)[1][r] == c
    return dict(
        drop=found,
        recover=pickup,
        unclaimed=found & ~pickup,
        first=first,
        timing=when,
        picker=v[:, 5],
        delay=delay,
        killer=killer,
        tick=tick[r],
        death=(when > 0) & (when <= 192),
        short=found & (v[:, 7] <= 320),
    )


def fields(d, h, r, c):
    x = h[r, -1]
    live = x[:, :, 5] > 0
    idx = np.arange(len(r))
    others = live.copy()
    others[idx, c] = False
    t = others[:, :5].sum(1)
    ct = others[:, 5:].sum(1)
    paths = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[r]
    route = paths[idx, -1, :, c, 3]
    line = paths[idx, -1, :, c, 0]
    allies = np.where(others[:, :5], route[:, :5], np.inf)
    friend = allies.argmin(1)
    nearest = allies.min(1)
    old = paths[idx, 0, :, c, 3]
    close = np.exp(-route / 600) * others
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1, c]
    hp = x[:, :, 5] / 100
    before = h[r, -3]
    gain = (old - route).clip(-300, 300) / 300
    speed = np.linalg.norm(x[:, :, :3] - before[:, :, :3], axis=2).clip(max=300) / 300
    with np.load(OUT / "pastview-local.npz") as z:
        view = z["possible"][r, -5:]
        flash = z["flash"][r, -1]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r].sum(1).clip(max=10)
    steps = np.load(OUT / "demosound-local.npz")["events"][r, -4:, :, 1]
    heard = np.zeros((len(r), 10, 10), bool)
    # Listener times are interpolated from two poses no later than cutoff.
    for k in range(4):
        ev = steps[:, k]
        lag = ev[:, None, :, 1:2] / 32
        pos = lag * h[r, k - 5, :, None, :3] + (1 - lag) * h[r, k - 4, :, None, :3]
        dist = np.linalg.norm(pos - ev[:, None, :, 3:], axis=3)
        heard |= (ev[:, None, :, 0] > 0) & (ev[:, None, :, 2] > 0) & (dist <= ev[:, None, :, 2])
    aim = np.exp(-degrees(x) / 15)
    foe = live[:, 5:]
    pressure = close[:, 5:]
    watch = foe & view[idx, -1, 5:, c]
    threat = pressure * (1 + watch + aim[idx, 5:, c])
    target = threat.argmax(1) + 5
    ally_view = view[idx, -1, :5, target]
    ally_step = heard[idx, :5, target]
    ally_aim = aim[idx, :5, target]
    base = np.c_[d.seconds.to_numpy()[r], t, ct, hp[idx, c], zone]

    def distance(a):
        return np.exp(-np.where(others[:, :5], a[:, :5], np.inf).min(1) / 600)

    def team(access):
        return np.c_[base, access[:, :5].max(1), access[:, :5].sum(1), access[:, 5:].max(1), access[:, 5:].sum(1)]

    own = team(close)
    # Control evaluates recovery at the location of another living attacker.
    alt = live.copy()
    alt[idx, friend] = False
    wrong = team(np.exp(-paths[idx, -1, :, friend, 3] / 600) * alt)
    motion = np.c_[own, speed[idx, c], (gain[:, :5] * close[:, :5]).sum(1), (gain[:, 5:] * pressure).sum(1)]
    support = close[:, :5]
    cue = np.c_[
        (ally_view * support).sum(1),
        (ally_step * support).sum(1),
        (ally_aim * support).sum(1),
        (fire[:, :5] * support).sum(1),
        (fire[:, 5:] * pressure).sum(1),
        watch.sum(1),
    ]
    danger = np.c_[
        motion,
        watch.sum(1),
        (view[idx, -1, c, 5:] & foe).sum(1),
        (view[idx, :, 5:, c].any(1) & foe).sum(1),
        (view[idx, :, c, 5:].any(1) & foe).sum(1),
        (heard[idx, c, 5:] & foe).sum(1),
        (heard[idx, 5:, c] & foe).sum(1),
        fire[idx, c],
        (fire[:, 5:] * pressure).sum(1),
        flash[idx, c],
        (aim[idx, 5:, c] * pressure).max(1),
        (aim[idx, c, 5:] * pressure).max(1),
        (hp[idx, c] - before[idx, c, 5] / 100),
        cue[:, :4],
    ]
    forms = dict(
        context=base,
        nearest=np.c_[base, distance(route)],
        straight=np.c_[base, distance(line)],
        race=np.c_[base, distance(route), pressure.max(1)],
        allies=np.c_[base, distance(route), support.sum(1)],
        team=own,
        duplicate=np.c_[own, own[:, base.shape[1] :]],
        wrong=wrong,
        motion=motion,
        cues=np.c_[motion, cue],
    )
    # Straight-line continuation, limited to 250 units in one second.
    # This does not infer an actual route through walls or an actual drop point.
    shift = x[:, :, :3] - before[:, :, :3]
    shift *= np.minimum(1, 250 / np.linalg.norm(shift, axis=2, keepdims=True).clip(min=1))
    for key, sign in (("forward", 1), ("backward", -1), ("static", 0)):
        pos = x[:, :, :3] + sign * shift
        gap = np.linalg.norm(pos - pos[idx, c, None], axis=2)
        forms[key] = np.c_[own, team(np.exp(-gap / 600) * others)[:, base.shape[1] :]]
    assert np.isfinite(danger).all()
    return danger, forms, live, nearest, friend


def fit(x, y, a, b, reg=0.02):
    sc = StandardScaler()
    m = LogisticRegression(C=reg, max_iter=100, solver="newton-cholesky")
    m.fit(sc.fit_transform(x[a]).clip(-5, 5), y[a])
    assert m.n_iter_.max() < 100
    p = m.predict_proba(sc.transform(x[b]).clip(-5, 5))
    return p[:, 1] if p.shape[1] == 2 else p[:, 1:]


def forecasts(d, r, c, y, data, n, split):
    danger, forms, live, _, _ = data
    use = (r >= n) == (split == "extra")
    ix = np.flatnonzero(use)
    idx = np.arange(len(ix))
    p = mass(split, r[use], live[use])["actual"][:, 1:]
    q = p[idx, c[use]]
    assert (q > 0).all()
    available = live[:, :5].sum(1) > 1
    drop, rec, first = y["drop"], y["recover"], y["first"]
    assert available[drop].all()
    keys = ["prior", "direct", "direct_drop", "constant", "uniform", "opener", "base", "average", *forms]
    pred = {k: np.full((len(ix), 2), np.nan) for k in keys}
    late_drop = drop & (y["timing"] >= 64)
    late = {k: np.full(len(ix), np.nan) for k in ("late", "direct")}
    # A death can occur after planting or on the last attacker's round-ending kill.
    # This separate target does not use the structural zero for C4 drops.
    death = {k: np.full(len(ix), np.nan) for k in ("integrated", "direct")}
    assert y["death"][first].all()
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        a = np.isin(r, tr)
        b = np.flatnonzero(np.isin(r, te))
        if len(b) == 0:
            continue
        assert not a[b].any() and not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        j = np.searchsorted(ix, b)
        np.testing.assert_array_equal(ix[j], b)
        assert np.isnan(pred["prior"][j]).all()
        chosen = a & available
        given = chosen & drop
        base_rec = rec[given].mean()
        first_rate = drop[chosen & first].mean()
        no_first = fit(danger, drop, chosen & ~first, b)
        total = q[j] * first_rate + (1 - q[j]) * no_first
        direct = fit(danger, drop, chosen, b)
        unif = p[j, :5].sum(1) / live[b, :5].sum(1)

        def combine(name, dprob, pr, rows=j):
            pred[name][rows] = np.column_stack([dprob * pr, dprob * (1 - pr)])

        combine("prior", np.full(len(b), drop[chosen].mean()), base_rec)
        combine("base", total, base_rec)
        recover = {}
        for k, x in forms.items():
            recover[k] = fit(x, rec, given, b, 0.04)
            combine(k, total, recover[k])
        combine("uniform", unif * first_rate + (1 - unif) * no_first, recover["team"])
        combine("opener", q[j], recover["team"])
        combine("constant", q[j] * first_rate + (1 - q[j]) * drop[chosen & ~first].mean(), recover["team"])
        combine("direct_drop", direct, recover["team"])
        combine("average", (total + direct) / 2, recover["team"])
        pred["direct"][j] = fit(danger, np.where(drop, np.where(rec, 1, 2), 0), chosen, b)
        later = fit(danger, late_drop, chosen & first, b)
        other = fit(danger, late_drop, chosen & ~first, b)
        late["late"][j] = q[j] * later + (1 - q[j]) * other
        late["direct"][j] = fit(danger, late_drop, chosen, b)
        death["integrated"][j] = q[j] + (1 - q[j]) * fit(danger, y["death"], a & ~first, b)
        death["direct"][j] = fit(danger, y["death"], a, b)
    for value in pred.values():
        assert np.isfinite(value).all()
        # Last attacker deaths end play instead of producing a recoverable drop.
        value[~available[ix]] = 0
        assert (value.sum(1) <= 1 + 1e-10).all()
    for value in late.values():
        assert np.isfinite(value).all()
        value[~available[ix]] = 0
    assert all(np.isfinite(v).all() for v in death.values())
    return ix, pred, q, late, death


def audit(d, r, y, ix, pred, q, late, death, split):
    rows = []
    idx = r[ix]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[idx]
    sec = d.seconds.to_numpy()[idx]
    ci = setup(d, idx)
    drop = y["drop"][ix]
    target = y["recover"][ix]
    later = y["delay"][ix] > 320
    short = y["short"][ix] & ~target
    neither = drop & ~target & ~later & ~short
    assert np.array_equal(target.astype(int) + later + short + neither, drop.astype(int))

    def counts(j):
        return dict(
            drops=drop[j].sum(),
            pickups=target[j].sum(),
            no_drop=(~drop[j]).sum(),
            ended_5=short[j].sum(),
            later_pickup=later[j].sum(),
            pickup_by8_after5=(later[j] & (y["delay"][ix[j]] <= 512)).sum(),
            no_pickup_long=neither[j].sum(),
            carrier_deaths=y["death"][ix[j]].sum(),
            nonfirst_drops=(drop[j] & ~y["first"][ix[j]]).sum(),
            t_wins=d.win.to_numpy()[idx[j]].sum(),
        )

    totals = counts(np.arange(len(idx)))
    for task in ("drop", "recover", "unclaimed", "death", "first", "late_drop"):
        label = drop & (y["timing"][ix] >= 64) if task == "late_drop" else y[task][ix]
        if task == "late_drop":
            scores = {**late, "any_time": pred["team"].sum(1)}
            refs = ["direct", "any_time"]
        elif task == "death":
            scores = {**death, "raw_opener": q}
            refs = ["direct", "raw_opener"]
        elif task == "first":
            scores = {"raw_opener": q}
            refs = ["raw_opener"]
        elif task == "drop":
            scores = {
                k: v.sum(1)
                for k, v in pred.items()
                if k in ("prior", "direct", "direct_drop", "constant", "uniform", "opener", "team", "average")
            }
            scores["raw_opener"] = q
            refs = ["direct_drop", "opener", "uniform", "constant", "team"]
        else:
            scores = {k: v[:, int(task == "unclaimed")] for k, v in pred.items()}
            refs = ["direct", "base", "nearest", "team", "wrong", "race", "static", "backward", "duplicate"]
        losses = {k: (v - label) ** 2 for k, v in scores.items()}
        for model, v in scores.items():
            row = dict(
                split=split,
                task=task,
                model=model,
                n=len(ix),
                events=label.sum(),
                rate=label.mean(),
                forecast=v.mean(),
                brier=losses[model].mean(),
                ap=average_precision_score(label, v),
                **totals,
            )
            for ref in refs:
                row.update({ref + "_" + k: z for k, z in ci(losses[ref] - losses[model]).items()})
            bins = np.searchsorted([0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4], v)
            row["ece"] = np.abs(np.bincount(bins, v - label)).sum() / len(ix)
            rows.append(dict(row, scope="all"))
            if model not in (
                "raw_opener",
                "integrated",
                "direct_drop",
                "direct",
                "opener",
                "nearest",
                "team",
                "cues",
                "base",
                "late",
                "any_time",
                "average",
                "forward",
                "static",
            ):
                continue
            # Descriptive ranking at a fixed budget versus deployable
            # first-threshold crossings. No outcome enters either selector.
            order = np.argsort(-v, kind="stable")
            rank = order[:100]
            selections = {"top100": rank}
            for threshold in (0.025, 0.05, 0.1, 0.2, 0.3):
                hit = v >= threshold
                if hit.any():
                    selections[f"first{threshold:g}"] = choose(rd, sec, hit)
            for name, j in selections.items():
                hh = label[j]
                delay = y["timing"][ix[j[hh]]] / 64
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=model,
                        scope=name,
                        n=len(j),
                        events=hh.sum(),
                        rate=hh.mean(),
                        forecast=v[j].mean(),
                        false_alarms=(~hh).sum(),
                        coverage=hh.sum() / label.sum(),
                        **counts(j),
                        early=(delay >= 1).sum(),
                        lead=np.median(delay) if len(delay) else None,
                    )
                )
    # Three exclusive classes. Equal clock weight. Joint log score in nats.
    lab = np.where(drop, 1 + target.astype(int), 0)
    joint = {}
    for model, v in pred.items():
        p = np.c_[1 - v.sum(1), v[:, 1], v[:, 0]]
        joint[model] = -np.log(p[np.arange(len(lab)), lab].clip(1e-12, 1))
    for model, loss in joint.items():
        row = dict(split=split, task="joint", model=model, n=len(ix), scope="all", logloss=loss.mean())
        for ref in ("direct", "base", "team", "nearest", "wrong", "race", "static", "backward", "duplicate"):
            row.update({ref + "_" + k: z for k, z in ci(joint[ref] - loss).items()})
        rows.append(row)
    return rows


def examples(d, r, c, y, data, ix, pred):
    v = pred["team"]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r[ix]]
    sec = d.seconds.to_numpy()[r[ix]]
    for k, cut in ((0, 0.05), (1, 0.2)):
        hits = choose(rd, sec, v[:, k] >= cut)
        for kind, target in (("pickup", y["recover"]), ("no fast pickup", y["unclaimed"]), ("no drop", ~y["drop"])):
            idx = hits[target[ix[hits]]]
            for m in idx[np.argsort(-v[idx, k])[:3]]:
                i = ix[m]
                s = d.iloc[r[i]]
                nearest = data[3][i]
                ally = data[4][i]
                print(
                    kind,
                    r[i],
                    s.demo,
                    "R",
                    s["round"],
                    s.seconds,
                    "tick",
                    y["tick"][i],
                    "carrier T",
                    1 + c[i],
                    "nearest T",
                    ally + 1,
                    round(nearest),
                    "drop",
                    round(v[m].sum(), 4),
                    "pickup",
                    round(v[m, 0], 4),
                    "no fast pickup",
                    round(v[m, 1], 4),
                    f"killer CT{y['killer'][i] - 4} at {y['timing'][i] / 64:.3f}s" if y["death"][i] else "survived 3s",
                    f"picker T{y['picker'][i] + 1} after {y['delay'][i] / 64:.3f}s"
                    if y["delay"][i] > 0
                    else "no pickup",
                    "T win",
                    s.win,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :, 0] > 0
    r = np.where(inv.any(1) & ~h[:, -1, :, 13].any(1))[0]
    c = inv[r].argmax(1)
    assert (c < 5).all() and (inv[r].sum(1) == 1).all() and (h[r, -1, c, 5] > 0).all()
    y = labels(d, h, r, c)
    data = fields(d, h, r, c)
    rows = []
    for split in ("maps", "teams", "extra"):
        ix, pred, q, late, death = forecasts(d, r, c, y, data, n, split)
        rows.extend(audit(d, r, y, ix, pred, q, late, death, split))
        if args.examples and split == "maps":
            examples(d, r, c, y, data, ix, pred)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "recoverrisk.csv", index=False)
    print(
        table.query("scope=='all' and task!='joint' and model in ['team','direct','raw_opener','nearest','cues']")[
            ["split", "task", "model", "n", "events", "rate", "forecast", "brier", "ap", "direct_gain", "base_gain"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
