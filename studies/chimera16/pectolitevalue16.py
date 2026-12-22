"""Pectolite. Who reaches a wounded player's duel before it ends?

Development only. Resolve multiple nearby Jadeite candidates at a given
round, tick and ordered duel by the lowest eligible candidate slot. Train
on distinct duel clocks, order by tick and evaluate the earliest per
round separately. All living teammates can hit, including those who did
not generate the reading. Spectator projections cannot measure perception.

First event in the next 64 ticks is victim death, teammate firearm damage
to the attacker, or attacker death without earlier allied damage. Ties go
to victim death then damage, including lethal assisted shots. Multiple
first hitters split first-event credit. No such event by round end or +64
is unresolved. This does not equate earlier help with saving the victim.

Compare unconditional forecasts, pooled discrete hazards at four 16-tick
intervals, and hazards split across helpers. Hazard training restricts
each interval to cases still at risk. Every held reading is forecast for
every interval using only its initial information. Hazards are scaled
when their sum exceeds one, then integrated against survival. Reverse
the helper's hazard sequence to test timing. Compare identities against
nearest, shifted weapon timers, motion-only and current views. Win prices
average conditional training estimates over predicted event mixtures.
Series bootstrap intervals treat predictions as fixed. Two reproducibility
runs reuse one Jadeite opportunity build and raw weapon scan.
"""

import filecmp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import wollastonitevalue16 as w
from scipy.special import expit
from wollastonitevalue16 import ar, bu, c, j, jo

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-pectolitevalue.csv"
REPORT = c.OUT / "pectolitevalue.csv"
BINS = (16, 32, 48, 64)
FAMILIES = ("ready", "motion", "current", "wrong", "reverse")


def sample(frame, z, x, y, stats, items):
    key = np.array([z[k] for k in ("r", "tick", "v", "j", "b")])
    order = np.lexsort(key[::-1])
    keep = order[np.r_[True, np.any(np.diff(key[:-1, order], axis=1), 0)]]
    assert len(keep) == len(np.unique(key[:-1].T, axis=0))
    assert np.all((np.diff(z["r"][keep]) != 0) | (np.diff(z["tick"][keep]) >= 0))

    def take(values):
        return {k: a[keep] for k, a in values.items()}

    return frame.iloc[keep].reset_index(drop=True), take(z), x[keep], take(y), stats[keep], items[keep]


def events(y, cues, clock):
    v, h, a = cues["dead"], cues["first"], clock["end"]
    when = np.minimum(np.minimum(v, h), a)
    code = np.where(when > 64, 0, np.where(v == when, 1, np.where(h == when, 2, 3)))
    first = cues["hit"] == h[:, None]
    credit = first / first.sum(1)[:, None] * (code[:, None] == 2)
    np.testing.assert_allclose(credit.sum(1), code == 2)
    np.testing.assert_array_equal(code == 2, y["before"])
    print(
        "first",
        np.bincount(code),
        "ties",
        ((v == h) & (h <= 64)).sum(),
        ((a == h) & (h <= 64)).sum(),
        "later death",
        ((code == 2) & (v <= 64)).sum(),
    )
    return when, code, credit


def inputs(z, x, stats, items, cues, options, pressure):
    r, b = np.nonzero(cues["helper"])
    n = np.arange(len(x))
    dv = bu.loadout(z, stats, items)
    combat = np.c_[dv[n, z["v"]], dv[n, z["j"]]]
    stock = np.c_[x[:, :13], jo.power(z, x[:, :13])[:, -2:]]
    body = bu.geometry(z, pressure)
    base = np.c_[stock, body, combat]
    features = w.team_features(z, cues, options, stock, pressure)
    main = {k: np.c_[features[k], combat] for k in ("one_ready", "two_ready", *FAMILIES)}
    main.update(base=base, stock=stock)
    matrix, keys = bu.shared(main, np.empty((len(x), 0)))
    # Suppress arbitrary candidate terms. Model the actual injured/shooter pair.
    stable = np.c_[np.delete(x[:, :13], 6, axis=1), body[:, :12], combat]
    alt = {k: options[k][r, b] for k in FAMILIES}
    alt["plain"] = alt["ready"]
    alt.update({k: np.c_[feat, stable[r]] for k, feat in alt.copy().items() if k != "plain"})
    terms, slots = bu.shared(alt, np.empty((len(r), 0)))
    return stock, (matrix, keys), (terms, slots), r, b


def logistic(x, cv, r, actual, active):
    pred = np.zeros(len(r))
    for train, test in zip(*cv, strict=True):
        first = (train & active)[r]
        take = test[r]
        if not take.any():
            continue
        assert not (first & take).any()
        old = x[first]
        mu = old.mean(0)
        scale = old.std(0).clip(0.12)
        data = np.c_[np.ones(len(old)), (old - mu) / scale]
        y = actual[first]
        a = y.mean().clip(0.08, 0.92)
        penalty = 24 * np.eye(data.shape[1])
        penalty[0, 0] = 0
        coef = np.zeros(data.shape[1])
        coef[0] = np.log(a / (1 - a))
        for _ in range(8):
            p = expit(data @ coef)
            g = data.T @ (y - p) - penalty @ coef
            mat = (data.T * (p * (1 - p))) @ data + penalty
            delta = np.linalg.solve(mat, g)
            coef += delta * min(1, 4 / max(np.abs(data @ delta).max(), 1e-8))
            if np.max(abs(delta)) < 0.0005:
                break
        pred[take] = expit(coef[0] + (x[take] - mu) / scale @ coef[1:]).clip(1e-8, 1 - 1e-8)
    assert np.all((pred > 0) & (pred < 1))
    return pred


def normalize(q):
    z = np.maximum(q, 0)
    return z / z.sum(1, keepdims=True).clip(1)


def hazards(pooled, local, r, b, when, code, credit, cv):
    assigned = credit[r, b]
    event = np.eye(4)[code][:, 1:]
    risk = np.arange(len(when))
    mat, keys = pooled
    x, roles = local
    estimates = {}
    for step in (0, *BINS):
        active = when > max(0, step - 16)
        at = (when <= step) if step else (when <= 64)
        fold = cv[0] & active, cv[1]
        common = ar.fit(mat, keys, event * at[:, None], fold, risk)
        actual = assigned * at[r]
        raw = ar.fit(x, roles, actual[:, None], fold, r)
        single = {k: q[:, 0] for k, q in raw.items()}
        for key in ("ready", "current", "motion", "wrong"):
            single["log_" + key] = logistic(x[:, roles[key]], cv, r, actual, active)
        individual = {k: np.zeros_like(credit) for k in single}
        for k, p in single.items():
            individual[k][r, b] = p
        estimates[step] = (common, individual)
        if step in (0, 64):
            print("bin", step, len(cv[0]), int(time.time()))
    return estimates


def integrate(est):
    mass = {}
    by_slot = {}
    for group, kind in (("direct", (0,)), ("clock", BINS)):
        branches = {}
        for t in kind:
            models, ind = est[t]
            for k, val in models.items():
                branches.setdefault("pool_" + k, []).append(val)
            for k, slots in ind.items():
                name = k.removeprefix("log_")
                if name == "plain":
                    name = "ready"
                common = models[name]
                branches.setdefault(k, []).append(np.c_[common[:, [0, 2]], slots])
            if group == "clock":
                future = est[80 - t][1]["log_ready"]
                branches.setdefault("reversed_time", []).append(np.c_[models["ready"][:, [0, 2]], future])
        for name, versions in branches.items():
            key = group + "_" + name
            q = np.zeros_like(versions[0])
            history = []
            for hz in versions:
                q += normalize(hz) * (1 - q.sum(1))[:, None]
                if q.shape[1] > 3:
                    sub = np.c_[1 - q.sum(1), q[:, 0], q[:, 2:].sum(1), q[:, 1]]
                else:
                    sub = np.c_[1 - q.sum(1), q]
                history.append(sub)
            if q.shape[1] > 3:
                by_slot[key] = q[:, 2:]
            mass[key] = np.stack(history, axis=1)
            assert mass[key].min() > -1e-6
            np.testing.assert_allclose(mass[key].sum(2), 1)
    return mass, by_slot


def forecast(cv, stock, y, code, mass, pooled, cues, z, options):
    true = np.eye(4)[code]
    price = jo.table(cv, stock, code, y["win"], np.eye(4)[:, 1:])
    win = {k: (q[:, -1] * price).sum(1) for k, q in mass.items()}
    win["direct_stock"] = jo.table(cv, stock, np.zeros(len(stock), int), y["win"], np.empty((1, 0)))[:, 0]
    mat, keys = pooled
    result = ar.fit(
        mat, keys, np.column_stack([y[k] for k in ("dead", "any", "both", "win", "before")]), cv, np.arange(len(stock))
    )
    pair = jo.table(
        cv,
        stock,
        y["dead"].astype(int) + 2 * y["any"],
        y["win"],
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]]),
    )
    for key in ("base", "ready", "two_ready"):
        d, h, b, p, _ = result[key].T
        joint = b.clip(np.maximum(0, d + h - 1), np.minimum(d, h))
        q = np.column_stack([1 - d - h + joint, d - joint, h - joint, joint])
        win["pair_" + key] = (q * pair).sum(1)
        win["flat_" + key] = p
    before = {k: p[:, -1, 2] for k, p in mass.items()}
    before["flat_ready"] = result["ready"][:, 4]
    slots, _, _, _ = w.slots(z, cues, options, y, cv)
    before["union"] = 1 - np.prod(1 - slots["before"]["ready"], axis=1)
    return win, before, true


PRIMARY = "clock_log_ready"


def keyset(pred):
    use = (
        "direct_pool_ready",
        "direct_pool_two_ready",
        "direct_pool_one_ready",
        "direct_pool_base",
        "direct_log_ready",
        "clock_pool_ready",
        "clock_pool_two_ready",
        "clock_current",
        "clock_ready",
        "clock_log_current",
        "clock_log_wrong",
        "clock_log_motion",
        "clock_reversed_time",
        "clock_reverse",
        "direct_stock",
        "pair_ready",
        "pair_two_ready",
        "flat_ready",
        "union",
        PRIMARY,
    )
    return {k: pred[k] for k in use if k in pred}


def compare(rows, z, frame, s, y, when, code, credit, mass, slots, win, before, true):
    primary = [PRIMARY, "direct_log_ready"]
    c.assess(rows, z, frame, s, "win", y["win"], keyset(win), primary)
    c.assess(rows, z, frame, s, "before", true[:, 2], keyset(before), primary)
    c.assess(rows, z, frame, s, "race", true, {k: q[:, -1] for k, q in keyset(mass).items()}, primary)
    for i, name in ((1, "victim"), (3, "attacker")):
        c.assess(rows, z, frame, s, name, true[:, i], {k: q[:, -1, i] for k, q in keyset(mass).items()}, [PRIMARY])
    for k, t in enumerate(BINS[:-1]):
        truth = (when <= t) & (code == 2)
        pred = {key: v[:, k, 2] for key, v in keyset(mass).items() if v.shape[1] == len(BINS)}
        c.assess(rows, z, frame, s, "before" + str(t), truth, pred, [PRIMARY])
    c.assess(rows, z, frame, s, "person", credit, keyset(slots), primary)
    full = np.c_[true[:, [0, 1, 3]], credit]
    named = {k: np.c_[mass[k][:, -1, [0, 1, 3]], q] for k, q in keyset(slots).items()}
    c.assess(rows, z, frame, s, "named_race", full, named, primary)


def checks(rows, frame, z, s, when, code, credit, cues, slots, before, y):
    correct = credit.argmax(1)
    closest = np.where(cues["helper"], cues["distance"], np.inf).argmin(1)
    eligible = (credit.max(1) == 1) & (cues["helper"].sum(1) >= 2)
    take = np.flatnonzero(eligible)
    ix = take[np.unique(z["r"][take], return_index=True)[1]]
    tags = {k: p.argmax(1) for k, p in keyset(slots).items()}
    tags.update(closest=closest, candidate=z["b"])
    accuracy = np.column_stack([g[ix] == correct[ix] for g in tags.values()]).astype(float)
    pos = list(tags).index(PRIMARY)
    gain = accuracy[:, [pos]] - accuracy
    band = c.intervals(frame.iloc[ix], np.ones(len(ix)), gain)
    for k, name in enumerate(tags):
        rows.append(
            dict(
                split=s,
                scope="qualifying",
                task="rank",
                n=len(ix),
                model=PRIMARY,
                ref=name,
                score=accuracy[:, pos].mean(),
                base=accuracy[:, k].mean(),
                gain=gain[:, k].mean(),
                lead=np.median(when[ix]) / 64,
                series_low=band["series_low"][k],
                series_high=band["series_high"][k],
            )
        )
    if s != "strict":
        return
    for tag in (PRIMARY, "direct_log_ready", "union", "clock_pool_ready"):
        for threshold in (0.2, 0.3, 0.4, 0.5):
            p = before[tag]
            idx = np.flatnonzero(p >= threshold)
            idx = idx[np.unique(z["r"][idx], return_index=True)[1]]
            if len(idx) < 8:
                continue
            match = code[idx] == 2
            band = c.intervals(frame.iloc[idx], np.ones(len(idx)), match[:, None])
            rows.append(
                dict(
                    split="alert",
                    scope="first",
                    task="before",
                    n=len(idx),
                    model=tag,
                    cut=threshold,
                    forecast=p[idx].mean(),
                    observed=match.mean(),
                    positive=match.sum(),
                    miss=(~match).sum(),
                    lead=np.median(when[idx[match]]) / 64 if match.any() else None,
                    series_low=band["series_low"][0],
                    series_high=band["series_high"][0],
                    died_soon=(match & y["dead"][idx]).sum(),
                    dead_first=(code[idx] == 1).sum(),
                    shooter_first=(code[idx] == 3).sum(),
                    no_event=(code[idx] == 0).sum(),
                )
            )
    chosen = tags[PRIMARY]
    for label, mask in dict(
        correct_far=eligible & (chosen == correct) & (closest != correct),
        victim_first=code == 1,
        attacker_first=code == 3,
        died=eligible & y["dead"] & (chosen == correct),
    ).items():
        take = np.flatnonzero(mask)
        if not len(take):
            continue
        p = before[PRIMARY]
        a = take[p[take].argmax()]
        f = frame.iloc[a]
        print(
            label,
            f.pair,
            f["map"],
            f["round"],
            z["tick"][a],
            "v a",
            z["v"][a],
            z["j"][a],
            "best closest",
            chosen[a],
            closest[a],
            "prob",
            round(p[a], 3),
            "first",
            when[a],
            "hit",
            cues["first"][a],
            "dead",
            cues["dead"][a],
            "win",
            y["win"][a],
        )


def evaluate(world, data, dest):
    start = time.monotonic()
    frame, z, x, y, stats, items = sample(*data)
    pressure, clock, _ = jo.outcomes(z, y)
    cues = w.labels(z, y)
    when, code, credit = events(y, cues, clock)
    bank = w.projections(frame, z, cues)
    options = w.context(z, cues, bank, stats, items)
    stock, pooled, local, r, b = inputs(z, x, stats, items, cues, options, pressure)
    print("ready", len(frame), len(r), pooled[0].shape, local[0].shape, round(time.monotonic() - start, 1))
    rows = []
    for s, cv in ar.groups(world, dict(r=z["r"], frame=frame)):
        est = hazards(pooled, local, r, b, when, code, credit, cv)
        mass, slots = integrate(est)
        win, before, true = forecast(cv, stock, y, code, mass, pooled, cues, z, options)
        compare(rows, z, frame, s, y, when, code, credit, mass, slots, win, before, true)
        checks(rows, frame, z, s, when, code, credit, cues, slots, before, y)
        print(
            s,
            round(time.monotonic() - start, 1),
            {k: round(float(((p - y["before"]) ** 2).mean()), 6) for k, p in keyset(before).items()},
        )
    out = pd.DataFrame(rows)
    assert not out.duplicated(["split", "scope", "task", "model", "ref", "cut"]).any()
    out.to_csv(dest, index=False, float_format="%.9f")
    print(len(out), round(time.monotonic() - start, 1))


def study(world, frame, z, x, cols, y, stats, items):
    for dest in (FILE, REPORT):
        evaluate(world, (frame, z, x, y, stats, items), dest)
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = j.sample()
    study(*pack, *j.weapons(pack[1], pack[2]))


if __name__ == "__main__":
    main()
