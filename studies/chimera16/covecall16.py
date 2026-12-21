"""A direct five-second T stack warning at first crossing per round.

Preplant development only. At each clock use the same focus region as
baymix. A positive outcome requires at least two Ts and no CT recorded
alive within 900 route units at +5 s. Early ends and missing endpoints
are misses. Never issue while the formation is already present.
Position is a spectator estimate, not what any player heard or saw.

The direct score predicts the binary stack label from ten players'
current geometry, loadouts, orientation, motion and past cue proxies.
All ordering and spatial weights are fixed functions of the cutoff.
Decompose this event into two Ts or more and no CT. Average both
factorizations of the joint probability, training each logistic head
directly from those binary labels. The role-specific positions are ranked
by fixed travel heuristics. Baymix enters only as a benchmark, never
a training feature or calibration input.

Within each legal outer training set, make fresh out-of-fold direct
scores by withholding entire events in four inner folds. Use only
first raw crossings per training round to fit a regularized logit
correction at that threshold. Apply to the outer score refitted on all
legal training examples. Neither the alerts nor their timing change.
Probability is for that alert population, not for arbitrary positions.
Strict outer refits exclude the evaluation map, both teams and event.
The other splits use volleyfirst16. Inner event folds are not meant to
simulate further team and map exclusions. All are subsets of their
outer training set. Development-only, including model exploration.

Direct_call and bay_call each evaluate the first qualifying call from
their selector, once per round. Same_clock is their exact intersection.
Direct_extra includes a different clock even in a shared round. The two
thresholds can use the same rounds. Possible counts rounds with some
positive eligible outcome. Missed_rounds counts all such rounds without
a correct alert in this subset. Bias is actual minus predicted and
positive Brier gains favor the named column. Intervals resample whole
series at fixed forecasts. Differences against baymix compare exactly
the same alert times, not the respective selected populations.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from baymix16 import path as benchmark
from commitjoint16 import data
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from leanwarn16 import first
from scipy.special import expit, logit
from strandfit16 import SPLITS
from tideroster16 import STACK
from tidezone16 import labels
from volleyfirst16 import folds

CUTS = np.array([0.20, 0.40])


def design(g, h):
    n = len(g["r"])
    row = np.arange(n)
    r = g["r"]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        edge = f["state"].reshape(n, 10, 5, -1).max(2)
    live = g["live"]
    cell = g["route"][:, 0]
    move = g["step"][:, 0, -1]
    aim = g["align"][:, 0, :, 0]
    vel = g["align"][:, 0, :, 3]
    speed = g["stride"][:, -1]
    old = g["step"][:, 0, 0]
    hp = g["health"]
    gear = g["gear"]
    risk = edge[:, :, 10]
    seen = edge[:, :, 9]
    c = g["carrier"]
    clock = g["clock"] / 100.0
    focus = (np.exp(-cell / 1050) * c).sum(1)
    # Rank by adjusted route length. Smooth counts use only current state.
    distance = cell - 310 * move - 120 * vel - 75 * aim - 45 * old + 80 * (1 - hp) + 80 * risk
    order = np.argsort(np.where(live, distance, np.inf).reshape(n, 2, 5), axis=2, kind="stable")
    order[:, 1] += 5
    attack, defense = order.transpose(1, 0, 2)
    inside = expit((900 - cell) / 240) * live
    weight = expit((900 - distance) / 235) * live
    narrow = expit((900 - distance) / 100) * live
    clock_end = clock >= 1.1
    base = np.c_[
        np.ones(n),
        clock,
        clock**3,
        clock <= 0.20,
        clock > 0.9,
        clock_end,
        g["confidence"],
        focus,
        c.any(1),
        ((c * cell).sum(1) < 900) & c.any(1),
    ]

    def totals(x):
        return x.reshape(n, 2, 5).sum(2)

    alive = totals(live)
    total = np.c_[
        alive / 5,
        alive == 1,
        alive == 2,
        totals(weight),
        totals(inside),
        totals(narrow),
        totals(live & (cell <= 900)),
        totals(hp * live) / 5,
        totals(gear * live) / 5,
        totals(move * weight),
        totals(aim * weight),
        totals(seen * weight),
        totals(risk * live),
        totals(live * np.exp(-g["route"][:, 1] / 1100)),
    ]

    def rank(ids):
        j = ids
        on = live[row, j]
        d = (cell[row, j] - 900) / 400
        x = (distance[row, j] - 900) / 400
        current = weight[row, j]
        frame = np.c_[
            on,
            np.where(on, d.clip(-2, 3), 3),
            np.where(on, x.clip(-2, 3), 3),
            current,
            narrow[row, j],
            inside[row, j],
            on & (d <= 0),
            np.minimum(x, 0) * on,
            np.maximum(x, 0).clip(max=2) * on,
            hp[row, j] * on,
            gear[row, j] * on,
            risk[row, j] * on,
            seen[row, j] * on,
            c[row, j],
            move[row, j] * on,
            old[row, j] * on,
            aim[row, j] * on,
            vel[row, j] * on,
            speed[row, j] * on,
            current * move[row, j],
            current * speed[row, j],
            current * edge[row, j, 0],
            current * edge[row, j, 12],
            current * edge[row, j, 13],
            current * edge[row, j, 15],
            current * edge[row, j, 24],
            g["signals"][row, 1, j].clip(max=2) * current[:, None],
        ]
        return frame

    left = rank(attack[:, 1])
    right = rank(defense[:, 0])

    def flank(ids):
        u, v = ids[:, 0], ids[:, 1]
        loc = h[r, -1, :, :3]
        space = np.linalg.norm(loc[row, u] - loc[row, v], axis=1)
        close = np.exp(-space / 480) * live[row, v]
        f = weight[row, u] * weight[row, v]
        return np.c_[close, f, close * f, weight[row, ids[:, 2]], weight[row, ids[:, 3]], weight[row, ids[:, 4]]]

    a = weight[row, attack[:, 1]]
    b = 1 - weight[row, defense[:, 0]]
    both = a * b
    gate = np.c_[
        both,
        a * focus,
        b * focus,
        both * focus,
        clock * both,
        a * alive[:, 1] / 5,
        b * alive[:, 0] / 5,
        a * right[:, 11],
        b * left[:, 11],
        np.minimum(a, b),
        a * (alive[:, 0] == 2),
        b * (alive[:, 1] == 1),
    ]
    X = np.c_[
        base,
        total,
        left,
        right,
        flank(attack),
        flank(defense),
        gate,
        rank(attack[:, 0])[:, [3, 11, 14, 16]],
        rank(defense[:, 1])[:, [3, 11, 14, 16]],
    ]
    assert np.isfinite(X).all()
    return X


def fit(x, y, penalty, offset=None):
    if offset is None:
        offset = logit(np.clip(y.mean(), 0.001, 0.999))
    w = np.zeros(x.shape[1])
    reg = np.diag(penalty)
    for _ in range(25):
        z = x @ w + offset
        p = expit(z)
        grad = x.T @ (p - y) + penalty * w
        step = np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]) + reg, grad)
        if grad @ step < 1e-8:
            break
        # Bounded backtracking for rare-event training folds.
        previous = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * w @ reg @ w
        change = x @ step
        for scale in 2.0 ** (-np.arange(16)):
            test = z - change * scale
            candidate = w - step * scale
            if np.sum(np.logaddexp(0, test) - y * test) + 0.5 * candidate @ reg @ candidate <= previous:
                w = candidate
                break
    assert grad @ step < 1e-4
    return w, offset


def crossfit(d, r, x, y, rd, clock, legal, groups, side):
    event = pd.factorize(d.event.to_numpy()[r])[0]
    series = d.series.to_numpy()[r]
    penalty = np.full(x.shape[1], 4.0)
    penalty[0] = 0.1

    def predict(train, test):
        # Fit on the two observed sides of the end condition. No forecast
        # becomes an input. Apply the product rule in both directions.
        l, r = side.T

        def predict_event(target, mask):
            ids = train[mask[train]]
            w, b = fit(x[ids], target[ids], penalty)
            return expit(x[test] @ w + b)

        everyone = np.ones(len(y), bool)
        a = predict_event(l, everyone)
        b = predict_event(r, everyone)
        c = predict_event(l, r)
        e = predict_event(r, l)
        return logit(np.clip(0.5 * (a * e + b * c), 1.0e-7, 1 - 1.0e-7))

    def one(pair):
        train, test = pair
        assert not np.intersect1d(series[train], series[test]).size
        ids = np.flatnonzero(train & legal)
        inner = np.full(len(r), np.nan)
        # Balance inner event folds by the available row counts.
        key, count = np.unique(event[ids], return_counts=True)
        assert len(key) >= 2
        size = np.zeros(min(len(key), 4))
        group = np.full(event.max() + 1, -1)
        for i in np.argsort(-count, kind="stable"):
            j = np.argmin(size)
            size[j] += count[i]
            group[key[i]] = j
        for j in range(len(size)):
            val = ids[group[event[ids]] == j]
            keep = ids[group[event[ids]] != j]
            assert not np.intersect1d(series[val], series[keep]).size
            inner[val] = predict(keep, val)
        assert np.array_equal(np.isfinite(inner), train & legal)
        coeff = []
        examples = []
        for cut in CUTS:
            sel = first(inner >= logit(cut), rd, clock)
            assert train[sel].all()
            score = inner[sel]
            z = np.c_[np.ones(len(sel)), score]
            correction, _ = fit(z, y[sel], np.array([3.0, 8.0]), score)
            coeff.append(correction)
            examples.append(len(sel))
        idx = np.flatnonzero(test & legal)
        logits = predict(ids, idx)
        adjusted = logits[:, None] + np.c_[np.ones(len(idx)), logits] @ np.array(coeff).T
        return idx, expit(logits), expit(adjusted), examples

    raw = np.zeros(len(r))
    p = np.zeros((len(r), len(CUTS)))
    seen = np.zeros(len(r), bool)
    samples = []
    with ThreadPoolExecutor(max_workers=4) as workers:
        for idx, score, pred, n in workers.map(one, groups):
            assert not seen[idx].any()
            seen[idx] = True
            raw[idx] = score
            p[idx] = pred
            samples.append(n)
    print("calibration size", np.min(samples, 0), np.max(samples, 0), flush=True)
    return raw, p, seen, np.asarray(samples)


def flags(score, rd, clock, moving):
    result = np.zeros((len(score), len(CUTS)), bool)
    for j, cut in enumerate(CUTS):
        result[first((score >= cut) & moving, rd, clock), j] = True
    return result


def dataset():
    d, h = development()[:2]
    g, t = data()
    r = g["r"]
    area, current, _ = labels(g, t)
    y = STACK[area.reshape(-1, 2, 5).sum(2) @ [6, 1]]
    moving = ~STACK[current.reshape(-1, 2, 5).sum(2) @ [6, 1]]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    legal = moving & (g["live"][:, :5].sum(1) >= 2)
    assert not (y & moving & ~legal).any()
    clock = g["clock"]
    x = design(g, h)
    cnt = area.reshape(-1, 2, 5).sum(2)
    return d, r, x, y, rd, clock, moving, legal, np.c_[cnt[:, 0] >= 2, cnt[:, 1] == 0]


def run(split, d, r, x, y, rd, clock, moving, legal, side):
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    raw, p, seen, samples = crossfit(d, r, x, y, rd, clock, legal, groups, side)
    np.testing.assert_array_equal(seen, use & legal)
    with np.load(benchmark(split)) as z:
        np.testing.assert_array_equal(z["r"], r[use])
        np.testing.assert_array_equal(y[use], STACK[z["y"]])
        bay = z["learn"] @ STACK
    raw, p, moving, clock, rd, r, y = [v[use] for v in (raw, p, moving, clock, rd, r, y)]
    alert = flags(raw, rd, clock, moving)
    bay_alert = flags(bay, rd, clock, moving)
    if split == "strict":
        dest = OUT / "covecall-local.npz"
        temp = dest.with_suffix(".tmp.npz")
        np.savez(temp, r=r, raw=raw, cuts=CUTS, alert=alert, prob=p, bay_alert=bay_alert, bay=bay)
        temp.replace(dest)
    for j, cut in enumerate(CUTS):
        idx = alert[:, j]
        print(
            split,
            cut,
            idx.sum(),
            y[idx].sum(),
            raw[idx].mean(),
            p[idx, j].mean(),
            y[idx].mean(),
            ((p[idx, j] - y[idx]) ** 2).mean(),
            flush=True,
        )
    return r, raw, p, y, rd, clock, moving, alert, bay_alert, bay, samples


def evaluate(d, split, result):
    r, raw, p, y, rd, clock, moving, alert, bay_alert, bay, samples = result
    eligible = len(np.unique(rd[moving]))
    possible = len(np.unique(rd[y & moving]))
    rows = []
    f = d.iloc[r].reset_index(drop=True)

    def score(scope, cut, sel, models, cal_size):
        if not sel.any():
            return
        f0 = f[sel]
        n = len(f0)
        w = np.full(n, 1 / n)
        actual = y[sel]
        ci = compare(f0, actual.astype(float), w)
        ref = models["baymix"][sel]
        for name, v in models.items():
            forecast = v[sel]
            err = (forecast - actual) ** 2
            diff = (ref - actual) ** 2 - err
            residual = actual - forecast
            gap = compare(f0, residual, w)
            gain = compare(f0, diff, w)
            rel = compare(f0, (raw[sel] - actual) ** 2 - err, w)
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    cut=cut,
                    model=name,
                    n=n,
                    eligible=eligible,
                    possible=possible,
                    coverage=n / eligible,
                    hits=int(actual.sum()),
                    false_alarms=int((~actual).sum()),
                    missed_rounds=possible - actual.sum(),
                    hit_coverage=actual.sum() / possible,
                    forecast=forecast.mean(),
                    actual=actual.mean(),
                    lo=ci["series_low"],
                    hi=ci["series_high"],
                    bias=residual.mean(),
                    bias_low=gap["series_low"],
                    bias_high=gap["series_high"],
                    brier=err.mean(),
                    gain_vs_bay=diff.mean(),
                    gain_vs_raw=((raw[sel] - actual) ** 2 - err).mean(),
                    raw_low=rel["series_low"],
                    raw_high=rel["series_high"],
                    median_clock=np.median(clock[sel]),
                    min_cal=cal_size.min(),
                    max_cal=cal_size.max(),
                    **gain,
                )
            )

    for j, cut in enumerate(CUTS):
        choice = alert[:, j]
        common = choice & bay_alert[:, j]
        predictions = dict(baymix=bay, raw=raw, calibrated=p[:, j])
        score("direct_call", cut, choice, predictions, samples[:, j])
        score("same_clock", cut, common, predictions, samples[:, j])
        score("direct_extra", cut, choice & ~common, predictions, samples[:, j])
        # The direct correction is trained on direct calls only. Do not
        # apply it to benchmark calls selected at different times.
        score("bay_call", cut, bay_alert[:, j], dict(baymix=bay, raw=raw), samples[:, j])
        for low, high in ((0, 0.4), (0.4, 0.6), (0.6, 1.01)):
            sel = choice & (p[:, j] >= low) & (p[:, j] < high)
            if sel.sum() >= 50 and f.series[sel].nunique() >= 8:
                score(f"prob_{low:.1f}", cut, sel, predictions, samples[:, j])
    return rows


def main():
    db = dataset()
    rows = []
    for split in SPLITS:
        table = run(split, *db)
        rows += evaluate(db[0], split, table)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "covecall.csv", index=False, float_format="%.9f")
    print(
        frame.loc[
            (frame.scope == "direct_call") & (frame.model == "calibrated"),
            ["split", "cut", "n", "hits", "false_alarms", "forecast", "actual", "bias", "gain_vs_bay", "gain_vs_raw"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
