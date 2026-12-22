"""Dolomite. Nested calibration and selection of friendly first-screen calls.

Citrine development bank, no existing forecasts loaded. As in Beryl,
forecast after a kill plus 32 ticks with >=2 living friends and no
opponent currently on estimated screen. First unique teammate with a
possible screen at 8 Hz in the next 1.5s, else none. Ties count as
misses. Estimates use geometry, smoke, flash and a reference viewport,
not measured perception. Anonymous step and gun reports are proximity
proxies. Inputs assume friendly telemetry sharing, no hidden opponents.

Primary: first per round and side at raw top probability >=.35. Assess
binary Brier calibration of the named call by a logistic offset fitted
on first calls selected with the same rule inside each training fold.
Also compare timing and precision at thresholds matching its training
coverage. Choose training thresholds by matching the number of round-side
calls rather than selecting on held scores or outcomes. Decisions are
chronological. Coverage can differ on held examples. Multiple budgets
and alternate models exploratory.

Strict outer testing excludes teams, tournament and map. Teams permits
map overlap. Maps excludes map alone so may share teams or series.
Within each outer training pool, five inner folds hold out entire series.
Beryl ridge models refit for each inner fold and again on full training
data. Fit calibrators on the inner predictions only. Thresholds use these
training scores with fitted calibration, so their training volumes need
not generalize. No cut based on held quantiles. Known periods of play
in the same round stay together, including prior pauses in record.
Every precision interval resamples series together at fixed forecasts.

Fixed compares calibration on identical held raw calls. Positive gains
are raw minus model Brier. First adjusts log odds on the first inner
threshold crossing. Platt uses all inner rows. Select uses role terms
on first crossings. Record fits on prior-score records. Time adds inner
lead scores to light's context. Rerank can also change the named player.
Calls compare precision with the original raw rule for the same outcome.
Improved there counts series with more correct calls. Different counts
actor changes relative to raw at the same decision. Half and late
require at least 32 and 64 ticks respectively to both first screen and
any gunshot or opposing gun HP. Earlier action counts as a miss. Same
keeps the original name. Cal uses the direct lead model's name. Chain
multiplies ordinary screen probability by conditional warning probability.
Vs_direct compares with the lead-specific uncalibrated model and
fixed_direct rescoring freezes that model's calls. Half and late columns
count all correct names passing each lead cutoff, independent of task.
Success requires a correct task call, firing, damaging a screened opponent
and surviving through one second from the estimated screen or earlier
round end. Lead is median seconds to screen among hits. Warning also
caps at the first gun event. Printed slots one-based, missing slot zero,
missing tick 999. Tick rate 64 Hz.
"""

import numpy as np
import pandas as pd
from citrinebank16 import load
from history16 import OUT, development
from rotateroute16 import bootstrap

CUTS = (0.35, 0.25, 0.15)


def prepare(d, z):
    r, g, i = z["r"], z["g"], z["slot"]
    series = d.series.to_numpy()[r]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, b = np.unique(demo, return_index=True, return_inverse=True)
    groups = 2 * r + z["side"]
    _, group = np.unique(groups, return_inverse=True)
    order = np.lexsort((z["tick"], group))
    assert np.all((np.diff(group[order]) != 0) | (np.diff(z["tick"][order]) > 0))
    # The group ordering depends on identities and time only. All calls
    # for a given side of a round stay together in every held fold.
    x = z["form_full"].astype(float)
    n = z["size"]
    start = n.cumsum() - n
    mean = np.add.reduceat(x, start, axis=0) / n[:, None]
    pooled = np.c_[mean, np.maximum.reduceat(x, start, axis=0)[:, 4:]]
    mask = i == z["name"][g]
    assert np.array_equal(np.bincount(g, mask), z["event"])
    raw = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    lead = z["first"].copy()
    for j, (l, u) in enumerate(zip(lo, hi, strict=True)):
        _, tick, src, dst, gun, kind, dmg = raw[l:u].T
        dt = tick - z["tick"][j]
        hp = (
            (dt > 0)
            & (dt <= 320)
            & (kind == 0)
            & (gun == 1)
            & (src >= 0)
            & (dst >= 0)
            & (src // 5 != dst // 5)
            & (dmg > 0)
        )
        lead[j] = min(lead[j], dt[hp].min(initial=999))
    gap = np.minimum(lead, z["lag"])
    np.testing.assert_array_equal(z["target_late"], z["event"] & (gap >= 64))
    labels = np.c_[z["event"], z["event"] & (gap >= 32), z["target_late"]]

    def stats(design, response, block, eligible, penalty, intercept):
        p = design.shape[1]
        reg = np.eye(p) * penalty
        if intercept:
            reg[0, 0] = 0
        ids = np.flatnonzero(eligible)
        ids = ids[np.argsort(block[ids], kind="stable")]
        chunks = np.split(ids, np.searchsorted(block[ids], np.arange(1, len(idx))))
        cross = np.stack([design[q].T @ design[q] for q in chunks])
        rhs = np.stack([design[q].T @ response[q] for q in chunks])

        def predict(train, test):
            w = np.linalg.solve(cross[train].sum(0) + reg, rhs[train].sum(0))
            return design[test] @ w

        return predict

    rate = stats(pooled, labels.astype(float), b, r >= 0, 55, True)
    centered = x - mean[g]
    role = [stats(centered, mask - 1 / n[g], b[g], target[g], 35, False) for target in labels.T]

    # Refit separately on every inner subset, then all outer training
    # data for outer test. Cached statistics are only per development demo.
    def scores(fit, test):
        tr = fit[idx]
        assert np.array_equal(tr[b], fit)
        assert not np.intersect1d(b[fit], b[test]).size
        event = rate(tr, test).clip(0.001, 0.999)
        use = test[g]
        select = g[use]
        mat = np.zeros((len(event), 5, 3))
        j = np.cumsum(test)[select] - 1
        for k, model in enumerate(role):
            strength = (model(tr, use) + 1 / n[select]).clip(0.005, 1)
            mat[j, i[use] % 5, k] = strength / np.bincount(j, strength)[j] * event[j, k]
        np.testing.assert_allclose(mat.sum(1), event)
        return mat

    z.update(group=group, series=series, order=order, gap=gap, labels=labels, begin=start)
    return scores


def crossfit(z, train, test, scores):
    assert not np.any(train & test)
    series = z["series"]
    keys = np.unique(series[train])
    np.random.default_rng(314).shuffle(keys)
    p = np.zeros((len(train), 5, 3))
    done = np.zeros(len(train), bool)
    for chunk in np.array_split(keys, 5):
        hold = train & np.isin(series, chunk)
        fit = train & ~hold
        assert fit.any() and hold.any() and not done[hold].any()
        assert not np.intersect1d(series[fit], series[hold]).size
        p[hold] = scores(fit, hold)
        done |= hold
    assert np.array_equal(done, train)
    p[test] = scores(train, test)
    return p


def record(z, value):
    # Prefix maximum strictly before the current pause. No future
    # maximum or number of future opportunities enters this covariate.
    order = z["order"]
    unit = z["group"][order]
    start = np.r_[0, 1 + np.flatnonzero(np.diff(unit))]
    rank = np.arange(len(order)) - start[unit]
    prior = np.maximum.accumulate(unit * 2.0 + value[order]) - unit * 2.0
    peak = np.zeros(len(order))
    peak[order] = np.where(rank > 0, np.roll(prior, 1), 0)
    pos = np.empty(len(order), int)
    pos[order] = rank
    return peak, pos


def choose(z, mask):
    ids = z["order"][mask[z["order"]]]
    if not len(ids):
        return ids
    return ids[np.r_[True, np.diff(z["group"][ids]) != 0]]


def fit_offset(x, raw, hit, train, penalty=10):
    # Raw log odds as offset. Regularized deviations including intercept
    # avoid divergent fits on sparse first calls.
    s = raw.clip(0.0001, 0.9999)
    offset = np.log(s / (1 - s))
    u = x[train]
    target = hit[train]
    reg = np.eye(x.shape[1]) * penalty
    reg[0, 0] = 1
    w = np.zeros(x.shape[1])
    for _ in range(6):
        q = 1 / (1 + np.exp(-(offset[train] + u @ w).clip(-22, 22)))
        grad = u.T @ (q - target) + reg @ w
        w -= np.linalg.solve(u.T @ (u * (q * (1 - q))[:, None]) + reg, grad)
    return 1 / (1 + np.exp(-(offset + x @ w).clip(-22, 22)))


def cutoff(z, score, train, desired):
    # Only training histories enter the retrospective budget calculation.
    best = np.full(z["group"].max() + 1, -1.0)
    np.maximum.at(best, z["group"][train], score[train])
    top = np.sort(best[best >= 0])[::-1]
    assert 0 < desired < len(top)
    return (top[desired - 1] + top[desired]) / 2


def calibrate(z, raw, train, test):
    # Raw top actor is frozen across screen methods. The two direct
    # warning heads separately choose their highest actor.
    rows = np.arange(len(train))
    side = z["side"]
    event = raw.sum(1)
    slot = raw.argmax(1)
    p = raw.max(1)
    value = p[:, 0]
    actor = 5 * side + slot[:, 0]
    valid = train | test
    index = np.full((len(rows), 5), -1)
    index[z["g"], z["slot"] % 5] = np.arange(len(z["g"]))
    idx = index[rows, slot[:, 0]]
    assert (idx[valid] >= 0).all()
    hit = actor == z["name"]
    prior, rank = record(z, value)
    new = value > prior
    chance = event[:, 0]
    runner = np.sort(raw[:, :, 0], axis=1)[:, -2]
    share = value / np.maximum(0.001, chance)
    margin = value - runner
    x = z["x"][idx]
    slope = np.log(value.clip(0.0001, 0.9999) / (1 - value.clip(0.0001, 0.9999)))
    ones = np.ones(len(train))
    basic = np.c_[ones, slope + 1]
    powers = np.c_[
        basic,
        np.maximum(value - 0.22, 0) * 5,
        chance * 2,
        share * 2,
        margin * 3,
        np.eye(6)[z["size"]][:, 2:5],
        rank == 0,
        np.minimum(rank, 4) / 4,
        prior,
    ]
    motion = np.c_[
        x[:, 3],
        x[:, 5:14],
        x[:, 24:27],
        x[:, 30:33],
        z["screens"][idx].any(1),
        z["moving"],
        z["history"],
        z["form_full"][idx, 40:48],
    ]

    def cues(u):
        q = z["cue"][u]
        return np.c_[
            q.any((2, 3)),
            q[:, :, :2].any((2, 3)),
            q[:, :, :, 0].any(2),
            q[:, :, :, 1::2].any((2, 3)),
            q.any(-1).sum(2) / 4,
        ]

    audio = cues(idx)
    local = np.c_[motion, audio]
    context = np.c_[powers, local, (value[:, None] - 0.20) * 5 * local]
    # All call selection and fitting labels below belong to outer train.
    prob = dict(
        raw=value,
        platt=fit_offset(basic, value, hit, train),
        role=fit_offset(powers, value, hit, train),
        context=fit_offset(context, value, hit, train, 22),
        record=fit_offset(context, value, hit, train & new, 22),
    )
    # Time decomposition at the same proposed actor, generated out
    # of sample wherever learned calibration uses it.
    future_score = raw[rows, slot[:, 0], 1:]
    timing = np.c_[powers, local, future_score * 10, event[:, 1:] * 4]
    prob["time"] = fit_offset(timing, value, hit, train, 18)
    prob["light"] = fit_offset(np.c_[powers, local], value, hit, train, 18)
    # Individual calibration before choosing the name, tested separately
    # because this can change the recipient of the call.
    group = z["g"]
    u = np.arange(len(group))
    role_slot = z["slot"]
    raw_i = raw[group, role_slot % 5]
    m = z["x"]
    raw_prob = raw_i[:, 0]
    adj = np.c_[
        np.ones(len(u)),
        event[group, 0],
        raw_prob,
        raw_prob / np.maximum(0.001, event[group, 0]),
        raw_prob >= value[group],
        value[group] - raw_prob,
        m[:, 3],
        m[:, 5:14],
        m[:, 24:27],
        m[:, 30:33],
        z["screens"].any(1),
        cues(u),
        raw_i[:, 1:] * 10,
        event[group, 1:] * 4,
    ]
    pi = fit_offset(adj, raw_prob, role_slot == z["name"][group], train[group], 24)
    dense = np.zeros((len(train), 5))
    dense[group, role_slot % 5] = pi
    # Friendly telemetry to prioritize timely contacts: predict success
    # AND at least half a second before both screen and any gun event.
    same_half = fit_offset(timing, future_score[:, 0], hit & (z["gap"] >= 32), train, 18)
    same_late = fit_offset(timing, future_score[:, 1], hit & (z["gap"] >= 64), train, 18)
    models = {k: (s, actor, 0) for k, s in prob.items()}
    models.update(half_same=(same_half, actor, 1), late_same=(same_late, actor, 2))
    models["rerank"] = (dense.max(1), dense.argmax(1) + 5 * side, 0)
    for k, name in [(1, "half"), (2, "late")]:
        j = slot[:, k] + 5 * side
        score = p[:, k]
        models[name] = score, j, k
        sel = index[rows, slot[:, k]]
        u = z["x"][sel]
        context2 = np.c_[
            ones,
            score * 10,
            event[:, k] * 4,
            event[:, 0] * 2,
            raw[rows, slot[:, k], 0] * 4,
            z["size"] / 5,
            u[:, 3],
            u[:, 8:14],
            u[:, 26],
            u[:, 30:33],
            cues(sel),
            rank == 0,
            z["screens"][sel].any(1),
        ]
        models[name + "_cal"] = fit_offset(context2, score, (j == z["name"]) & z["labels"][:, k], train, 16), j, k
    # Separate occurrence and warning length, using the proposed name.
    # Conditional refits learn only from training cases on which this
    # inner-out-of-fold name was correct. No such filter at deployment.
    for k, name in [(1, "half_chain"), (2, "late_chain")]:
        estimate = future_score[:, k - 1] / np.maximum(0.001, value)
        fraction = np.clip(estimate, 0.02, 0.98)
        model = fit_offset(timing, fraction, z["labels"][:, k], train & hit, 32)
        models[name] = prob["time"] * model, actor, k
    for cut in CUTS:
        ids = choose(z, train & (value >= cut))
        assert np.all(train[ids])
        baseline = (fit_offset(basic, value, hit, ids, 5), actor, 0)
        shrink = (fit_offset(powers, value, hit, ids, 12), actor, 0)
        methods = dict(models, first=baseline, select=shrink)
        for key, (q, j, task) in methods.items():
            threshold = cut if key == "raw" else cutoff(z, q, train, len(ids))
            yield cut, key, q[test], j[test], task, threshold


def fit(z, scores, split):
    outputs = {}
    raw_reference = np.zeros((len(z["r"]), 5))
    done = np.zeros(len(raw_reference), bool)
    for train, test in zip(z["train_" + split], z["test_" + split], strict=True):
        assert not done[test].any()
        mat = crossfit(z, train, test, scores)
        raw_reference[test] = mat[test, :, 0]
        for cut, name, q, actor, task, thresh in calibrate(z, mat, train, test):
            key = (cut, name)
            if key not in outputs:
                outputs[key] = (np.zeros(len(done)), np.full(len(done), -1), task, np.zeros(len(done)))
            values, who, _, levels = outputs[key]
            values[test] = q
            who[test] = actor
            levels[test] = thresh
        done |= test
    assert done.all()
    pred = outputs[0.35, "raw"]
    np.testing.assert_allclose(pred[0], raw_reference.max(1))
    assert np.all((pred[1] % 5) == raw_reference.argmax(1))
    print(split, "first", len(choose(z, pred[0] >= 0.35)), flush=True)
    return outputs


def intervals(z):
    code = pd.factorize(z["series"])[0]
    n = code.max() + 1
    draws = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)

    def counts(idx):
        return np.bincount(code[idx], minlength=n)

    def compare(results, reference):
        idx, positive = results
        jdx, previous = reference
        successes = counts(positive)
        base = counts(previous)
        delta = (draws @ successes) / (draws @ counts(idx)) - (draws @ base) / (draws @ counts(jdx))
        lo, hi = np.quantile(delta, [0.025, 0.975])
        return dict(
            gain=len(positive) / len(idx) - len(previous) / len(jdx),
            low=lo,
            high=hi,
            improved=(successes > base).sum(),
            series=(counts(idx) > 0).sum(),
        )

    return compare


def evaluate(d, z, split, outputs, rows):
    compare = intervals(z)
    group = z["group"]
    n = group.max() + 1
    event = z["event"]
    raw, actor, _, _ = outputs[0.35, "raw"]
    for cut in CUTS:
        sel = choose(z, raw >= cut)
        base = np.full(n, -1)
        base[group[sel]] = sel
        ci = bootstrap(d, z["r"][sel])
        for (threshold, key), (q, who, task, level) in outputs.items():
            if threshold != cut:
                continue
            y = (who == z["name"]) & z["labels"][:, task]
            same = (actor == z["name"]) & z["labels"][:, task]
            if task == 0 and key != "rerank":
                # Same held calls, same actor regardless of calibration.
                before = np.square(raw[sel] - same[sel])
                new = np.square(q[sel] - same[sel])
                rows.append(
                    dict(
                        split=split,
                        test="fixed",
                        budget=cut,
                        method=key,
                        n=len(sel),
                        hits=y[sel].sum(),
                        pred=q[sel].mean(),
                        obs=y[sel].mean(),
                        brier=new.mean(),
                        **ci(before - new),
                    )
                )
            ids = choose(z, q >= level)
            good = ids[y[ids]]
            right = ids[who[ids] == z["name"][ids]]
            ref = sel[same[sel]]
            # Same side-round eligibility and target for both policies.
            previous = base[group[ids]]
            both = previous >= 0
            earlier = previous[both]
            delta = z["tick"][ids[both]] - z["tick"][earlier]
            rows.append(
                dict(
                    split=split,
                    test="calls",
                    budget=cut,
                    method=key,
                    require=(0, 0.5, 1)[task],
                    n=len(ids),
                    opportunities=n,
                    possible=len(np.unique(group[z["labels"][:, task]])),
                    threshold=level[ids].mean(),
                    hits=len(good),
                    miss=len(ids) - len(good),
                    early=len(right) - len(good),
                    wrong=event[ids].sum() - len(right),
                    tie=((z["lag"][ids] < 999) & ~event[ids]).sum(),
                    none=(z["lag"][ids] == 999).sum(),
                    pred=q[ids].mean(),
                    obs=y[ids].mean(),
                    brier=np.square(q[ids] - y[ids]).mean(),
                    baseline_n=len(sel),
                    baseline_hits=len(ref),
                    yield_change=(len(good) - len(ref)) / n,
                    half=(z["gap"][right] >= 32).sum(),
                    late=(z["gap"][right] >= 64).sum(),
                    lead=np.median(z["lag"][good]) / 64 if len(good) else None,
                    warning=np.median(z["gap"][good]) / 64 if len(good) else None,
                    success=z["target_survive"][good].sum(),
                    won=z["win"][good].sum(),
                    added=(~both).sum(),
                    dropped=len(sel) - both.sum(),
                    sooner=(delta < 0).sum(),
                    later=(delta > 0).sum(),
                    different=(actor[ids] != who[ids]).sum(),
                    added_hit=y[ids[~both]].sum(),
                    dropped_hit=len(ref) - same[earlier].sum(),
                    **compare((ids, good), (sel, ref)),
                )
            )
            if key in ("half_cal", "late_cal", "half_chain", "late_chain", "half_same", "late_same"):
                bkey = key.split("_")[0]
                orig, person, _, bound = outputs[cut, bkey]
                initial = choose(z, orig >= bound)
                valid = (person == z["name"]) & z["labels"][:, task]
                correct = initial[valid[initial]]
                rows.append(
                    dict(
                        split=split,
                        test="vs_direct",
                        budget=cut,
                        method=key,
                        n=len(ids),
                        hits=len(good),
                        baseline_n=len(initial),
                        baseline_hits=len(correct),
                        baseline=bkey,
                        **compare((ids, good), (initial, correct)),
                    )
                )
                if key.endswith("_cal"):
                    assert np.array_equal(person, who)
                    before = (orig[initial] - valid[initial]) ** 2
                    after = (q[initial] - valid[initial]) ** 2
                    rows.append(
                        dict(
                            split=split,
                            test="fixed_direct",
                            budget=cut,
                            method=key,
                            n=len(initial),
                            hits=len(correct),
                            obs=valid[initial].mean(),
                            pred=q[initial].mean(),
                            brier=after.mean(),
                            baseline=bkey,
                            **bootstrap(d, z["r"][initial])(before - after),
                        )
                    )
            if split == "strict" and key in ("time", "half_cal") and cut == 0.35:
                for subset in [ids[~both & y[ids] & z["target_survive"][ids]], ids[~both & ~y[ids]]]:
                    for j in subset[np.argsort(-q[subset])[:2]]:
                        r = z["r"][j]
                        meta = d.iloc[r]
                        print(
                            "example",
                            key,
                            meta["map"],
                            meta["round"],
                            r,
                            z["tick"][j],
                            actor[j] + 1,
                            who[j] + 1,
                            "scores",
                            raw[j],
                            q[j],
                            level[j],
                            "observer",
                            z["name"][j] + 1,
                            "lag,warning,hp,death",
                            z["lag"][j],
                            z["gap"][j],
                            z["hp"][j],
                            z["fall"][j],
                            flush=True,
                        )
    if split == "strict":
        assert len(choose(z, raw >= 0.35)) == 377
        assert (actor[choose(z, raw >= 0.35)] == z["name"][choose(z, raw >= 0.35)]).sum() == 165


if __name__ == "__main__":
    development_rows = development()[0]
    data = load()
    refit = prepare(development_rows, data)
    records = []
    for check in ("strict", "teams", "maps"):
        estimates = fit(data, refit, check)
        evaluate(development_rows, data, check, estimates, records)
    pd.DataFrame(records).to_csv(OUT / "dolomiteview.csv", index=False, float_format="%.8f")
