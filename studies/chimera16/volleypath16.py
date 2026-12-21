"""Nested, physically supported forecasts of two gun deaths in five seconds.

On regular development preplant clocks, predict two opposing firearm
kills, four distinct players in the first two, and four distinct players
whose two pair midpoints *at the cutoff* are at least 650 units apart.
Same definition and outer team, event and map exclusions as cascadepath16.
Clocks with short remaining rounds count. Ambiguous second-third ties count
toward two, but cannot identify four distinct participants.

The raw and direct_late baselines are independent binary fits. Project
orders the raw scores, then imposes support. Tree fits nested probabilities
by conditioning on the parent outcome in training. Soft adds log-compressed
pressure and relative support. Cal adds a monotone logit calibration using
three held tournament groups inside each training split. Shuffled applies
the same method after redistributing reciprocal links among live players.

Timed and ahead use the soft features. Timed sums over three possible
first-death intervals and ahead retains only intervals starting at least
one second out. Time_wrong and ahead_wrong repeat this after the same
redistribution. Branch probabilities are multiplied before summing over
the unknown first-death interval. No realized times are inputs at test.
Held scores and bootstrap intervals use equal snapshot weights. First-call
evaluation allows at most one alert per round for each target and policy.
These are retrospective spectator forecasts. Four separate players need
not be in separate fights or fighting at the same instant.
"""

import numpy as np
import pandas as pd
from cascadepath16 import conditional, design, labels, pair_candidates
from edgepath16 import draws
from edgepick16 import sides
from exactbridge16 import partners
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from scipy.optimize import minimize
from scipy.special import expit, logit

TARGETS = ["two", "separate", "far"]


def support(h, z):
    r = z["r"]
    # Require at least three live players for two opposing gun deaths.
    # Check the support against all development labels in train().
    x = h[r, -1]
    first = (x[:, :, 5] > 0).sum(1) >= 3
    a, b = np.triu_indices(25, 1)
    keep = (a // 5 != b // 5) & (a % 5 != b % 5)
    a, b = a[keep], b[keep]
    valid = sides(z["valid"])[0]
    open_pair = valid[:, a] & valid[:, b]
    midpoint = (x[:, I[:25], :3] + x[:, J[:25], :3]) / 2
    possible = np.zeros_like(open_pair)
    for start in range(0, len(r), 1024):
        ix = slice(start, start + 1024)
        delta = midpoint[ix, a] - midpoint[ix, b]
        possible[ix] = np.sum(delta**2, axis=2) >= 650**2
    near = (open_pair & ~possible).any(1)
    far = (open_pair & possible).any(1)
    return np.c_[first, open_pair.any(1), far], far & ~near


def project(q, can, must):
    """Euclidean projection of three independent scores onto their order."""
    x, y, z = q.T
    avg = (x + y + z) / 3
    merged = (x + y) / 2
    last = (y + z) / 2
    a = np.maximum.reduce([x, merged, avg])
    c = np.minimum.reduce([z, last, avg])
    # The middle value follows from the conserved sum in isotonic regression.
    b = x + y + z - a - c
    assert (b >= c - 1.0e-9).all() and (b <= a + 1.0e-9).all()
    out = np.column_stack([a, b, c]) * can
    out[must, 2] = out[must, 1]
    return out


def features(data, key):
    """Compress large simultaneous opportunity counts and add relative support.

    Base columns have the same cutoff information as cascadepath16.
    Group columns are paired maxima and square roots of summed products.
    Group shares allow the far predictor to compare spread vs all possible
    separate engagements at the same clock. No outcomes inform these ratios.
    """
    base = data["base"].astype(float)
    pairs = data[key].astype(float)
    assert (base >= 0).all() and (pairs >= 0).all()
    raw = np.column_stack([base, pairs])
    group = pairs.reshape(-1, 6, 2)
    shared = group[:, :4, :].sum(1)
    prop = group[:, :4, :] / (0.05 + shared[:, None])
    ratio = group[:, 5, :] / (0.05 + group[:, 3, :])
    pool = base.copy()
    # Keep the clock and aggregate roster controls on their original scale.
    pool[:, 9:] = np.log1p(6 * pool[:, 9:])
    shaped = np.c_[pool, np.log1p(6 * pairs), prop.reshape(len(base), -1), ratio]
    return raw, shaped


def calibrate(v, target, p):
    """Fit positive log-odds slopes around identity. Tail knots regularized."""

    def basis(a):
        s = logit(np.clip(a, 1.0e-6, 1 - 1.0e-6))
        x = np.column_stack(
            [np.ones(len(a)), np.minimum(s + 3, 0), np.clip(s + 1, -2, 0), np.clip(s, -1, 1), np.maximum(s - 1, 0)]
        )
        np.testing.assert_allclose(x[:, 1:].sum(1), s, atol=1.0e-10)
        return x, s

    x, s = basis(v)
    held, offset = basis(p)
    penalty = np.array([1.0, 12.0, 12.0, 12.0, 12.0])

    def objective(beta):
        z = s + x @ beta
        loss = np.sum(np.logaddexp(z, 0) - target * z) + 0.5 * np.sum(penalty * beta * beta)
        gradient = x.T @ (expit(z) - target) + penalty * beta
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-3, 3)] + [(-0.95, 2.0)] * 4,
        options={"ftol": 1.0e-11, "maxiter": 80},
    )
    if not result.success:
        raise ValueError(result.message)
    return expit(offset + held @ result.x)


def stage(x, y, train, test, grp, cal):
    def raw(a, b):
        t = y[a].astype(float)
        assert 0 < t.mean() < 1
        return conditional(x[a], t[:, None], x[b], np.array([logit(t.mean())]))[:, 0]

    pred = raw(train, test)
    if not cal:
        return pred, pred
    ix = np.flatnonzero(train)
    held = np.full(len(ix), np.nan)
    for j in range(3):
        b = grp[ix] == j
        if b.any():
            held[b] = raw(ix[~b], ix[b])
    assert np.isfinite(held).all()
    return pred, calibrate(held, y[ix].astype(float), pred)


def timeline(x, m, y, can, must, train, test):
    # A tree of hypothetical first-death clocks, not observed at prediction.
    # Delay 321 means no firearm death. Include a one-second camera boundary.
    boundaries = np.array([64, 160, 321])
    phase = np.searchsorted(boundaries, m["lead"], side="right")
    # Each interval's hazard conditions only on surviving earlier intervals.
    prob = np.zeros((test.sum(), 3))
    unseen = np.ones(len(prob))
    for j in range(3):
        ix = train & (phase >= j) & can[:, 0]
        target = (phase[ix] == j).astype(float)
        hit = conditional(x[ix], target[:, None], x[test], np.array([logit(target.mean())]))[:, 0]
        prob[:, j] = unseen * hit
        unseen *= 1 - hit
    assert np.allclose(prob.sum(1) + unseen, 1)
    # Train one conditional regression at each level. Only the training
    # rows reveal which coarse interval actually contained the first kill.
    clock = np.eye(3)
    fixed = np.repeat(x[test], 3, axis=0)
    held = np.column_stack([fixed, np.tile(clock, (test.sum(), 1))])
    out = np.empty((test.sum(), 3, 3))
    joint = prob.copy()
    for k in range(3):
        parent = phase < 3 if k == 0 else y[:, k - 1]
        informative = can[:, k] & (~must if k == 2 else True)
        ix = train & parent & informative
        u = np.column_stack([x[ix], clock[phase[ix]]])
        target = y[ix, k].astype(float)
        mass = conditional(u, target[:, None], held, np.array([logit(target.mean())])).reshape(-1, 3)
        mass[~can[test, k]] = 0
        if k == 2:
            mass[must[test]] = 1
        joint *= mass
        out[:, :, k] = joint
    assert (out <= prob[:, :, None] + 1.0e-8).all()
    return out


def train(d, n, r, y, can, must, f, m):
    event = d.event.to_numpy()[r]
    labels = np.column_stack([y[k] for k in TARGETS])
    assert not (labels & ~can).any()
    assert not (labels[:, 1] & must & ~labels[:, 2]).any()
    plain, shape = features(f, "live")
    _, wrong = features(f, "shuffled")
    results = {name: np.zeros_like(labels, dtype=float) for name in ["tree", "soft", "cal", "shuffled"]}
    once = np.zeros(len(r), bool)
    paths = np.zeros((len(r), 3, 3))
    swapped = np.zeros_like(paths)
    direct = np.zeros_like(labels, dtype=float)
    for it, (a, b) in enumerate(partners(d, r, n, "both", True)):
        assert not once[b].any()
        once[b] = True
        outer = pd.factorize(event[a])[0]
        assert outer.max() >= 2
        grp = np.full(len(r), -1)
        grp[a] = outer % 3
        paths[b] = timeline(shape, m, labels, can, must, a, b)
        swapped[b] = timeline(wrong, m, labels, can, must, a, b)
        late = labels[a] & (m["lead"][a, None] >= 64)
        direct[b] = conditional(shape[a], late.astype(float), shape[b], logit(late.mean(0))) * can[b]
        for j in range(3):
            parent = labels[:, j - 1] if j else r >= 0
            informative = can[:, j] & (~must if j == 2 else True)
            valid = a & parent & informative
            dest = b & informative
            if j == 2:
                for p in results.values():
                    p[b & must, j] = 1.0
            if not dest.any():
                continue
            target = labels[:, j]
            results["tree"][dest, j] = stage(plain, target, valid, dest, grp, False)[0]
            low, high = stage(shape, target, valid, dest, grp, True)
            results["soft"][dest, j], results["cal"][dest, j] = low, high
            results["shuffled"][dest, j] = stage(wrong, target, valid, dest, grp, True)[1]
        if it % 10 == 0:
            print("outer", it, flush=True)
    assert once.all()
    result = {k: np.cumprod(v, axis=1) for k, v in results.items()}
    result["timed"] = paths.sum(1)
    result["ahead"] = paths[:, 1:].sum(1)
    result["time_wrong"] = swapped.sum(1)
    result["ahead_wrong"] = swapped[:, 1:].sum(1)
    assert (result["ahead"] <= result["timed"] + 1.0e-7).all()
    return result, direct


def load():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "edgeboard-local.npz") as f:
        z = {k: f[k] for k in ["r", "valid", "state", "side", "cue", "forward"]}
    r = z["r"]
    y, m = labels(d, h, r)
    can, must = support(h, z)
    f = design(d, h, z)
    result, direct = train(d, n, r, y, can, must, f, m)
    with np.load(OUT / "cascadepath-local.npz") as cache:
        np.testing.assert_array_equal(cache["r"], r)
        names = cache["targets"].tolist()
        independent = cache["live"][:, [names.index(t) for t in TARGETS]]
    result["project"] = project(independent, can, must)
    for p in result.values():
        assert (p[:, 0] + 1.0e-9 >= p[:, 1]).all() and (p[:, 1] + 1.0e-9 >= p[:, 2]).all()
        assert np.isfinite(p).all() and not (p[~can] > 0).any()
        assert np.allclose(p[must, 1], p[must, 2])
    for current, late in [("timed", "ahead"), ("time_wrong", "ahead_wrong")]:
        early = outcomes(result[current] - result[late])[:, 1:]
        tail = outcomes(result[late])[:, 1:]
        complete = np.c_[1 - result[current][:, 0], early, tail]
        assert (complete >= -1e-10).all()
        np.testing.assert_allclose(complete.sum(1), 1, atol=1e-9)
    result["raw"] = independent
    result["direct_late"] = direct
    np.savez_compressed(OUT / "volleypath-local.npz", r=r, targets=np.array(TARGETS), **result)
    return d, h, n, z, y, m, result


def interval(d, r, val):
    res = {}
    for key in ["event", "series"]:
        j = pd.factorize(d[key].to_numpy()[r])[0]
        mass = np.bincount(j)
        diff = np.bincount(j, val)
        if len(mass) < 2:
            continue
        boot = draws(len(mass))
        res[key + "_up"] = (diff > 0).sum()
        res[key + "_low"], res[key + "_high"] = np.quantile((boot @ diff) / (boot @ mass), [0.025, 0.975])
    return res


def outcomes(p):
    return np.column_stack([1 - p[:, 0], p[:, 0] - p[:, 1], p[:, 1] - p[:, 2], p[:, 2]])


def ece(y, p):
    # Fixed, relatively narrow bins in the common low-probability region.
    bin_id = np.searchsorted([0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], p, side="right")
    return np.abs(np.bincount(bin_id, p - y)).sum() / len(p)


def metrics(d, n, z, y, m, result):
    r = z["r"]
    truth = np.column_stack([y[k] for k in TARGETS]).astype(float)
    late = truth * (m["lead"][:, None] >= 64)
    rows = []
    pairs = [
        ("project", "raw"),
        ("tree", "raw"),
        ("soft", "tree"),
        ("cal", "soft"),
        ("cal", "raw"),
        ("cal", "shuffled"),
        ("timed", "raw"),
        ("timed", "project"),
        ("timed", "cal"),
        ("timed", "time_wrong"),
        ("ahead", "direct_late"),
        ("ahead", "ahead_wrong"),
    ]
    splits = dict(all=r >= 0, core=r < n, extra=r >= n, hidden=~z["state"][:, :, 9].any(1))
    for label, use in splits.items():
        for name, ref in pairs:
            if label != "all" and (name, ref) not in [("timed", "raw"), ("ahead", "direct_late")]:
                continue
            t = (late if name == "ahead" else truth)[use]
            p = result[name][use]
            q = result[ref][use]
            for k, target in enumerate(TARGETS + ["four_way"]):
                stats = {}
                if k < 3:
                    a = p[:, k]
                    b = q[:, k]
                    measured = t[:, k]
                    err = (a - measured) ** 2
                    old = (b - measured) ** 2
                    stats = dict(
                        actual=measured.mean(),
                        mean=a.mean(),
                        before=b.mean(),
                        ece=ece(measured, a),
                        old_ece=ece(measured, b),
                    )
                elif ref in ["raw", "direct_late"]:
                    continue
                else:
                    err = ((outcomes(p) - outcomes(t)) ** 2).sum(1)
                    old = ((outcomes(q) - outcomes(t)) ** 2).sum(1)
                rows.append(
                    dict(
                        task="score",
                        scope=label,
                        target=target,
                        model=name,
                        ref=ref,
                        n=len(p),
                        brier=err.mean(),
                        base=old.mean(),
                        gain=(old - err).mean(),
                        **stats,
                        **interval(d, r[use], old - err),
                    )
                )
    return rows


def first_call(eligible, group, seconds):
    idx = np.flatnonzero(eligible)
    ordered = idx[np.lexsort((seconds[idx], group[idx]))]
    return ordered[np.unique(group[ordered], return_index=True)[1]]


def alerts(d, h, n, z, y, m, result):
    r = z["r"]
    can, _ = support(h, z)
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    seconds = d.seconds.to_numpy()[r]
    observed = m["pair"].reshape(len(r), 2, 2)
    actual = np.sort(np.min(observed, 2) * 5 + np.max(observed, 2) - 5, axis=1)
    rows = []
    lead = m["lead"] >= 64
    for j, name in enumerate(TARGETS):
        if j:
            possible, proposals = pair_candidates(h, r, z, j == 2)
            np.testing.assert_array_equal(possible, can[:, j])
            exact = y[name] & (proposals["live"] == actual).all(1)
        for minimum in [0.2, 0.3, 0.5]:
            old = first_call(can[:, j] & (result["raw"][:, j] >= minimum), group, seconds)
            for model in ["raw", "soft", "cal", "timed", "ahead", "direct_late"]:
                late = model in ["ahead", "direct_late"]
                if minimum == 0.5 and late:
                    continue
                if minimum == 0.2 and not late:
                    continue
                p = result[model][:, j]
                new = first_call(can[:, j] & (p >= minimum), group, seconds)
                choices = [("own", new)]
                if not late and model != "raw":
                    choices.append(("fixed", old))
                for kind, ids in choices:
                    if not len(ids):
                        continue
                    success = y[name][ids]
                    adequate = success & lead[ids]
                    target = adequate if late else success
                    gap = interval(d, r[ids], p[ids] - target)
                    rows.append(
                        dict(
                            task="call",
                            scope=kind,
                            target=name,
                            model=model,
                            threshold=minimum,
                            n=len(ids),
                            hits=target.sum(),
                            actual=target.mean(),
                            mean=p[ids].mean(),
                            bias=(p[ids] - target).mean(),
                            bias_event_low=gap.get("event_low"),
                            bias_event_high=gap.get("event_high"),
                            correct_early=adequate.sum(),
                            named=(exact[ids] & lead[ids]).sum() if j else np.nan,
                            too_late=(success & ~lead[ids]).sum(),
                            no_kill=(m["lead"][ids] > 320).sum(),
                        )
                    )
        # Hold fixed every old qualifying clock. Compare ranking for a usable
        # one-second lead at half capacity (round up per cohort and clock).
        # This is a retrospective, matched-volume comparison only.
        minimum = 0.5 if j == 0 else 0.3
        alarm = first_call(can[:, j] & (result["raw"][:, j] >= minimum), group, seconds)
        strata = pd.DataFrame(dict(sec=seconds[alarm], core=r[alarm] < n)).groupby(["sec", "core"]).indices.values()
        outcomes = y[name][alarm] & lead[alarm]
        masks = {}
        for model in ["raw", "timed", "ahead", "direct_late", "ahead_wrong"]:
            keep = np.zeros(len(alarm), bool)
            for ix in strata:
                pick = np.argsort(-result[model][alarm[ix], j], kind="stable")
                keep[ix[pick[: (len(ix) + 1) // 2]]] = True
            masks[model] = keep
            rows.append(
                dict(
                    task="budget",
                    scope="fixed",
                    target=name,
                    model=model,
                    threshold=minimum,
                    n=keep.sum(),
                    hits=outcomes[keep].sum(),
                    actual=outcomes[keep].mean(),
                    named=(exact[alarm[keep]] & lead[alarm[keep]]).sum() if j else np.nan,
                )
            )
        for ref in ["timed", "direct_late"]:
            a = masks["ahead"]
            b = masks[ref]
            assert a.sum() == b.sum()
            # Exact matched count. Whole-cluster resampling of signed
            # contribution per original alert, scaled by the retained share.
            diff = (a.astype(float) - b) * outcomes / a.mean()
            rows.append(
                dict(
                    task="budget_gain",
                    scope="fixed",
                    target=name,
                    model="ahead",
                    ref=ref,
                    n=a.sum(),
                    gain=diff.mean(),
                    **interval(d, r[alarm], diff),
                )
            )
    return rows


def main():
    d, h, n, z, y, m, result = load()
    rows = metrics(d, n, z, y, m, result) + alerts(d, h, n, z, y, m, result)
    df = pd.DataFrame(rows)
    df.round(10).to_csv(OUT / "volleypath.csv", index=False)
    print(
        df.query("scope=='all' and model in ['timed','ahead']")[
            ["target", "model", "ref", "brier", "gain", "event_low", "event_high", "ece", "old_ece"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
