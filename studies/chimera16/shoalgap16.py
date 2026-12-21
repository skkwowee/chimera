"""Prospective C4 run outcomes on held development series.

The clock starts at the first confirmed 8 Hz C4 input run after an idle
Quay pause. This is a forecast at the SECOND held sample (age 8 ticks)
and each subsequent half second while the same run remains active. It
is not a forecast at the original pause. Only prefixes through the
landmark determine entry. No check on whether the player will survive,
stop or complete after the landmark is used to select the risk set.

See reedgap16 for sampling and exposure definitions. With L the last
held sample, live gaps require two missing inputs alive and no plant or
round end through L+32. Death is personal preplant death through L+16.
Plant is personal completion by L+32. Retain all others as residual.
Interrupt = live gap or death. No intention, perception or causality
inferred. Gunfire, injuries and step emissions use the trailing 32
ticks including the landmark. Stale shifts all event and view inputs
back half a second with current health and clock held fixed. Missing
step channels default to no emissions. Sound_known excludes those
demos for scoring at the first landmark. View approximates geometry,
cone, smoke and flash. All features are observer-side.

Regularized multinomial estimators pool at-risk landmarks, giving
longer runs more rows. Strict development exclusions by series, event,
map and both teams. Brier gain = base minus model, joint sums all
four class losses. First_round keeps earliest start per round. Calls
keep first threshold crossing per round over all episodes and ages.
Coverage divides correct calls by rounds with any qualifying positive.
Lead to first absent sample or actual death, in ticks at 64 Hz.
Intervals resample series at fixed held predictions, pointwise for
gain or call precision. Exploratory thresholds, no selection correction.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from leanwarn16 import first
from reedgap16 import exposure, runs
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

AGES = np.array([8, 40, 72, 104, 136, 168])
CLASSES = ("gap", "death", "plant", "residual")


def landmarks(frame, q):
    # Only the prefix to the present sample is checked. A landing can
    # occur beyond the original pause +320 if the first run started late.
    row, age = [], []
    for k in AGES:
        start = q["first"] // 8 - 1
        use = ~q["active"]
        for n in range(1 + k // 8):
            use &= q["go"][np.arange(len(use)), start + n]
        row.extend(np.flatnonzero(use))
        age.extend([k] * use.sum())
    a = pd.DataFrame(dict(idx=row, age=age))
    ids = a.idx.to_numpy()
    now = q["first"][ids] + a.age.to_numpy()
    assert (now <= q["last"][ids]).all()
    print("counts", a.age.value_counts().sort_index().to_dict(), flush=True)
    exposure(frame, q, a)
    return a


def inputs(frame, q, b, a):
    rows = a.idx.to_numpy()
    actor = q["who"][rows]
    age = a.age.to_numpy()
    now = q["first"][rows] + age
    hp = q["hp_all"][rows, now // 8 - 1].astype(float)
    alive = hp > 0
    t = alive[:, :5].sum(1)
    ct = alive[:, 5:].sum(1)
    op = hp[np.arange(len(rows)), actor]
    assert np.all(op > 0)
    seconds = frame.seconds.to_numpy()[rows] + now / 64
    clock = np.c_[
        age == 8,
        age / 160,
        (age / 160) ** 2,
        age[:, None] == AGES,
        seconds / 115,
        (seconds / 115) ** 2,
        (115 - seconds <= 6),
        (115 - seconds <= 10),
    ]
    state = np.c_[
        clock, t / 5, ct / 5, t == 1, ct == 1, t <= ct, op / 100, hp[:, :5].sum(1) / 500, hp[:, 5:].sum(1) / 500
    ]

    def history(lag):
        names = (
            "fire",
            "hurt",
            "killshot",
            "ally_fire",
            "ally_gunhurt",
            "ally_down",
            "ally_out",
            "ct_fire",
            "ct_down",
            "step",
            "ally_step",
            "ct_step",
        )
        x = np.zeros((len(rows), len(names)))
        for i, (j, k) in enumerate(zip(rows, now - lag, strict=True)):
            for h, field in enumerate(names):
                v = b[j][field]
                x[i, h] = np.sum((v <= k) & (v > k - 32))
        return (x > 0).astype(float)

    recent = history(0)
    older = history(32)
    keys = ["visible", "exposed", "line", "teammate_view", "only_peer", "near_ct", "aimed"]
    view = a[[key + "_now" for key in keys]].to_numpy(float)
    lag = a[[key + "_old" for key in keys]].to_numpy(float)
    X = dict(
        clock=clock,
        state=state,
        own=np.c_[state, recent[:, :3]],
        fire=np.c_[state, recent[:, :9]],
        sound=np.c_[state, recent],
        stale=np.c_[state, older, lag],
        sight=np.c_[state, view],
        full=np.c_[state, recent, view],
    )
    label = q["status"][rows]
    y = np.select([label == k for k in CLASSES[:3]], [0, 1, 2], default=3)
    return X, y, now


def multinom(x, y, test):
    # Symmetric logit ridge, one intercept per cause. Precondition in
    # training only. No case weighting based on how long a run lasts.
    reg = 150.0
    mean = x.mean(0)
    scale = x.std(0).clip(0.14)
    X = np.c_[np.ones(len(x)), ((x - mean) / scale).clip(-4, 4)]
    xt = np.c_[np.ones(len(test)), ((test - mean) / scale).clip(-4, 4)]
    d = X.shape[1]
    R = reg * np.eye(d)
    R[0, 0] = 0
    mat = np.linalg.inv(np.linalg.cholesky(0.09 * X.T @ X + R)).T
    penalty = mat.T @ R @ mat
    x = X @ mat
    prior = np.log((y.sum(0) + 0.5) / (len(y) + 2))
    target = x.T @ y

    def loss(theta):
        w = theta.reshape(d, 4)
        score = x @ w + prior
        p = softmax(score, axis=1)
        val = logsumexp(score, axis=1).sum() - (y * score).sum() + 0.5 * (w * (penalty @ w)).sum()
        grad = x.T @ p - target + penalty @ w
        return val, grad.ravel()

    opt = minimize(loss, np.zeros(d * 4), jac=True, method="L-BFGS-B", options={"ftol": 1e-9, "maxiter": 100})
    assert opt.success and np.max(abs(opt.jac)) < 0.04
    return softmax(xt @ mat @ opt.x.reshape(d, 4) + prior, axis=1)


def fit(frame, q, a, X, y):
    rows = a.idx.to_numpy()
    outcome = np.eye(4)[y]
    result = {k: np.full_like(outcome, np.nan) for k in X}
    with np.load(OUT / "oakgrid-local.npz") as f:
        r = f["r"]
        loc = np.searchsorted(r, q["r"][rows])
        np.testing.assert_array_equal(r[loc], q["r"][rows])
        folds = f["strict_train"][:, loc], f["strict_test"][:, loc]
    assert (folds[1].sum(0) == 1).all()
    events = frame.iloc[rows].reset_index(drop=True)
    team = events.pair.str.split("|", regex=False)
    for n, (tr, te) in enumerate(zip(*folds, strict=True)):
        if not te.any():
            continue
        assert set(team[tr].explode()).isdisjoint(team[te].explode())
        for f in ("series", "event", "map"):
            assert set(events[f][tr]).isdisjoint(events[f][te])
        for name, x in X.items():
            result[name][te] = multinom(x[tr], outcome[tr], x[te])
        if n % 20 == 0:
            print("fold", n, flush=True)
    for values in result.values():
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values.sum(1), 1)
    return result


def estimates(f, diffs):
    index = pd.factorize(f.series)[0]
    n = index.max() + 1
    count = np.bincount(index)
    sums = np.zeros((n, diffs.shape[1]))
    np.add.at(sums, index, diffs)
    weights = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)
    dist = (weights @ sums) / (weights @ count)[:, None]
    return np.quantile(dist, [0.025, 0.975], axis=0), n, (sums > 0).sum(0)


def score(frame, q, a, y, now, p):
    rows = a.idx.to_numpy()
    ages = a.age.to_numpy()
    clock = q["tick"][rows] + now
    groups = q["group"][rows]
    f = frame.iloc[rows].reset_index(drop=True)
    table = []
    contrasts = [
        ("clock", "state"),
        ("state", "own"),
        ("own", "fire"),
        ("state", "fire"),
        ("fire", "sound"),
        ("state", "sight"),
        ("state", "full"),
        ("sight", "full"),
        ("sound", "full"),
        ("stale", "full"),
    ]
    initial = ages == 8
    one = first(initial, groups, clock)
    scopes = {str(k): np.flatnonzero(ages == k) for k in AGES}
    scopes["first_round"] = one
    scopes["sound_known"] = np.flatnonzero(initial & q["sound"][rows])
    for scope, ids in scopes.items():
        for label in (*CLASSES, "interrupt", "joint"):
            if label == "residual":
                continue
            if label == "joint":
                losses = {k: np.square(v[ids] - np.eye(4)[y[ids]]).sum(1) for k, v in p.items()}
                obs = None
            else:
                if label == "interrupt":
                    prob = {k: v[ids, :2].sum(1) for k, v in p.items()}
                    obs = y[ids] < 2
                else:
                    c = CLASSES.index(label)
                    prob = {k: v[ids, c] for k, v in p.items()}
                    obs = y[ids] == c
                losses = {k: np.square(v - obs) for k, v in prob.items()}
            gains = np.column_stack([losses[b] - losses[k] for b, k in contrasts])
            ci, n, up = estimates(f.iloc[ids], gains)
            for j, (b, k) in enumerate(contrasts):
                table.append(
                    dict(
                        section="score",
                        scope=scope,
                        label=label,
                        n=len(ids),
                        series=n,
                        base=b,
                        model=k,
                        positive=obs.sum() if obs is not None else None,
                        rate=obs.mean() if obs is not None else None,
                        mean=prob[k].mean() if obs is not None else None,
                        start=losses[b].mean(),
                        brier=losses[k].mean(),
                        gain=gains[:, j].mean(),
                        low=ci[0, j],
                        high=ci[1, j],
                        up=up[j],
                    )
                )
    for target in ("gap", "death", "interrupt"):
        correct = (y < 2) if target == "interrupt" else (y == CLASSES.index(target))
        lag = np.where(y == 1, q["death"][rows], q["last"][rows] + 8) - now
        assert (lag[correct] > 0).all()
        cuts = [0.05, 0.10, 0.2] if target == "death" else [0.15, 0.25, 0.4]
        total = len(np.unique(groups[correct]))
        for k in ("state", "sound", "stale", "full"):
            prob = p[k][:, :2].sum(1) if target == "interrupt" else p[k][:, CLASSES.index(target)]
            for cutoff in cuts:
                ids = first(prob >= cutoff, groups, clock)
                if not len(ids):
                    continue
                hits = ids[correct[ids]]
                interval, n, _ = estimates(f.iloc[ids], correct[ids, None].astype(float))
                table.append(
                    dict(
                        section="calls",
                        scope="first_crossing",
                        label=target,
                        n=len(ids),
                        series=n,
                        model=k,
                        threshold=cutoff,
                        positive=len(hits),
                        rate=correct[ids].mean(),
                        mean=prob[ids].mean(),
                        low=interval[0, 0],
                        high=interval[1, 0],
                        eligible=len(np.unique(groups)),
                        possible=total,
                        coverage=len(hits) / total,
                        lead32=(lag[hits] >= 32).sum(),
                        lead64=(lag[hits] >= 64).sum(),
                        median_ticks=np.median(lag[hits]) if len(hits) else None,
                        gaps=(y[ids] == 0).sum(),
                        deaths=(y[ids] == 1).sum(),
                        plants=(y[ids] == 2).sum(),
                        other=(y[ids] == 3).sum(),
                    )
                )
                if k == "full" and target == "interrupt" and cutoff == 0.25:
                    for kind in (0, 1, 2):
                        eligible = ids[(y[ids] == kind) & ((lag[ids] >= 32) | (kind == 2))]
                        if len(eligible):
                            i = eligible[prob[eligible].argmax()]
                            m = rows[i]
                            print(
                                CLASSES[kind],
                                f.iloc[i][["series", "demo", "round"]].to_dict(),
                                q["who"][m],
                                clock[i],
                                ages[i],
                                lag[i],
                                prob[i],
                                p["state"][i, :2].sum(),
                                flush=True,
                            )
    out = pd.DataFrame(table)
    out.to_csv(OUT / "shoalgap.csv", index=False, float_format="%.9f")
    print(
        out.loc[
            (out.scope == "8") & out.model.eq("full"),
            ["label", "base", "n", "positive", "start", "brier", "gain", "low", "high"],
        ]
        .round(5)
        .to_string(index=False)
    )
    print(
        out.loc[
            (out.section == "calls") & out.model.eq("full"),
            ["label", "threshold", "n", "positive", "rate", "mean", "lead32", "lead64"],
        ]
        .round(4)
        .to_string(index=False)
    )


def main():
    frame, q, b = runs(development()[0])
    a = landmarks(frame, q)
    X, y, now = inputs(frame, q, b, a)
    p = fit(frame, q, a, X, y)
    score(frame, q, a, y, now, p)


if __name__ == "__main__":
    main()
