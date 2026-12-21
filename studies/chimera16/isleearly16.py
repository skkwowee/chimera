"""Nested, development-only calibration of a tactical adjustment before a kill.

For each held development group, three inner series refits approximate
the richer site, direct and combat-value models. Only their scalar or
feature-based adjustment transfers to the original held logits. No outer
outcomes enter these fits. Coefficient sweeps and their intervals are
exploratory. Run without arguments for all folds and the paired report,
or run --split NAME for each fold bank before --score.
"""

import argparse

import numpy as np
import pandas as pd
from firstrike16 import I, J
from havenearly16 import path as prior
from history16 import OUT, development, load_forecasts
from inletrole16 import fit
from order16 import weights
from passagegrid16 import read
from scipy.optimize import minimize
from scipy.special import expit, logit
from tidetail16 import intervals
from volleyfirst16 import folds

SPLITS = ("strict", "maps", "teams", "extra")


def path(split):
    return OUT / f"isleearly-{split}-local.npz"


def inputs():
    d, h = development()[:2]
    t = read()
    r = t["r"]
    frame = d.iloc[r].reset_index(drop=True)
    n = len(r)
    with np.load(OUT / "volleygrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        event = f["edge"].reshape(n, 2, 25).sum(2)
    with np.load(OUT / "pressgrid-local.npz") as f:
        site = f["dist"][r, :, :, :, 0]
        c = f["carrier"][r]
        alive = f["live"][r]
    focus = (c[:, None] * site[:, :, 2]).sum(2).argmin(1)
    ii = np.arange(n)
    delta = site[ii, focus, 0] - site[ii, focus, 2]
    length = np.linalg.norm(h[r, -1, :, :3] - h[r, -5, :, :3], axis=2)
    delta = np.clip(delta, -length - 32, length + 32).clip(-350, 350)
    distance = np.where(c.any(1), (site[ii, focus, 2] * c).sum(1), np.inf)
    progress = (delta * c).sum(1)
    ally = (delta[:, :5] * alive[:, :5]).sum(1) / alive[:, :5].sum(1)
    with np.load(OUT / "triggergrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        timing = f["clock"]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        v = f["state"]
        near = v[:, :, 0]
        aim = v[:, :, 2]
        fire = f["cue"][:, :, 0]
        open_line = np.maximum(f["forward"][:, :, 0], f["side"][:, :, :2].max(2))
        ready = 0.2 + 0.8 * v[:, :, 16]
        direct = v[:, :, 9]
        able = aim * ready
        raw = able * (0.25 * near + 0.5 * direct + 0.25 * open_line)
        features = np.stack(
            [
                aim,
                aim * near,
                direct,
                open_line,
                able * direct,
                able * near,
                able * open_line,
                fire * able,
                raw,
                raw * (1 - v[:, :, 19]),
                raw * v[:, :, 20],
                v[:, :, 24],
                v[:, :, 15],
                raw * c[:, J],
                raw * c[:, I],
            ],
            axis=2,
        )
        pooled = features.reshape(n, 2, 25, -1)
        sel = np.concatenate([pooled.max(2), pooled.sum(2)], axis=2)
        strength = sel[:, 0] - sel[:, 1]
    y = t["win"].astype(float)
    close = site[ii, focus, 2]
    step = np.exp(-close / 800) * alive
    capacity = step.reshape(n, 2, 5).sum(2)
    position = np.c_[
        capacity,
        np.where(c.any(1), np.exp(-distance / 1000), 0),
        progress / 320,
        ally / 320,
        capacity[:, 0] - capacity[:, 1],
        np.exp(-t["left"] / 20),
    ]
    return dict(
        frame=frame,
        r=r,
        shot=event,
        y=y,
        base=t["base"],
        timing=timing,
        direction=np.c_[strength, t["base"][:, :16]],
        rich=np.c_[t["end"], strength, position],
        distance=distance,
        progress=progress,
        ally=ally,
    )


def solve(x, y):
    x = np.ascontiguousarray(x, dtype="f")
    target = y.astype(float)
    start = logit(np.mean(target))

    def fun(w):
        z = (x @ w[:-1].astype("f")).astype(float) + w[-1] + start
        grad = expit(z) - target
        obj = np.logaddexp(0, z).sum() - target @ z + 12.5 * (w[:-1] @ w[:-1])
        slope = np.r_[grad.astype("f") @ x + 25 * w[:-1], grad.sum()]
        return obj / len(z), slope / len(z)

    opt = minimize(
        fun, np.zeros(x.shape[1] + 1), method="L-BFGS-B", jac=True, options=dict(gtol=1e-5, maxiter=135, ftol=1e-9)
    )
    assert abs(opt.jac).max() < 0.001, opt.message
    opt.x[-1] += start
    return opt.x


def proxy(z, a, b):
    # No held model outputs enter these fits. The first side has mass
    # 0.5 on admissible opposite-side ties.
    shot = z["shot"]
    event = shot.sum(1)
    y = z["y"]

    def std(name, scale):
        x = z[name]
        mu = x[a].mean(0)
        sd = x[a].std(0).clip(0.05)
        return np.clip((x - mu) / sd, -5, 5) * scale

    def score(x, target, mask):
        w = solve(x[mask], target[mask])
        return x[b] @ w[:-1] + w[-1]

    raw = z["base"]
    base = score(raw, y, a)
    contact = expit(score(std("timing", 0.7), event, a))
    direction = expit(score(std("direction", 0.6), shot[:, 0], a & (event > 0)))
    rich = std("rich", 0.2)
    site = score(np.c_[raw, rich], y, a)
    mark = 3 * shot
    beta = solve(np.c_[raw[a], mark[a]], y[a])
    val = raw[b] @ beta[:-3] + beta[-1]
    both = expit(val + 3 * beta[-3]) * direction + expit(val + 3 * beta[-2]) * (1 - direction)
    pressure = logit((1 - contact) * expit(val) + contact * both)
    return np.c_[site, pressure - base, contact, base]


def calibrate(model, z, idx, rate, reverse=False):
    d = z["distance"][idx]
    close = (d < 1200).astype(float)
    pace = z["progress"][idx] / 350
    team = z["ally"][idx] / 350
    mobile = np.isfinite(d).astype(float)
    sign = -1 if reverse else 1
    proximity = expit((1200 - d) / 300)
    expected = expit((1200 - d + sign * (pace + team) * 175) / 300)
    one = np.ones(len(d))
    activity = np.c_[rate, rate**2, (rate > 0.5)]
    route = np.c_[close, proximity, expected, sign * pace, sign * team * mobile]
    design = dict(
        global_rate=one[:, None],
        fight=np.c_[one, activity],
        distance=np.c_[one, close, proximity],
        progress=np.c_[one, route],
        joint=np.c_[one, route, activity, rate * proximity, rate * sign * pace],
    )
    return design[model]


def estimate(z, a, b, forecast, test):
    site, gap, contact, _ = forecast.T
    truth = z["y"][a]
    mass = weights(z["frame"].iloc[a])
    mass = mass * len(mass)
    out = {}
    near = (z["distance"] < 1200).astype(float)
    for model in ("global_rate", "fight", "distance", "progress", "joint"):
        row = calibrate(model, z, a, contact)
        col = calibrate(model, z, b, test)
        design = gap[:, None] * row
        # Delta coefficient on the log odds. Partial pooling and conservative bounds.
        for suffix, penalty in [("", 16), ("_light", 3)]:

            def optimize(base, penalty=penalty, design=design):
                alpha = np.zeros(design.shape[1])
                for _ in range(12):
                    p = expit(site + base * gap + design @ alpha)
                    h = design.T @ (design * (mass * p * (1 - p))[:, None]) + penalty * np.eye(len(alpha))
                    gradient = design.T @ (mass * (truth - p)) - penalty * alpha
                    step = np.linalg.solve(h, gradient)
                    alpha -= step
                    if abs(step).max() < 1e-8:
                        break
                return alpha

            beta = optimize(0.25)
            out[model + suffix] = (0.25 + col @ beta).clip(0, 1)
            if model == "joint":
                out["wrong" + suffix] = (0.25 + calibrate(model, z, b, test, True) @ beta).clip(0, 1)
                out["away" + suffix] = (0.25 + calibrate(model, z, b, 1 - test) @ beta).clip(0, 1)
                anchor = optimize(0.5 * near[a])
                out["anchored" + suffix] = (0.5 * near[b] + col @ anchor).clip(0, 1)
    return out


def build(split):
    import time

    z = inputs()
    d = development()[0]
    r = z["r"]
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    with np.load(prior(split)) as f:
        np.testing.assert_array_equal(f["r"], r[use])
        p, delta = logit(f["passage"]), logit(f["support"]) - logit(f["direct"])
        actual = f["rate"]
        ref = f["gate_support"]
        np.testing.assert_allclose(z["distance"][use], f["distance"])
    names = z["frame"].series.to_numpy()
    out = {}
    source = []
    seen = np.zeros(len(r), int)
    start = time.perf_counter()
    for step, (a, b) in enumerate(groups):
        assert not np.any(a & b)
        assert not (set(names[a]) & set(names[b]))
        seen[b] += 1
        bank = np.empty((len(r), 4))
        code = np.full(len(r), -1)
        code[a] = pd.factorize(names[a])[0] % 3
        for j in range(3):
            train = a & (code != j)
            test = a & (code == j)
            assert not set(names[train]) & set(names[test])
            if test.any():
                bank[test] = proxy(z, train, test)
        forecast = bank[a]
        assert np.isfinite(forecast).all()
        source.append(forecast)
        ids = b[use]
        co = estimate(z, a, b, forecast, actual[ids])
        for name, v in co.items():
            out.setdefault(name, np.zeros(use.sum()))[ids] = v
        if step % 10 == 0:
            print(split, step, len(groups), time.perf_counter() - start, flush=True)
    np.testing.assert_array_equal(seen, use.astype(int))
    near = (z["distance"][use] < 1200).astype(float)
    prior_gate = 0.5 * near
    np.testing.assert_allclose(expit(p + prior_gate * delta), ref)
    out.update(gate=prior_gate, none=np.zeros(len(p)), activity=0.5 * actual)
    np.savez_compressed(
        path(split),
        r=r[use],
        base=p,
        delta=delta,
        rate=actual,
        distance=z["distance"][use],
        progress=z["progress"][use],
        team=z["ally"][use],
        **{"w_" + k: v for k, v in out.items()},
    )
    np.savez_compressed(OUT / f"isleearly-{split}-inner-local.npz", bank=np.concatenate(source))


def fixed(d, rate, pace, team):
    # Continuous weight for either approaching the site or a likely fight.
    out = {}
    close = expit((1200 - d) / 300)
    projected = expit((1200 - d + 0.5 * (pace + team)) / 300)
    reverse = expit((1200 - d - 0.5 * (pace + team)) / 300)
    either = projected + (1 - projected) * rate
    out.update(
        smooth=0.5 * close,
        approach=0.5 * projected,
        soft=0.5 * either,
        soft_far=0.5 * (reverse + (1 - reverse) * rate),
        stationary=0.5 * (close + (1 - close) * rate),
        joint_only=0.5 * projected * rate,
        top=0.5 * np.maximum(projected, rate),
        equal=0.25 * (projected + rate),
        strong_stationary=0.75 * (close + (1 - close) * rate),
        strong_reverse=0.75 * (reverse + (1 - reverse) * rate),
        strong_activity=0.75 * rate,
        strong_progress=0.75 * projected,
        fixed=0.5 * np.ones(len(d)),
        strong=0.75 * either,
        high=1.0 * either,
    )
    return out


def readiness(z, rate, ix):
    d = z["distance"][ix]
    u = z["progress"][ix]
    v = z["ally"][ix]
    p = expit((1200 - d + (u + v) * 0.5) / 300)
    return np.c_[
        np.ones(len(p)),
        logit(rate.clip(1e-5, 1 - 1e-5)),
        p,
        np.exp(-d / 1200),
        u / 350,
        v / 350 * np.isfinite(d),
        np.isfinite(d),
    ]


def recalibrate(d, split, z, source):
    # Learn a common coefficient for each fixed shape using only cross-fitted
    # proxy log odds within this outer training group.
    r = z["r"]
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    np.testing.assert_array_equal(r[use], source["r"])
    with np.load(OUT / f"isleearly-{split}-inner-local.npz") as f:
        bank = f["bank"]
    union = (read()["delay"] <= 15) | (z["shot"].sum(1) > 0)
    offset = 0
    store = {}
    for a, b in groups:
        rows = bank[offset : offset + a.sum()]
        offset += a.sum()
        site, gap, rate, raw = rows.T
        ids = b[use]
        # Separate task: combine the inner held gun rate with carrier motion
        # to forecast a gun kill within 5 seconds OR plant within 15 seconds.
        old = readiness(z, rate, a)
        new = readiness(z, source["rate"][ids], b)
        for key, cols in {"event": np.arange(7), "event_rate": [0, 1], "event_route": [0, 2, 3, 4, 5, 6]}.items():
            beta = fit(old[:, cols], union[a].astype(float), 12)
            q = expit(new[:, cols] @ beta)
            store.setdefault(key, np.zeros(use.sum()))[ids] = 0.5 * q
        given = fixed(z["distance"][a], rate, z["progress"][a], z["ally"][a])
        given["activity"] = 0.5 * rate
        held = fixed(source["distance"][ids], source["rate"][ids], source["progress"][ids], source["team"][ids])
        held["activity"] = 0.5 * source["rate"][ids]
        base = weights(z["frame"].iloc[a]) * a.sum()
        y = z["y"][a]
        for key in ("fixed", "soft", "stationary", "approach", "activity"):
            train = 2 * given[key]
            test = 2 * held[key]
            u = gap * train
            coef = 0.5
            for _ in range(12):
                p = expit(site + coef * u)
                step = (base @ ((p - y) * u) + 12 * (coef - 0.5)) / (base @ (p * (1 - p) * u**2) + 12)
                coef -= step
                if abs(step) < 1e-8:
                    break
            store.setdefault("tuned_" + key, np.zeros(use.sum()))[ids] = test * np.clip(coef, 0, 1)
    assert offset == len(bank)
    return store


def all_scores(d, z, split):
    with np.load(path(split)) as f:
        archive = dict(f)
    r = archive["r"]
    coefficients = {k[2:]: v for k, v in archive.items() if k.startswith("w_")}
    coefficients.update(fixed(archive["distance"], archive["rate"], archive["progress"], archive["team"]))
    coefficients.update(recalibrate(d, split, z, archive))
    base = archive["base"]
    gap = archive["delta"]
    p = {k: expit(base + w * gap) for k, w in coefficients.items()}
    for value in p.values():
        assert np.isfinite(value).all()
    with np.load(prior(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_allclose(p["gate"], f["gate_support"], atol=1e-10)
        np.testing.assert_allclose(p["none"], f["passage"], atol=1e-10)
    np.savez_compressed(OUT / f"isleearly-{split}-win-local.npz", r=r, **p)
    return r, coefficients, p, archive


def summary(d, z, split):
    r, coeff, p, arc = all_scores(d, z, split)
    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy(float)
    near = arc["distance"] < 1200
    rate = arc["rate"]
    held = np.isfinite(arc["distance"])
    tables = []
    outcomes = {k: (v - y) ** 2 for k, v in p.items()}
    nll = {k: -np.log(np.where(y, v, 1 - v).clip(min=1e-12)) for k, v in p.items()}
    full = [("gate", name) for name in p if name != "gate"]
    full.extend([(key, "joint") for key in ("global_rate", "fight", "progress", "distance", "wrong", "away")])
    full.extend(
        [(key, "soft") for key in ("activity", "smooth", "approach", "stationary", "soft_far", "joint_only", "equal")]
    )
    full.extend(
        [
            (key, "tuned_soft")
            for key in ("tuned_fixed", "tuned_activity", "tuned_approach", "tuned_stationary", "soft", "joint")
        ]
    )
    full.extend([("none", name) for name in ("gate", "soft", "joint", "tuned_soft", "anchored")])
    full.extend([(key, "event") for key in ("event_rate", "event_route", "soft")])
    full.extend(
        [
            (key, "strong")
            for key in ("strong_activity", "strong_progress", "strong_reverse", "strong_stationary", "soft")
        ]
    )
    subset = [
        ("gate", candidate)
        for candidate in ("joint", "anchored", "soft", "tuned_soft", "progress", "fight", "strong", "event")
    ]
    subset.extend(
        [("fight", "joint"), ("progress", "joint"), ("tuned_activity", "tuned_soft"), ("tuned_approach", "tuned_soft")]
    )

    def report(mask, scope, mode, task, loss, checks):
        sub = frame.iloc[mask]
        w = weights(sub) if mode == "round" else np.full(mask.sum(), 1 / mask.sum())
        before = np.column_stack([loss[a][mask] for a, b in checks])
        after = np.column_stack([loss[b][mask] for a, b in checks])
        stats = intervals(sub, w, before - after)
        stats.update(base=w @ before, score=w @ after, gain=w @ (before - after))
        if scope == "all":
            event = intervals(sub.assign(series=sub.event), w, before - after)
            stats.update(event_low=event["series_low"], event_high=event["series_high"])
        for j, (ref, model) in enumerate(checks):
            tables.append(
                dict(
                    split=split,
                    scope=scope,
                    weighting=mode,
                    task=task,
                    ref=ref,
                    model=model,
                    n=len(sub),
                    coefficient=w @ coeff[model][mask],
                    shift=w @ np.abs(p[model][mask] - p[ref][mask]),
                    **{k: v[j] for k, v in stats.items()},
                )
            )

    report(r >= 0, "all", "round", "win", outcomes, full)
    report(r >= 0, "all", "clock", "win", outcomes, full)
    report(r >= 0, "all", "round", "nll", nll, subset)
    for scope, mask in dict(near=near, far=held & ~near, ground=~held, quiet=rate < 0.25, hot=rate >= 0.5).items():
        report(mask, scope, "round", "win", outcomes, subset)
    for name in ("gate", "joint", "fight", "progress", "soft", "anchored", "tuned_soft", "strong", "event"):
        w = weights(frame)
        v = p[name]
        binid = np.minimum((v * 10).astype(int), 9)
        ece = np.abs(np.bincount(binid, weights=w * (v - y))).sum()
        changed = (v > 0.5) != (p["gate"] > 0.5)
        tables.append(
            dict(
                split=split,
                scope="all",
                weighting="round",
                task="calibration",
                model=name,
                n=len(w),
                ece=ece,
                observed=w @ y,
                forecast=w @ v,
                changed=changed.sum(),
                right=((v[changed] > 0.5) == y[changed]).sum(),
            )
        )
    return tables


def score():
    d = development()[0]
    z = inputs()
    df = pd.DataFrame([row for split in SPLITS for row in summary(d, z, split)])
    df.to_csv(OUT / "isleearly.csv", index=False, float_format="%.10f")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--split", choices=SPLITS)
    cli.add_argument("--score", action="store_true")
    args = cli.parse_args()
    if args.split:
        build(args.split)
    else:
        if not args.score:
            for split in SPLITS:
                build(split)
        score()


if __name__ == "__main__":
    main()
