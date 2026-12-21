"""Pricing an imminent gunfight when the remaining players and clock matter.

Replay the both200 forecast at all regular development preplant pauses.
Assess how much of the change comes from (1) weighting, (2) the team
likely to land the first gun kill, (3) the identities within that team.
Only the first gun kill in a five-second window is 'first'. It need
not open the round. All forecasts use data available at the pause.

'weighted' transfers the log-odds difference between two direct logistic
models with identical state, regularization and outer training examples.
One trains on every preplant pause equally, the other weights each by the
reciprocal number of training pauses in its round, normalized to mean one.
'balanced' also equalizes series. 'roster' instead models the conditional
mean of that reciprocal by clock and survivors separately for each winner.
'response' integrates it across predicted first-kill and response scenarios.
No realized length of a held round enters a forecast.

'round' rows use equal series, rounds within series and pauses within round.
'clock' rows give every pause equal weight.
In subgroup rows, mass and contribution retain the all-pause weights.
'lookback' uses realized events exclusively to attribute scores after the
fact. None of those outcomes determines a forecast. Series bootstrap
intervals hold the fits fixed. All schedules are exploratory on overlapping
development folds. Neither shot outcomes nor positions are interventions.
"""

import argparse

import numpy as np
import pandas as pd
from edgejoint16 import combine
from firstrike16 import I, J
from focalprice16 import forecast, parts, readout
from history16 import OUT, development
from isleearly16 import fixed, solve
from isleearly16 import path as checkpoint
from islegrid16 import FILE, SPLITS
from order16 import weights
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from tidetail16 import intervals
from volleygrid16 import RUN, TRADE, read
from volleyjoint16 import encode


def archive(split):
    return OUT / f"jettyearly-{split}-local.npz"


def odds(p):
    return logit(np.clip(p, 1e-8, 1 - 1e-8))


def swap_side(origin, source):
    # Preserve the relative directed probabilities within each killing
    # side of origin. Take the total mass on each side from source.
    p = origin[:, :50].reshape(-1, 2, 25)
    q = source[:, :50].reshape(-1, 2, 25)
    x = p * q.sum(2, keepdims=True) / p.sum(2, keepdims=True).clip(min=1e-40)
    return np.c_[x.reshape(len(p), 50), source[:, 50]]


def replies(split, r, law):
    # Conditional on each hypothetical opening kill, use the existing
    # distribution over possible second victims. An answer on the killer
    # anywhere in the remaining five-second window is called a return.
    with np.load(OUT / f"replymix-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        stop = f["single"]
        both = f["two"]
    totals = []
    branches = []
    for k in range(0, len(r), 512):
        u = slice(k, k + 512)
        x = both[u].astype(float)
        denom = stop[u] + x.sum(2)
        assert not ((law[u, :50] > 0) & (denom == 0)).any()
        cond = x / denom.clip(min=1e-40)[:, :, None]
        p = law[u, :50] / law[u, :50].sum(1, keepdims=True)
        # k only, k followed by team extension, return on k, other side response
        part = law[u, :50]
        more = [(part * (cond * mask).sum(2)).reshape(-1, 2, 25).sum(2) for mask in [RUN, TRADE, ~(RUN | TRADE)]]
        stop_only = part.reshape(-1, 2, 25).sum(2) - sum(more)
        branches.append(np.c_[law[u, 50], stop_only, *more])
        totals.append(np.column_stack([(p * (cond * mask).sum(2)).sum(1) for mask in [TRADE, RUN, ~RUN]]))
    prob = np.vstack(branches)
    np.testing.assert_allclose(prob.sum(1), 1)
    assert prob.min() > -1e-9
    return np.vstack(totals).T, prob


def inputs(split):
    v = readout(split)
    r = v["r"]
    with np.load(FILE) as f:
        use = f[split + "_test"].any(0)
        np.testing.assert_array_equal(r, f["r"][use])
        valid = f["valid"][use]
        tick = f["tick"][use]
    with np.load(OUT / "pressgrid-local.npz") as f:
        live = f["live"][r]
    n = len(r)
    count = live.reshape(n, 2, 5).sum(2)
    np.testing.assert_array_equal(valid, live[:, I] & live[:, J])
    with np.load(checkpoint(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        base = f["base"]
        dist = f["distance"]
        strength = fixed(dist, f["rate"], f["progress"], f["team"])["strong"]
    with np.load(OUT / f"islevalue-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        direct = f["direct"]
        gate = f["gate_support"]
    with np.load(OUT / f"islestretch-{split}-linked-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["tick"], tick)
        early = f["q200"][:, 0].astype(float)
        late = f["q900"][:, 0].astype(float)
        q = early.sum(1)
        assert not (q[~valid] > 0).any()
    old = v["pressure"]
    values = v["values"]
    rate, p0, dir0 = parts(old)
    _, p, direction = parts(q)
    _, p9, d9 = parts(late.sum(1))
    both = combine(rate, p, direction)
    span = combine(rate, p9, direction)
    bridge = combine(rate, p, dir0)
    reduced = swap_side(old, both)
    identity = swap_side(both, old)
    np.testing.assert_allclose(swap_side(reduced, identity), old, atol=1e-9)
    equal = combine(rate, p, np.full_like(direction, 0.5))
    last = combine(rate, p9, d9)
    for law in (both, span, reduced, identity, bridge, equal, last):
        assert np.all(law[:, :50][~valid] == 0)
        np.testing.assert_allclose(law.sum(1), 1)
    (trade, run, counter), prob = replies(split, r, both)
    raw = forecast(both, values)
    prices = {
        key: forecast(law, values)
        for key, law in dict(
            strong=old,
            pair200=bridge,
            side=reduced,
            names=identity,
            who=combine(rate, p0, direction),
            both200=both,
            uniform=equal,
            reversed=combine(rate, p, 1 - direction),
            span=span,
            both900=last,
            rate200=np.c_[q, 1 - q.sum(1)],
            pair900=combine(rate, p9, dir0),
        ).items()
    }
    prices.update(once=forecast(both, v["once"]))
    side = both[:, :50].reshape(n, 2, 25).sum(2)
    shares = side / rate[:, None]
    payoff = (both[:, :50] * values[:, :50]).reshape(n, 2, 25).sum(2) / side.clip(min=1e-40)
    volatility = np.sqrt(((values - raw[:, None]) ** 2 * both).sum(1))
    tilt = 2 * shares[:, 0] - 1
    confidence = (p * abs(direction * 2 - 1)).sum(1)
    hazard = q.sum(1)
    fast = early[:, 0].sum(1) / hazard.clip(min=1e-40)
    elimination = (shares * (count[:, ::-1] == 1)).sum(1)
    spare = count.min(1)
    balance = (count[:, 0] - count[:, 1]).astype(float)
    expected = balance + rate * tilt
    return dict(
        r=r,
        branch=prob,
        gate=gate,
        base=base,
        rate=rate,
        strength=strength,
        distance=dist,
        direct=direct,
        vol=volatility,
        fast=fast,
        run=run,
        counter=counter,
        trade=trade,
        spare=spare,
        alive=count.sum(1),
        tilt=tilt,
        old_tilt=2 * old[:, :25].sum(1) / rate - 1,
        expected=expected,
        balance=balance,
        confidence=confidence,
        eliminate=elimination,
        top=p.max(1),
        payoff=payoff,
        none=values[:, 50],
        shift=prices["both200"] - prices["strong"],
        move=abs(hazard - rate),
        **{"price_" + k: v for k, v in prices.items()},
    )


def integrate(mass, initial, reference, mean_t, mean_ct):
    # Recenter the branch-wise log odds so their average is exactly
    # the supplied unweighted reference before tilting. Only relative
    # leverage by casualty scenario changes the implied round weights.
    sh = np.zeros(len(reference))
    for _ in range(16):
        p = expit(initial + sh[:, None])
        error = (mass * p).sum(1) - reference
        if abs(error).max() < 1e-10:
            break
        sh -= (error / (mass * p * (1 - p)).sum(1).clip(min=1e-10)).clip(-2, 2)
    np.testing.assert_allclose((mass * p).sum(1), reference, atol=1e-7)
    return np.log((mass * p * mean_t).sum(1) / (mass * (1 - p) * mean_ct).sum(1)) - odds(reference)


def future(banks, x, y, a, b, z, ids, v, observed, balanced):
    # Nine disjoint first / response states. All realized states are
    # from training only. Ties share weight over legal orders.
    marks = np.eye(9)[:, 1:]
    state = observed[a] @ marks
    payoff = solve(np.c_[x[a], state * 3], y[a])
    value = 3 * marks @ payoff[x.shape[1] : -1]
    base = z["base"][ids]
    strength = z["strength"][ids]
    reference = expit(base + strength * (odds(z["price_both200"][ids]) - odds(z["direct"][ids])))
    controls = banks["roster"]
    old = np.c_[np.ones(a.sum()), controls[a]]
    new = np.c_[np.ones(b.sum()), controls[b]]

    # Mark anticipated relative strength after the encounter, single
    # casualty or teammate return. Current rosters and time also enter.
    def surface(raw, m):
        net = m @ np.array([1, -1, 2, -2, 0, 0, 0, 0])
        losses = m @ np.array([1, 1, 2, 2, 2, 2, 2, 2])
        late = raw[:, 1]
        return np.c_[raw, m, net * (1 - late), losses * (1 - late)]

    design = surface(old, state)
    mask = y[a] > 0
    co = np.stack([poisson(design[u], v[u], 12) for u in [mask, ~mask]], 1)
    frac = np.stack([np.exp(surface(new, np.broadcast_to(m, (len(new), 8))) @ co) for m in marks], 1)
    share = z["branch"][ids]
    initial = np.broadcast_to(value, (len(share), 9))
    out = {}
    for name, states in [
        ("response", initial),
        ("flat", np.zeros_like(initial)),
        ("swap", initial[:, [0, 2, 1, 4, 3, 6, 5, 8, 7]]),
    ]:
        out[name] = integrate(share, states, reference, frac[:, :, 0], frac[:, :, 1])
    # Direct refit under the training length weights as a control.
    model = LogisticRegression(C=0.04, solver="newton-cholesky", max_iter=60, tol=2e-6)
    model.fit(x[a], y[a])
    np.testing.assert_allclose(model.predict_proba(x[b])[:, 1], z["direct"][ids], atol=1e-7)
    model.fit(x[a], y[a], sample_weight=balanced)
    assert max(model.n_iter_) < 60
    out["balanced"] = model.decision_function(x[b]) - odds(z["direct"][ids])
    model.fit(x[a], y[a], sample_weight=v)
    assert max(model.n_iter_) < 60
    out["weighted"] = model.decision_function(x[b]) - odds(z["direct"][ids])
    return out


def drivers(d):
    with np.load(OUT / "passagegrid-local.npz") as f:
        r = f["r"]
        y = f["win"].astype(float)
        seconds = 115 - f["left"]
    np.testing.assert_allclose(seconds, d.seconds.to_numpy()[r])
    with np.load(OUT / "pressgrid-local.npz") as f:
        live = f["live"][r]
        c = f["carrier"][r]
        route = f["dist"][r, :, -1, :, 0]
    n = len(r)
    count = live.reshape(n, 2, 5).sum(2)
    spare = count.min(1)
    ar = (10 - count.sum(1)) / 8
    edge = (count[:, 0] - count[:, 1]) / 4
    u = seconds / 115
    left = 1 - u
    clock = np.stack([u, u**2, np.exp(-5 * u), np.exp(-5 * left)], 1)
    few = np.c_[ar, abs(edge), edge, (spare == 1), (spare <= 2), count <= 1, ar * left, edge * left]
    cdist = np.where(c.any(1), (route * c[:, None]).sum(2).min(1), np.inf)
    prox = expit((1200 - cdist) / 300)
    site = np.c_[np.isfinite(cdist), prox, prox * left, np.exp(-cdist / 500)]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        s = f["state"]
        ready = s[:, :, 16] * s[:, :, 2]
        aim = ready * (s[:, :, 0] + s[:, :, 9])
        opening = ready * np.maximum(f["forward"][:, :, 0], f["side"][:, :, :2].max(2))
        pressure = (aim + opening).reshape(n, 2, 25)
        active = pressure.max(2)
        contacts = np.c_[active, active.max(1), np.log1p(pressure.sum(2)), (active[:, 0] - active[:, 1]) * left]
    return (
        r,
        y,
        dict(
            time=clock,
            roster=np.c_[clock, few],
            site=np.c_[clock, few, site],
            fight=np.c_[clock, few, contacts],
            all=np.c_[clock, few, site, contacts],
        ),
    )


def poisson(x, y, ridge):
    # Quasi-Poisson for a positive conditional mean. The response is a
    # reciprocal pause count, scaled to about one. Free intercept.
    k = x.shape[1]
    p = np.zeros(k)
    p[0] = np.log(y.mean())
    penalty = np.eye(k) * ridge
    penalty[0, 0] = 0.0
    for _ in range(24):
        mu = np.exp(x @ p)
        score = x.T @ (mu - y) + penalty @ p
        h = x.T @ (x * mu[:, None]) + penalty
        step = np.linalg.solve(h, score)
        p -= step
        if max(abs(step)) < 1e-7:
            break
    assert np.isfinite(p).all() and max(abs(step)) < 1e-5
    return p


def estimate_tilt(d, z, split):
    # The round-balanced metric weights each clock by 1/N within its
    # round. A training-clock forecast therefore needs the conditional
    # mean of that weight by outcome. Learn both surfaces from training
    # rounds only. Never multiply test odds by a realized test duration.
    r, y, banks = drivers(d)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"])
        train, test = f[split + "_train"], f[split + "_test"]
    use = test.any(0)
    np.testing.assert_array_equal(r[use], z["r"])
    frame = d.iloc[r]
    series = frame.series.to_numpy()
    with np.load(OUT / f"isleearly-{split}-inner-local.npz") as f:
        inner = f["bank"]
    with np.load(OUT / "passagegrid-local.npz") as f:
        xbase = f["base"]
    g = read()
    np.testing.assert_array_equal(r, g["r"])
    full = encode(g)[0]
    observed = np.c_[full[:, :3], full[:, 3:5] + full[:, 5:7], full[:, 7:]]
    offset = 0
    out = {}
    for a, b in zip(train, test, strict=True):
        assert not (set(series[a]) & set(series[b]))
        # Calculate targets locally, not with full-frame group sizes.
        old = frame.iloc[a]
        size = old.groupby(["series", "demo", "round"]).series.transform("size").to_numpy()
        v = 1.0 / size
        v /= v.mean()
        target = y[a] > 0
        ids = b[use]

        def save(name, adj, ids=ids):
            out.setdefault(name, np.zeros(use.sum()))[ids] = adj

        save("constant", np.log(v[target].mean() / v[~target].mean()))
        for key, tau in future(banks, xbase, y, a, b, z, ids, v, observed, weights(old) * len(old)).items():
            save(key, tau)
        rows = inner[offset : offset + a.sum()]
        offset += a.sum()
        for key in [*banks, "rate", "value"]:
            x = banks.get(key, banks["all"])
            left, right = x[a], x[b]
            if key in ("rate", "value"):
                hazard = rows[:, 2]
                price = expit(rows[:, 3])
                prior = z["direct"][ids]
                rate = z["rate"][ids]
                left = np.c_[left, hazard, hazard**2, hazard * left[:, 0]]
                right = np.c_[right, rate, rate**2, rate * right[:, 0]]
                if key == "value":
                    left = np.c_[left, price, price * (1 - price)]
                    right = np.c_[right, prior, prior * (1 - prior)]
            left = np.c_[np.ones(a.sum()), left]
            right = np.c_[np.ones(b.sum()), right]
            coefs = poisson(left[target], v[target], 12) - poisson(left[~target], v[~target], 12)
            save(key, (right @ coefs).clip(-1, 1))
    assert offset == len(inner)
    return {"offset_" + k: v for k, v in out.items()}


def build(split):
    from time import perf_counter

    start = perf_counter()
    z = inputs(split)
    z.update(estimate_tilt(development()[0], z, split))
    np.savez_compressed(archive(split), **z)
    print(split, perf_counter() - start, flush=True)


def forecasts(z, frame):
    base = z["base"]
    direct = odds(z["direct"])
    h = z["strength"]
    tilt = z["tilt"]
    correction = odds(z["price_both200"]) - direct
    reference = base + h * correction
    share = z["trade"]
    uncertainty = z["confidence"]
    early = frame.seconds.to_numpy() / 115
    used = (10 - z["alive"]) / 8
    prices = {k.removeprefix("price_"): v for k, v in z.items() if k.startswith("price_")}
    adj = {k.removeprefix("offset_"): v for k, v in z.items() if k.startswith("offset_")}
    raw = {k: base + h * (odds(v) - direct) for k, v in prices.items()}
    raw.update(gate=odds(z["gate"]), state=direct, passage=base)
    # Sensitivity to offsets, with no weighting at inference using an
    # observed duration. Each training fold supplies its own coefficients.
    raw.update({k: reference + v for k, v in adj.items()})
    raw.update({k + "_half": reference + 0.5 * adj[k] for k in ("roster", "weighted", "balanced")})
    raw["invert"] = reference - adj["roster"]
    raw["mix"] = reference + 0.5 * (adj["roster"] + adj["weighted"])
    for target in ("weighted", "balanced", "roster"):
        for k in ("gate", "strong", "passage", "state", "side", "once", "uniform", "names"):
            raw[target + "_" + k] = raw[k] + adj[target]
    # Exploratory trust schedules after observing where the first
    # adjustment helped. Positive tilt favors a T first kill.
    schedules = dict(
        shortage=h + used - 0.3,
        elapsed=h + 0.5 * early - 0.2,
        traded=h + share - 0.1,
        decisive=h + z["vol"] - 0.05,
        confident=h * (0.75 + 0.75 * uncertainty),
        doubt=h * (1.3 - 0.8 * uncertainty),
        direction=h + 0.5 * tilt + 0.05,
        mirror=h - 0.5 * tilt + 0.05,
        smaller=h - 0.05,
        late=h * (0.35 + early),
    )
    for key, trust in schedules.items():
        raw[key] = base + trust.clip(0, 1) * correction
        raw["weighted_" + key] = raw[key] + adj["weighted"]
    # Is directional trust simply shifting the prior in favor of T?
    direction = (h + 0.5 * tilt + 0.05).clip(0, 1)
    raw["weighted_direction_old"] = base + (h + 0.5 * z["old_tilt"] + 0.05).clip(0, 1) * correction + adj["weighted"]
    raw["weighted_direction_side"] = base + direction * (odds(prices["side"]) - direct) + adj["weighted"]
    raw["weighted_direction_old_law"] = base + direction * (odds(prices["strong"]) - direct) + adj["weighted"]
    raw["weighted_intercept"] = raw["weighted"] + 0.05
    raw["weighted_rate_bias"] = raw["weighted"] + 0.1 * z["rate"]
    out = {k: expit(v) for k, v in raw.items()}
    assert all(np.isfinite(p).all() for p in out.values())
    return out


def score_split(d, split, ref):
    with np.load(archive(split)) as f:
        z = dict(f)
    r = z["r"]
    frame = d.iloc[r].reset_index(drop=True)
    win = frame.win.to_numpy()
    w = weights(frame)
    p = forecasts(z, frame)
    np.savez_compressed(OUT / f"jettyearly-{split}-win-local.npz", r=r, **p)
    loss = {k: (win - q) ** 2 for k, q in p.items()}
    for name in ("both200", "strong", "pair200", "both900"):
        wanted = ref.loc[
            (ref.split == split) & (ref.task == "win") & (ref.ref == "gate") & (ref.model == name), "score"
        ]
        np.testing.assert_allclose(w @ loss[name], wanted.item(), rtol=0, atol=1e-9)
    nll = {k: -np.log(np.where(win, q, 1 - q).clip(1e-12)) for k, q in p.items()}
    checks = [("both200", k) for k in p if k != "both200"]
    checks.extend([("strong", k) for k in ("both200", "side", "names", "pair200", "who")])
    checks.extend(
        [("side", "both200"), ("names", "both200"), ("pair200", "both200"), ("who", "both200"), ("gate", "both200")]
    )
    checks.extend(
        [
            (a, b)
            for b in ("roster", "weighted", "balanced")
            for a in (
                "constant",
                "time",
                "response",
                b + "_state",
                b + "_passage",
                b + "_gate",
                b + "_strong",
                b + "_side",
                b + "_names",
                b + "_once",
                b + "_uniform",
            )
        ]
    )
    checks.extend([("roster", k) for k in ("weighted", "balanced", "all", "site", "fight", "rate", "value")])
    checks.extend([("weighted", k) for k in p if k.startswith("weighted_")])
    checks.extend(
        [
            ("response", "flat"),
            ("response", "swap"),
            ("weighted", "balanced"),
            ("weighted", "mix"),
            ("state", "weighted_state"),
            ("state", "balanced_state"),
            ("passage", "weighted_passage"),
            ("weighted_mirror", "weighted_direction"),
            ("weighted_intercept", "weighted_direction"),
            ("weighted_rate_bias", "weighted_direction"),
        ]
    )
    checks.extend(
        [
            (k, "weighted_direction")
            for k in (
                "weighted_direction_old",
                "weighted_direction_side",
                "weighted_direction_old_law",
                "weighted_state",
                "weighted_passage",
                "weighted_strong",
            )
        ]
    )
    checks = list(dict.fromkeys(checks))
    small = [
        ("gate", "strong"),
        ("gate", "both200"),
        ("strong", "both200"),
        ("strong", "side"),
        ("side", "both200"),
        ("both200", "constant"),
        ("both200", "roster"),
        ("both200", "response"),
        ("both200", "weighted"),
        ("both200", "balanced"),
        ("both200", "weighted_direction"),
        ("weighted", "weighted_direction"),
        ("weighted_passage", "weighted"),
        ("weighted_state", "weighted"),
        ("weighted_strong", "weighted"),
        ("weighted_direction_side", "weighted_direction"),
    ]
    records = []

    def emit(scope, mask, kind, table, comp, unit="round"):
        ids = np.flatnonzero(mask)
        if len(ids) < 20:
            return
        sub = frame.iloc[ids]
        mass = w[mask].sum()
        wt = weights(sub) if unit == "round" else np.full(len(ids), 1 / len(ids))
        left = np.column_stack([table[a][mask] for a, b in comp])
        right = np.column_stack([table[b][mask] for a, b in comp])
        gain = left - right
        stats = intervals(sub, wt, gain)
        if scope == "all":
            event = intervals(sub.assign(series=sub.event), wt, gain)
            stats.update(event_low=event["series_low"], event_high=event["series_high"])
        stats.update(
            base=wt @ left,
            score=wt @ right,
            gain=wt @ gain,
            contribution=w[mask] @ gain if unit == "round" else gain.sum(0) / len(r),
        )
        for j, (a, b) in enumerate(comp):
            records.append(
                dict(
                    split=split,
                    scope=scope,
                    weighting=unit,
                    task=kind,
                    ref=a,
                    model=b,
                    n=len(ids),
                    mass=mass,
                    average=wt @ p[b][mask],
                    observed=wt @ win[mask],
                    **{k: v[j] for k, v in stats.items()},
                )
            )

    emit("all", r >= 0, "win", loss, checks)
    emit("all", r >= 0, "win", loss, small, "clock")
    emit("all", r >= 0, "nll", nll, small)
    if split == "strict":
        phase = 115 - frame.seconds.to_numpy()
        masks = dict(
            full=z["alive"] == 10,
            depleted=(z["alive"] < 10) & (z["alive"] >= 7),
            few=z["alive"] < 7,
            late=phase <= 45,
            early=phase > 45,
            close=z["distance"] < 1200,
            unheld=~np.isfinite(z["distance"]),
            likely=z["rate"] >= 0.5,
            unlikely=z["rate"] < 0.5,
            volatile=z["vol"] >= 0.09,
            stable=z["vol"] < 0.09,
            return_high=z["trade"] >= 0.1,
            return_low=z["trade"] < 0.1,
            first_T=z["tilt"] > 0,
            first_CT=z["tilt"] <= 0,
            flat=z["confidence"] < 0.25,
            sharp=z["confidence"] >= 0.45,
        )
        for name, mask in masks.items():
            emit(name, mask, "win", loss, small)
        # Descriptive only: never used by forecasts.
        with np.load(FILE) as f:
            np.testing.assert_array_equal(r, f["r"])
            pos = f["pos"][:, 0]
            reply = f["reply"]
        for name, mask in dict(
            no_unique=pos == 50,
            single=(pos < 50) & (reply == 0),
            sweep=reply == 1,
            trade_2s=reply == 2,
            other=reply == 3,
        ).items():
            emit(name, mask, "lookback", loss, small)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--split", choices=SPLITS)
    args = parser.parse_args()
    if args.split:
        build(args.split)
        return
    if not args.score:
        for split in SPLITS:
            build(split)
    ref = pd.read_csv(OUT / "islemix.csv")
    d = development()[0]
    df = pd.DataFrame([v for s in SPLITS for v in score_split(d, s, ref)])
    df.to_csv(OUT / "jettyearly.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
