"""Does a listener's observed turn reveal the next personal fight?

Development only. Preplant, one record per live listener and forecast
window with a still-live enemy discharging a gun 32..95 ticks ago.
Use each source's earliest shot in this interval. Pick the nearest
in 3D at its last strictly preceding 8 Hz frame, up to 1500 units.
Freeze both positions at that frame to measure yaw change to four
samples later. The full half-second interval ends 1..8 ticks before
the nominal half-second mark after discharge. We can observe poses,
not actual hearing, attention or intent. Conditioning on survival to
cutoff allows prediction, not causal inference.

Forecast first unique personal opposing firearm-damage edge by +3s,
outgoing vs incoming. No edge, ties and early ends without an edge
stay in the denominator. Distinguish involvement of the chosen shooter
from fights with other enemies. No test series, event, team or map
is used to fit its predictions. Bootstrap whole series, fixed forecasts.

Control includes current HP, gear, recent possible sight and fight activity,
motion, initial alignment, translation and unsigned yaw change. Turn adds
signed yaw change to control. State adds current mutual facing to control;
actual adds signed yaw change to state. Prior substitutes pre-shot turn.
Wrong and rotated substitute a cyclic live enemy (same if sole survivor)
for turn and current pair orientation respectively. Lateral = 60..120
degrees at the last pre-shot pose. Slow = <30u in the previous half second.
Face threshold is .95 cosine. Unengaged excludes listener gunfire, HP loss
and possible sight of the chosen source over the last three half-second
bins; sight sampled at four instants. Unseen excludes sampled sight in both
directions over that period. Neither proxy establishes actual perception.

Paths and direction gains are multiclass Brier reductions; signed is
squared error reduction on outgoing minus incoming. Observed rows instead
compare outcomes minus mean predictions. Exploratory pointwise intervals.
"""

import numpy as np
import pandas as pd
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development
from rotateroute16 import bootstrap


def norm(x):
    return np.linalg.norm(x, axis=-1)


def cosine(x, y):
    return (x * y).sum(-1) / (norm(x) * norm(y)).clip(min=1e-6)


def facing(x):
    rad = np.deg2rad(x[..., 3])
    return np.stack([np.cos(rad), np.sin(rad)], -1)


def bearing(x, z):
    return cosine(facing(x), z[..., :2] - x[..., :2])


def discharges(d):
    """As-of ages and history as of each source's first eligible shot."""
    start = np.empty(len(d), int)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz")["rounds"]
        start[ix] = bounds[d["round"].to_numpy(int)[ix] - 1, 0]
    now = start + 64 * d.seconds.to_numpy(int)
    raw = np.load(OUT / "popfire-local.npz")["events"]
    raw = raw[(raw[:, 2] >= 0) & (raw[:, 4] == 1) & (raw[:, 5] == 2)]
    age = np.full((len(d), 10), -1)
    fresh = np.zeros_like(age, bool)
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        u, v = np.searchsorted(raw[:, 0], [ix.min(), ix.min() + 1])
        tick, slot = raw[u:v, 1:3].T
        lag = now[ix, None] - tick
        z, k = np.where((lag >= 32) & (lag < 96))
        np.maximum.at(age, (ix[z], slot[k]), lag[z, k])
        prior = lag - age[ix[:, None], slot]
        fresh[ix] = age[ix] >= 0
        z, k = np.where((prior > 0) & (prior <= 64))
        fresh[ix[z], slot[k]] = False
    counts = np.load(OUT / "fireclock-local.npz")["counts"]
    np.testing.assert_array_equal(age >= 0, counts[:, 1:3].sum(1) > 0)
    return age, fresh, counts


def select(d, h):
    age, fresh, counts = discharges(d)
    live = h[:, -1, :, 5] > 0
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    r, j, k = np.where(
        live[:, :, None]
        & live[:, None, :]
        & (age[:, None, :] >= 0)
        & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
        & ~h[:, -1, :, 13].any(1)[:, None, None]
    )
    pre = 15 - age[r, k] // 8
    assert (pre >= 4).all()
    dist = norm(pose[r, pre, j, :3] - pose[r, pre, k, :3])
    grid = np.full((len(d), 10, 10), np.inf)
    grid[r, j, k] = dist
    r, j = np.where(grid.min(2) <= 1500)
    k = grid[r, j].argmin(1)
    lag = age[r, k]
    pre = 15 - lag // 8
    assert ((16 - pre) * 8 > lag).all()
    assert (((16 - pre) * 8 - lag) <= 8).all()
    wrong = rotate(live)[r, k]
    return r, j, k, lag, fresh[r, k], counts, pose, pre, wrong


def labels(r, j, k):
    damage = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    lag = np.stack([damage[r, j, :, 0], damage[r, :, j, 0]], 1)
    lag = np.where((lag > 0) & (lag <= 192), lag, 193)
    first = lag.min((1, 2))
    edge = (lag == first[:, None, None]) & (first[:, None, None] <= 192)
    tie = edge.sum((1, 2)) > 1
    edge[tie] = False
    same = edge[np.arange(len(r)), :, k]
    y = edge.any(2)
    return y, same, tie


def design(d, h):
    r, j, k, age, fresh, shots, pose, pre, wrong = select(d, h)
    y, same, tie = labels(r, j, k)
    q = np.arange(len(r))
    x = h[r, -1, j]
    z = h[r, -1, k]
    before = pose[r, pre, j]
    other = pose[r, pre, k]
    past = pose[r, pre - 4, j]
    follow = pose[r, pre + 4, j]
    opp = pose[r, pre + 4, k]
    sight = np.load(OUT / "pastview-local.npz")
    possible = sight["possible"]
    recent = possible[r, -4:, j, k].any(1)
    exposed = possible[r, -4:, k, j].any(1)
    now = possible[r, -1, j, k]
    incoming = possible[r, -1, k, j]
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")
    live = h[r, -1, :, 5] > 0
    rival = live & (j[:, None] // 5 != np.arange(10) // 5)
    rival[q, k] = False
    alt = h[r, -1]
    nearest = np.where(rival, norm(x[:, None, :3] - alt[:, :, :3]), np.inf).min(1)
    nearest_ally = np.where(
        live & (j[:, None] // 5 == np.arange(10) // 5) & (j[:, None] != np.arange(10)),
        norm(x[:, None, :3] - alt[:, :, :3]),
        np.inf,
    ).min(1)

    # Shared recent fight and weapon status. No later samples.
    def player(slot):
        item, clip, reload = ready[r, -1, slot].T
        codes = h[r, -1, slot]
        return np.c_[
            codes[:, 5] / 100,
            codes[:, 7] / 5000,
            item >= 4,
            item == 4,
            (clip <= 0) | (reload == 1),
            shots[r, -1, slot] > 0,
            shots[r, 1:3, slot].sum(1).clip(max=8) / 8,
            h[r, -4, slot, 5] > codes[:, 5],
            sight["flash"][r, -1, slot] > 0,
            norm(codes[:, :3] - h[r, -2, slot, :3]) / 125,
        ]

    dist = norm(x[:, :3] - z[:, :3])
    near = np.exp(-dist / 750)
    activity = np.c_[
        j >= 5,
        d.seconds.to_numpy()[r] / 100,
        live[:, :5].sum(1) / 5,
        live[:, 5:].sum(1) / 5,
        age / 64,
        fresh,
        player(j),
        player(k),
        dist / 1500,
        near,
        abs(x[:, 2] - z[:, 2]) / 200,
        np.exp(-nearest / 750),
        np.exp(-nearest_ally / 750),
        recent,
        exposed,
        now,
        incoming,
        sight["smoke"][r, -1, j, k],
        (possible[r, -1, j] & rival).any(1),
        (possible[r, -1, :, j] & rival).any(1),
    ]

    def yaw(ref, start, end):
        v = ref[:, :2] - before[:, :2]
        return cosine(facing(end), v) - cosine(facing(start), v)

    init = bearing(before, other)
    lateral = abs(init) <= 0.5
    face = bearing(x, z)
    oppface = bearing(z, x)
    delta = yaw(other, before, follow)
    earlier = yaw(other, past, before)
    fake = yaw(pose[r, pre, wrong], before, follow)
    # Translation at fixed initial listener yaw, including enemy motion.
    translate = cosine(facing(before), opp[:, :2] - follow[:, :2]) - init
    size = norm(facing(before) - facing(follow))
    stride = norm(follow[:, :3] - before[:, :3]) / 125
    approach = norm(before[:, :3] - other[:, :3])
    since = norm(follow[:, :3] - opp[:, :3])
    control = np.c_[
        activity,
        approach / 1500,
        init,
        init > 0.95,
        lateral,
        bearing(other, before),
        (approach - since) / 250,
        stride,
        norm(before[:, :3] - past[:, :3]) / 125,
        size,
        translate,
    ]

    def pair(a, b):
        return np.c_[a, a > 0.95, a > 0.995, b, b > 0.95, b > 0.995, a * near, b * near, a * b]

    poseblock = pair(face, oppface)
    alt = h[r, -1, wrong]
    different = pair(bearing(x, alt), bearing(alt, x))
    state = np.c_[control, poseblock]

    def add(base, v):
        return np.c_[base, v, v * lateral, v * near, abs(v), v * (j >= 5)]

    forms = dict(
        control=control,
        turn=add(control, delta),
        state=state,
        observer=np.c_[control, poseblock[:, [0, 1, 2, 6]]],
        shooter=np.c_[control, poseblock[:, [3, 4, 5, 7]]],
        rotated=np.c_[control, different],
        actual=add(state, delta),
        prior=add(state, earlier),
        wrong=add(state, fake),
    )
    quiet = ~recent & (shots[r, -3:, j].sum(1) == 0) & (h[r, -4, j, 5] == x[:, 5])
    off = norm(before[:, :3] - past[:, :3]) < 30
    meta = dict(
        r=r,
        j=j,
        k=k,
        delta=delta,
        earlier=earlier,
        lateral=lateral,
        quiet=quiet,
        slow=off,
        fresh=fresh,
        multi=k != wrong,
        sight=recent | exposed,
        approach=approach <= 750,
        face=face > 0.95,
        attentive=oppface > 0.95,
        initial=init > 0.95,
    )
    return forms, meta, y, same, tie


def target(y, same):
    labels = np.c_[~y.any(1), same, y & ~same]
    assert (labels.sum(1) == 1).all()
    return labels.astype(float)


def fit(d, r, forms, labels):
    from sklearn.linear_model import LogisticRegression

    pred = {k: np.zeros_like(labels) for k in forms}
    visited = np.zeros(len(r), int)
    groups = list(partners(d, r, 0, "both", True))
    for key, X in forms.items():
        X = np.ascontiguousarray(X, dtype=float)
        assert np.isfinite(X).all()
        for a, b in groups:
            if key == "control":
                visited[b] += 1
            model = LogisticRegression(C=0.08, tol=1e-5, max_iter=150, solver="newton-cholesky")
            model.fit(X[a], labels[a].argmax(1))
            assert model.n_iter_.max() < 150
            pred[key][b] = model.predict_proba(X[b])
        print(key, ((pred[key] - labels) ** 2).sum(1).mean(), flush=True)
    assert (visited == 1).all()
    return pred


def outcomes(z):
    a, b, c, e = z[:, 1:].T
    direction = np.c_[z[:, 0], a + c, b + e]
    return dict(
        paths=z,
        direction=direction,
        signed=(a + c - b - e)[:, None],
        source=(a + b)[:, None],
        other=(c + e)[:, None],
        any=(a + b + c + e)[:, None],
    )


def evaluate(d, m, y, same, tie, pred):
    r = m["r"]
    truth = target(y, same)
    observed = outcomes(truth)
    estimates = {key: outcomes(v) for key, v in pred.items()}
    loss = {
        key: {name: ((values - observed[name]) ** 2).sum(1) for name, values in v.items()}
        for key, v in estimates.items()
    }
    rows = []
    signal = m["delta"]
    lateral = m["lateral"]
    test = dict(
        all=np.ones(len(r), bool),
        T=m["j"] < 5,
        CT=m["j"] >= 5,
        fresh=m["fresh"],
        unengaged=m["quiet"],
        unseen=~m["sight"],
        multiple=m["multi"],
        near=m["approach"],
        lateral=lateral,
        mutual=m["face"] & m["attentive"],
        shooter_only=~m["face"] & m["attentive"],
        observer_only=m["face"] & ~m["attentive"],
        neither=~m["face"] & ~m["attentive"],
        slow_lateral=lateral & m["slow"],
        fresh_lateral=lateral & m["fresh"],
        lateral_T=lateral & (m["j"] < 5),
        lateral_CT=lateral & (m["j"] >= 5),
    )
    for scope, mask in test.items():
        if mask.sum() < 40:
            continue
        stats = bootstrap(d, r[mask])
        info = dict(
            scope=scope,
            n=mask.sum(),
            outgoing=y[mask, 0].mean(),
            incoming=y[mask, 1].mean(),
            source_out=same[mask, 0].mean(),
            source_in=same[mask, 1].mean(),
            tie=tie[mask].sum(),
        )
        for model, base in (
            ("turn", "control"),
            ("state", "control"),
            ("state", "rotated"),
            ("state", "observer"),
            ("state", "shooter"),
            ("actual", "state"),
            ("actual", "wrong"),
            ("actual", "prior"),
        ):
            for metric in observed if scope in ("all", "lateral", "unengaged") else ("paths", "direction"):
                a = loss[model][metric][mask]
                b = loss[base][metric][mask]
                rows.append(
                    dict(
                        **info,
                        metric=metric,
                        model=model,
                        baseline=base,
                        score=a.mean(),
                        reference=b.mean(),
                        **stats(b - a),
                    )
                )
    for scope, mask in test.items():
        if scope not in ("all", "lateral", "lateral_T", "lateral_CT", "fresh_lateral", "slow_lateral", "unengaged"):
            continue
        for title, turn in (("toward", signal >= 0.15), ("away", signal <= -0.15), ("flat", abs(signal) < 0.15)):
            z = mask & turn
            if z.sum() < 20:
                continue
            stats = bootstrap(d, r[z])
            for metric in ("signed", "source", "other"):
                a = observed[metric][z, 0]
                for key in ("control", "state"):
                    b = estimates[key][metric][z, 0]
                    rows.append(
                        dict(
                            scope=scope + "_" + title,
                            n=z.sum(),
                            metric=metric,
                            model="observed",
                            baseline=key,
                            score=a.mean(),
                            reference=b.mean(),
                            outgoing=y[z, 0].mean(),
                            incoming=y[z, 1].mean(),
                            source_out=same[z, 0].mean(),
                            source_in=same[z, 1].mean(),
                            face=m["face"][z].mean(),
                            sight=m["sight"][z].mean(),
                            pretrend=m["earlier"][z].mean(),
                            tie=tie[z].sum(),
                            **stats(a - b),
                        )
                    )
    # Conditional diagnostics of the very same predictions. Neither contact
    # nor counterpart is known prospectively, and neither defines a fit.
    for scope, mask, out, inc in (
        ("conditional_source", same.any(1), [1], [2]),
        ("conditional_other", (y & ~same).any(1), [3], [4]),
        ("conditional_any", y.any(1), [1, 3], [2, 4]),
    ):
        stats = bootstrap(d, r[mask])
        conditional = {}
        for key, v in pred.items():
            p = v[mask][:, out].sum(1) / v[mask][:, out + inc].sum(1)
            conditional[key] = (p - y[mask, 0]) ** 2
        for model, base in (
            ("turn", "control"),
            ("state", "control"),
            ("state", "rotated"),
            ("actual", "state"),
            ("actual", "wrong"),
            ("actual", "prior"),
        ):
            a, b = conditional[model], conditional[base]
            rows.append(
                dict(
                    scope=scope,
                    n=mask.sum(),
                    outgoing=y[mask, 0].mean(),
                    metric="given_hit",
                    model=model,
                    baseline=base,
                    score=a.mean(),
                    reference=b.mean(),
                    **stats(b - a),
                )
            )
    return rows


def main():
    d, h, _, _ = development()
    forms, m, y, same, tie = design(d, h)
    pred = fit(d, m["r"], forms, target(y, same))
    table = pd.DataFrame(evaluate(d, m, y, same, tie, pred))
    table.to_csv(OUT / "edgeturn.csv", index=False, float_format="%.9g")
    print(table[table.scope.eq("all") & table.metric.isin(["paths", "direction"])].to_string(index=False))


if __name__ == "__main__":
    main()
