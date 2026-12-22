"""Anorthite. Does the right helper turning toward a reported sector
forecast who actually shoots the attacker, survives and wins?

Primary strict development: named helper kills the shooter with a gun
and survives through +128 or earlier round end. Forecast all living
helpers at 16 ticks after a fresh nonfatal gun injury, no intervening
deaths. Keep even silent helpers and absent reports. For +32 evaluate a
new overlapping risk set, not just the same decisions delayed. Same
eight-tick bin, 24-tick buffer and 16 tick sharing latency as Axinite.
One anonymous message per helper relative to dispatch yaw. The message
can refer to another gun entirely. 2000 distance units and suppression
by nonself friendly shots are approximations. Current friendly motion
and screen estimates are assumed shared. No measured sound or intent.

Freeze retains initial alignment, helper and victim state, prior and
current firearm activity, turns, spacing, anonymous screen flags,
earlier sector count and movement magnitude. Response adds current
helper alignment to the same report. Earlier uses the previous turn.
Mirror reverses turn direction. Swap applies the next living helper's
turn, holding the report fixed. Fit original ridge logistic model then
one training-only Newton update with new columns, as in Zirconolite.
Tests at individually oriented helpers use one row per possible helper.
Damage and kill use any matching event in the next two seconds. Trade
requires shooter killing victim by gun, then helper killing shooter by
gun. Safe requires the helper killing shooter by gun and surviving.
These are not conditional on getting to shoot.
Exploratory Sequence estimates kill through named damage, then
survival or trade given kill, using baseline state at later hurdles.
In folds with a kill missing a damage record, fit the first hurdle
to damage or kill from baseline state. This diagnostic uses the
same held opportunity set and never observes actual kills at test. Rank assesses which
player among two or more, conditional on observing a safe kill.

Direct estimates friendly win from the same friendly inputs as the
conditional model. Route learns win conditional on whether another
ally kills the shooter and survives, kills them and dies, or neither.
At inference clip the sum of helper probabilities and enforce safety
as a subset of kills. Team prices use no held labels. Estimate the
same direction changes on the stronger Axinite conversion model.
Resample series at fixed predictions. First chooses one wound per
round. Quiet requires no sampled helper sight in the previous half
second and no recent personal discharge. Map_series removes series
overlap allowed by Maps. Strict excludes event, both clubs and map,
Teams permits maps. All are reused development folds.
"""

import numpy as np
import pandas as pd
from ilmenitevalue16 import OUT, build, dataset, first, intervals
from onyxvalue16 import arrays, observations
from peridotvalue16 import paths
from tourmalinitevalue16 import access
from zirconolitevalue16 import cues, project


def packets(t, data, age):
    _, _, _, raw = data
    with np.load(OUT / "refugegrid-local.npz") as a:
        loc = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "v")])
        )
        assert loc.min() >= 0
        last = a["off"].searchsorted(age, side="right")
        off = a["off"][:last]
        pose = a["x"][loc, :last, :, :6]
    assert off[-1] == age
    fire = raw[(raw[:, 4] == 1) & (raw[:, 5] == 2) & (raw[:, 2] >= 0)]
    lo, hi = np.searchsorted(fire[:, 0], [t["r"], t["r"] + 1])
    size = hi - lo
    i = np.arange(len(size))
    u = np.repeat(i, size)
    k = np.arange(len(u)) + (lo - size.cumsum() + size)[u]
    lag = fire[k, 1] - t["tick"][u]
    take = (lag >= age - 55) & (lag <= age)
    u, lag, src = u[take], lag[take], fire[k[take], 2]
    b = off.searchsorted(lag)
    a = b - 1
    w = ((lag - off[a]) / (off[b] - off[a]))[:, None, None]
    x = pose[u, a, :, :3] * (1 - w) + pose[u, b, :, :3] * w
    delta = x[np.arange(len(u)), src, None] - x
    inside = (np.linalg.norm(delta, axis=2) <= 2000) & (np.arange(10) != src[:, None])
    rival = src // 5 != t["side"][u]

    def packet(delay):
        end = age - delay
        d = off.searchsorted(end)
        assert off[d] == end
        # Relative angles are re-expressed in dispatch frame.
        yaw = pose[:, d, :, 3]
        buffer = np.zeros((*yaw.shape, 12), bool)
        stamp = np.full(yaw.shape, 3)
        for j in range(3):
            sel = (lag <= end - 8 * j) & (lag > end - 8 * (j + 1))
            event, who = np.where(inside & sel[:, None])
            assert (off[b[event]] <= end).all()
            row = u[event]
            masked = np.zeros(yaw.shape, bool)
            friendly = ~rival[event]
            masked[row[friendly], who[friendly]] = True
            ok = (~masked[row, who]) & (stamp[row, who] == 3)
            event, row, who = event[ok], row[ok], who[ok]
            bearing = np.degrees(np.arctan2(delta[event, who, 1], delta[event, who, 0]))
            slot = ((bearing - yaw[row, who] + 15) // 30).astype(int) % 12
            buffer[row, who, slot] = True
            stamp[row, who] = j
        assert np.array_equal(buffer.any(2), stamp < 3)
        return buffer, stamp, yaw

    return packet(16)


from ilmenitevalue16 import logistic, scale
from scipy.special import expit


def outcomes(t, raw):
    r = t["r"]
    g = t["g"]
    rows = np.arange(len(r))
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    n = hi - lo
    u = np.repeat(rows, n)
    k = np.arange(len(u)) + (lo - n.cumsum() + n)[u]
    _, tick, i, j, gun, kind, hp = raw[k].T
    lag = tick - t["tick"][u] - t["age"]
    keep = (lag > 0) & (lag <= 128)
    jshoot = (j == t["k"][u]) & (gun == 1) & (i >= 0)

    def time(who, mask):
        a = np.full((len(r), 10), 999)
        m = keep & mask
        np.minimum.at(a, (u[m], who[m]), lag[m])
        return a

    at = (g, t["person"])
    hit = time(i, jshoot & (kind == 0) & (hp > 0))[at]
    death = time(j, (j >= 0) & (kind == 1))[at]
    kill = time(i, jshoot & (kind == 1))[at]
    fell = time(j, (j == t["v"][u]) & (i == t["k"][u]) & (kind == 1) & (gun == 1))[rows, t["v"]]
    assert np.all(np.add.reduceat((kill < 999).astype(int), t["begin"]) <= 1)
    return dict(
        damage=hit < 999, kill=kill < 999, safe=(kill < 999) & (death == 999), trade=(kill < 999) & (kill > fell[g])
    ), kill


def inputs(t, data, age):
    msg, clock, yaw = packets(t, data, age)
    g = t["g"]
    j = t["person"]
    bins = msg[g, j]
    stamp = clock[g, j]
    p = t["track"]
    x = p[:, -1]
    a = t["injured"][g, -1]
    np.testing.assert_allclose(yaw[g, j], p[:, -2, 3])
    delta = x[:, 3] - p[:, -2, 3]
    prior = p[:, -2, 3] - p[:, -3, 3]
    dist = np.linalg.norm(x[:, :3] - a[:, :3], axis=1)
    close = np.exp(-dist / 700)

    def align(change):
        beta = np.arange(12) * 30 - change[:, None]
        c = np.cos(np.deg2rad(beta))
        mean = (c * bins).sum(1) / bins.sum(1).clip(1)
        facing = (np.exp(5 * (c - 1)) * bins).max(1)
        return np.c_[mean, facing, facing * close, facing * t["now"][:, 6]].astype("f")

    frozen = align(delta * 0)
    obs = observations(t, age)
    see = obs["strips"][g, j % 5]
    seen = see.any((1, 2))
    quiet = ~seen & (t["now"][:, 6] == 0)
    direct = np.c_[
        x[:, 5:10],
        a[:, 5:8],
        x[:, 14] > 0,
        t["size"][g],
        t["other"][g],
        t["side"][g],
        t["clock"][g],
        t["now"],
        t["old"][:, 6],
        t["vnow"][g, 6],
        close,
        np.log1p(dist),
        np.cos(np.deg2rad(x[:, 3] - a[:, 3])),
        np.cos(np.deg2rad(delta)),
        np.cos(np.deg2rad(prior)),
        np.linalg.norm(x[:, :3] - p[:, -2, :3], axis=1),
        seen,
        see[:, -1].any(1),
        see[:, -1, 2],
        obs["notes"][g, j % 5, 0].any((1, 2)),
        bins.sum(1),
        stamp == 0,
        stamp == 1,
        stamp == 2,
        frozen,
    ]
    # The controls retain the same baseline including exact dispatch alignment.
    changes = dict(response=delta, mirror=-delta, earlier=prior, swap=delta[t["wrong"]])
    price = cues(data, t, age)["personal"][:, [0, 1, 4, 5, 6]]
    heard = bins.any(1)

    def pool(x):
        return np.add.reduceat(x, t["begin"], axis=0)

    common = np.c_[price, pool(heard), pool(heard * close), pool(heard * stamp)]

    def group(z):
        return np.c_[
            common, pool(z[:, 0]), pool(z[:, 2]), np.maximum.reduceat(z[:, 1], t["begin"]), price[:, 2] * pool(z[:, 2])
        ]

    variants = {k: align(v) for k, v in changes.items()}
    team = {k: group(v) for k, v in variants.items()}
    team["freeze"] = group(frozen)
    team["shared"] = team["response"]
    return direct, variants, team, heard, quiet, frozen


def personal(tr, te, base, variants, targets):
    norm = scale(base, tr)
    a, b = norm(base[tr]), norm(base[te])
    extra = {}
    for key, raw in variants.items():
        f = scale(raw, tr)
        extra[key] = f(raw[tr])[:, 1:], f(raw[te])[:, 1:]
    out = {}
    for name, y in targets.items():
        label = y[tr].astype("f")
        coef = logistic(a, label)
        p = expit(a @ coef)
        w = (p * (1 - p))[:, None]
        eta = b @ coef
        out[name, "freeze"] = expit(eta)
        h = a.T @ (a * w) + 130 * np.eye(a.shape[1])
        h[0, 0] -= 130
        proj = np.linalg.solve(h, a.T * w.T)
        for key, (l, r) in extra.items():
            inc = proj @ l
            beta = np.linalg.solve(l.T @ (w * (l - a @ inc)) + 130 * np.eye(l.shape[1]), l.T @ (label - p))
            out[name, key] = expit(eta + (r - b @ inc) @ beta)
    # Factor rare outcomes via two additional training-only conditionals.
    # The hurdle includes kills without a damage record in its first event.
    hurdle = targets["damage"] | targets["kill"]
    first = out["damage", "response"]
    if (targets["kill"][tr] & ~targets["damage"][tr]).any():
        first = expit(b @ logistic(a, hurdle[tr].astype("f")))
    for name in ("kill", "trade", "safe"):
        mask = hurdle[tr] if name == "kill" else targets["kill"][tr]
        cond = logistic(a[mask], targets[name][tr][mask].astype("f"))
        prior = first if name == "kill" else out["kill", "sequence"]
        out[name, "sequence"] = prior * expit(b @ cond)
    return out


def forecast(z, t, seq, site, matrix, roles, team, labels, tr, te):
    g = t["g"]
    local = personal(tr[g], te[g], matrix, roles, labels)
    base = project(z, tr, te, seq, site, team)
    out = {}
    for key in ["freeze", *roles]:
        out["economic", key] = base[key]
        out["danger", key] = base["opponent_" + key]
    # Same response features at each direct and mediated price.
    raw = np.c_[z[0], z[1][:, z[0].shape[1] :], z[2], team["response"]]
    transform = scale(raw, tr)
    a, b = transform(raw[tr]), transform(raw[te])
    y = z[-1][tr]
    out["economic", "direct"] = expit(b @ logistic(a, y))

    def total(x):
        return np.add.reduceat(x, t["begin"])

    status = total(labels["kill"].astype(int)) + total(labels["safe"].astype(int))
    w = logistic(np.c_[a, np.eye(3, dtype="f")[status[tr]] * 4], y)
    price = expit((b @ w[:-3])[:, None] + 4 * w[-3:])
    begin = np.flatnonzero(np.r_[True, np.diff(g[te[g]]) != 0])
    for key in ["freeze", *roles, "sequence"]:
        death = np.add.reduceat(local["kill", key], begin).clip(0, 1)
        safe = np.minimum(death, np.add.reduceat(local["safe", key], begin))
        out["economic", "route_" + key] = ((np.c_[1 - death, death - safe, safe]) * price).sum(1)
    return local, out


def compare(t, s, name, scope, y, idx, groups, bank, rows):
    table = t["frame"].iloc[groups[idx]]
    pairs = [("freeze", "response"), ("earlier", "response"), ("mirror", "response"), ("swap", "response")]
    if name in ("kill", "trade", "safe"):
        pairs.extend([("response", "sequence"), ("freeze", "sequence")])
    if name == "economic":
        pairs.extend(
            [
                ("direct", "route_response"),
                ("route_freeze", "route_response"),
                ("route_response", "response"),
                ("route_response", "route_sequence"),
            ]
        )
    if scope != "all":
        pairs = pairs[:1] + ([("direct", "route_response")] if name == "economic" else [])
    labels = y[idx].astype(float)
    pred = {k: v[idx] for k, v in bank.items()}
    weight = np.ones(len(idx)) / len(idx)
    loss = {k: (labels - v) ** 2 for k, v in pred.items()}
    diff = np.column_stack([loss[k] - loss[q] for k, q in pairs])
    ci = intervals(table, weight, diff)
    for j, (k, q) in enumerate(pairs):
        p = pred[q]
        ece = abs(np.bincount(np.minimum(9, (p * 10).astype(int)), weight * (labels - p))).sum()
        rows.append(
            dict(
                age=t["age"],
                split=s,
                target=name,
                scope=scope,
                ref=k,
                model=q,
                n=len(idx),
                series=table.series.nunique(),
                rounds=np.unique(t["r"][groups[idx]]).size,
                rate=labels.mean(),
                mean=p.mean(),
                ece=ece,
                base=loss[k].mean(),
                brier=loss[q].mean(),
                gain=diff[:, j].mean(),
                low=ci["series_low"][j],
                high=ci["series_high"][j],
                up=ci["series_up"][j],
            )
        )


def evaluate(t, age, s, z, variants, heard, quiet, frozen, labels, kill, output, rows):
    g = t["g"]
    n = len(t["r"])
    r = np.arange(n)
    one = first(t["r"], t["tick"], r * 0, np.ones(n, bool))
    first_mask = np.isin(g, one)
    for key, y in {**labels, "economic": z[-1], "danger": z[4][:, 1]}.items():
        bank = {k: v for (task, k), v in output.items() if task == key}
        if key == "economic" and s == "strict":
            assert abs(np.mean((bank["response"] - y) ** 2) - {16: 0.161837279, 32: 0.163914664}[age]) < 1e-6
        groups = g if key in labels else r
        masks = {"all": np.arange(len(groups))}
        if s == "strict":
            if key in labels:
                masks.update(
                    quiet=np.flatnonzero(quiet & heard),
                    first=np.flatnonzero(first_mask),
                    mobile=np.flatnonzero(heard & (frozen[:, 1] < 0.95)),
                )
            else:
                masks.update(first=one)
        for scope, idx in masks.items():
            compare(t, s, key, scope, y, idx, groups, bank, rows)
        if key == "safe":
            # The scoring cohort below is outcome-selected only to measure
            # identity conditional on a positive event. No forecast refit.
            chosen = np.flatnonzero(y & (t["size"][g] > 1))
            rank = {}
            for name, prob in bank.items():
                mx = np.maximum.reduceat(prob, t["begin"])[g]
                ties = prob == mx
                frac = ties / np.add.reduceat(ties, t["begin"])[g]
                rank[name] = frac[chosen]
            # For rank rows Brier equals top-one error when there are no ties.
            assert all(np.isin(a, [0, 1]).all() for a in rank.values())
            compare(t, s, "rank_safe", "all", np.ones(len(chosen)), np.arange(len(chosen)), g[chosen], rank, rows)
            if s == "strict":
                for sign in [True, False]:
                    delta = bank["response"] - bank["freeze"]
                    ok = (y == sign) & heard & quiet & (frozen[:, 1] < 0.95) & (variants["response"][:, 1] > 0.5)
                    if not ok.any():
                        continue
                    j = np.argmax(np.where(ok, delta, -np.inf))
                    i = g[j]
                    print(
                        "example",
                        age,
                        sign,
                        t["frame"].iloc[i]["map"],
                        t["frame"].iloc[i]["round"],
                        t["r"][i],
                        t["tick"][i],
                        t["v"][i],
                        t["person"][j],
                        kill[j],
                        labels["trade"][j],
                        bank["freeze"][j],
                        bank["response"][j],
                        output["economic", "freeze"][i],
                        output["economic", "response"][i],
                        t["win"][i],
                        flush=True,
                    )


def main():
    data = dataset()
    rows = []
    for age in (16, 32):
        t = build(data, age)
        z = arrays(data, t, age)
        seq = paths(t, z[-2], data[-1])
        labels, kill = outcomes(t, data[-1])
        site = access(t, data[0], age)["reach"]
        matrix, variants, team, heard, quiet, frozen = inputs(t, data, age)
        series = t["frame"].series.to_numpy()
        ids = series[np.unique(t["group"], return_index=True)[1]]
        t["folds"]["map_series"] = [(a & ~np.isin(ids, ids[b]), b) for a, b in t["folds"]["maps"]]
        for s, folds in t["folds"].items():
            output = {}
            cover = np.zeros(len(series), int)
            for train, test in folds:
                tr, te = train[t["group"]], test[t["group"]]
                assert not np.any(tr & te)
                if s != "maps":
                    assert not np.intersect1d(series[tr], series[te]).size
                cover[te] += 1
                local, team_scores = forecast(z, t, seq, site, matrix, variants, team, labels, tr, te)
                for bank, idx in [(local, te[t["g"]]), (team_scores, te)]:
                    for key, val in bank.items():
                        output.setdefault(key, np.zeros(len(idx)))[idx] = val
            assert (cover == 1).all()
            evaluate(t, age, s, z, variants, heard, quiet, frozen, labels, kill, output, rows)
            print(
                age,
                s,
                [
                    (a["target"], round(a["gain"], 7))
                    for a in rows
                    if a["age"] == age and a["split"] == s and a["scope"] == "all" and a["ref"] in ("freeze", "direct")
                ],
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUT / "anorthitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
