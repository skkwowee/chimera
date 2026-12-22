"""Topaz. Who replaces the fastest player to an objective after a kill?

Primary before scoring: strict all active gun kills. Apply half the
estimated conditional value of replacement pressure to Orchid Chain.
Each two-second loss set leaves a nearest player, a backup and a
fastest objective task completion estimate. Subtract the average
over all live-player combinations with the SAME number of deaths.
Therefore only the allocation of losses can drive the scenario terms.
Train a partial logistic adjustment over direct kill features, clock,
current access, recent casualties and actual casualty counts in the
legal training rounds. At test time integrate with Iris Cross held loss
probabilities. No observed later casualties in any inference inputs.

The clock selects the radar site closer by directed route to a held
C4 or to its most recent recorded release. Preplant access measures
arrival there, including elapsed round time, and T pickup + plant
timing. After plant use the recorded planter location as a proxy,
with current CT kit or active defuse. Use movement in the previous
quarter second, extrapolated 0.5 s, bounded by actual displacement.
Project an approach to an objective replacement after a previous
casualty using the side of a death in the last 3 s and survivors'
movement toward the objective in the last quarter-second. This is an
association only. No visibility, intent or causal claim. Timing ignores
handoffs, equipment pickups, path obstacles to a loose bomb and prior
defuse progress. Effective travel speed 225 units per second.

Rotate assigns projected losses to cyclic living teammates. Still holds
players in place and Reverse negates their movement. Other sends both
teams to the farther preplant site. Attribution controls keep prices
fixed. Counts retains only the re-pricing induced by conditioning on
counts, current pressure and context. Intervals resample whole series
with predictions fixed. Panels overlap. Development only.
"""

import numpy as np
import pandas as pd
from dahliavalue16 import ITEM
from gentianvalue16 import FILE
from grovegrid16 import routes
from history16 import development
from orchidvalue16 import OUT, evaluate, first, observed, panel, predictors, read, rotate
from rubyvalue16 import basefit
from scipy.special import expit, logit

BITS = ((np.arange(32)[:, None] >> np.arange(4, -1, -1)) & 1).astype(int)
CODE = 1 << np.arange(4, -1, -1)


def deaths(z):
    e = np.load(OUT / "popfire-local.npz")["events"]
    death = e[(e[:, 5] == 1) & (e[:, 3] >= 0)]
    past = np.zeros((len(z["r"]), 2))
    future = np.zeros((len(z["r"]), 10), bool)
    delay = np.full(future.shape, 129)
    lo, hi = np.searchsorted(death[:, 0], [z["r"], z["r"] + 1])
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        dt = death[a:b, 1] - z["tick"][k]
        who = death[a:b, 3]
        past[k] = np.bincount(who[(dt < 0) & (dt >= -192)] // 5, minlength=2)
        use = (dt > 0) & (dt <= 128)
        future[k, who[use]] = True
        delay[k, who[use]] = dt[use]
    live = z["x"][:, 1, :, 5] > 0
    assert not (future & ~live & z["active"][:, None]).any()
    return past, future & live, delay


def scenarios(z, past):
    x = z["x"][:, 1].astype(float)
    live = x[:, :, 5] > 0
    idx = np.arange(len(live))
    post = z["plant"]
    with np.load(OUT / "fuseclock-local.npz") as f:
        lookup = pd.Index(f["r"]).get_indexer(z["r"])
        assert (lookup[post] >= 0).all()
        seconds = np.where(post, 40 - (z["tick"] - f["tick"][lookup]) / 64, 115 - z["seconds"])
        planted = f["bomb"][lookup[post]]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        release = f["record"]
    with np.load(ITEM) as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        hand, drawn, zone, kit = f["fields"].transpose(2, 0, 1)
    holding = hand & live
    known = post | holding.any(1) | (release[:, 0] > 0)
    loc = np.where(holding.any(1)[:, None], x[idx, holding.argmax(1), :3], release[:, 5:8])
    loc[post] = planted
    pos = z["x"][:, :, :, :3]
    allpoints = np.concatenate([pos, np.repeat(loc[:, None, None, :], 2, axis=1)], axis=2)
    route = routes(development()[0], z["r"], allpoints)
    near = route[:, 1, -1].argmin(1)
    dist = np.linalg.norm(pos - loc[:, None, None, :], axis=3)
    step = np.linalg.norm(pos[:, 1] - pos[:, 0], axis=2).clip(max=62.5)
    live = live.reshape(-1, 2, 5)
    safe = live[:, :, None, :] & (BITS == 0)
    legal = ~((~live[:, :, None, :]) & (BITS == 1)).any(3)
    active = np.broadcast_to(known[:, None, None], safe.shape[:3])
    previous = (past > 0)[:, :, None]
    stalls = {}

    def compute(key):
        focus = 1 - near if key == "other" else near
        site = route[idx, :, -1, focus][:, 1]
        reach = route[idx, :, :10, focus]
        approach = np.where(post[:, None, None], dist, reach)
        scale = {"still": 0, "reverse": -2}.get(key, 2)

        def project(val):
            return np.maximum(0, val[:, 1] + scale * np.clip(val[:, 1] - val[:, 0], -step, step))

        eta = project(approach) / 225
        task = eta.copy()
        plant = project(dist) / 225 + site[:, None] / 225 + 3.2
        plant = np.where(holding & zone, 3.2, plant)
        task[:, :5] = np.where(post[:, None], eta[:, :5], plant[:, :5])
        task[:, 5:] += np.where(post[:, None], np.where(kit[:, 5:], 5, 10), 0)
        task[:, 5:] = np.where(post[:, None] & (x[:, 5:, 12] > 0), np.where(kit[:, 5:], 5, 10), task[:, 5:])

        def blocked(a):
            return np.where(safe, a.reshape(-1, 2, 1, 5), 1000)

        t = blocked(eta)
        quick, backup = np.partition(t, 1, axis=3)[:, :, :, :2].transpose(3, 0, 1, 2)
        first = np.exp(-quick / 3)
        second = np.exp(-backup / 3)
        action = blocked(task).min(3)
        duty = np.stack([~post, post], axis=1)[:, :, None]
        arrival_time = np.where(duty, action, quick)
        stalls[key] = (arrival_time >= arrival_time[:, :, :1] + 1) & safe.any(3) & legal & active
        possible = expit((seconds[:, None, None] - action - 2) / 2) * duty
        arrival = np.exp(-action / 5) * duty
        motion = (np.exp(-eta / 3) - np.exp(-approach[:, 1] / 675)).reshape(-1, 2, 1, 5)
        response = (motion * safe).sum(3) * previous
        resources = safe * np.exp(-t / 3) * np.sqrt(x[:, :, 5].clip(0, 100) / 100).reshape(-1, 2, 1, 5)
        q = np.stack(
            [
                first,
                second,
                arrival,
                possible,
                first * previous,
                response,
                resources.sum(3),
                post[:, None, None] * first,
            ],
            axis=-1,
        )
        q *= active[:, :, :, None]
        start = q[:, :, 0].copy()
        # Average every legal assignment within the realized loss count.
        for num in range(6):
            choose = BITS.sum(1) == num
            w = legal[:, :, choose]
            mean = (q[:, :, choose] * w[:, :, :, None]).sum(2) / w.sum(2).clip(1)[:, :, None]
            q[:, :, choose] -= mean[:, :, None, :]
        q *= legal[:, :, :, None]
        return start, q.astype(np.float32)

    tables = {}
    for key in ["fast", "still", "reverse", "other"]:
        start, tables[key] = compute(key)
        if key == "fast":
            now = start
    perm = rotate(live.reshape(-1, 10)).reshape(-1, 2, 5) % 5
    rotated = BITS[:, perm].transpose(1, 2, 0, 3) @ CODE
    tables["rotate"] = np.take_along_axis(tables["fast"], rotated[:, :, :, None], axis=2)
    metadata = np.c_[post, seconds.clip(-5, 30), past, known, now.reshape(len(x), -1)]
    stalls["rotate"] = np.take_along_axis(stalls["fast"], rotated, axis=2)
    average = np.zeros_like(stalls["fast"], dtype=float)
    for num in range(6):
        mask = BITS.sum(1) == num
        fraction = stalls["fast"][:, :, mask].sum(2) / legal[:, :, mask].sum(2).clip(1)
        average[:, :, mask] = fraction[:, :, None]
    stalls["uniform"] = average
    return metadata, tables, known, stalls


def relative(v, sign):
    return np.concatenate([v[:, 0] * sign[:, None], v[:, 1] * sign[:, None]], axis=1)


def protect(z, future):
    # Determine who could guard the earliest defuser in each scenario.
    from elderberryvalue16 import CACHE_LINE, history

    ids, bomb, age, used, _, _ = history(z, development()[0])
    with np.load(CACHE_LINE) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"][ids])
        route = f["site"]
        veil = f["veil"]
    x = z["x"][ids, 1]
    old = z["x"][ids, 0]
    live = x[:, :, 5] > 0
    with np.load(ITEM) as f:
        kit = f["fields"][ids, :, 3]
    ready = (z["weapon"][ids, 1] != "") & (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    dist = np.linalg.norm(x[:, :, :3] - bomb[:, None, :], axis=2)
    olddist = np.linalg.norm(old[:, :, :3] - bomb[:, None, :], axis=2)
    advance = ((olddist - dist) / 63).clip(-1, 1)
    finish = np.maximum(0, (route - 55) / 225 - 0.25 * advance) + np.where(kit, 5, 10)
    finish = np.where(x[:, :, 12] > 0, np.maximum(0.05, np.where(kit, 5, 10) - used), finish)
    arrival = np.maximum(0, veil / 225 - 0.25 * advance) + 0.18 + 0.38 * (~ready)
    arrival = np.maximum(arrival, x[:, :, 14])
    cover = z["geom"][ids, 1, 5:, :5, 6] * ready[:, 5:, None] * (x[:, 5:, 14, None] <= 0)
    edge = live.reshape(-1, 2, 1, 5) & (BITS == 0)
    legal = ~((~live.reshape(-1, 2, 1, 5)) & (BITS == 1)).any(3)
    ts, cts = edge[:, 0], edge[:, 1]
    eta = np.where(cts, finish[:, None, 5:], 1000)
    who = eta.argmin(2)
    done = eta.min(2)
    guardian = cts & (who[:, :, None] != np.arange(5))
    protected = (cover[:, None] * guardian[:, :, :, None]).max(2)
    # A ready guard within one second of the objective can also contribute.
    backup = (guardian * np.exp(-route[:, None, 5:] / 350) * ready[:, None, 5:]).max(2)
    risk = expit((done[:, :, None] - arrival[:, None, :5]) * 2)
    soon = risk * np.exp(-arrival[:, None, :5] / 2)
    slack = 40 - age[:, None] - done
    possible = expit(slack)

    # Clock x CT subset x T slot -> clock x T subset x CT subset.
    def total(w):
        return ts @ w.transpose(0, 2, 1)

    deadline = np.broadcast_to(possible[:, None], (len(ids), 32, 32))
    pending = total(risk)
    open_risk = total(soon * (1 - protected))
    guards = total(risk * protected)
    can = deadline * np.exp(-pending)
    mass = total(soon)
    pressure = np.stack(
        [
            deadline,
            can,
            deadline * mass,
            deadline * total(risk * (1 - protected)),
            deadline * open_risk,
            deadline * guards,
            deadline * backup[:, None],
            deadline * backup[:, None] * pending,
        ],
        axis=3,
    ).astype(np.float32)
    current = pressure[:, 0, 0].copy()
    valid = legal[:, 0, :, None] & legal[:, 1, None]
    for a in range(6):
        for b in range(6):
            which = (BITS.sum(1)[:, None] == a) & (BITS.sum(1)[None] == b)
            w = valid[:, which]
            p = pressure[:, which]
            avg = (p * w[:, :, None]).sum(1) / w.sum(1).clip(1)[:, None]
            pressure[:, which] = (p - avg[:, None]) * w[:, :, None]
    peer = rotate(live).reshape(-1, 2, 5) % 5
    mapping = BITS[:, peer].transpose(1, 2, 0, 3) @ CODE
    lost = future[ids].reshape(-1, 2, 5) @ CODE
    realized = pressure[np.arange(len(ids)), lost[:, 0], lost[:, 1]]
    return ids, current, pressure, mapping, realized


def contest(s, z, ix, chain, x, ctx, future, law, scenario):
    from orchidvalue16 import design, fit, intercept

    ids, current, pressure, mapping, realized = scenario
    sel = np.flatnonzero(z["plant"][ix])
    here = ix[sel]
    local = pd.Index(ids).get_indexer(here)
    assert (local >= 0).all()
    a = law[sel]
    product = a.sum(2)[:, :, None] * a.sum(1)[:, None, :]
    perm = mapping[local]
    forecast = np.einsum("nab,nabd->nd", a, pressure[local])
    wrong = np.einsum("nab,nabd->nd", a, pressure[local[:, None, None], perm[:, 0, :, None], perm[:, 1, None, :]])
    independent = np.einsum("nab,nabd->nd", product, pressure[local])
    orient = z["sign"][ids, None]
    y = z["frame"].win.to_numpy(float)[ids]
    # Current T perspective used for this postplant correction.
    direct = np.c_[x[ids] * orient, ctx[ids]]
    roster = future[ids].reshape(-1, 2, 5).sum(2)
    use_next = np.c_[direct, current, roster]
    shifts = {k: np.zeros(len(ix)) for k in ["clock", "race", "wrong", "independent", "backup", "unguarded"]}
    marked = np.zeros(len(sel))
    with np.load(OUT / "islegrid-local.npz") as g:
        test = g[s + "_test"][:, np.searchsorted(g["r"], z["r"])]
    for tr, te in zip(z["train"][s], test, strict=True):
        keep = te[here]
        use = tr[ids] & z["active"][ids]
        if not keep.any():
            continue
        marked[keep] += 1
        v = local[keep]
        q = sel[keep]
        m, h, beta, _, _, _ = basefit(direct, use, y)
        eta = m @ beta
        b = intercept(design(current, use))
        theta = fit(b[use], y[use], 150, eta[use])
        shifts["clock"][q] = b[v] @ theta
        _, h, _, p, w, lhs = basefit(use_next, use, y)
        scale = realized[use].std(0).clip(0.02)
        residual = realized[use] / scale
        f = residual - h @ np.linalg.solve(lhs, h.T @ (w[:, None] * residual))
        price = np.linalg.solve(f.T @ (w[:, None] * f) + np.eye(f.shape[1]) * 125, f.T @ (y[use] - p)) / scale
        for name, t in [("race", forecast), ("wrong", wrong), ("independent", independent)]:
            shifts[name][q] = t[keep] @ price
        shifts["backup"][q] = forecast[keep, 6:] @ price[6:]
        shifts["unguarded"][q] = forecast[keep, :3] @ price[:3]
    np.testing.assert_array_equal(marked, 1)
    shifts["together"] = shifts["race"] + shifts["clock"]
    return {k: expit(logit(chain) + 0.5 * v) for k, v in shifts.items()}


def hazard(z, s, ix, dead, marginal, alive, labels):
    # Harder count-matched allocation: fit individual casualty odds
    # only on the training folds. Condition independent Bernoulli losses
    # on each side total and replace its mass with that of Cross.
    from orchidvalue16 import design, fit, intercept

    live = z["x"][:, 1, :, 5] > 0
    r, i = np.where(live & z["active"][:, None])
    x = z["x"][:, 1]
    g = z["geom"][:, 1]
    foe = (i[:, None] // 5 != np.arange(10) // 5) & live[r]
    dist = np.linalg.norm(x[r, i, None, :3] - x[r, :, :3], axis=2)
    state = np.c_[
        x[r, i, 5:10],
        z["plant"][r],
        i < 5,
        z["i"][r] == i,
        z["pulse"][r, 0, i][:, [0, 2, 3, 6, 9]],
        live[r].sum(1),
        foe.sum(1),
        np.exp(-np.where(foe, dist, np.inf).min(1) / 600),
        (g[r, :, i] * foe[:, :, None]).max(1),
        (g[r, i, :] * foe[:, :, None]).max(1),
    ]
    odds = np.zeros_like(live, dtype=float)
    with np.load(OUT / "islegrid-local.npz") as f:
        test = f[s + "_test"][:, np.searchsorted(f["r"], z["r"])]
    for tr, te in zip(z["train"][s], test, strict=True):
        a = tr[r]
        b = te[r]
        h = intercept(design(state, a))
        beta = fit(h[a], dead[r[a], i[a]].astype(float), 180)
        odds[r[b], i[b]] = h[b] @ beta
    propensity = np.exp(odds[ix].reshape(-1, 2, 5) @ BITS.T)
    propensity *= ~((~alive[:, :, None, :]) & (BITS == 1)).any(3)
    p = np.zeros(alive.shape[:2])
    for k in range(6):
        mask = BITS.sum(1) == k
        h = propensity[:, :, mask]
        p += marginal[:, :, mask].sum(2) * (h * labels[:, :, mask]).sum(2) / h.sum(2).clip(1e-12)
    return p


def audit(s, z, ix, marginal, known, dead, stalls, rows, delay):
    code = dead[ix].reshape(-1, 2, 5) @ CODE
    duty = z["plant"][ix].astype(int)
    side = np.arange(2)[None]
    alive = (z["x"][ix, 1, :, 5] > 0).reshape(-1, 2, 5)
    chosen = side == duty[:, None]
    pool = (alive.sum(2) > 1) & known[ix, None]
    ready = stalls["fast"][ix]
    label = np.take_along_axis(ready, code[:, :, None], axis=2).squeeze(2)
    p = {k: (marginal * a[ix]).sum(2) for k, a in stalls.items()}
    p["danger"] = hazard(z, s, ix, dead, marginal, alive, ready)
    checks = [("uniform", "fast"), ("danger", "fast"), ("rotate", "fast"), ("still", "fast")]
    for name, mask in [
        ("all", pool),
        ("carrier_side", pool & chosen & ~z["plant"][ix, None]),
        ("defuse_side", pool & chosen & z["plant"][ix, None]),
        ("other", pool & ~chosen),
    ]:
        i, j = np.where(mask)
        frame = z["frame"].iloc[ix[i]].reset_index(drop=True)
        scores = {k: v[i, j] for k, v in p.items()}
        y = label[i, j].astype(float)
        k = len(rows)
        evaluate(rows, s, "side", name, frame, y, scores, checks, np.ones(len(y)), task="delay")
        rows[k]["cases"] = y.sum()
        rows[k]["observed_win"] = np.mean(frame.win.to_numpy()[y > 0] == (j[y > 0] == 0))
    # One side nomination per round, first threshold crossing. The
    # outcome is a vacancy under frozen travel estimates, not observed ETA.
    for threshold in [0.2, 0.4]:
        i, j = np.where(pool & (p["fast"] >= threshold))
        q = first(z["r"][ix[i]], z["tick"][ix[i]], p["fast"][i, j])
        a, b = i[q], j[q]
        frame = z["frame"].iloc[ix[a]].reset_index(drop=True)
        y = label[a, b]
        scores = {k: v[a, b] for k, v in p.items()}
        k = len(rows)
        evaluate(rows, s, "call", str(threshold), frame, y.astype(float), scores, checks, np.ones(len(y)), task="delay")
        if len(rows) > k:
            rows[k]["cases"] = y.sum()
            rows[k]["false_alarms"] = len(y) - y.sum()
            times = delay[ix[a]].reshape(-1, 2, 5)[np.arange(len(a)), b]
            mask = ready[a, b]
            hit = np.full(len(a), 129)
            for dt in range(1, 129):
                fire = mask[np.arange(len(a)), (times <= dt) @ CODE]
                hit[fire & y] = np.minimum(hit[fire & y], dt)
            assert (hit[y] <= 128).all()
            rows[k].update(median_ticks=np.median(hit[y]), half=(y & (hit >= 32)).sum(), second=(y & (hit >= 64)).sum())
        if s == "strict":
            print("forecast delay", threshold, len(y), y.sum(), scores["fast"].mean())
            for result in [True, False]:
                eligible = np.flatnonzero(y == result)
                if len(eligible):
                    h = eligible[np.argmax(scores["fast"][eligible])]
                    m = ix[a[h]]
                    print(
                        "case",
                        z["kills"][m],
                        frame["map"].iat[h],
                        frame["round"].iat[h],
                        b[h],
                        scores["fast"][h],
                        result,
                        np.flatnonzero(dead[m]),
                        frame.win.iat[h],
                    )


def scores(s, z, ix, chain, x, ctx, future, tables, scenario, known, stalls, rows, delay):
    with np.load(OUT / f"irisnet-{s}-cross-local.npz") as f:
        np.testing.assert_array_equal(f["idx"], ix)
        np.testing.assert_array_equal(f["kills"], z["kills"][ix])
        law = f["pred"][:, :1024].astype(float).reshape(-1, 32, 32)
    law /= law.sum((1, 2))[:, None, None]
    marginal = np.stack([law.sum(2), law.sum(1)], axis=1)
    assert (marginal @ BITS)[z["x"][ix, 1, :, 5].reshape(-1, 2, 5) == 0].max() < 1e-6
    sign = z["sign"]
    target = np.where(sign > 0, z["frame"].win, 1 - z["frame"].win)
    lost = future.reshape(-1, 2, 5)
    units = lost.sum(2)
    count = np.c_[units, units * sign[:, None], (units == 0) * sign[:, None]]
    expected = marginal @ BITS.sum(1)
    audit(s, z, ix, marginal, known, future, stalls, rows, delay)
    forecast = np.c_[expected, expected * sign[ix, None], marginal[:, :, 0] * sign[ix, None]]
    direct = np.c_[x, ctx * sign[:, None]]
    control = np.c_[direct, count]
    code = lost @ CODE
    realized = relative(tables["fast"][np.arange(len(code))[:, None], np.arange(2), code], sign)
    prior = {k: relative(np.einsum("nsc,nscd->nsd", marginal, v[ix]), sign[ix]) for k, v in tables.items()}
    prior["counts"] = np.zeros_like(prior["fast"])
    tilt = {k: np.zeros(len(ix)) for k in prior}
    marked = np.zeros(len(ix))
    with np.load(OUT / "islegrid-local.npz") as g:
        test = g[s + "_test"][:, np.searchsorted(g["r"], z["r"])]
    for tr, te in zip(z["train"][s], test, strict=True):
        keep = te[ix]
        use = tr & z["active"]
        if not keep.any():
            continue
        marked[keep] += 1
        v = ix[keep]
        m, h, _, p, w, lhs = basefit(control, use, target)
        # Use only held forecast counts for the projection at inference.
        from orchidvalue16 import intercept

        mu = control[use].mean(0)
        sd = control[use].std(0).clip(0.05)
        infer = intercept(((np.c_[direct[v], forecast[keep]] - mu) / sd).clip(-5, 5))
        scale = realized[use].std(0).clip(0.02)
        a = realized[use] / scale
        projection = np.linalg.solve(lhs, h.T @ (w[:, None] * a))
        f = a - h @ projection
        beta = np.linalg.solve(f.T @ (w[:, None] * f) + np.eye(f.shape[1]) * 300, f.T @ (target[use] - p))
        for key in prior:
            delta = (prior[key][keep] / scale - infer @ projection) @ beta
            tilt[key][keep] = sign[v] * delta
    np.testing.assert_array_equal(marked, 1)
    tilt["only"] = tilt["fast"] - tilt["counts"]
    return (
        {k: expit(logit(chain) + 0.5 * v) for k, v in tilt.items()}
        | {"chain": chain}
        | contest(s, z, ix, chain, x, ctx, future, law, scenario)
    )


def main():
    z = read()
    raw, x = predictors(z)
    obs, loss, shot = observed(z)
    past, dead, delay = deaths(z)
    ctx, tables, known, stalls = scenarios(z, past)
    scenario = protect(z, dead)
    rows = []
    for s in ["strict", "teams", "maps", "extra"]:
        ix, bank, _ = panel(z, obs, loss, shot, raw, x, s)
        out = scores(s, z, ix, bank["chain"], x, ctx, dead, tables, scenario, known, stalls, rows, delay)
        head = first(z["r"][ix], z["tick"][ix], -ix)
        opening = head[(z["left"][ix[head]] == 5) & (z["right"][ix[head]] == 4)]
        scopes = dict(
            all=np.arange(len(ix)),
            opening=opening,
            previous=np.flatnonzero(past[ix].sum(1) > 0),
            pre=np.flatnonzero(~z["plant"][ix]),
            post=np.flatnonzero(z["plant"][ix]),
        )
        for label, v in scopes.items():
            tests = [("chain", "fast"), ("counts", "fast"), ("rotate", "fast")]
            if s == "strict":
                tests.extend((p, "fast") for p in ["still", "reverse", "other"])
            if label == "post":
                tests.extend(
                    [
                        ("chain", "clock"),
                        ("chain", "race"),
                        ("chain", "together"),
                        ("clock", "together"),
                        ("wrong", "race"),
                        ("independent", "race"),
                        ("unguarded", "race"),
                        ("chain", "backup"),
                    ]
                )
            frame = z["frame"].iloc[ix[v]].reset_index(drop=True)
            n = len(rows)
            evaluate(
                rows,
                s,
                "kill",
                label,
                frame,
                frame.win.to_numpy(float),
                {k: p[v] for k, p in out.items()},
                tests,
                np.ones(len(v)),
            )
            rows[n]["known"] = known[ix[v]].sum()
            print(
                s, label, len(v), *(round(rows[n][k], 8) for k in ["base", "score", "gain", "low", "high"]), flush=True
            )
    pd.DataFrame(rows).to_csv(OUT / "topazvalue.csv", index=False, float_format="%.12f")


if __name__ == "__main__":
    main()
