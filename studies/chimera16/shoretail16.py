"""Separate first gun kill, death volume and team allocation within five seconds.

Rebuild the previous equal-weight cresttail pool per hypothetical opener.
Hold all first-gun masses, no-gun continuations, and every per-opener
total number of deaths fixed. Reallocate sides for two to four deaths.
Unchanged at higher volumes where training examples are extremely rare.
Quantities count all causes, including possible non-gun casualties before
the first opposing gun kill. Never use observed openers or death totals at
inference. Diagnostic given rows condition on realized outcomes.

For each extra volume, jointly model the allocation and the role of the
second opposing gun kill, if any. A trade means the next gun victim is
the first gun killer, a repeat means the first shooter kills again.
Neither implies an attempted trade or measures what a player perceived.
Disjoint means four different players. Include a separate no-second-gun
role for explosives and other causes. Series resampling holds models
fixed. Exploratory development only. Rank and rank_blend are follow-up
checks, transporting the within-role allocation to the older held
second-link ranking. Half averages full and the previous pooled model.
Wrong substitutes another live participant on each side for the added
survivor terms. Direct estimates the team split from the same features
without the role labels. State leaves out all new survivor opportunities.
The two and later variants restrict each change to the two or three-to-four
death branches by forecast volume. They sum over all possible volumes.
"""

import argparse

import cresttail16 as base
import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from order16 import weights
from scipy.optimize import minimize
from scipy.special import expit, softmax
from strandfit16 import SPLITS
from volleyfirst16 import folds
from volleygrid16 import read, sequences


def path(split, name):
    return OUT / f"shoretail-{split}-{name}-local.npz"


def inputs(split):
    t = base.outcomes()
    d = development()[0]
    use, groups = folds(d, t["r"], len(load_forecasts()[0]), split)
    return t, use, groups


def volume(split):
    """Reconstruct only the full component of cresttail, check its marginal."""
    t, use, groups = inputs(split)
    z = base.features(t["r"])
    r = t["r"][use]
    i, k = t["i"], t["k"]
    obs = np.c_[z["common"][i, k], z["extra"][i, k]].astype(float)
    age = t["age"]
    long = t["long"]
    x = np.c_[obs, base.interval(age), long]
    j = np.cumsum(use) - 1
    signal = np.empty((len(r), 50, 2))
    dur = np.empty((len(r), 50, 4))
    age_bias = np.empty((len(r), 4, 2))
    long_bias = np.empty((len(r), 2))
    offset = np.empty((len(r), 30))
    width = z["common"].shape[2]
    for a, b in groups:
        tr = a[i]
        loc = j[b]
        beta, bias, off = base.fit(x[tr], t["cell"][tr], z["count"][i, k][tr], t["w"][tr])
        u, e = base.clockfit(z["delay"][i, k][tr].astype(float), long[tr], age[tr], t["w"][tr])
        signal[loc] = z["common"][b] @ beta[:width] + z["extra"][b] @ beta[width:-5] + bias
        dur[loc] = expit((z["delay"][b] @ u)[:, :, None] + e)
        age_bias[loc] = beta[-5:-1]
        long_bias[loc] = beta[-1]
        offset[loc] = off
    counts = z["count"][use]
    del z
    first, time, no, old, prev = base.baseline(split, r)
    side = I // 5
    law = np.zeros((len(r), 50, 10), dtype="f")
    qsum = no.copy()
    assign = np.eye(10)[base.A + base.B]
    for start in range(0, len(r), 384):
        end = min(start + 384, len(r))
        a, b = np.where(first[start:end] > 0)
        loc = a + start
        count = counts[loc, b]
        pred = np.zeros((len(a), 30))
        for m in range(4):
            y = signal[loc, b] + age_bias[loc, m]
            lo = base.dist(y, offset[loc], count)
            hi = base.dist(y + long_bias[loc], offset[loc], count)
            pred += time[loc, b, m, None] * (lo + (hi - lo) * dur[loc, b, m, None])
        cell = base.LOCATION[side[b]]
        prior = np.take_along_axis(prev[loc, b], cell, axis=1)
        both = (pred + prior) * 0.5 * first[loc, b, None]
        law[loc, b] = both @ assign
        for s in (0, 1):
            m = side[b] == s
            qsum[start:end, base.LOCATION[s]] += np.add.reduceat(
                both[m], np.r_[0, np.flatnonzero(np.diff(a[m])) + 1], axis=0
            )
    with np.load(base.path(split)) as f:
        np.testing.assert_allclose(f["old"], old, atol=1e-8)
        pool = (f["old"] + f["full"]) * 0.5
        np.testing.assert_allclose(pool, qsum, atol=1e-8)
    np.testing.assert_allclose(law.sum(2), first, atol=1e-7)
    np.savez(path(split, "volume"), r=r, law=law, pool=pool, no=no, counts=counts.astype(np.int8))
    print("volume", split, flush=True)


def feature_blocks(r):
    """Exclude the first victim from follow-up candidates. Preserve the
    original roster in the pre-engagement support and threat summaries.
    """
    from cascadegrid16 import BACK
    from costhurt16 import family
    from replypath16 import INCOMING, OUTGOING

    def get(name, *keys):
        with np.load(OUT / f"{name}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            return [f[k] for k in keys]

    x, valid, motion, side, cues = get("edgeboard", "state", "valid", "forward", "side", "cue")
    (raw,) = get("costhurt", "held")
    gun = family(raw)
    base0, duel = get("cascadegrid", "base", "duel")
    (projected,) = get("replypath", "x")
    (peer,) = get("volleyorder-context", "peer")
    near = x[:, :, 0]
    aim = x[:, :, 2]
    view = x[:, :, 9]
    hp = x[:, :, 18]
    gear = x[:, :, 20]
    active = x[:, :, 16]
    approach = np.maximum(motion[:, :, 0], side[:, :, :2].max(2))
    reachable = 0.35 * near + 0.35 * view + 0.30 * approach
    ready = (0.2 + 0.8 * active) * (0.15 + 0.85 * aim)
    tactical = reachable * ready * (1.3 - 0.3 * hp[:, BACK])
    volume = tactical.reshape(len(r), 10, 5).sum(2)
    # Shooter's allies could cover a would-be trader, or be vulnerable
    # to them. Profile each remaining rival's other opportunities.
    threat = volume[:, I] - tactical
    allies = tactical[:, BACK].reshape(len(r), 10, 5).sum(2)[:, I] - tactical[:, BACK]

    def summaries(v):
        return np.stack([v.max(2), v.sum(2)], 2)

    hit = tactical[:, INCOMING]
    punish = hit * (1 - allies[:, INCOMING].clip(0, 1))
    available = valid[:, INCOMING]
    duel_delta = duel[:, :, 6:14] - duel[:, BACK, 6:14]
    weapons = np.stack([gun[:, I] == k for k in [1, 3, 4, 6, 7]], 2).astype("f")
    # Test whether an enemy aligned on the hypothetical shooter
    # matters more than the population of healthy opponents.
    profile = np.stack(
        [
            near * active,
            reach := reachable * aim,
            reach * hp,
            reach * gear,
            reach * cues[:, :, 1],
            reach * cues[:, :, 9],
            reach * x[:, :, 24],
            tactical,
            tactical * gear,
            tactical * (gun[:, I] == 1),
            tactical * hp,
            threat * near,
            allies * near,
        ],
        2,
    )
    delta = (profile[:, INCOMING] - profile[:, OUTGOING]) * available[:, :, :, None]
    best = delta.max(2) + delta.min(2)
    added = np.concatenate(
        [
            duel_delta,
            projected[:, :, [0, 1, 2, 3, 4, 8, 9, 10, 14, 15, 16, 17, 18, 19, 20]],
            delta.sum(2),
            best,
            summaries(punish),
            summaries(hit),
            summaries(tactical[:, OUTGOING]),
        ],
        2,
    )
    row = np.arange(len(r))[:, None]
    donor = 5 * peer[:, I] + peer[:, J] % 5
    assert valid[row, donor][valid].all()
    main = np.concatenate(
        [base0, x[:, :, [0, 2, 3, 9, 10, 16, 17, 22, 23, 24, 25]], cues[:, :, [0, 1, 6, 7, 8, 9]], weapons], 2
    )
    return main, added, donor


def labels(t):
    idx, _, k, l = sequences(read())
    l = l[k >= 0]
    np.testing.assert_array_equal(idx[k >= 0], t["i"])
    np.testing.assert_array_equal(k[k >= 0], t["k"])
    k = t["k"]
    # 0 trade, 1 repeat, 2 disjoint loss, 3 disjoint success, 4 no next gun.
    role = np.select([l < 0, J[l] == I[k], I[l] == I[k], J[l] // 5 == I[k] // 5], [4, 0, 1, 2], default=3)
    a, b = divmod(t["cell"], 5)
    n = a + b
    assert (n[l >= 0] > 0).all()
    return a, n, role


def states(role):
    # Legal responses for 1, 2 or 3 additional casualties, relative
    # to the opener. A trade and an unrelated loss each require a>=1.
    m, a, k = np.array(
        [
            (m, a, k)
            for m in range(1, 4)
            for a in range(m + 1)
            for k in range(5 if role else 1)
            if not role or k == 4 or (a if k % 2 == 0 else m - a) > 0
        ]
    ).T
    b = m - a
    diff = (a - b) * 0.5
    if role:
        linked = (k < 2).astype(float)
        impact = np.c_[
            diff, linked * 0.75, ((k == 0) * 1.0 - (k == 1)) * 0.5, ((k == 2) * 1.0 - (k == 3)) * 0.5, 0.25 * (k == 4)
        ]
        # Weak prior penalizes no-second-gun and long same-team runs.
        intercept = -2.5 * (k == 4) - 0.4 * abs(a - b)
    else:
        impact = diff[:, None]
        intercept = -0.4 * abs(a - b)
    return (m, a, b, k, impact, intercept)


def legal(c, table):
    m, a, b, k, _, _ = table
    val = (a <= c[:, 0, None]) & (b <= c[:, 1, None])
    if k.max() > 0:
        val &= (k == 4) | ((c[:, 1, None] > 0) & ((k < 2) | (c[:, 0, None] > 1)))
    return val


def train(x, c, labels, w, role):
    a, n, k = labels
    table = states(role)
    m, own, _, klass, impact, intercept = table
    val = legal(c, table) & (m == n[:, None])
    y = (n[:, None] == m) & (a[:, None] == own)
    if role:
        y &= k[:, None] == klass
    assert y.sum() == len(x) and (val[y]).all()
    obs = np.argmax(y, axis=1)
    center = x.mean(0)
    scale = x.std(0).clip(0.35)
    X = (x - center) / scale
    freq = w @ y
    penalty = 120
    factor = np.linalg.inv(np.linalg.cholesky(0.3 * (X.T @ X) + penalty * np.eye(X.shape[1]))).T
    count = len(m)
    sd = (freq + 4) ** -0.5
    row = np.arange(len(x))

    def loss(theta):
        beta = factor @ theta[count:].reshape(X.shape[1], -1)
        alpha = theta[:count] * sd
        logit = (X @ beta) @ impact.T + alpha + intercept
        logit[~val] = -np.inf
        peak = logit.max(1)
        q = np.exp(logit - peak[:, None])
        total = q.sum(1)
        risk = w @ (np.log(total) + peak - logit[row, obs])
        err = (q / total[:, None] - y) * w[:, None]
        di = (err.sum(0) + 2 * alpha) * sd
        db = factor.T @ (X.T @ (err @ impact) + penalty * beta)
        return risk + alpha @ alpha + penalty / 2 * (beta**2).sum(), np.r_[di, db.ravel()]

    out = minimize(
        loss,
        np.zeros(count + X.shape[1] * impact.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 90, "ftol": 1e-8},
    )
    assert out.success, out.message
    beta = (factor @ out.x[count:].reshape(X.shape[1], -1)) / scale[:, None]
    return beta, intercept + out.x[:count] * sd - (center @ beta) @ impact.T


def rank_role(split, r):
    from volleygrid16 import RUN, SAME, TRADE

    with np.load(OUT / f"replymix-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        orders = f["two"]
    rank = np.stack(
        [np.einsum("ijk,jk->ij", orders, mask.astype(float)) for mask in (TRADE, SAME, ~RUN & ~TRADE, RUN & ~SAME)],
        axis=2,
    )
    return rank / rank.sum(2, keepdims=True).clip(1e-100)


def predict(split, blocks=None):
    t, use, groups = inputs(split)
    with np.load(path(split, "volume")) as f:
        r = f["r"]
        np.testing.assert_array_equal(r, t["r"][use])
        law, pool, counts = f["law"].astype(float), f["pool"], f["counts"]
    main, added, donor = blocks or feature_blocks(t["r"])
    u = np.cumsum(use) - 1
    idx, k = t["i"], t["k"]
    c = main[idx, k, 1:3].astype(int) - [0, 1]
    a, n, role0 = labels(t)
    eligible = (n > 0) & (n <= 3)
    rank = rank_role(split, r)
    names = ["full", "direct", "wrong", "state", "rank"]
    forecast = {}
    for name in names:
        print(split, name, flush=True)
        alt = name == "wrong"
        mark = name != "direct"
        table = states(mark)
        m, own, other, klass, impact, _ = table
        delta = np.zeros_like(pool)
        delta[:, (base.LEFT + base.RIGHT >= 2) & (base.LEFT + base.RIGHT <= 4)] = -pool[
            :, (base.LEFT + base.RIGHT >= 2) & (base.LEFT + base.RIGHT <= 4)
        ]
        # Unchanged no-gun continuation. It can have multiple losses too.
        with np.load(path(split, "volume")) as f:
            no = f["no"]
        in_range = (base.LEFT + base.RIGHT >= 2) & (base.LEFT + base.RIGHT <= 4)
        delta[:, in_range] += no[:, in_range]
        branch = np.zeros((len(idx), 5))
        given = np.zeros((len(idx), 4))
        totals = np.zeros((len(r), 5))
        iw = main.shape[2]
        seen = main[idx, k]
        if name != "state":
            seen = np.c_[seen, added[idx, donor[idx, k] if alt else k]]
        for left, right in groups:
            tr = left[idx] & eligible
            beta, bias = train(seen[tr].astype(float), c[tr], (a[tr], n[tr], role0[tr]), t["w"][tr], mark)
            held = np.flatnonzero(right)
            for start in range(0, len(held), 384):
                test = held[start : start + 384]
                loc = u[test]
                pair, edge = np.where(law[loc, :, 1:4].sum(2) > 0)
                clock = test[pair]
                here = loc[pair]
                score = main[clock, edge] @ beta[:iw]
                if name != "state":
                    score += added[clock, donor[clock, edge] if alt else edge] @ beta[iw:]
                logits = score @ impact.T + bias
                logits[~legal(counts[here, edge], table)] = -np.inf
                opening = I[edge] // 5
                for v in range(1, 4):
                    sel = m == v
                    prob = logits[:, sel]
                    possible = law[here, edge, v] > 0
                    prob[~possible] = 0
                    p = softmax(prob, axis=1)
                    if name == "rank":
                        # Transport the predicted split inside each role
                        # to the old reply ranking, retaining non-gun mass.
                        role_index = klass[sel]
                        b = p @ np.eye(5)[role_index]
                        prior = rank[here, edge] * (b[:, :4] > 0)
                        remain = prior.sum(1, keepdims=True)
                        prior = np.where(remain > 0, prior * (1 - b[:, 4, None]) / remain.clip(1e-90), b[:, :4])
                        ratio = np.c_[prior / b[:, :4].clip(1e-90), np.ones(len(b))]
                        p *= ratio[:, role_index]
                        np.testing.assert_allclose(p.sum(1), 1, atol=1e-7)
                    ct = p @ np.eye(4)[own[sel]]
                    mass = law[here, edge, v, None]
                    if mark:
                        what = p @ np.eye(5)[klass[sel]]
                        np.add.at(totals, here, what * mass)
                    for side in (0, 1):
                        z = opening == side
                        order = 5 * np.arange(v + 1) + v - np.arange(v + 1)
                        cells = base.LOCATION[side, order]
                        delta[:, cells] += np.column_stack(
                            [np.bincount(here[z], (ct[z, col] * mass[z, 0]), minlength=len(r)) for col in range(v + 1)]
                        )
                    # Retrospective scoring only on the realized link and
                    # total. Does not enter the preceding integration.
                    keep = np.flatnonzero(np.isin(idx, test) & (n == v))
                    row = np.searchsorted(clock * 50 + edge, idx[keep] * 50 + k[keep])
                    np.testing.assert_array_equal(clock[row] * 50 + edge[row], idx[keep] * 50 + k[keep])
                    assert possible[row].all()
                    if mark:
                        branch[keep] = what[row]
                    given[keep] = ct[row]
        q = pool + delta
        np.testing.assert_allclose(delta @ np.eye(11)[base.LEFT + base.RIGHT], 0, atol=2e-7)
        assert q.min() > -1e-9
        forecast[name] = q
        forecast[name + "_given"] = given[use[idx] & eligible]
        if mark:
            forecast[name + "_roles"] = branch[use[idx] & eligible]
            forecast[name + "_all"] = totals
    np.savez(path(split, "result"), r=r, pool=pool, **forecast)


def evaluate(split, d, t):
    from crestcount16 import path as prior

    with np.load(path(split, "result")) as f:
        z = dict(f)
    r = z["r"]
    frame = d.iloc[r]
    loc = np.searchsorted(t["r"], r)
    np.testing.assert_array_equal(t["r"][loc], r)
    with np.load(prior(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        gun, price = f["gun"], f["price"]
    with np.load(base.path(split)) as f:
        np.testing.assert_allclose(f["old"], gun, atol=2e-6)
        pool_given = (f["given_old"] + f["given_full"]) * 0.5
    controls = ["full", "direct", "wrong", "state", "rank"]
    bank = {k: z[k] for k in controls + ["pool"]}
    bank["old"] = gun
    bank["rank_blend"] = 0.5 * (z["rank"] + z["full"])
    bank["half"] = (z["full"] + z["pool"]) * 0.5
    two = (base.LEFT + base.RIGHT) == 2
    for name in ("full", "rank"):
        bank[name + "_two"] = np.where(two, z[name], z["pool"])
        bank[name + "_later"] = np.where(~two, z[name], z["pool"])
    id_ = t["actual"][loc]
    y = np.eye(36)[id_]
    sign = np.eye(3)[np.sign(base.RIGHT - base.LEFT) + 1]
    margin = np.eye(11)[5 + base.RIGHT - base.LEFT]
    score = {}
    wins = {}
    for key, p in bank.items():
        err = p - y
        score[key] = dict(
            count=(err**2).sum(1),
            direction=((err @ sign) ** 2).sum(1),
            margin=((err @ margin) ** 2).sum(1),
            swing=(err @ ((base.RIGHT - base.LEFT >= 2) | (base.LEFT - base.RIGHT >= 2))) ** 2,
        )
        # Keep prior identity prices unchanged. Where gun assigned no
        # mass use its normalized support as in crestblend.
        v = p * (gun > 0)
        win = (v * price).sum(1) / v.sum(1)
        wins[key] = dict(win=(win - frame.win.to_numpy()) ** 2)
    rows = []

    def compare(scope, fr, loss, w):
        keyed = {("original" if k == "pool" else k): v for k, v in loss.items()}
        result = base.paired(split, scope, fr, keyed, w)
        rows.extend(
            [
                {**p, "ref": "pool" if p["ref"] == "original" else p["ref"]}
                for p in result
                if not p["ref"].endswith(("_later", "_two"))
            ]
        )
        if "half" in loss:
            pair = base.paired(split, scope, fr, {"original": loss["pool"], "full": loss["half"]}, w)
            rows.extend([{**p, "ref": "pool", "model": "half"} for p in pair])
            for method in ("rank", "rank_blend", "full_two", "full_later", "rank_two", "rank_later"):
                if method in loss:
                    pair = base.paired(split, scope, fr, {"original": loss["pool"], "full": loss[method]}, w)
                    rows.extend([{**p, "ref": "pool", "model": method} for p in pair])

    compare("all", frame, score, np.ones(len(r)))
    compare("all", frame, wins, weights(frame))
    # Role branch over forecasts on all clocks. Event requires two to
    # four total deaths and at least one opposing gun kill.
    a, n, role = labels(t)
    eligible = (n > 0) & (n <= 3)
    picked = np.isin(t["i"], loc)
    selected = picked & eligible
    ids = np.searchsorted(loc, t["i"][selected])
    weights0 = t["w"][selected]
    case = role[selected]
    cases = np.zeros((len(r), 5))
    np.add.at(cases, (ids, case), weights0)

    def errors(diff):
        return dict(
            roles=(diff**2).sum(1),
            trade=diff[:, 0] ** 2,
            repeat=diff[:, 1] ** 2,
            separate_loss=diff[:, 2] ** 2,
            separate_success=diff[:, 3] ** 2,
            no_gun_reply=diff[:, 4] ** 2,
            first_side_again=(diff[:, 1] + diff[:, 3]) ** 2,
        )

    methods = ["full", "wrong", "state", "rank"]
    for name in methods:
        np.testing.assert_allclose(z[name + "_all"].sum(1), z["full_all"].sum(1), atol=1e-8)
        np.testing.assert_allclose(z[name + "_roles"].sum(1), 1.0, atol=1e-8)
    loss = {name: errors(z[name + "_all"] - cases) for name in methods}
    compare("all", frame, loss, np.ones(len(r)))
    # Given the amount and first edge, compare team allocation directly.
    observed = np.eye(4)[a[selected]]
    counts = n[selected]
    opening = I[t["k"][selected]] // 5
    labels0 = base.LOCATION[opening[:, None], (5 * np.arange(4) + counts[:, None] - np.arange(4)).clip(0, 29)]
    q0 = np.take_along_axis(pool_given[eligible[picked]], labels0, axis=1) * (np.arange(4) <= counts[:, None])
    q0 /= q0.sum(1, keepdims=True)
    alloc = {name: z[name + "_given"] for name in controls}
    alloc.update(pool=q0, half=(q0 + alloc["full"]) * 0.5, rank_blend=0.5 * (alloc["full"] + alloc["rank"]))
    flip = 2 * np.arange(4) > counts[:, None] + 1
    loss = {
        name: dict(allocation=((p - observed) ** 2).sum(1), reversal=(((p - observed) * flip).sum(1)) ** 2)
        for name, p in alloc.items()
    }
    roles = {name: errors(z[name + "_roles"] - np.eye(5)[case]) for name in methods}
    for label, m in {"given": ids >= 0, "second": counts == 1, "third_plus": counts >= 2}.items():
        for group in (loss, roles):
            subset = {key: {name: x[m] for name, x in vals.items()} for key, vals in group.items()}
            compare(label, frame.iloc[ids[m]], subset, weights0[m])
    if split == "strict":
        for role_id, role_name in enumerate(["trade", "repeat", "separate_loss", "separate_success", "no_second_gun"]):
            keep = role_id == case
            first_won = frame.win.to_numpy()[ids] == (1 - opening)
            rows.append(
                dict(
                    split=split,
                    scope="realized",
                    task=role_name,
                    n=weights0[keep].sum(),
                    first_win=np.average(first_won[keep], weights=weights0[keep]),
                    lose_ground=np.average((2 * a[selected] > counts)[keep], weights=weights0[keep]),
                    fall_behind=np.average((2 * a[selected] > counts + 1)[keep], weights=weights0[keep]),
                )
            )
        for role_id, role_name in enumerate(["trade", "repeat"]):
            for name in methods:
                p = z[name + "_all"][:, role_id]
                for cut in (0.10, 0.20):
                    mask = p >= cut
                    if not mask.any():
                        continue
                    rows.append(
                        dict(
                            split=split,
                            scope="alert",
                            task=role_name,
                            model=name,
                            n=mask.sum(),
                            hits=cases[mask, role_id].sum(),
                            expected=p[mask].mean(),
                            threshold=cut,
                            realized=cases[mask, role_id].mean(),
                        )
                    )
    return rows


def score():
    t = base.outcomes()
    d = development()[0]
    df = pd.DataFrame([row for split in SPLITS for row in evaluate(split, d, t)])
    df.to_csv(OUT / "shoretail.csv", index=False, float_format="%.11f")
    print(
        df.query("split=='strict' and scope=='all' and ref in ['pool','state','wrong','direct'] and model=='full'")[
            ["scope", "task", "ref", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="reuse reconstructed volume, refit only allocations")
    args = parser.parse_args()
    if not args.score:
        for s in [args.split] if args.split else SPLITS:
            if not args.refresh:
                volume(s)
            predict(s)
    if not args.split:
        score()
