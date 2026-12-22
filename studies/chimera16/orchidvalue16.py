"""Orchid. Price competing damage, conversion and survival after a kill.

Primary before scoring: add half the estimated round-value residual of
all surviving shooters' first HP outcomes to Magnolia Challenge. Use all
10,255 active development gun kills. Fit within the legal training rounds
of each outer fold. Obtain equivalent observed role totals from the event
log and project out what is already explained by the same inputs as the
direct win model. Fit a ridge-linear correction to the direct probability,
weighted by its logistic variance. Use only held Nectar Chain probabilities
to integrate this additive change. No product assumption across players
and no held predictions enter training.

Each live shooter who fires and has a unique first opposing firearm HP
target within three seconds can fail to convert, have a teammate kill that
target, or personally kill the target by then. Separate alive and dead
shooters at three seconds or round end in each case. These counts can
include multiple contributors to the same kill. Separate four roles:
the original killer, their allies, opponents targeting that killer,
and opponents targeting other allies. Include the no-HP and no-shot cases
as zero contribution, never as exclusions. A quiet assist, earlier fire
and later death need not reflect coordination or actual perception.

Compare personal returns and the original killer only, other fights only,
pooling the survival outcomes, ignoring non-personal finishes and pooling
allies with the killer. Peer takes a different living ally as the focal
player when possible in the held actor and target roles only. Direct and
Parallel replace the held probabilities, holding the price map fixed.
First is one eligible kill per round, tie by row order. Equal clock weight.
Series intervals for fixed predictions omit model selection uncertainty.
Development refits have overlapping samples. No causal interpretation.

Exploratory controls after the primary. Credit uses only the two team
totals for a shooter personally killing their first HP target. Contact
counts first HP participants without requiring the kill. Cross uses the
Iris held two-second all-cause death totals on the same clocks. Two_clocks
combines both Credit and Cross in a single fit. Capped scales the personal
kill mass down proportionally if several shooters together exceed one
expected kill against a specific target, leaving all other counts alone.
Marginals do not form a coherent distribution of complete team outcomes.
Neural is Nectar's own auxiliary T-win head and Head_blend is an equal
blend with Challenge. Chain_finish applies the primary adjustment directly
to Jasmine Finish. Unscaled uses the entire unshrunk correction. Equal_round
reweights held clocks inversely by eligible kills per round for scoring only.

Named weights predicted personal finishes by the particular target's resource,
objective status, ready pressure and immediate exposure, plus corresponding
shooter-weighted terms for any and surviving finishes. Center each player's
descriptors among that side's survivors. Swapped cycles the descriptors among
living teammates at inference. This tests whether the player assignment matters
beyond team totals. After excluding the first clock from each round, Later
reports all remaining eligible kills. Crowd needs at least two live actors
on each side. The visibility and tactical estimates remain spectator proxies.

Additional sensitivity. Split the two team finish totals by whether the
shooter's first firearm discharge after the observed kill occurs in ticks
1..63 or 64..192. These are first shot times, not damage times. Early,
Late and Timing use only the first, last, or both groups respectively.
Strict sensitivity checks replace Chain with Nectar's earlier fitted
variants, changing its cue history (Quiet, Delayed, Signal_peer and
Teamcue), movement (Still), or support (Lane, Wrong). Keep direct
predictors and prices frozen. These changes affect just the projected
attribution, not every input of the composite round predictor.
"""

import numpy as np
import pandas as pd
from magnoliavalue16 import (
    OUT,
    classes,
    design,
    evaluate,
    exposure,
    first,
    fit,
    hazard,
    intercept,
    predictors,
    read,
    rotate,
)
from scipy.special import expit


def observed(z):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(z["r"])
    dead = np.full((n, 10), 193)
    lag = np.full((n, 50), 193)
    lethal = lag.copy()
    shot = np.full((n, 10), 193)
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    for k in np.flatnonzero(z["active"]):
        _, tick, i, j, gun, kind, hp = ev[lo[k] : hi[k]].T
        dt = tick - z["tick"][k]
        future = (dt > 0) & (dt <= 192)
        ok = (i >= 0) & (gun > 0)
        valid = ok & (j >= 0) & (i // 5 != j // 5)
        pair = i * 5 + j % 5
        for a, b, test in [
            (shot, i, ok & (kind == 2)),
            (lag, pair, valid & (kind == 0) & (hp > 0)),
            (lethal, pair, valid & (kind == 1)),
            (dead, j, (kind == 1) & (j >= 0)),
        ]:
            use = future & test
            np.minimum.at(a[k], b[use], dt[use])
    dmg = lag.reshape(n, 10, 5)
    when = dmg.min(2)
    one = (dmg == when[:, :, None]).sum(2) == 1
    who = dmg.argmin(2)
    actor = np.arange(10)
    row = np.arange(n)[:, None]
    enemy = 5 * (actor < 5) + who
    live = z["x"][:, 1, :, 5] > 0
    assert not (one & (~live | ~live[row, enemy])).any()
    assert not (one & (shot > 192)).any()
    finish = lethal[row, actor * 5 + who] <= 192
    together = lethal.reshape(n, 2, 5, 5).min(2)[row, actor // 5, who] <= 192
    role = 2 * np.where(finish, 2, together.astype(int)) + (dead <= 192)
    a, b = np.where(one)
    outcome = np.zeros((n, 10, 5, 6))
    outcome[a, b, who[a, b], role[a, b]] = 1
    print("first HP outcomes", np.bincount(role[one]), "same target by team", np.sum(together & one), flush=True)
    return outcome, relative((dead <= 128), z["i"]), shot


def groups(q, slot):
    n = len(q)
    actor = np.arange(10)
    own = actor // 5 == slot[:, None] // 5
    killer = actor == slot[:, None]
    r = np.arange(n)
    total = q.sum(2)
    focus = total[r, slot]
    allied = (total * (own & ~killer)[:, :, None]).sum(1)
    back = (q[r, :, slot % 5] * ~own[:, :, None]).sum(1)
    out = (total * ~own[:, :, None]).sum(1) - back
    p = np.stack([focus, allied, back, out], axis=1)
    np.testing.assert_allclose(p.sum(1), total.sum(1), atol=1e-7)
    return p


def load(z, s, key, ix, timed=False):
    with np.load(OUT / f"nectarnet-{s}-{key}-local.npz") as f:
        np.testing.assert_array_equal(f["idx"], ix)
        np.testing.assert_array_equal(f["kills"], z["kills"][ix])
        prob = f["pred"][:, :-1].astype(float).reshape(-1, 10, 156)
    live = z["x"][ix, 1, :, 5] > 0
    np.testing.assert_allclose(prob.sum(2), live, atol=3e-6)
    q = prob[:, :, :155].reshape(-1, 10, 5, 31)[:, :, :, :30].reshape(-1, 10, 5, 5, 6).sum(2)
    if timed:
        early = prob[:, :, :155].reshape(-1, 10, 5, 31)[:, :, :3, :30].reshape(-1, 10, 3, 5, 6).sum(2)
        return q, early
    return q


def components(p):
    return dict(
        chain=p,
        personal=p[:, [0, 2]],
        other=p[:, [1, 3]],
        pooled=p.reshape(len(p), 4, 3, 2).sum(3),
        finish_only=p[:, :, 4:],
        team=p.reshape(len(p), 2, 2, 6).sum(2),
    )


def cross(z, s, ix):
    with np.load(OUT / f"irisnet-{s}-cross-local.npz") as f:
        np.testing.assert_array_equal(f["idx"], ix)
        np.testing.assert_array_equal(f["kills"], z["kills"][ix])
        probs = f["pred"][:, :1024].astype(float)
    probs /= probs.sum(1, keepdims=True)
    states = ((np.arange(1024)[:, None] >> np.arange(9, -1, -1)) & 1).astype(float)
    expected = probs @ states
    assert (expected[z["x"][ix, 1, :, 5] <= 0] < 1e-5).all()
    return relative(expected, z["i"][ix])


def relative(dead, hero):
    own = np.arange(10) // 5 == hero[:, None] // 5
    return np.c_[(dead * ~own).sum(1), (dead * own).sum(1)]


def extension(p, cross):
    team = p.reshape(len(p), 2, 2, 6).sum(2)
    credit = team[:, :, 4:].sum(2)
    return dict(credit=credit, contact=team.sum(2), cross=cross, two_clocks=np.c_[credit, cross])


def urgency(z):
    x = z["x"][:, 1]
    live = x[:, :, 5] > 0
    kit = np.load(OUT / "dahliavalue-items-local.npz")
    np.testing.assert_array_equal(kit["kills"], z["kills"])
    c4, drawn, zone, tool = kit["fields"].transpose(2, 0, 1)
    kit.close()
    post = z["plant"][:, None]
    task = np.where(post, tool | (x[:, :, 12] > 0), c4 | (drawn & zone))
    ready = (z["weapon"][:, 1] != "") & (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    g = z["geom"][:, 1]
    enemy = np.arange(10)[None, :, None] // 5 != np.arange(10)[None, None, :] // 5
    fire = g[:, :, :, 6] * enemy * ready[:, :, None]
    pressure = fire.max(2)
    danger = fire.max(1)
    resource = np.sqrt(x[:, :, 5].clip(0, 100) / 100) * (0.5 + 0.5 * (x[:, :, 7] / 5000).clip(0, 1))
    mat = np.stack([resource, task, pressure, danger], axis=2) * live[:, :, None]
    p = mat.reshape(len(x), 2, 5, 4)
    center = p.sum(2, keepdims=True) / live.reshape(len(x), 2, 5, 1).sum(2, keepdims=True).clip(1)
    return (p - center).reshape(len(x), 10, 4) * live[:, :, None]


def named(q, prior, actor):
    n = len(q)
    enemy = np.arange(10) // 5 != actor[:, None] // 5
    self_finish = q[:, :, :, 4:].sum(3)
    clean = q[:, :, :, 4].sum(2)
    loss = self_finish.reshape(n, 2, 5, 5).sum(2)[:, ::-1].reshape(n, 10)
    credited = self_finish.sum(2)

    def summarize(played):
        weighted = prior * played[:, :, None]
        return np.c_[(weighted * enemy[:, :, None]).sum(1), (weighted * ~enemy[:, :, None]).sum(1)]

    return np.c_[relative(loss, actor), summarize(loss), summarize(credited), summarize(clean)]


def onsets(total, early, idx):
    def count(block):
        # Positive own shot conversions, relative returns opposite.
        credit = block[..., 4:].sum((2, 3))
        return relative(credit, idx)[:, ::-1]

    short = count(early)
    long = count(total) - short
    return dict(early=short, late=long, timing=np.c_[short, long])


def panel(z, observed, loss, shot, raw, control, s):
    with np.load(OUT / f"jasminevalue-{s}-local.npz") as f:
        ix = f["idx"]
        finish = f["finish"]
        np.testing.assert_array_equal(z["kills"][ix], f["kills"])
    r = z["r"]
    with np.load(OUT / "islegrid-local.npz") as f:
        j = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][j], r)
        train = f[s + "_train"][:, j]
        test = f[s + "_test"][:, j]
    np.testing.assert_array_equal(ix, np.flatnonzero(z["active"] & test.any(0)))
    np.testing.assert_array_equal(train, z["train"][s])
    y = classes(z)
    prior = exposure(z, y)
    grid = np.stack([exposure(z, np.full(len(y), k)) for k in range(5)], 1)
    own = z["i"][ix]
    peer = rotate(z["x"][ix, 1, :, 5] > 0)[np.arange(len(ix)), own]
    qc, earlier = load(z, s, "chain", ix, True)
    estimates = components(groups(qc, own))
    estimates["peer"] = groups(qc, peer)
    estimates.update(extension(estimates["chain"], cross(z, s, ix)))
    # For a named opponent at most one shooter can be assigned a gun kill.
    sum_credit = qc[..., 4:].reshape(len(ix), 2, 5, 5, 2).sum((2, 4))
    scale = np.maximum(sum_credit, 1.0)[:, :, None, :, None]
    capped = qc.copy().reshape(len(ix), 2, 5, 5, 6)
    capped[..., 4:] /= scale
    estimates["capped"] = groups(capped.reshape(qc.shape), own)
    print("excess named conversion", s, (sum_credit > 1).any((1, 2)).sum(), sum_credit.max(), flush=True)
    with np.load(OUT / f"nectarnet-{s}-chain-local.npz") as f:
        direct_head = f["pred"][:, -1].astype(float)
    choices = ["direct", "parallel"]
    if s == "strict":
        choices += ["quiet", "delayed", "signal_peer", "teamcue", "still", "lane", "wrong"]
    for key in choices:
        estimates[key] = groups(load(z, s, "peer" if key == "signal_peer" else key, ix), own)
    estimates.update(onsets(qc, earlier, own))
    signs = z["sign"]
    win = z["frame"].win.to_numpy(float)
    won = np.where(signs > 0, win, 1 - win)
    identities = urgency(z)
    realized = components(groups(observed, z["i"]))
    realized.update(onsets(observed, observed * (shot < 64)[:, :, None, None], z["i"]))
    realized["named"] = named(observed, identities, z["i"])
    estimates["named"] = named(qc, identities[ix], own)
    swapped = rotate(z["x"][ix, 1, :, 5] > 0)
    estimates["swapped"] = named(qc, identities[ix][np.arange(len(ix))[:, None], swapped], own)
    realized.update(extension(realized["chain"], loss))
    marked = np.zeros(len(ix))
    base = np.zeros(len(ix))
    shift = np.zeros(len(ix))
    contribution = {k: np.zeros(len(ix)) for k in estimates}
    for tr, te in zip(train, test, strict=True):
        keep = te[ix]
        if not keep.any():
            continue
        u = tr & z["active"]
        v = ix[keep]
        marked[keep] += 1
        assert not np.intersect1d(r[u], r[v]).size
        m = intercept(design(control, u))
        a = m[u]
        b = m[v]
        beta = fit(a, won[u], 180)
        p = expit(a @ beta)
        q = expit(b @ beta)
        base[keep] = q
        # Reproduce Magnolia without importing any of its held outputs into training.
        mu = prior[u].mean(0)
        sd = prior[u].std(0).clip(0.05)
        other = fit(np.c_[a, (prior[u] - mu) / sd], won[u], 180)
        conditional = expit((b @ other[:-10])[:, None] + ((grid[v] - mu) / sd) @ other[-10:])
        w = hazard(intercept(design(raw["challenge"], u)), y, u, v)
        shift[keep] = (conditional * w).sum(1) - q
        # Partial out direct predictors in the local weighted linear model.
        weight = p * (1 - p)
        eye = np.eye(a.shape[1]) * 180
        eye[0, 0] = 0
        lhs = a.T @ (weight[:, None] * a) + eye
        for key, events in realized.items():
            f = events[u].reshape(len(a), -1)
            scale = f.std(0).clip(0.08)
            f = f / scale
            projection = np.linalg.solve(lhs, a.T @ (weight[:, None] * f))
            centered = f - a @ projection
            ridge = np.eye(f.shape[1]) * 100
            effect = np.linalg.solve(centered.T @ (weight[:, None] * centered) + ridge, centered.T @ (won[u] - p))
            for model in (
                [key, "peer", *choices, "capped"]
                if key == "chain"
                else (["named", "swapped"] if key == "named" else [key])
            ):
                forecast = estimates[model][keep].reshape(len(b), -1) / scale
                contribution[model][keep] = q * (1 - q) * ((forecast - b @ projection) @ effect)
    np.testing.assert_array_equal(marked, 1)
    orient = signs[ix]

    def clip(x):
        return x.clip(0.001, 0.999)

    challenge = clip(finish + 0.5 * orient * shift)
    if s == "strict":
        np.testing.assert_allclose(((win[ix] - challenge) ** 2).mean(), 0.130089577, atol=1e-8)
    bank = {k: clip(challenge + orient * p * 0.5) for k, p in contribution.items()}
    bank.update(
        challenge=challenge,
        finish=finish,
        matched=np.where(orient > 0, base, 1 - base),
        added=np.where(orient > 0, clip(base + contribution["chain"]), 1 - clip(base + contribution["chain"])),
    )
    bank.update(
        unscaled=clip(challenge + orient * contribution["chain"]),
        chain_finish=clip(finish + 0.5 * orient * contribution["chain"]),
        neural=direct_head,
        head_blend=0.5 * (challenge + direct_head),
    )
    return ix, bank, estimates


def main():
    z = read()
    raw, control = predictors(z)
    q, loss, shot = observed(z)
    truth = groups(q, z["i"])
    rows = []
    for s in ["strict", "teams", "maps", "extra"]:
        ix, bank, est = panel(z, q, loss, shot, raw, control, s)
        scopes = dict(
            all=np.arange(len(ix)), equal_round=np.arange(len(ix)), first=first(z["r"][ix], z["tick"][ix], -ix)
        )
        scopes["later"] = np.setdiff1d(scopes["all"], scopes["first"])
        if s == "strict":
            scopes.update(
                post=np.flatnonzero(z["plant"][ix]),
                pre=np.flatnonzero(~z["plant"][ix]),
                crowd=np.flatnonzero((z["left"][ix] > 1) & (z["right"][ix] > 1)),
            )
        for key, g in scopes.items():
            tests = [
                ("challenge", "chain"),
                ("matched", "added"),
                ("personal", "chain"),
                ("pooled", "chain"),
                ("peer", "chain"),
            ]
            if key == "all":
                tests += [("challenge", k) for k in ["personal", "other", "pooled", "team", "finish_only"]] + [
                    (k, "chain") for k in ["other", "direct", "parallel", "team", "finish_only"]
                ]
            if key in ("all", "first", "equal_round"):
                tests.extend(
                    [
                        ("challenge", k)
                        for k in ["credit", "contact", "cross", "two_clocks", "unscaled", "chain_finish", "head_blend"]
                    ]
                )
                tests.extend([(k, "chain") for k in ["credit", "cross", "capped", "two_clocks", "head_blend"]])
            if key in ("all", "first", "later", "crowd"):
                tests.extend([("challenge", "named"), ("credit", "named"), ("swapped", "named")])
            if key == "all":
                tests.extend([("challenge", k) for k in ["early", "late", "timing"]])
                tests.extend([(k, "timing") for k in ["early", "late", "credit"]])
                if s == "strict":
                    tests.extend(
                        [(k, "chain") for k in ["quiet", "delayed", "signal_peer", "teamcue", "still", "lane", "wrong"]]
                    )
            weights = np.ones(len(g))
            if key == "equal_round":
                ids = z["r"][ix[g]]
                weights = 1.0 / np.bincount(ids)[ids]
                weights /= weights.mean()
            frame = z["frame"].iloc[ix[g]].reset_index(drop=True)
            start = len(rows)
            evaluate(
                rows,
                s,
                "kill",
                key,
                frame,
                frame.win.to_numpy(float),
                {k: a[g] for k, a in bank.items()},
                tests,
                weights,
                task="win",
            )
            result = rows[start]
            print(s, key, len(g), *(round(result[k], 8) for k in ["base", "score", "gain", "low", "high"]), flush=True)
        if s == "strict":
            for b in np.argsort(-abs(bank["chain"] - bank["challenge"]))[:5]:
                j = ix[b]
                print(
                    "case",
                    z["kills"][j],
                    z["frame"]["map"].iat[j],
                    z["frame"]["round"].iat[j],
                    z["frame"].win.iat[j],
                    bank["challenge"][b],
                    bank["chain"][b],
                    est["chain"][b, :, 4].round(2),
                    truth[j, :, 4],
                )
    pd.DataFrame(rows).to_csv(OUT / "orchidvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
