"""Does the return kill matter to round value? Development only.

First reproduce the held direct and five-outcome grovespace win
forecasts on every observation. Replace its conditional hazard by the
GPU first-kill hazard. Then train the same direct model with 17 branches,
one outside, four first timing-side states times four replies. Compare
to substituting training-set frequencies of replies within each first
state. Transfer retains the old first-pair probabilities and uses the
new conditional reply distribution for that same pair. The reversed
control swaps continuation and the two types of opposing response in
aggregate, preserving no-reply mass. Named adds whether C4 was involved
and whether the immediately preceding shooter was killed.

All branches use realized future outcomes in training only. Sum out
all possible events on held samples. Uncertainty resamples development
series at fixed forecasts. All clocks share equal weight to recover
grovespace, even if they come from the same round. No causal claims.
"""

import argparse

import numpy as np
import pandas as pd
from deltarole16 import inputs
from estuaryrole16 import core
from grovespace16 import features, read
from grovespace16 import path as previous
from havengrid16 import FILE, SPLITS, I, J
from havennet16 import KEYS, path
from history16 import OUT, development, load_forecasts
from inletrole16 import fit, intercept, norm
from scipy.special import expit
from tidetail16 import intervals
from volleyfirst16 import folds


def aggregate(v):
    return v.reshape(len(v), 2, 2, 25, 4).sum(3).reshape(len(v), 4, 4)


def full(p):
    flat = p.reshape(len(p), -1)
    return np.c_[1 - flat.sum(1), flat]


def layout():
    first = np.c_[1.75 * np.eye(5), [0, 4, -4, 4, -4]]
    origin = np.r_[0, np.repeat(np.arange(1, 5), 4)]
    direction = np.array([0, 1, -1, 1, -1])[origin]
    reply = np.r_[0, np.tile(np.arange(4), 4)]
    side = direction * np.array([0, 1, -1, -1])[reply]
    table = np.c_[first[origin], 4 * side, 1.5 * np.eye(17), 1.75 * np.eye(4)[reply], direction * (reply == 2)]
    return first, table


def fit_values(d, h, t, g, r, split, branch, reply):
    raw, base, *_ = features(d, h, t, g)
    _, _, _, action, _, cues, forward, _, _, lateral = inputs(d, h, t)
    generic, match = action[:2]
    sign = np.where(t["s"] < 5, 1.0, -1.0)
    winner = d.win.to_numpy(float)
    use0, groups = folds(d, np.arange(len(d)), len(load_forecasts()[0]), split)
    use = use0[r]
    place = np.cumsum(use) - 1
    first, table = layout()
    category = np.where(branch == 0, 0, 1 + 4 * (branch - 1) + reply)
    with np.load(previous(split)) as f:
        np.testing.assert_array_equal(f["r"], r[use])
        old = {k: f[k] for k in ["direct", "threat_first", "threat_price", "terminal", "threat_static", "hazard"]}
    prices = np.full((use.sum(), 17), np.nan)
    freq = np.full((use.sum(), 4, 4), np.nan)
    named = np.full((use.sum(), 17), np.nan)
    slopes = np.full((use.sum(), 3), np.nan)
    live = t["x"][:, -1, :, 5] > 0
    carry = t["x"][:, -1, :, 15] > 0
    own = carry[:, I]
    lost = carry[:, J]
    prev = t["s"][:, None] == J
    role = np.stack([own, lost, prev], axis=-1).astype(float) * 1.75
    pos = np.zeros(len(t["r"]), int)
    inside = np.where(branch != 0)[0]
    pos[inside] = 5 * g["shooter"][inside] + g["victim"][inside] % 5
    assert live[inside, I[pos[inside]]].all()
    actual = role[np.arange(len(r)), pos] * (branch > 0)[:, None]
    for step, (left, right) in enumerate(groups):
        a, b = left[r], right[r]
        if not b.any():
            continue
        idx = place[b]
        train = raw[left]
        mu = train.mean(0)
        sd = train.std(0).clip(0.05)
        coef = fit(intercept((train - mu) / sd), winner[left], 120)
        prior = intercept(((base - mu) / sd).clip(-8, 8)) @ coef

        def std(x, a=a):
            return norm(x, a).clip(-5, 5)

        body = (
            np.c_[
                np.ones(len(r)),
                prior * sign,
                sign,
                0.45 * std(base) * sign[:, None],
                0.36 * std(generic),
                0.28 * std(match),
                0.14 * std(cues),
                0.1 * std(lateral),
                0.16 * std(forward),
            ]
            * sign[:, None]
        )
        y = winner[r[a]]
        direct = fit(body[a], y, 100, prior[a])
        np.testing.assert_allclose(expit(body[b] @ direct + prior[b]), old["direct"][idx], atol=1e-7)

        def surface(code, labels, extra=None, a=a, b=b, y=y, body=body, prior=prior):
            x = np.c_[body[a], code[labels[a]]]
            if extra is not None:
                x = np.c_[x, extra[a]]
            beta = fit(x, y, 100, prior[a])
            width = body.shape[1]
            offset = prior[b] + body[b] @ beta[:width]
            end = width + code.shape[1]
            return offset[:, None] + code @ beta[width:end], beta[end:]

        initial, _ = surface(first, branch)
        np.testing.assert_allclose(expit(initial), old["threat_price"][idx], atol=1e-7)
        prices[idx] = expit(surface(table, category)[0])
        named[idx], slopes[idx] = surface(table, category, actual)
        counts = np.bincount(category[a], minlength=17)[1:].reshape(4, 4) + 1
        freq[idx] = counts / counts.sum(-1, keepdims=True)
        if step % 20 == 0:
            print(split, step, flush=True)
    return use, old, prices, freq, named, slopes, role[use]


def build(split):
    d, h = development()[:2]
    t = core()
    g = read()
    r = t["r"]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"])
        reply = f["reply"]
    use, old, prices, freq, named, slopes, role = fit_values(d, h, t, g, r, split, g["branch"], reply)
    held = r[use]
    with np.load(OUT / f"fordrole-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], held)
        hazard = f["q_hazard"][:, :, I, J]

    def reduce(q):
        return q.reshape(len(held), 2, 2, 25).sum(3).reshape(-1, 4)

    original = full(reduce(hazard))
    np.testing.assert_allclose(original, old["hazard"])
    out = {k: old[k] for k in ["direct", "threat_first", "terminal", "threat_static"]}
    out["linear_reply"] = (full(original[:, 1:, None] * freq) * prices).sum(1)
    for key in KEYS:
        with np.load(path(split, key)) as f:
            np.testing.assert_array_equal(held, f["r"])
            np.testing.assert_array_equal(t["tick"][use], f["tick"])
            detail = f["detail"].astype(float)
            q = f["q200"][:, 0].astype(float)
            j = aggregate(detail)
            np.testing.assert_allclose(f["joint200"], j, atol=2e-7)
            for step in (40, 100, 200):
                p = full(reduce(f["q" + str(step)][:, 0].astype(float)))
                out[f"{key}{step}"] = (old["threat_price"] * p).sum(1)
                out[f"{key}_joint{step}"] = (prices * full(f["joint" + str(step)].astype(float))).sum(1)
        if key != "linked":
            continue
        # Recover the predicted conditional reply by pair and bin.
        cond = detail / detail.sum(-1, keepdims=True).clip(min=1e-18)
        trans = aggregate(hazard[:, :, :, None] * cond)
        np.testing.assert_allclose(trans.sum(2), original[:, 1:], atol=1e-7)
        out["transfer"] = (prices * full(trans)).sum(1)
        out["flat"] = (prices * full(reduce(q)[:, :, None] * freq)).sum(1)
        flipped = j.copy()
        flipped[:, :, 1] = j[:, :, 2] + j[:, :, 3]
        flipped[:, :, 2:] = j[:, :, 1, None] * freq[:, :, 2:] / freq[:, :, 2:].sum(2, keepdims=True)
        np.testing.assert_allclose(flipped.sum(2), j.sum(2))
        out["flip"] = (prices * full(flipped)).sum(1)
        amount = (role * slopes[:, None, :]).sum(2)
        payoff = named[:, 1:].reshape(len(held), 2, 2, 1, 4) + amount.reshape(len(held), 1, 2, 25, 1)
        out["named"] = expit(named[:, 0]) * (1 - detail.sum((1, 2, 3))) + (
            detail * expit(payoff.reshape(detail.shape))
        ).sum((1, 2, 3))
    out["blend"] = (out["threat_first"] + out["linked200"]) / 2
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(OUT / f"havenvalue-{split}-local.npz", r=held, tick=t["tick"][use], **out, prices=prices, freq=freq)


def score():
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        grid = {k: f[k] for k in ["near", "held", "r", "tick", "blind"]}
    for split in SPLITS:
        with np.load(OUT / f"havenvalue-{split}-local.npz") as f:
            bank = {k: f[k] for k in f if k not in ["prices", "freq"]}
        r = bank.pop("r")
        idx = np.searchsorted(grid["r"], r)
        np.testing.assert_array_equal(grid["r"][idx], r)
        np.testing.assert_array_equal(grid["tick"][idx], bank.pop("tick"))
        frame = d.iloc[r]
        y = frame.win.to_numpy(float)
        held = grid["held"][idx]
        near = grid["near"][idx]
        loss = {k: (p - y) ** 2 for k, p in bank.items()}
        checks = [
            ("threat_first", k)
            for k in [
                "linked40",
                "linked100",
                "linked200",
                "linked_joint200",
                "named",
                "blend",
                "transfer",
                "linear_reply",
            ]
        ]
        checks.extend(
            [
                (k, "linked200")
                for k in [
                    "direct",
                    "terminal",
                    "threat_static",
                    "single200",
                    "peer200",
                    "back200",
                    "wrong200",
                    "quiet200",
                ]
            ]
        )
        checks.extend(
            [
                (k, "linked_joint200")
                for k in ["direct", "linked200", "flat", "flip", "named", "peer_joint200", "wrong_joint200"]
            ]
        )
        checks.append(("linear_reply", "transfer"))
        for scope, keep in dict(all=r >= 0, near=near, far=held & ~near, blind=grid["blind"][idx]).items():
            if scope == "blind" and split != "strict":
                continue
            a, b = [np.stack([loss[p[j]][keep] for p in checks], 1) for j in [0, 1]]
            n = keep.sum()
            w = np.ones(n) / n
            ci = intervals(frame.iloc[keep], w, a - b)
            for j, (ref, mod) in enumerate(checks):
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        n=n,
                        ref=ref,
                        model=mod,
                        base=w @ a[:, j],
                        score=w @ b[:, j],
                        gain=w @ (a[:, j] - b[:, j]),
                        forecast=w @ bank[mod][keep],
                        observed=w @ y[keep],
                        **{k: v[j] for k, v in ci.items()},
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "havenvalue.csv", index=False, float_format="%.9f")
    print(table[(table.split == "strict") & (table.scope == "near")].to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--split", choices=SPLITS)
    cli.add_argument("--score", action="store_true")
    opt = cli.parse_args()
    if not opt.score:
        for s in [opt.split] if opt.split else SPLITS:
            build(s)
    if not opt.split:
        score()
