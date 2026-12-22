"""Tupelo. Does predicted casualty balance improve strong injury win odds?

Primary is actor-by-actor expected net casualties versus Direct on all
strict Salal injury clocks. Estimate the unanticipated part of the
loss from training outcomes after a +16 pause using ridge on Direct's
injury features and its prior. Estimate a local logit slope for win using
a regularized score step on the remaining variation. Apply the slope to
the difference between the GPU forecast and the training projection,
on the probability scale using the Bernoulli derivative. No held forecasts
enter fitting. No observed future casualty enters at inference. A
probability update approximates a conditional mean, not a causal effect.

Try separate roles, future gun trades and resource weights, and test
whether shrinking, stale geometry, actor rotation or removing sound
helps. All contrasts beyond the primary are exploratory. Net loss is
opposing deaths minus own losses and may be negative. Freeze prior odds
when the round is already over. All intervals cluster on series.
"""

import numpy as np
import pandas as pd
from aldernet16 import SPLITS, folds
from balsavalue16 import design
from cedarview16 import first
from history16 import OUT
from inletrole16 import fit, intercept
from rotateroute16 import bootstrap
from scipy.special import expit
from tupeloscore16 import laws, read
from tupelovalue16 import setup


def load(z, s):
    t = z["t"]
    with np.load(OUT / f"tupelovalue-{s}-local.npz") as f:
        for k in ("e", "r"):
            np.testing.assert_array_equal(t[k], f[k])
        direct = f["direct"]
        prior = f["prior"]
    keys = ["body", "center", "direct", "pooled"]
    if s == "strict":
        keys += ["staleray", "noray", "stationary", "nosound", "delay", "wrong"]
    forecasts = {k: laws(read(t, s, k)) for k in keys}
    return direct, prior, forecasts


def terms(t, q=None, swap=False):
    live = t["alive"][:, :, 2]
    ally = np.arange(10) < 5
    r = np.arange(len(live))
    if q is None:
        dead = t["dt"] <= 128
        trade = t["outcome"] == 3
    else:
        dead = q["death"]
        trade = q["trade"]
    if swap:
        slot = np.arange(10)
        peer = (slot[:, None] // 5 == slot // 5)[None] & live[:, None, :]
        j = np.where(peer, (slot - slot[:, None] - 1) % 5, 9).argmin(-1)
        dead = dead[r[:, None], j]
    net = live * dead * np.where(ally, -1.0, 1.0)
    victim = net[r, t["hero"]]
    shooter = net[r, t["threat"]]
    loss = net.sum(1)
    focal = victim + shooter
    hp = t["pos"][:, :, 5, 5] / 100
    gear = np.minimum(t["pos"][:, :, 5, 7] / 5000, 1.0)
    price = (0.6 + 0.4 * hp) * (0.5 + 0.5 * gear)
    trade = live[r, t["threat"]] * trade
    return np.c_[loss, victim, shooter, loss - focal, trade, (net * price).sum(1)]


def model(z, s):
    d, r, t, ok, y = [z[k] for k in ("d", "r", "t", "ready", "y")]
    base, prior, forecasts = load(z, s)
    truth = terms(t)
    estimated = {k: terms(t, v) for k, v in forecasts.items()}
    estimated["rotated"] = terms(t, forecasts["body"], True)
    corrected = {}
    beta = np.zeros_like(truth)
    weights = np.zeros(len(r))
    projection = np.zeros_like(truth)
    touched = np.zeros(len(r), int)
    for tr, te in zip(*folds(d, np.arange(len(d)), s), strict=True):
        a = tr[r] & ok
        b = te[r] & ok
        if not b.any():
            continue
        touched[b] += 1
        regular = tr & z["pre"]
        mu = z["prior"][regular].mean(0)
        sd = z["prior"][regular].std(0).clip(0.05)
        x = intercept(((z["prior"][regular] - mu) / sd).clip(-5, 5))
        coef = fit(x, d.win.to_numpy(float)[regular], 100)
        offset = (intercept(((z["exact"] - mu) / sd).clip(-5, 5)) @ coef) * z["side"]
        x = intercept(design(z["info"], a))
        p = expit(offset + x @ fit(x[a], y[a], 300, offset[a]))
        np.testing.assert_allclose(p[b], base[b], atol=1.0e-8)
        np.testing.assert_allclose(expit(offset[b]), prior[b], atol=1.0e-8)
        # Linear projection onto the information already used at this clock.
        design0 = np.c_[x, offset]
        prob = p[a]
        weight = prob * (1 - prob)
        u = design0[a]
        ridge = np.eye(u.shape[1]) * 25
        ridge[0, 0] = 0
        coef = np.linalg.solve(u.T @ (weight[:, None] * u) + ridge, u.T @ (weight[:, None] * truth[a]))
        left = truth[a] - u @ coef
        projection[b] = design0[b] @ coef
        score = left.T @ (y[a] - prob)
        info = left.T @ (weight[:, None] * left)
        for idx in ([0], [1, 2, 3], [4], [5]):
            slopes = np.linalg.solve(info[np.ix_(idx, idx)] + 20 * np.eye(len(idx)), score[idx])
            beta[np.ix_(b, idx)] = slopes
        weights[b] = p[b] * (1 - p[b])
    np.testing.assert_array_equal(touched, ok)

    def update(k, src, idx, scale=1):
        shift = weights * ((estimated[src] - projection) * beta)[:, idx].sum(1)
        corrected[k] = (base + shift * scale).clip(0.001, 0.999)
        corrected[k][~ok] = base[~ok]

    corrected["base"] = base
    for key in estimated:
        update(key, key, [0])
    update("half", "body", [0], 0.5)
    for key, idx in (("role", [1, 2, 3]), ("trade", [4]), ("worth", [5])):
        for src in ("body", "rotated"):
            update(key + ("_swap" if src == "rotated" else ""), src, idx)
    np.testing.assert_allclose(corrected["rotated"], corrected["body"], atol=1.0e-8)
    print(s, "slopes", beta[ok].mean(0), "mean change", abs(corrected["body"] - base).mean(), flush=True)
    return corrected, truth, estimated, projection


def main():
    z = setup()
    d, r, t, y = [z[k] for k in ("d", "r", "t", "y")]
    rows = []
    for s in SPLITS:
        q, truth, est, projection = model(z, s)
        for scope, ix in dict(all=np.arange(len(r)), first=first(r, t["clock"], -np.arange(len(r)))).items():
            boot = bootstrap(d, r[ix])

            def compare(task, ref, name, x, a, b, ix=ix, boot=boot, s=s, scope=scope):
                left = (a[ix] - x[ix]) ** 2
                right = (b[ix] - x[ix]) ** 2
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        target=task,
                        ref=ref,
                        model=name,
                        n=len(ix),
                        base=left.mean(),
                        score=right.mean(),
                        **boot(left - right),
                    )
                )

            for k in q:
                if k not in ("base", "rotated"):
                    compare("win", "base", k, y, q["base"], q[k])
                if k in est and k not in ("rotated", "body"):
                    compare("win", k, "body", y, q[k], q["body"])
            for k, v in est.items():
                if k == "rotated":
                    continue
                compare("balance", "projection", k, truth[:, 0], projection[:, 0], v[:, 0])
                if k != "body":
                    compare("balance", k, "body", truth[:, 0], v[:, 0], est["body"][:, 0])
    df = pd.DataFrame(rows)
    print(df[(df.split == "strict") & (df.scope == "all") & (df.ref == "base")].to_string(index=False))
    df.to_csv(OUT / "tupeloprice.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
