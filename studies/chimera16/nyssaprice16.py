"""Nyssa. Reconcile individual death forecasts with team totals.

Exploratory follow-up. Enumerate every five-player death subset on
each side. Start with independent Bernoulli odds. Sum to get both
count distributions and each player's conditional death chance within
each count. Preserve relative odds of every feasible death pattern
within each balance class and impose the held probabilities of no
death, more T losses, a positive tie or more CT losses by five seconds.
The result also makes the death probabilities add to the expected
counts. No fitting of held forecasts. No rounding of probabilities
before calculating outcomes. All pauses retain a player on each side.

Use original Meranti Race features in the T-win regression, then
condition on balance, on both totals or additionally on the share
of equipment lost. Fit on observed training outcomes. Integrate over
all count outcomes with held forecasts. For equipment use conditional
mean equipment loss for each count before applying the logistic link.
Credit and Sumac transfers apply a frozen log odds difference to
existing development forecasts. No validation or independent test.
"""

import numpy as np
import pandas as pd
from aldernet16 import SPLITS, folds
from balsavalue16 import design
from birchflow16 import load
from history16 import OUT, development
from irokobank16 import BANK
from jarrahvalue16 import logistic, odds
from merantibank16 import FILE
from merantivalue16 import predictors, prepare
from nyssanet16 import path
from rotateroute16 import bootstrap
from scipy.special import expit

MASK = ((np.arange(32)[:, None] >> np.arange(5)) & 1).astype(float)
COUNT = np.eye(6)[MASK.sum(1).astype(int)]
A, B = np.indices((6, 6)).reshape(2, -1)
COST = np.stack([A, B], 1)
CODE = np.where(A + B == 0, 0, 2 + np.sign(B - A))
LABEL = np.eye(4)[CODE]


def subsets(p, live):
    p = np.where(live, p.clip(1e-5, 1 - 1e-5), 0.0)
    # Every subset likelihood is the product of selected odds times
    # a common factor. Apply exact zeros for missing players.
    powers = np.ones((len(p), 1))
    for v in (p / (1 - p)).T:
        powers = np.c_[powers, powers * v[:, None]]
    prob = powers / powers.sum(1, keepdims=True)
    freq = prob @ COUNT
    numerator = prob @ (COUNT[:, :, None] * MASK[:, None, :]).reshape(32, 30)
    selected = numerator.reshape(len(p), 6, 5) / freq[:, :, None].clip(min=1.0e-50)
    np.testing.assert_allclose((freq[:, :, None] * selected).sum(1), p, atol=1e-8)
    return freq, selected


def reconcile(v, live, p):
    balance = np.c_[v[:, 0], v[:, 1:4] + v[:, 4:7]]
    balance = balance / balance.sum(1, keepdims=True)
    n = len(v)
    f, q = subsets(p.reshape(-1, 5), live.reshape(-1, 5))
    f = f.reshape(n, 2, 6)
    q = q.reshape(n, 2, 6, 5)
    base = f[:, 0, A] * f[:, 1, B]
    weight = base * (balance / (base @ LABEL))[:, CODE]
    np.testing.assert_allclose(weight @ LABEL, balance, atol=1.0e-8)

    def marginal(w):
        s = np.stack([w @ np.eye(6)[A], w @ np.eye(6)[B]], 1)
        return (q * s[..., None]).sum(2)

    m = marginal(weight)
    np.testing.assert_allclose(m.sum(2), weight @ COST, atol=1.0e-8)
    assert not m.reshape(n, 10)[~live].any()
    return dict(base=base, weight=weight, death=m.reshape(n, 10), choice=q)


def terms(z):
    size = z["live"].reshape(-1, 2, 5).sum(2)
    n = len(size)
    frac = COST / size[:, None]
    exhausted = size[:, None] == COST
    balance = np.broadcast_to(LABEL[None, :, 1:], (n, 36, 3))
    counts = np.broadcast_to(COST[None], (n, 36, 2))
    return np.concatenate([balance, counts, frac, exhausted], 2)


def values(d, z, raw, observed, lost, s):
    out = {}
    n = len(raw)
    v = terms(z)
    x = v[np.arange(n), observed]
    for k in ("balance", "count", "gear"):
        out[k] = np.empty((n, 36))
    coef = np.empty((n, 2))
    for tr, te in zip(*folds(d, z["r"], s), strict=True):
        u = np.c_[design(z["simple"], tr), design(raw, tr)]
        j = u.shape[1] + 1
        for k, a in (("balance", x[:, :3]), ("count", x), ("gear", np.c_[x, lost])):
            b = logistic(u[tr], a[tr], z["targets"]["win"][tr])
            m = 3 if k == "balance" else 9
            out[k][te] = (b[0] + u[te] @ b[1:j])[:, None] + v[te, :, :m] @ b[j : j + m]
            if k == "gear":
                coef[te] = b[-2:]
    return out, coef


def equipment(x, power, coef):
    cost = (x["choice"] * power[:, :, None]).sum(3) * coef[:, :, None]
    return cost[:, 0, A] + cost[:, 1, B]


def forecast(d, z, raw, true, t, s, rows):
    r = z["r"]
    n = len(r)
    live = z["live"]
    with np.load(path(s, "full")) as f:
        np.testing.assert_array_equal(f["r"], r)
        v = f["pred"].astype(float)
    with np.load(OUT / f"merantivalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        race = f["win"]
    carrier = z["c"]
    gear = t["kit"][:, :, 2].reshape(n, 2, 5) * live.reshape(n, 2, 5)
    power = gear / gear.sum(2, keepdims=True).clip(min=0.5)
    dead = true.reshape(n, 2, 5)
    obs = dead.sum(2)
    code = 6 * obs[:, 0] + obs[:, 1]
    lost = (power * dead).sum(2)
    price, coef = values(d, z, raw, code, lost, s)
    risk = v[:, 77:87]
    direct = v[:, 21:31]
    w = reconcile(v, live, risk)
    rev = np.take_along_axis(risk, t["peer"], 1)
    other = reconcile(v, live, rev)
    plain = reconcile(v, live, direct)

    def integrate(k, x, adjust=True):
        score = price[k]
        if k == "gear":
            score = score + equipment(x, power, coef)
        return (expit(score) * x["weight" if adjust else "base"]).sum(1)

    probs = dict(
        race=race,
        balance=integrate("balance", w),
        count=integrate("count", w),
        gear=integrate("gear", w),
        independent=integrate("count", w, False),
        wrong=integrate("gear", other),
        direct=integrate("gear", plain),
    )
    tests = [
        ("race", "balance"),
        ("race", "count"),
        ("race", "gear"),
        ("balance", "count"),
        ("count", "gear"),
        ("direct", "gear"),
        ("wrong", "gear"),
        ("independent", "count"),
    ]
    if s == "strict":
        for tag, name, key in (("credit", "rowan", "credit"), ("sumac", "sumac", "average")):
            probs[tag] = load(f"{name}blend-strict-clock", r, key)[0]
            for model in ("balance", "count", "gear"):
                label = tag + "_" + model
                probs[label] = expit(odds(probs[tag]) + odds(probs[model]) - odds(race))
                tests.append((tag, label))
        np.savez(OUT / "nyssaprice-local.npz", r=r, weight=w["weight"], death=w["death"], win=probs["count"])
    counts = live.reshape(n, 2, 5).sum(2)
    idx = np.arange(n)
    panels = dict(all=idx, multi=idx[counts.min(1) >= 2], solo=idx[counts.min(1) == 1], held=idx[carrier.any(1)])
    win = z["targets"]["win"]
    result = np.eye(36)[code]
    scores = {k: (p - win) ** 2 for k, p in probs.items()}
    q = dict(raw=risk, project=w["death"], parallel=direct, parallel_project=plain["death"], peer=other["death"])

    def person(a, mask):
        return (((a - true) ** 2) * mask).sum(1) / mask.sum(1).clip(min=1)

    for group, ix in panels.items():
        boot = bootstrap(d, r[ix])

        def compare(task, ref, key, a, b, ix=ix, boot=boot, group=group):
            a, b = a[ix], b[ix]
            assert np.isfinite(a + b).all()
            rows.append(
                dict(
                    split=s,
                    scope=group,
                    task=task,
                    n=len(ix),
                    ref=ref,
                    model=key,
                    base=a.mean(),
                    score=b.mean(),
                    **boot(a - b),
                )
            )

        for ref, key in tests:
            compare("win", ref, key, scores[ref], scores[key])
        for ref, key in [
            ("raw", "project"),
            ("parallel", "parallel_project"),
            ("parallel_project", "project"),
            ("peer", "project"),
        ]:
            compare("death", ref, key, person(q[ref], live), person(q[key], live))
            if group == "held":
                compare("carrier", ref, key, person(q[ref], carrier), person(q[key], carrier))
        for ref, z0 in [("raw", w["base"]), ("parallel_project", plain["weight"]), ("peer", other["weight"])]:
            compare("count", ref, "project", ((z0 - result) ** 2).sum(1), ((w["weight"] - result) ** 2).sum(1))


def main():
    d = development()[0]
    z = prepare(d)
    raw = predictors(z)["race"]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        true = f["lag"] < 999
    with np.load(BANK) as f:
        t = {k: f[k] for k in ("r", "peer", "kit")}
    np.testing.assert_array_equal(z["r"], t["r"])
    rows = []
    for s in SPLITS:
        forecast(d, z, raw, true, t, s, rows)
        print(s, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "nyssaprice.csv", index=False, float_format="%.9f")
    print(table.query("split=='strict' and scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
