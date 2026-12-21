"""Pecan. Does predicting first damage by future survivors improve win forecasts?

Condition the Meranti win model on both teams' casualty counts by 5s.
Add counts on each side surviving to that horizon after the quiet
first second, split by first dealing or taking opposing firearm HP.
Fit on observed training outcomes only. At prediction time enumerate
the 36 count pairs and approximate survivor contacts within each by
their predicted means. Conditional on survival, assume each player's
contact independent of the rest of the casualty set. Compare assigning
contact rates to other players, reversing damage direction, using no
forecast contacts or ignoring the Osier team constraint. Also apply
the contact log odds difference to Sumac, a sensitivity check only.

Separately compare Pecan player mortality against Osier and their
mean. Impose the seven team timing and balance probabilities, using
Pecan timing shares. Within each player's delayed deaths preserve the
predicted share following a quiet opening. Development only.
"""

import numpy as np
import pandas as pd
from aldernet16 import SPLITS, folds
from balsavalue16 import design
from birchflow16 import load
from history16 import OUT, development
from irokobank16 import BANK
from jarrahvalue16 import logistic, odds
from merantivalue16 import predictors, prepare
from nyssaprice16 import A, B, reconcile, terms
from osiernet16 import path as prior
from osierprice16 import project
from pecanbank16 import FILE
from pecannet16 import path
from pecanscore16 import laws
from rotateroute16 import bootstrap
from scipy.special import expit


def fit(z, d, s, b, dead):
    x = predictors(z)["race"]
    v = terms(z)
    n = len(x)
    counts = dead.reshape(n, 2, 5).sum(2)
    trial = v[np.arange(n), 6 * counts[:, 0] + counts[:, 1]]
    seen = np.stack([((b["phase"] == 0) & (b["outcome"] == k)).reshape(n, 2, 5).sum(2) for k in (1, 2)], 2).reshape(
        n, 4
    )
    raw, extra, coef = np.empty((n, 36)), np.empty((n, 36)), np.empty((n, 4))
    for tr, te in zip(*folds(d, z["r"], s), strict=True):
        u = np.c_[design(z["simple"], tr), design(x, tr)]
        j = u.shape[1] + 1
        for target, branch in [(raw, trial), (extra, np.c_[trial, seen])]:
            beta = logistic(u[tr], branch[tr], z["targets"]["win"][tr])
            target[te] = (beta[0] + u[te] @ beta[1:j])[:, None] + v[te] @ beta[j : j + 9]
        coef[te] = beta[j + 9 :]
    return raw, extra, coef


def score(z, d, s, b, t, rows):
    r = z["r"]
    live = z["live"]
    n = len(r)
    y = b["outcome"]
    quiet = b["phase"] == 0
    killed = (y >= 3) | (b["phase"] == 3)

    def read(src):
        with np.load(src) as f:
            np.testing.assert_array_equal(f["r"], r)
            return f["pred"].astype(float)

    p = read(path(s, "full"))
    w = laws(p, live)
    v = read(prior(s, "sequence"))
    totals = reconcile(v, live, w["death"])
    contact = p[..., 5:7] / (1 - w["death"][..., None]).clip(min=1e-8)
    assert contact.sum(-1).max() < 1.00001
    raw, extra, coef = fit(z, d, s, b, killed)

    def win(q, base=False):
        # Rates per survivor are assigned before summing over possible counts.
        benefit = (q * coef.reshape(n, 2, 1, 2).repeat(5, axis=2).reshape(n, 10, 2)).sum(2)
        gain = ((1 - totals["choice"]) * benefit.reshape(n, 2, 1, 5)).sum(-1)
        score = extra + gain[:, 0, A] + gain[:, 1, B]
        return (expit(score) * totals["base" if base else "weight"]).sum(1)

    def price(x):
        return (expit(raw) * x).sum(1)

    wt = totals["weight"]
    r0 = price(wt)
    r1 = win(contact)
    probs = dict(
        count=r0,
        contact=r1,
        reverse=win(contact[..., ::-1]),
        rotate=win(contact[np.arange(n)[:, None], t["peer"]] * live[..., None]),
        independent=win(contact, True),
        unscaled=price(totals["base"]),
    )
    tests = [("count", "contact"), ("reverse", "contact"), ("rotate", "contact"), ("unscaled", "independent")]
    if s == "strict":
        base = load("sumacblend-strict-clock", r, "average")[0]
        probs.update(sumac=base, transfer=expit(odds(base) + odds(r1) - odds(r0)))
        tests.append(("sumac", "transfer"))
    boot = bootstrap(d, r)

    def report(task, key, ref, a, b):
        rows.append(dict(split=s, task=task, model=key, ref=ref, n=n, base=a.mean(), score=b.mean(), **boot(a - b)))

    for ref, key in tests:
        report("win", key, ref, *[(probs[k] - t["won"]) ** 2 for k in (ref, key)])
    for i, name in enumerate(["T_deal", "T_take", "CT_deal", "CT_take"]):
        rows.append(dict(split=s, task="log_odds", model=name, n=n, score=coef[:, i].mean()))
    a = w["death"]
    early = w["early"] / a.clip(min=1.0e-9)
    share = w["clean"] / w["late"].clip(min=1.0e-9)

    def make(m):
        u = project(v, live, m, early)
        later = u["death"] - u["snap"]
        return dict(death=u["death"], late=later, clean=later * share)

    both = make((a + v[:, 77:87]) / 2)
    methods = dict(plain=w, team=make(a), both=both)
    pairs = [("plain", "team"), ("team", "both"), ("plain", "both")]
    if s == "strict":
        with np.load(OUT / "osierprice-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            methods["blend"] = dict(late=f["mix"] - f["mix_early"], death=f["mix"])
        pairs.extend([("blend", "team"), ("blend", "both")])
        np.savez(OUT / "pecanprice-local.npz", r=r, win=r1, **both)
    for task, truth in dict(death=killed, late=y >= 3, clean=quiet & (y >= 3)).items():
        for ref, key in pairs:
            if task not in methods[ref]:
                continue
            report(
                task, key, ref, *[(((methods[k][task] - truth) ** 2) * live).sum(1) / live.sum(1) for k in (ref, key)]
            )


def main():
    d = development()[0]
    z = prepare(d)
    with np.load(BANK) as f:
        t = {k: f[k] for k in ("r", "won", "peer")}
    with np.load(FILE) as f:
        b = dict(f)
    for k in (t, b):
        np.testing.assert_array_equal(k["r"], z["r"])
    rows = []
    for s in SPLITS:
        score(z, d, s, b, t, rows)
        print(s, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pecanprice.csv", index=False, float_format="%.9f")
    print(df.query("task=='win' and model=='contact' and ref=='count'").to_string(index=False))


if __name__ == "__main__":
    main()
