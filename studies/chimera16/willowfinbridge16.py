"""Willowfin. Can reactions beyond the initial duel change win forecasts?

Spectator at impact. Use a player's first lethal exchange forecast to
predict their loss within three seconds. Count death first by opposing
gun, or a first gun kill followed by death including a trade. Ties and
non-gun deaths without a first kill are left out. Use the same target
in every fold that fits the value of losses. Price a complete pair of
team counts under the conditional independence approximation, average
with Objective at equal weights. Compare all players vs just the two in
the original wound, each with separately fitted prices. This is an
exploratory test after inspecting the two-second win results.

Restore only later matchup risks from Branch on top of Line or
the opposite. Preserve each late probability by using the corresponding
conditional hazard, given no early event. Fate after a kill is pooled
across time. Early uses Branch for early encounters and Line for
later hazards and the conditional fate of a killer. Late reverses
the assignment. Outside and Focus use their own prices.
Ablate follow-up risk with a separately priced first-loss-only outcome.
These contrasts measure predictive signal. No tactical intervention.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from willowfinscore16 import BANK, SPLITS, outside, read
from willowfinvalue16 import (
    OUT,
    count_grid,
    counts,
    design,
    evaluate,
    first,
    fit,
    folds,
    intercept,
    offset,
    setup,
    splits,
)


def priors(z, s, truth):
    d, r, t = z["d"], z["r"], z["t"]
    a, b = splits(d, t, s)
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    price = {k: np.full((len(r), 36), np.nan) for k in truth}
    terms = {k: counts(z["count"], y[:, :5].sum(1), y[:, 5:].sum(1)) for k, y in truth.items()}
    for j, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        u, v = a[j], b[j]
        np.testing.assert_array_equal(tr[r], u)
        np.testing.assert_array_equal(te[r], v)
        pre = offset(z, tr, False)
        x = intercept(design(z["source"]["objective"], u))
        grid = count_grid(z["count"][v])
        for k, obs in terms.items():
            coef = fit(np.c_[x[u], obs[u]], z["y"][u], 300, pre[u])
            price[k][v] = expit((pre[v] + x[v] @ coef[: x.shape[1]])[:, None] + grid @ coef[x.shape[1] :])
    assert all(np.isfinite(v).all() for v in price.values())
    return price


def expectation(risk, price):
    assert risk.min() >= 0 and risk.max() <= 1
    p = np.ones((len(risk), 2, 1))
    for v in risk.reshape(-1, 2, 5).transpose(2, 0, 1):
        p = np.pad(p * (1 - v[..., None]), ((0, 0), (0, 0), (0, 1))) + np.pad(
            p * v[..., None], ((0, 0), (0, 0), (1, 0))
        )
    mat = price.reshape(-1, 6, 6)
    return np.einsum("ijk,ij,ik->i", mat, p[:, 1], p[:, 0])


def loss(q):
    p = q["gun"]
    return p[:, :, :5].sum(-1) + p[:, :, 10:15].sum(-1) + q["after"][:, :, 1:3].sum(-1)


def mix(a, b):
    g = a["gun"]
    h = b["gun"]
    early = g[:, :, :5].sum(-1)
    slack = g[:, :, 10:].sum(-1)
    late = h[:, :, 10:15].sum(-1) / h[:, :, 10:].sum(-1).clip(1.0e-9)
    kills = g[:, :, 5:10].sum(-1) + slack * h[:, :, 15:20].sum(-1) / h[:, :, 10:].sum(-1).clip(1.0e-9)
    traded = b["after"][:, :, 1:3].sum(-1) / b["after"][:, :, :3].sum(-1).clip(1.0e-9)
    return np.minimum(1, early + slack * late + kills * traded)


def panel(z, s, bank, rows):
    t = z["t"]
    away = outside(t)
    role = bank["role"]
    killed = role < 5
    lost = killed | ((role >= 5) & (role < 10) & (bank["fate"] > 0))
    assert (lost <= (t["live"] & (t["dt"] <= 192))).all()
    price = priors(z, s, dict(all=lost, focus=lost & ~away, outside=lost & away, first=killed))
    with np.load(OUT / f"willowfinvalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        pred = {k: f[k] for k in ("half", "objective", "product")}
        # Smallest bit mask for each casualty count.
        index = 2 ** np.arange(6) - 1
        price["two"] = f["price"][(slice(None), (index[None, :] + 32 * index[:, None]).ravel())]

    def value(p, kind="all"):
        return 0.5 * (pred["objective"] + expectation(p, price[kind]))

    branch = read(t, s, "branch")
    line = read(t, s, "line")
    risk = loss(branch)
    line_risk = loss(line)
    pred.update(
        full=value(risk),
        focus=value(risk * ~away, "focus"),
        outside=value(risk * away, "outside"),
        first=value(np.maximum(0, risk - branch["after"][:, :, 1:3].sum(-1)), "first"),
        line=value(line_risk),
        direct=value(loss(read(t, s, "direct"))),
        local=value(loss(read(t, s, "local"))),
        two=value(branch["death"], "two"),
        early=value(mix(branch, line)),
        late=value(mix(line, branch)),
        line_out=value(np.where(away, line_risk, risk)),
        line_pair=value(np.where(away, risk, line_risk)),
    )
    pred["both"] = 0.5 * (pred["full"] + pred["half"])
    r = t["r"]
    idx = np.arange(len(r))
    for name, ix in dict(
        all=idx, first=first(r, t["clock"], -idx), late=idx[z["clock"] >= 90], full=idx[t["live"].all(1)]
    ).items():
        tests = [
            (k, "full")
            for k in (
                "objective",
                "focus",
                "outside",
                "first",
                "line",
                "direct",
                "local",
                "two",
                "half",
                "early",
                "late",
                "line_out",
                "line_pair",
            )
        ]
        tests.extend([("half", "both"), ("product", "two")])
        if name not in ("first", "all"):
            tests = [("objective", "full"), ("focus", "full"), ("half", "full")]
        evaluate(
            rows,
            s,
            "pricing",
            name,
            z["d"].iloc[r[ix]].reset_index(drop=True),
            z["y"][ix],
            {k: v[ix] for k, v in pred.items()},
            tests,
            np.ones(len(ix)),
        )
    print(s, [(k, round(((z["y"] - v) ** 2).mean(), 7)) for k, v in pred.items()], flush=True)


def main():
    z = setup()
    with np.load(BANK) as f:
        bank = dict(f)
    rows = []
    for s in (*SPLITS, "clean"):
        panel(z, s, bank, rows)
    pd.DataFrame(rows).to_csv(OUT / "willowfinbridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
