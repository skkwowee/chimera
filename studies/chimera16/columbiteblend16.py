"""Columbite. Combine earlier gun damage history with Run in log odds.
Exploratory development study after inspecting both models. Score all
readings at injury +2 seconds. Fixed quantities from held forecasts.
"""

import numpy as np
import pandas as pd
from columbitebranch16 import FILE as BRANCH
from columbitecompare16 import FILE as COMPARE
from columbitevalue16 import (
    OUT,
    SET,
    assess,
    designs,
    development,
    fit,
    gather,
    groups,
    labels,
    ledger,
    logit,
    momentum,
    perturb,
    roster,
    sample,
)


def main():
    z = sample()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    order = roster()
    idx, _ = labels(z)
    x, count, forms, _ = designs(z, d)
    rows = []
    save = {k: z[k] for k in ("tick", "r")}
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        f = gather(SET, z, s)["joint"]
        h = gather(OUT / "columbiteform-history-local.npz", z, s)
        prev, _, _ = ledger(z, frame, f, idx, order)
        pred, _ = fit(z, x, count, {k: forms[k] for k in ("count", "combined")}, idx, f, cv)
        p = f[:, 71]
        np.testing.assert_allclose(h["fixed"], p, atol=2.0e-7)
        step = momentum(z, f, 64)
        gear = 0.5 * (logit(pred["combined"].clip(1.0e-6, 1 - 1.0e-6)) - logit(pred["count"].clip(1.0e-6, 1 - 1.0e-6)))
        damage = logit(h["surviving"]) - logit(p)
        prior = 4 * prev[:, 7]
        run = perturb(p, prior + gear + step)
        total = step + gear + damage + prior
        values = dict(
            joint=p,
            run=run,
            form=h["surviving"],
            sum=perturb(p, total),
            half=perturb(p, step + gear + 0.5 * (prior + damage)),
            only_form=perturb(p, step + gear + damage),
            only_hist=perturb(p, prior + damage),
            no_history=perturb(p, step + gear),
            average=(run + h["surviving"]) / 2,
            reply=perturb(gather(BRANCH, z, s)["reply"][:, 71], total),
            deep=perturb(gather(COMPARE, z, s)["deep"][:, 71], total),
        )
        for k in ("rotate", "lag_survivor", "form"):
            values["with_" + k] = perturb(run, logit(h[k]) - logit(p))
        assess(rows, z, frame, s, "win", z["win"], values, ["sum", "half"])
        if s == "strict":
            save.update(values)
        print(s, {k: round(((v - z["win"]) ** 2).mean(), 7) for k, v in values.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "columbiteblend.csv", index=False, float_format="%.9f")
    np.savez_compressed(OUT / "columbiteblend-win-local.npz", **save)


if __name__ == "__main__":
    main()
