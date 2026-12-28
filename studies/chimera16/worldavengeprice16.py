"""Does the value of trading depend on the players left alive? Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldavengeadvance16 import OUT, compare, run, study


def price(rows, split, meta, g, use, k, sw, truth, down, ctx, side, pool, full, risk, value, y, values, f):
    n0, n1, h0, h1, hp = ctx[:, -5:].T
    own = np.where(side > 0, n0, n1)
    opp = np.where(side > 0, n1, n0)
    np.testing.assert_array_equal(opp[use], pool(np.ones(len(k)))[use])
    np.testing.assert_allclose(hp[k], f[:, 3])
    # Actor health, remaining roster, and how healthy the responder is relative to teammates.
    count = pool(np.ones(len(k))).clip(1)
    rel = f[:, 2] - pool(f[:, 2])[k] / count[k]
    context = np.c_[hp - 0.5, (own - opp) / 3, (own + opp - 5) / 4, own == 1, opp == 1, (h0 - h1) * side / 3]
    effects = np.c_[np.ones(len(k)), context[k], rel]
    signed = side[k, None] * effects
    observed = np.column_stack([pool(truth * a) for a in signed.T])
    exposure = f[:, 9]
    summary = np.column_stack([pool(exposure * a) for a in signed.T])
    shared = np.c_[ctx, side[:, None] * context, summary]

    def loss(p):
        assert ((p >= 0) & (p <= 1)).all()
        return ((p - y) ** 2)[:, None]

    def direct(x):
        return loss(expit((x * value(x)).sum(1)))

    def forecast(x, cols):
        coef = value(np.c_[x, observed[:, cols], side * down])
        raw = (x * coef[:, : x.shape[1]]).sum(1)
        quiet = expit(raw)
        trade = raw[k] + (signed[:, cols] * coef[k, x.shape[1] : -1]).sum(1)
        benefit = expit(trade) - quiet[k] + risk * (expit(trade + side[k] * coef[k, -1]) - expit(trade))

        def predict(p):
            return loss(quiet + pool(p * benefit))

        return predict

    np.testing.assert_allclose(forecast(ctx, [0])(full), values["fresh"], atol=1e-8)
    np.testing.assert_allclose(direct(ctx), values["direct"], atol=1e-8)
    for scope, x in [("status", np.c_[ctx, side[:, None] * context]), ("exposure", shared)]:
        model = forecast(x, list(range(8)))
        scores = dict(
            direct=direct(x),
            original=values["direct"],
            previous=values["fresh"],
            fixed=forecast(x, [0])(full),
            health=forecast(x, [0, 1, 7])(full),
            numbers=forecast(x, [0, 2, 3, 4, 5])(full),
            team=forecast(x, list(range(7)))(full),
            full=model(full),
            swap=model(full[sw]),
            uniform=model(pool(full)[k] / count[k]),
        )
        tests = (
            [("full", key) for key in scores if key != "full"]
            + [(key, "direct") for key in ["fixed", "health", "numbers", "team"]]
            + [("direct", "original")]
        )
        compare(rows, meta, g, use, 16, scope, split, scores, tests, ["winner"])


if __name__ == "__main__":
    rows = []
    run(partial(study, cache={}, rows=rows, calls=[], extension=price), motion=True)
    pd.DataFrame(rows).to_csv(OUT / "worldavengeprice16_scores.csv", index=False, float_format="%.10f")
