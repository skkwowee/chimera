"""Predict opening time conditional on the candidate pair, then mix directions."""

import numpy as np
import pandas as pd
from worldrelayarrow16 import OUT, direction, evaluate, fit


def mixture(z, x, y, shooter, w, s, outer, lag):
    u = np.arange(len(y))
    valid = (y < 25) & (shooter >= 0)
    short = lag <= 64
    # Conditional timing model sees both players, distance, projections and clock.
    design = np.delete(z, -2, axis=2)
    _, beta = fit(
        design[u, y.clip(max=24)],
        short,
        None,
        s,
        masks=[(tr & valid, te) for tr, te in outer],
        sample_weight=w,
        coefficients=True,
    )
    gate = 1 / (1 + np.exp(-np.einsum("npc,nc->np", design, beta)))
    rate = np.zeros((len(y), 1))
    for tr, te in outer:
        mask = tr & valid
        rate[te] = np.average(short[mask], weights=w[mask])
    score = gate[u, y.clip(max=24)]
    print(
        "timing n, short, brier, prior",
        valid.sum(),
        sum(valid & short),
        *[np.average((p[valid] - short[valid]) ** 2, weights=w[valid]) for p in [score, rate[:, 0]]],
    )

    def head(features, mask):
        return direction(features, y, shooter, w, s, [(tr & mask, te) for tr, te in outer])

    forecasts = {}
    for name, features in [("full", x), ("aim", x[:, :, :2])]:
        pooled = head(features, valid)
        soon = head(features, short)
        late = head(features, ~short)
        forecasts[name] = pooled
        forecasts[name + "_constant"] = rate * soon + (1 - rate) * late
        forecasts[name + "_predicted"] = gate * soon + (1 - gate) * late
        forecasts[name + "_reversed"] = (1 - gate) * soon + gate * late
    # Share all coefficients except an immediate adjustment for aim and line access.
    status = short[:, None, None]
    adjust = x[:, :, 1:4]
    expanded = np.concatenate([x, status * adjust], axis=2)
    _, coef = fit(
        expanded[u, y.clip(max=24)],
        shooter < 5,
        None,
        s,
        masks=[(tr & valid, te) for tr, te in outer],
        sample_weight=w,
        coefficients=True,
    )
    logits = np.einsum("npc,nc->np", x, coef[:, : x.shape[2]])
    shift = np.einsum("npc,nc->np", adjust, coef[:, x.shape[2] :])
    forecasts["shared"] = gate / (1 + np.exp(-logits - shift)) + (1 - gate) / (1 + np.exp(-logits))
    return forecasts


def run():
    df = evaluate(timing=mixture)
    old = pd.read_csv(OUT / "worldrelayarrow16_scores.csv")
    for name, ref in [("full", "forward"), ("aim", "aim")]:
        for key in ["conditional_logloss", "shooter", "edge", "expected"]:
            np.testing.assert_allclose(df[df.model == name][key], old[old.model == ref][key], atol=1e-7)
    print(
        df[df.policy == "sixth"][
            ["split", "model", "short", "long", "conditional_logloss", "low", "high", "shooter", "edge"]
        ].to_string(index=False)
    )
    df.to_csv(OUT / "worldrelaydecay16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
