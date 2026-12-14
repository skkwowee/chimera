"""Fixed sensitivity to global calibration of the six-seed change forecast."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from compose15 import replace
from integrate15 import offset, summary
from sixscene15 import change, predictions, update
from swing15 import DEST, load_forecasts, weights


def main():
    d, y, m = load_forecasts()
    ref = m["candidate"]
    lead = update(construct(ref)["both"], predictions())
    p = change(lead)
    assert np.all((p > 0) & (p < 1))
    valid = y < 3
    w = weights(d[valid])
    truth = (y[valid] != 1).astype(float)
    variants = {"original": p}
    for delta in (-0.1, -0.05, 0.05, 0.1):
        variants[f"shift{delta}"] = offset(p, delta)
    for temp in (0.9, 1.1):
        variants[f"temp{temp}"] = 1 / (1 + np.exp((np.log1p(-p) - np.log(p)) / temp))
    rows = []
    gaps = []
    for key, q in variants.items():
        if key != "original":
            out = replace(lead, q)
            rows.append(summary(d, y, {**ref, "endpoint": lead}, out).assign(recipe=key))
        b = np.minimum((10 * q[valid]).astype(int), 9)
        gap = sum(abs(w[b == j] @ (q[valid][b == j] - truth[b == j])) for j in range(10))
        gaps.append(gap)
    scores = contrasts(d[valid], truth, {k: q[valid] for k, q in variants.items()}, "original")
    scores["gap"] = gaps
    assert scores.ap.std() < 1e-12
    table = pd.concat(rows, ignore_index=True)
    scores.to_csv(DEST / "scenetemp_change.csv", index=False)
    table.to_csv(DEST / "scenetemp_endpoint.csv", index=False)
    print(
        scores[["recipe", "brier", "gain", "lower", "upper", "precision", "recall", "gap", "gain_outside"]]
        .round(6)
        .to_string(index=False)
    )
    print(table[["recipe", "candidate", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
