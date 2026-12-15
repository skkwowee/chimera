"""Paired development series intervals for four selected six-seed repeats."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkphase15 import REPEAT
from checkstagedtime15 import merge
from compare15 import evaluate
from integrate15 import summary
from sixscene15 import change, update
from swing15 import DEST, load_forecasts
from transitions15 import targets


def main():
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(d)], y)
    valid = y < 3
    t = targets(frame, h, r)[0][: len(d), :, 1]
    ten = (h[: len(d), -1, :, 5] > 0).all(1) & (t > 0).any(1)
    assert ten.sum() == 4732
    base = construct(m["candidate"])["both"]

    def forecast(prefix, key):
        q, _ = merge(prefix, key)
        if prefix == "permutationbase":
            np.testing.assert_allclose(q, np.load(DEST / "refitfine-partial.npy"), atol=1e-6, rtol=0)
        return update(base, q[:, :, [0, 2]].sum(2))

    control = forecast("permutationbase", "partial")
    models = {key: forecast(prefix, key) for prefix, keys in REPEAT.items() for key in keys}
    audit = pd.read_csv(DEST / "phase_repeat.csv").query("block=='six'").set_index("recipe")
    rows = []
    for name, mask, column in [("change", valid, "overall_gain"), ("ten", ten, "ten_gain")]:
        score = evaluate(
            d[mask], (y[mask] != 1).astype(int), change(control)[mask], {k: change(p)[mask] for k, p in models.items()}
        )
        np.testing.assert_allclose(score.gain, audit.loc[score.recipe, column], atol=1e-12)
        rows.append(score.assign(task=name, control=score.brier + score.gain, candidate=score.brier))
    for k, p in models.items():
        rows.append(summary(d, y, {**m["candidate"], "endpoint": control}, p).assign(recipe=k))
    out = pd.concat(rows)[["recipe", "task", "control", "candidate", "gain", "lower", "upper", "improved"]]
    assert out.notna().all().all() and len(out) == 12
    print(out.round(7).to_string(index=False))
    out.to_csv(DEST / "phase_intervals.csv", index=False)


if __name__ == "__main__":
    main()
