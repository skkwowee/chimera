"""Check end specialists and preserve the probability ratios in each branch."""

import numpy as np
import pandas as pd
from compare15 import evaluate
from integrate15 import combine, forecasts, offset, summary
from sequence15 import EPOCHS
from swing15 import DEST, load_forecasts


def ending(p, prob):
    out = p.copy()
    for columns, mass in [(slice(0, 3), 1 - prob), (slice(3, 5), prob)]:
        ratio = p[:, columns] / p[:, columns].sum(1, keepdims=True)
        out[:, columns] = mass[:, None] * ratio
        np.testing.assert_allclose(out[:, columns].sum(1), mass, atol=1e-9)
    assert np.isfinite(out).all() and (out >= 0).all()
    return out


def main():
    d, y, m = load_forecasts()
    ref = m["candidate"]
    p = ref["endpoint"].astype(float)
    base = p[:, 3:].sum(1)
    np.testing.assert_allclose(ending(p, base), p, atol=1e-7)
    grid = pd.read_csv(DEST / "ending.csv")
    assert len(grid) == 109
    selected = grid.query("epoch==12 and share==0.25").set_index("recipe")
    assert len(selected) == 6
    pred = {"pool18": base}
    for name in selected.index:
        a = np.load(DEST / f"{name}.npy")
        assert a.shape == (3, len(EPOCHS), len(y))
        pred[name] = 0.75 * base + 0.25 * a[:, EPOCHS.index(12)].mean(0)
    for shift in [0.1, 0.2, 0.3]:
        pred[f"offset{shift}"] = offset(base, shift)
    table = evaluate(d, (y >= 3).astype(int), base, pred)
    np.testing.assert_allclose(table.set_index("recipe").loc[selected.index, "brier"], selected.brier)
    table.to_csv(DEST / "end_paired.csv", index=False)
    print(table[["recipe", "brier", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))
    change, _, team = forecasts(ref)
    integrated = combine(p, change, offset(team, 0.15), 1)
    records = []
    for name, prob in pred.items():
        if name == "pool18":
            continue
        for key, start in [("pool18", p), ("integrated", integrated)]:
            result = summary(d, y, {**ref, "endpoint": start}, ending(start, prob))
            records.append(result.assign(recipe=name, control_name=key))
    result = pd.concat(records, ignore_index=True)
    result.to_csv(DEST / "end_impact.csv", index=False)
    print(
        result[["recipe", "control_name", "candidate", "gain", "lower", "upper", "improved"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
