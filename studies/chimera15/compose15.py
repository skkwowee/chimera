"""Replace only the conditional change probability in the five-way forecast."""

import numpy as np
import pandas as pd
from sequence15 import EPOCHS
from swing15 import DEST, load_forecasts


def replace(p, q):
    result = p.copy().astype(float)
    mass = p[:, :3].sum(1)
    assert (mass > 0).all()
    pair = p[:, [0, 2]]
    ratio = pair / pair.sum(1, keepdims=True)
    result[:, [0, 2]] = ratio * (mass * q)[:, None]
    result[:, 1] = mass * (1 - q)
    np.testing.assert_allclose(result.sum(1), 1, atol=1e-6)
    np.testing.assert_array_equal(result[:, 3:], p[:, 3:])
    np.testing.assert_allclose(result[:, 2] / result[:, [0, 2]].sum(1), ratio[:, 1])
    return result


def main():
    from report14 import report

    dev, labels, orig = load_forecasts()
    control = orig["candidate"]
    p = control["endpoint"].astype(float)
    base = p[:, [0, 2]].sum(1) / p[:, :3].sum(1)
    np.testing.assert_allclose(replace(p, base), p, atol=1e-12)
    rows = []
    for name in ["rep-17-1-1", "seq-17-1-1", "rep-5-1-1"]:
        q = np.load(DEST / f"{name}.npy")[:, EPOCHS.index(12)].mean(0)
        for share in [0.25, 0.5, 0.75, 1]:
            prob = replace(p, (1 - share) * base + share * q)
            table = report(dev, labels, control, {**control, "endpoint": prob})["summary"]
            rows.append(table[table.task == "endpoint"].assign(recipe=name, share=share))
    result = pd.concat(rows, ignore_index=True).drop(columns="recommend")
    result.to_csv(DEST / "compose.csv", index=False)
    print(result[["recipe", "share", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
