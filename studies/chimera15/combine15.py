"""Cross incoming change and direction forecasts in a coherent five-class model."""

import numpy as np
import pandas as pd
from compose15 import replace
from sequence15 import EPOCHS
from swing15 import DEST, load_forecasts


def main():
    from report14 import report

    dev, labels, orig = load_forecasts()
    control = orig["candidate"]
    p = control["endpoint"].astype(float)
    base = p[:, [0, 2]].sum(1) / p[:, :3].sum(1)
    direction = control["direction"].astype(float)
    direction /= direction.sum(1, keepdims=True)
    q = np.load(DEST / "rep-17-1-1.npy")[:, EPOCHS.index(12)].mean(0)
    rows = []
    for change in [0, 0.25, 0.5]:
        prior = replace(p, (1 - change) * base + change * q)
        pair = prior[:, [0, 2]]
        for share in [0, 0.25, 0.5, 0.75, 1]:
            prob = prior.copy()
            prob[:, [0, 2]] = (1 - share) * pair + share * direction * pair.sum(1, keepdims=True)
            np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
            np.testing.assert_array_equal(prob[:, 1::2], prior[:, 1::2])
            np.testing.assert_array_equal(prob[:, 3:], p[:, 3:])
            summary = report(dev, labels, control, {**control, "endpoint": prob})["summary"]
            rows.append(summary[summary.task == "endpoint"].assign(change=change, direction=share))
    result = pd.concat(rows, ignore_index=True).drop(columns="recommend")
    ref = pd.read_csv(DEST / "compose.csv").query("recipe=='rep-17-1-1' and share<=0.5")
    np.testing.assert_allclose(result.query("direction==0 and change>0").gain, ref.gain)
    result.to_csv(DEST / "combine.csv", index=False)
    print(result[["change", "direction", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
