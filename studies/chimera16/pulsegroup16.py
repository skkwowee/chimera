"""Two teammates turning toward one step emitter vs reassigned reactions.

Each qualifying listener order contributes once.
Keep the first listener fixed. For the second, average over every other
eligible live opposing emitter in this window. Controls can occur at
different times. No acoustic receipts. Damage is an evaluation label only.
"""

import numpy as np
import pandas as pd
from firstrike16 import I, J, labels
from history16 import OUT, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    z = np.load(OUT / "pulsefeatures-local.npz")
    valid = z["valid"]
    target = labels(valid, 320)[:n, :50].reshape(n, 10, 5)
    core = z["core"][:n].reshape(n, 10, 5, 12)
    pre = z["before"][:n, :, 0].reshape(n, 10, 5)
    gain = z["actual"][:n, :, 0].reshape(n, 10, 5)
    np.testing.assert_array_equal(I, np.repeat(np.arange(10), 5))
    np.testing.assert_array_equal(J % 5, np.tile(np.arange(5), 10))
    rows = []
    for scope, use in [
        ("inside", core[..., 1] > 0),
        ("blocked", core[..., 2] > 0),
        ("off_axis", (core[..., 2] > 0) & (abs(core[..., 5]) < 0.95)),
    ]:
        assert not (use & ~valid[:n].reshape(n, 10, 5)).any()
        for limit in (5, 13.5):
            for stage, g in [("before", pre), ("after", gain)]:
                turn = g > limit / 90
                alt = use.sum(2) - 1
                other = ((turn & use).sum(2)[:, :, None] - turn) / alt.clip(min=1)[:, :, None]
                # Other targets matched to the listener's own eligible set.
                selected = use & (alt[:, :, None] > 0)
                np.testing.assert_allclose((other * selected).sum(2), (turn & selected).sum(2))
                side = np.arange(10) // 5
                ally = (side[:, None] == side) & ~np.eye(10, dtype=bool)
                r, a, b, j = np.where(use[:, :, None, :] & selected[:, None, :, :] & ally[None, :, :, None])
                fixed = turn[r, a, j]
                actual = fixed & turn[r, b, j]
                control = fixed * other[r, b, j]
                diff = actual.astype(float) - control
                # First damage over all live opposing pairs from either listener to this emitter.
                damage = target[r, a, j] + target[r, b, j]
                by = pd.Series(diff).groupby(dev.series.to_numpy()[r]).mean()
                rows.append(
                    dict(
                        scope=scope,
                        degrees=limit,
                        stage=stage,
                        ordered=len(r),
                        windows=np.unique(r).size,
                        series=len(by),
                        positive=(by > 0).sum(),
                        anchors=fixed.sum(),
                        joint=actual.sum(),
                        expected=control.sum(),
                        excess=diff.sum(),
                        window_gap=pd.Series(diff).groupby(r).mean().mean(),
                        first_hit_joint=damage @ actual,
                        first_hit_expected=damage @ control,
                        first_hit_rate=(damage @ actual) / max(actual.sum(), 1),
                        control_rate=(damage @ control) / max(control.sum(), 1),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "pulsegroup.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
