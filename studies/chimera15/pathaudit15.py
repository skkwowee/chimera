"""Measure which two-second changes persist to five seconds in linked development rows."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkfine15 import partial
from sixscene15 import change, update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def main():
    from features14 import development

    d, y, m = load_forecasts()
    df, h, r, labels = development()
    np.testing.assert_array_equal(y, labels[: len(d)])
    states, idx = targets(df, h, r)
    linked = idx[: len(d)] >= 0
    loss = states[: len(d)][linked] == 0
    assert not (loss[:, :, 0] & ~loss[:, :, 1]).any()
    count = loss.reshape(-1, 2, 5, 2).sum(2)
    a, b = np.sign(count[:, 1] - count[:, 0]).T
    np.testing.assert_array_equal(b + 1, y[linked])
    key = np.select(
        [(a == 0) & (b == 0), a == 0, b == 0, a == b],
        ["stable_both", "late", "restored", "persistent"],
        default="reversed",
    )
    q = change(update(construct(m["candidate"])["both"], partial()[:, :, [0, 2]].sum(2)))[linked]
    w = weights(d[linked])
    rows = []
    for k in np.unique(key):
        use = key == k
        wt = w[use] / w[use].sum()
        error = (q[use] - (b[use] != 0)) ** 2
        rows.append(
            dict(
                path=k,
                windows=use.sum(),
                series=d[linked][use].series.nunique(),
                mass=w[use].sum(),
                prediction=wt @ q[use],
                flagged=wt @ (q[use] > 0.5),
                brier=wt @ error,
                error_share=w[use] @ error,
            )
        )
    table = pd.DataFrame(rows)
    table.error_share /= table.error_share.sum()
    np.testing.assert_allclose(table.mass.sum(), 1)
    table.to_csv(DEST / "pathaudit.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
