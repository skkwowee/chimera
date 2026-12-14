"""Relate five-second count changes to subsequent team-excluded win forecasts."""

import numpy as np
import pandas as pd
from candidate15 import construct
from sixscene15 import change, predictions, update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def main():
    from features14 import development

    dev, y, m = load_forecasts()
    d, h, r, labels = development()
    states, idx = targets(d, h, r)
    idx = idx[: len(y)]
    i = np.flatnonzero(idx >= 0)
    j = idx[i]
    assert (j < len(dev)).all() and (y[i] < 3).all()
    np.testing.assert_array_equal(dev.fold.to_numpy()[i], dev.fold.to_numpy()[j])
    np.testing.assert_array_equal(dev.win.to_numpy()[i], dev.win.to_numpy()[j])
    p = m["candidate"]["win"][:, 1].astype(float)
    delta = p[j] - p[i]
    w = weights(dev.iloc[i])
    lost = (states[i, :, 1] == 0).reshape(-1, 2, 5).sum(-1)
    net = lost[:, 1] - lost[:, 0]
    np.testing.assert_array_equal(np.sign(net) + 1, y[i])
    outcome = np.select([net > 0, net < 0, lost.sum(1) > 0], ["T", "CT", "equal_losses"], default="none")
    q = update(construct(m["candidate"])["both"], predictions())
    score = change(q)[i]
    rows = []
    for axis, category in [("outcome", outcome), ("forecast", np.digitize(score, [0.25, 0.5, 0.75]))]:
        for key in np.unique(category):
            mask = category == key
            wt = w[mask] / w[mask].sum()
            k = i[mask]
            rows.append(
                dict(
                    axis=axis,
                    group=str(key),
                    windows=len(k),
                    series=dev.iloc[k].series.nunique(),
                    mass=w[mask].sum(),
                    forecast=wt @ score[mask],
                    changed=wt @ (net[mask] != 0),
                    initial=wt @ p[k],
                    final=wt @ p[j[mask]],
                    delta=wt @ delta[mask],
                    absolute=wt @ np.abs(delta[mask]),
                    large=wt @ (np.abs(delta[mask]) >= 0.1),
                    win=wt @ dev.win.to_numpy()[k],
                )
            )
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.groupby("axis").mass.sum(), 1)
    np.testing.assert_allclose(table.final - table.initial, table.delta, atol=1e-12)
    table.to_csv(DEST / "valuepath.csv", index=False)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
