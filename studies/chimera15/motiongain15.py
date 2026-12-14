"""Compare player-specific movement and team gains across forecast-time strata."""

import numpy as np
import pandas as pd
from candidate15 import construct
from sixscene15 import change, update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def motion(p, active, t):
    p = p[..., 1:].astype(float)
    p = p / p.sum(2, keepdims=True)
    teammates = p.reshape(-1, 2, 5, 4)
    live = active.reshape(-1, 2, 5, 1)
    mean = (teammates * live).sum(2, keepdims=True) / live.sum(2, keepdims=True).clip(min=1)
    dispersion = (((teammates - mean) ** 2) * live).sum((1, 2, 3)) / active.sum(1)
    error = np.square(p - np.eye(4)[(t - 1).clip(min=0)]).sum(2)
    return dispersion, (error * (t > 0)).sum(1) / (t > 0).sum(1).clip(min=1)


def main():
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(d)], y)
    states, idx = targets(frame, h, r)
    t = states[: len(d), :, 1]
    active = h[: len(d), -1, :, 5] > 0
    np.testing.assert_array_equal(t >= 0, active & (idx[: len(d), None] >= 0))
    use = (t > 0).any(1)
    assert (y[use] < 3).all()
    old = construct(m["candidate"])["both"]
    errors = {}
    team = {}
    spread = {}
    for k in ("partial", "shuffle"):
        p = np.load(DEST / f"fineplayer-players-{k}.npy")
        spread[k], errors[k] = motion(p, active, t)
        q = np.load(DEST / f"fineplayer-{k}.npy")[:, :, [0, 2]].sum(2)
        team[k] = change(update(old, q))
    move = errors["shuffle"] - errors["partial"]
    truth = (y != 1).astype(float)
    gain = (team["shuffle"] - truth) ** 2 - (team["partial"] - truth) ** 2
    w = weights(d[use])
    rows = []
    # Split on predicted movement disagreement within coarse risk and roster groups.
    risk = np.minimum((10 * change(old)).astype(int), 9)
    group = risk * 2 + active.all(1)
    high = np.zeros(len(d), bool)
    for key in np.unique(group):
        ind = group == key
        high[ind] = spread["partial"][ind] > np.median(spread["partial"][ind])
    for axis, category in [
        ("all", np.ones(len(d), bool)),
        ("ten", active.all(1)),
        ("dispersion", high),
        ("movement_improved", move > 0),
    ]:
        for value in np.unique(category[use]):
            take = category[use] == value
            mask = use & (category == value)
            wt = w[take] / w[take].sum()
            g = pd.Series(wt * gain[mask]).groupby(d.series.to_numpy()[mask]).sum()
            rows.append(
                dict(
                    axis=axis,
                    high=bool(value),
                    windows=mask.sum(),
                    mass=w[take].sum(),
                    series=len(g),
                    improved=(g > 0).sum(),
                    prevalence=wt @ truth[mask],
                    movement_gain=wt @ move[mask],
                    change_gain=wt @ gain[mask],
                    dispersion=wt @ spread["partial"][mask],
                )
            )
    table = pd.DataFrame(rows)
    for _, block in table.groupby("axis"):
        np.testing.assert_allclose(block.mass.sum(), 1)
        np.testing.assert_allclose(block.mass @ block.change_gain, w @ gain[use])
    table.to_csv(DEST / "motiongain.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
