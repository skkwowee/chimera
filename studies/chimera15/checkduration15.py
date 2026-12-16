"""Score duration and timing supervision against the selected six-seed forecast."""

import sys

import numpy as np
import pandas as pd
import torch
from candidate15 import construct
from duration15 import MODES, labels, rotate
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights


def check():
    h = np.ones((4, 17, 10, 6))
    h[1, 7:, 6, 5] = 0
    h[1, 12:, 0, 5] = 0
    h[3, 15:, 2, 5] = 0
    occ, first, known, end = labels(h, np.array([1, -1, 3, -1]))
    np.testing.assert_allclose(occ, [[0, 0.5, 0.5], [0, 1, 0], [0.2, 0.8, 0], [0, 1, 0]])
    np.testing.assert_array_equal(known, [True, False, True, False])
    np.testing.assert_array_equal(end, [1, 1, 0, 1])
    np.testing.assert_array_equal(first[[0, 0, 2], [6, 0, 2]], [0, 5, 8])
    a = torch.arange(6)
    torch.testing.assert_close(rotate(a, torch.tensor([0, 1, 0, 1, 2, -1]), 3), torch.tensor([2, 3, 0, 1, 4, 5]))
    b = torch.tensor([[-1, 2, 4], [1, -1, -1]])
    torch.testing.assert_close(rotate(b, (b >= 0).long() - 1, 1), torch.tensor([[-1, 1, 2], [4, -1, -1]]))
    print("Duration targets and cyclic shifts checked")


def main(prefix="duration", modes=MODES, controls=(("matched", "duration"), ("permuted", "timing"))):
    from features14 import development

    d, y, m = load_forecasts()
    _, h, _, truth = development()
    np.testing.assert_array_equal(y, truth[: len(d)])
    full = (h[: len(d), -1, :, 5] > 0).all(1)
    base = construct(m["candidate"])["both"]
    paths = {"selected": "refitfine-partial", **{k: prefix + "-" + k for k in modes}}
    q = {}
    for key, path in paths.items():
        a = np.load(DEST / f"{path}.npy")
        assert a.shape == (6, len(d), 3) and (a >= 0).all()
        np.testing.assert_allclose(a.sum(2), 1, atol=1e-5)
        q[key] = a[:, :, [0, 2]].sum(2)
    scores = {}
    for key, a in q.items():
        scores[key] = np.stack(
            [
                ((update(base, a[ix]) - np.eye(5)[y]) ** 2).sum(1)
                for ix in [slice(None), slice(3), slice(3, None), *[slice(i, i + 1) for i in range(6)]]
            ]
        )
    records = []
    for name, mask in [("all", np.ones(len(d), bool)), ("ten", full)]:
        w = weights(d[mask])
        series = d.series.to_numpy()[mask]
        for ctrl, recipe in [("selected", k) for k in modes] + list(controls):
            a = scores[ctrl][:, mask]
            b = scores[recipe][:, mask]
            gains = (a - b) @ w
            by = pd.Series(w * (a[0] - b[0])).groupby(series).sum().to_numpy()
            assert len(by) == 16
            np.testing.assert_allclose(by.sum(), gains[0], atol=1e-12)
            lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
            records.append(
                dict(
                    group=name,
                    control=ctrl,
                    recipe=recipe,
                    reference=a[0] @ w,
                    brier=b[0] @ w,
                    gain=gains[0],
                    lower=lo,
                    upper=hi,
                    improved=(by > 0).sum(),
                    first=gains[1],
                    second=gains[2],
                    seeds=(gains[3:] > 0).sum(),
                )
            )
    table = pd.DataFrame(records)
    np.testing.assert_allclose(table.iloc[0].reference, 0.34221059052, atol=1e-8)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / f"{prefix}_team.csv", index=False)


if __name__ == "__main__":
    check()
    if "--test" not in sys.argv:
        main()
