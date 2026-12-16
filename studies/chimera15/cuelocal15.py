"""Separate training effects from test windows where delayed responses can be nonzero."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from checksubstitute15 import interval
from cuememory15 import make
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights


def main(prefix):
    from features14 import development

    dev, y, m = load_forecasts()
    _, h, _, truth = development()
    n = len(dev)
    np.testing.assert_array_equal(y, truth[:n])
    h = h[:n]
    live = h[:, -1, :, 5] > 0
    marks = np.load(DEST / "observed_local.npy", mmap_mode="r")[:n]
    enabled = np.concatenate(
        [make(h[ix], marks[ix], "response")[..., 4:].any((1, 2, 3)) for ix in np.array_split(np.arange(n), 40)]
    )
    base = construct(m["candidate"])["both"]
    losses = {}
    for mode in ("current", "response", "peer"):
        a = np.load(DEST / f"{prefix}-{mode}.npy")
        assert a.shape == (6, n, 3) and (a >= 0).all()
        np.testing.assert_allclose(a.sum(2), 1, atol=1e-5)
        q = update(base, a[:, :, [0, 2]].sum(2))
        losses[mode] = ((q - np.eye(5)[y]) ** 2).sum(1)
    rows = []
    for group, mask in (("all", np.ones(n, bool)), ("ten", live.all(1))):
        w = weights(dev[mask])
        for control in ("current", "peer"):
            delta = (losses[control] - losses["response"])[mask]
            for name, include in (("overall", mask), ("present", enabled), ("absent", ~enabled)):
                take = include[mask]
                by = pd.Series(w * take * delta).groupby(dev[mask]["map"].to_numpy()).sum()
                rows.append(
                    dict(
                        group=group,
                        control=control,
                        response=name,
                        n=int(take.sum()),
                        mass=w @ take,
                        maps=(by > 0).sum(),
                        **interval(dev[mask], w, take * delta),
                    )
                )
            np.testing.assert_allclose(rows[-3]["gain"], rows[-2]["gain"] + rows[-1]["gain"], atol=1e-12)
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / f"{prefix}_local.csv", index=False)


if __name__ == "__main__":
    main("cuetransfer" if "--maps" in sys.argv else "cuememory")
