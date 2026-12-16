"""Conditional change scores using only map- and team-excluded forecasts."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from routetransfer15 import MODES
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    dev, y, _ = load_forecasts()
    _, h, _, truth = development()
    np.testing.assert_array_equal(y, truth[: len(dev)])
    valid = y < 3
    d = dev[valid]
    live = h[: len(dev), -1, :, 5][valid] > 0
    a = np.load(DEST / "routetransfer-partial.npy")
    np.testing.assert_allclose(a, np.load(DEST / "mapfine-partial.npy"), atol=1e-6, rtol=0)
    a = a[:, valid][:, :, [0, 2]].sum(2)
    alt = np.load(DEST / "routetransfer-altered.npy")[:, valid].astype(float)
    direct = np.concatenate([np.load(DEST / f"{p}-full.npy") for p in ("transfer", "maprepeat")])[:, valid]
    assert a.shape == direct.shape == (6, len(d))
    w = weights(d)
    rows = []
    maps = []
    for j, mode in enumerate(MODES):
        p = alt[:, :, j]
        for kind, amount in [
            ("individual", ((a[:, :, None] - p[:, :, :10]) * live).sum(2)),
            ("simultaneous", a - p[:, :, 10]),
        ]:
            adj = (a + 0.5 * amount).clip(0, 1)
            for blend in (1, 0.25):

                def losses(v, blend=blend):
                    return ((blend * v + (1 - blend) * direct).mean(0) - (y[valid] != 1)) ** 2

                ref = losses(a)
                new = losses(adj)
                row = dict(mode=mode, kind=kind, blend=blend)
                rows.append(dict(**row, reference=w @ ref, brier=w @ new, **interval(d, w, ref - new)))
                for name in sorted(d["map"].unique()):
                    mask = d["map"].to_numpy() == name
                    maps.append(dict(**row, map=name, windows=mask.sum(), global_gain=w[mask] @ (ref - new)[mask]))
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "routetransfer_team.csv", index=False)
    pd.DataFrame(maps).to_csv(DEST / "routetransfer_maps.csv", index=False)


if __name__ == "__main__":
    main()
