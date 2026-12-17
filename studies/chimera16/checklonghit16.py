"""Coverage of death windows and Brier for five-second opening damage."""

import numpy as np
import pandas as pd
from convert16 import I, J, interval, weights
from firstrike16 import labels
from history16 import OUT, development, load_forecasts


def main():
    _, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    alive = h[:, -1, :, 5] > 0
    valid = alive[:, I] & alive[:, J]
    deaths = np.load(OUT / "outcomes-local.npz")["when"][:n]
    died = ((deaths > 0) & (deaths <= 320)).any(1)
    y = labels(valid, 320)[:n]
    short = labels(valid)[:n]
    assert np.all(y[:, -1] <= short[:, -1])
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"longhit-{split}-local.npz")
        loss = {}
        for key, p in pred.items():
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            assert p[:, :-1][~valid[:n]].max() < 1e-8
            loss[key] = ((p - y) ** 2).sum(1)
        b = loss["both"]
        for ref in ("peer", "smoke", "flash"):
            a = loss[ref]
            rows.append(
                dict(
                    split=split,
                    control=ref,
                    deaths=died.sum(),
                    covered1=(short[died, -1] == 0).sum(),
                    covered5=(y[died, -1] == 0).sum(),
                    reference=w @ a,
                    brier=w @ b,
                    **interval(dev, w, a - b),
                )
            )
    t = pd.DataFrame(rows)
    print(t.round(7).to_string(index=False))
    t.to_csv(OUT / "longhit.csv", index=False)


if __name__ == "__main__":
    main()
