"""Separate the first-pair score into event frequency, side and player contributions."""

import numpy as np
import pandas as pd
from fallpair16 import I, J, labels
from history16 import OUT, development, load_forecasts
from jointscore16 import normalize
from order16 import interval, score, weights


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    live = development()[1][:, -1, :, 5] > 0
    truth = labels(live[:, I] & live[:, J])[:n].reshape(n, 2, 25)
    rows = []
    for split in ("maps", "teams"):
        old = np.load(OUT / f"fallcredit-{split}-local.npz")["joint"].reshape(n, 2, 25)
        cache = np.load(OUT / f"jointclock-{split}-local.npz")
        for key in ("flat", "grid"):
            new = cache[key].sum(2).reshape(n, 2, 25)

            def loss(p, truth=truth):
                diff = p - truth
                return (diff**2).sum((1, 2)) + diff.sum((1, 2)) ** 2

            for name, p in [
                ("old", old),
                ("rate", normalize(old, (1, 2)) * new.sum((1, 2), keepdims=True)),
                ("side", normalize(old, 2) * new.sum(2, keepdims=True)),
                ("pair", normalize(new, 2) * old.sum(2, keepdims=True)),
                ("new", new),
            ]:
                hazard = p.sum((1, 2))
                assert hazard.max() <= 1.000001
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        stage=name,
                        brier=w @ loss(p),
                        event_ece=score(hazard, truth.sum((1, 2)), w)["ece"],
                        **interval(dev, w, loss(old) - loss(p)),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "jointaudit.csv", index=False)


if __name__ == "__main__":
    main()
