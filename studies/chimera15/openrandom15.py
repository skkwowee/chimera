"""Repeat the player omission control without selecting a favorable random draw."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import update
from openingref15 import predict
from openrank15 import rank_paths
from repeatimpact15 import references
from stackmark15 import inputs
from swing15 import DEST, weights


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    ref = references(d, h, y, dev, m, x)
    count, z = rank_paths(d, h, repeats=12)
    usable = count > 0
    blocks = {k: v for k, v in z.items() if k.startswith("draw") or k in ("all", "drop_far", "drop_near")}
    state = np.c_[x, count, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    truth = np.eye(5)[y[:n]]
    t = np.where(y < 3, y != 1, -1)
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        scores = predict(d, state, blocks, usable, t, n, split, strength=0.25 * np.sqrt(12))
        for block, q in ref.items():
            losses = {key: ((update(q, delta, "change") - truth) ** 2).sum(1) for key, delta in scores.items()}
            random = np.stack([v for k, v in losses.items() if k.startswith("draw")])
            assert len(random) == 12
            ref_loss = random.mean(0)
            for key in ("all", "drop_far", "drop_near"):
                new = losses[key]
                rows.append(
                    dict(
                        split=split,
                        block=block,
                        recipe=key,
                        reference=w @ ref_loss,
                        brier=w @ new,
                        draws_beaten=((random @ w) > (w @ new)).sum(),
                        random_min=(random @ w).min(),
                        random_max=(random @ w).max(),
                        **interval(dev, w, ref_loss - new),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "openrandom.csv", index=False)


if __name__ == "__main__":
    main()
