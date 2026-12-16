"""Separate effective regularization from which opening distances are supplied."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import update
from openingaudit15 import variants
from openingref15 import predict
from quietgate15 import gate
from repeatimpact15 import references
from stackmark15 import inputs
from swing15 import DEST, weights


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    ref = references(d, h, y, dev, m, x)
    count, z = variants(d, h)
    usable = count > 0
    mean = z["mean"][:, :4]
    blocks = {f"copies{k}": np.tile(mean, k) for k in (1, 3, 6, 12)}
    blocks.update(
        average=np.tile(mean[:, ::2], 3),
        peak=np.tile(mean[:, 1::2], 3),
        side_a=np.tile(mean[:, :2], 3),
        side_b=np.tile(mean[:, 2:], 3),
        opposite=np.tile(z["opposite"][:, 4:8], 3),
    )
    state = np.c_[x, count, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    truth = np.eye(5)[y[:n]]
    t = np.where(y < 3, y != 1, -1)
    w = weights(dev)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    rows = []
    for split in ("teams", "maps"):
        scores = predict(d, state, blocks, usable, t, n, split)
        for block, q in ref.items():
            ref_loss = ((q - truth) ** 2).sum(1)
            for key, delta in scores.items():
                p = update(q, delta, "change")
                loss = ((p - truth) ** 2).sum(1)
                diff = ref_loss - loss
                by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
                ll = np.log((p[np.arange(n), y[:n]] + 1e-10) / (q[np.arange(n), y[:n]] + 1e-10))
                rows.append(
                    dict(
                        split=split,
                        block=block,
                        recipe=key,
                        reference=w @ ref_loss,
                        brier=w @ loss,
                        quiet=w @ (quiet * diff),
                        maps=(by > 0).sum(),
                        log_gain=w @ ll,
                        **interval(dev, w, diff),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "openshrink.csv", index=False)


if __name__ == "__main__":
    main()
