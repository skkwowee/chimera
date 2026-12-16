"""Test reference side, sample count, timing and sensitivity of the opening adjustment."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import update
from openingref15 import distances, predict
from quietgate15 import gate
from repeatimpact15 import references
from stackmark15 import inputs
from swing15 import DEST, weights


def variants(d, h):
    pos = h[:, ::4, :, :3].reshape(-1, 5, 2, 5, 3).astype(float) / 1000
    full = (h[:, -1, :, 5] > 0).all(1)
    alive = (h[:, -1, :, 5] > 0).reshape(-1, 2, 5)
    rounds = d["round"].to_numpy()
    time = d.seconds.to_numpy()
    count = np.zeros(len(h), int)
    result = {
        k: np.zeros((len(h), 12))
        for k in ("prior", "opposite", "last", "first", "mean", "frozen", "backward", "center")
    }
    for indices in d.groupby(["series", "demo", (d["round"] - 1) // 12]).indices.values():
        if rounds[indices[0]] > 24:
            continue
        previous = []
        for number in sorted(set(rounds[indices])):
            rows = indices[rounds[indices] == number]
            start = rows[np.argmin(time[rows])]
            if previous:
                past = pos[previous]
                mask = alive[previous]
                centroid = (past * mask[:, None, :, :, None]).sum(3, keepdims=True) / mask.sum(2)[
                    :, None, :, None, None
                ]
                for i in rows[full[rows]]:
                    count[i] = len(previous)
                    for key, anchor, active in (
                        ("prior", past, mask),
                        ("opposite", past[:, :, ::-1], mask[:, ::-1]),
                        ("first", past[:1], mask[:1]),
                        ("frozen", past[:, -1:], mask),
                        ("backward", past[:, ::-1], mask),
                        ("center", centroid, np.ones_like(mask[:, :, :1])),
                    ):
                        result[key][i] = distances(pos[i], alive[i], anchor, active)
                    result["last"][i] = np.tile(result["prior"][i, :4], 3)
                    result["mean"][i] = np.tile(result["prior"][i, 4:8], 3)
            previous.append(start)
    return count, result


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    ref = references(d, h, y, dev, m, x)
    count, blocks = variants(d, h)
    usable = count > 0
    state = np.c_[x, count, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    t = np.where(y < 3, y != 1, -1)
    truth = np.eye(5)[y[:n]]
    w = weights(dev)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    baseline = pd.read_csv(DEST / "openingref.csv")
    rows = []
    for split in ("teams", "maps"):
        scores = predict(d, state, blocks, usable, t, n, split)
        for block, q in ref.items():

            def loss(p, truth=truth):
                return ((p - truth) ** 2).sum(1)

            new = loss(update(q, scores["prior"], "change"))
            match = baseline.query(
                "group=='ten' and recipe=='prior' and task=='change' and split==@split and block==@block"
            )
            np.testing.assert_allclose(w @ new, match.brier.item(), atol=1e-9, rtol=0)
            for key, delta in scores.items():
                if key == "prior":
                    continue
                old = loss(update(q, delta, "change"))
                diff = old - new
                by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
                rows.append(
                    dict(
                        split=split,
                        block=block,
                        control=key,
                        reference=w @ old,
                        brier=w @ new,
                        quiet=w @ (quiet * diff),
                        maps=(by > 0).sum(),
                        **interval(dev, w, diff),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "openingaudit.csv", index=False)


if __name__ == "__main__":
    main()
