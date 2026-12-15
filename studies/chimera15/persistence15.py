"""How well can unchanged recent team speed identify the real next clip?"""

import numpy as np
import pandas as pd
from retrieval15 import clips
from swing15 import DEST, load_forecasts
from transitions15 import targets


def main():
    from features14 import development

    d, y, _ = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(y, labels[: len(y)])
    _, idx = targets(frame, h, r)
    x, valid = clips(h, idx)
    assert valid[: len(d)].sum() == 4732
    rows = []
    for fold in range(8):
        i = np.flatnonzero(valid[: len(d)] & (d.fold.to_numpy() == fold))
        meta = d.iloc[i]
        assert meta.groupby("demo").series.nunique().eq(1).all()
        demo = meta.demo.to_numpy()
        rd = meta["round"].to_numpy()
        sec = meta.seconds.to_numpy()
        mask = (
            (demo[:, None] == demo[None, :]) & (rd[:, None] != rd[None, :]) & (abs(sec[:, None] - sec[None, :]) <= 10)
        )
        past = np.linalg.norm(np.diff(h[i, -3:, :, :3], axis=1), axis=-1) / 125
        query = past.clip(0, 2).reshape(len(i), 2, 2, 5).mean((1, 3)).astype(float)
        for seconds in [2, 5]:
            key = x[i, : seconds * 2, :, 0].mean(1).astype(float)
            dist = np.square(query[:, None] - key[None, :]).sum(2)
            win = (dist.diagonal()[:, None] < dist) + 0.5 * (dist.diagonal()[:, None] == dist)
            for group, use in [("clock", mask), ("matched", mask & (y[i, None] == y[i][None, :]))]:
                count = use.sum(1)
                keep = count > 0
                ranks = (use * win).sum(1)[keep] / count[keep]
                rows.append(dict(seconds=seconds, group=group, windows=len(ranks), wins=ranks.sum()))
    table = pd.DataFrame(rows).groupby(["seconds", "group"]).sum().reset_index()
    table["rate"] = table.wins / table.windows
    print(table.round(5).to_string(index=False))
    table.to_csv(DEST / "retrieval_persistence.csv", index=False)


if __name__ == "__main__":
    main()
