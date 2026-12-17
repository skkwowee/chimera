"""Within-opening comparisons of two helpers with different potential sight."""

import numpy as np
import pandas as pd
from competition16 import degrees
from convert16 import I, J, outcomes
from history16 import OUT, development, load_forecasts
from perception16 import channels


def main():
    _, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    mass, _ = outcomes(live[:, I] & live[:, J], 320)
    row, e = np.where(mass[:n] == 1)
    data = np.load(OUT / "outcomes-local.npz")
    hit = data["damage"]
    tick = hit[row, I[e], J[e]]
    use = tick <= 192
    r, a, b, t = row[use], I[e[use]], J[e[use]], tick[use]
    ids = np.arange(10)
    eligible = live[r] & (ids // 5 == b[:, None] // 5) & (ids != b[:, None])
    diff = hit[r, :, a].astype(int) - t[:, None]
    seen = channels(h, True)["unimpaired"][r, 1, :, a]
    angle = degrees(h[:n, -1])[r, :, a]
    dist = np.linalg.norm(h[r, -1, :, :3] - h[r, -1, a, None, :3], axis=2)
    rows = []
    for mode, mask in (("all", eligible), ("aligned", eligible & (angle <= 30))):
        for bound in (False, True):
            gap = abs(angle[:, :, None] - angle[:, None, :])
            spacing = abs(np.log((dist[:, :, None] + 1) / (dist[:, None, :] + 1)))
            pair = (mask & seen)[:, :, None] & (mask & ~seen)[:, None, :]
            if bound:
                pair &= (gap <= 10) & (spacing <= np.log(1.5))
            cost = np.where(pair, gap + 20 * spacing, np.inf)
            g = np.where(pair.any((1, 2)))[0]
            c, d = np.divmod(cost[g].reshape(len(g), 100).argmin(1), 10)
            assert pair[g, c, d].all()
            for horizon in (32, 128):
                yes = (diff > 0) & (diff <= horizon)
                left, right = yes[g, c], yes[g, d]
                rows.append(
                    dict(
                        group=mode,
                        bounded=bound,
                        seconds=horizon / 64,
                        windows=len(g),
                        series=dev.series.iloc[r[g]].nunique(),
                        visible_only=(left & ~right).sum(),
                        hidden_only=(right & ~left).sum(),
                        both=(left & right).sum(),
                        neither=(~left & ~right).sum(),
                    )
                )
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False))
    frame.to_csv(OUT / "helper.csv", index=False)


if __name__ == "__main__":
    main()
