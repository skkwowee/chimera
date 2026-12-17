"""Select a history using one seed and measure its removal on the other two seeds."""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    drop = "--drop" in sys.argv
    profile = "tendrop" if drop else "tenmask"
    prefix = "dropexplain" if drop else "tenexplain"
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"{prefix}-{split}-local.npz")
        ix = cache["ix"]
        frame = dev.iloc[ix]
        w = weights(frame)
        y = frame.win.to_numpy(float)
        p = np.load(OUT / f"{profile}-{split}-local.npz")["p"].astype(float)
        travel = np.linalg.norm(np.diff(h[ix, -5:, :, :3], axis=1), axis=-1).sum(1)
        for unit in ("phi", "pair"):
            v = cache[unit]
            ids = np.arange(10)[:, None] if unit == "phi" else cache["pairs"]
            masks = 1023 - (1 << ids).sum(1)
            group = (ids // 5).sum(1)
            movement = travel[:, ids].sum(2)
            summary = []
            pair_diff = []
            for s in range(3):
                j = np.arange(len(ix))
                best = abs(v[s]).argmax(1)
                other = p[np.arange(3) != s].mean(0)
                full = other[:, -1]
                removed = other[:, masks]
                same = (group[None, :] == group[best, None]) & (np.arange(len(ids)) != best[:, None])
                control = np.where(same, abs(movement - movement[j, best, None]), np.inf).argmin(1)
                assert same[j, control].all()
                top = removed[j, best]
                alt = removed[j, control]
                if unit == "pair":
                    second = full[:, None] + removed - other[:, 1023 - (1 << ids)].sum(2)
                    pair_diff.append([abs(second[j, best]), abs(second[j, control])])
                summary.append(
                    np.stack([abs(full - top), abs(full - alt), (top - y) ** 2, (alt - y) ** 2, (full - y) ** 2])
                )
            effect, placebo, toploss, altloss, base = np.mean(summary, 0)
            measures = [
                ("absolute_change", effect, placebo),
                ("loss_increase", toploss - base, altloss - base),
            ]
            if pair_diff:
                measures.append(("interaction", *np.mean(pair_diff, 0)))
            for measure, a, b in measures:
                rows.append(
                    dict(
                        split=split,
                        unit=unit,
                        measure=measure,
                        selected=w @ a,
                        matched=w @ b,
                        **interval(frame, w, a - b),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.selected - t.matched, t.gain, atol=1e-12)
    t.to_csv(OUT / ("droprank.csv" if drop else "tenrank.csv"), index=False)
    print(t.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
