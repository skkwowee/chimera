"""First damage within a pair facing through the same late smoke."""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, load_forecasts
from perception16 import channels
from smokeage16 import ages


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1]
    info = channels(h, True)
    x = h[:n, -1]
    angle = degrees(x)
    old = degrees(h[:n, -2])
    possible = info["available"][:n, -1] & (info["flash"][:n, -1, :, None] <= 0)
    ready = np.load(OUT / "readystate-local.npy")[:n, -1]
    armed = (ready[..., 0] >= 4) & (ready[..., 1] > 0) & (ready[..., 2] == 0)
    edge = np.zeros((n, 10, 10))

    def collect(r, now, tick, xyz, mask):
        pos = x[r, :, :3].copy()
        eye = pos.copy()
        eye[:, 2] += 64 - 18 * x[r, :, 11]
        pos[:, 2] += 45 - 14 * x[r, :, 11]
        scale = np.array([144, 144, 100])
        ray = (pos[None] - eye[:, None]) / scale
        vec = (np.array(xyz) + [0, 0, 60] - eye[:, None]) / scale
        frac = ((ray * vec).sum(-1) / (ray**2).sum(-1).clip(min=1e-9)).clip(0, 1)
        radius = np.linalg.norm(vec - frac[:, :, None] * ray, axis=-1)
        edge[r, mask] = radius[mask]

    count, age = ages(dev, x, collect)
    np.testing.assert_array_equal(count > 0, info["smoke"][:n, -1])
    alone = possible & (count == 1)
    r, a, b = np.where(alone[:, :5, 5:] & alone.transpose(0, 2, 1)[:, :5, 5:])
    b += 5
    equal = age[r, a, b] == age[r, b, a]
    r, a, b = r[equal], a[equal], b[equal]
    assert (edge[r, a, b] <= 1.00001).all()
    damage = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    hit = np.where(damage > 0, damage, 999)
    t = age[r, a, b] / 64
    rows = []
    for label, aim in [("cut", angle), ("previous", old)]:
        first = aim[r, a, b] < aim[r, b, a]
        i, j = np.where(first, a, b), np.where(first, b, a)
        best = aim[r, i, j]
        gap = aim[r, j, i] - best
        own = hit[r, i, j]
        other = hit[r, j, i]
        outer = edge[r, i, j] >= 0.75
        for name, m in [
            ("all", gap > 0),
            ("separated", gap >= 5),
            ("armed", (gap >= 5) & armed[r, i] & armed[r, j]),
            ("edge", outer & (gap > 0)),
            ("central", ~outer & (gap > 0)),
        ]:
            for lo, hi in [(1, 15), (15, 18), (18, 23)]:
                ok = m & (t >= lo) & (t < hi)
                rows.append(
                    dict(
                        aim=label,
                        group=name,
                        lo=lo,
                        hi=hi,
                        pairs=ok.sum(),
                        series=dev.series.iloc[r[ok]].nunique(),
                        closer=((own < other) & (own <= 64) & ok).sum(),
                        farther=((other < own) & (other <= 64) & ok).sum(),
                        tie=((own == other) & (own <= 64) & ok).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "faderace.csv", index=False)
    print(out[out.lo == 18].to_string(index=False))


if __name__ == "__main__":
    main()
