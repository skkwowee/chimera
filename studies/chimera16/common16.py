"""Retrospective check for the same opponent eliminating two known teammates."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from social16 import peer_index

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    live = h[:n, -1, :, 5] > 0
    data = np.load(OUT / "outcomes-local.npz")
    tick, who = data["when"][:n], data["who"][:n]
    times = np.where(tick > 0, tick, 321)
    i = np.arange(n)
    a, b, c = np.argsort(times)[:, :3].T
    first, second = who[i, a], who[i, b]
    ok = (times[i, a] < times[i, b]) & (times[i, b] < times[i, c]) & (a // 5 == b // 5)
    ok &= (first >= 0) & (second >= 0) & (first // 5 != a // 5) & (second // 5 != b // 5)
    ok &= live[i, first] & live[i, second]
    frame = dev[ok]
    w = weights(frame)
    y = (first[ok] == second[ok]).astype(float)
    i, a, b = i[ok], a[ok], b[ok]
    side = np.arange(10) // 5
    valid = live[ok, :, None] & live[ok, None, :] & (side[:, None] != side)
    j = np.arange(len(i))
    rotation = peer_index(live[ok])
    rows = []
    for split in ["teams", "maps"]:
        for profile in ["full", "credit"]:
            raw = np.load(OUT / f"{profile}-{split}-events.npz")["person"][:, i].astype(float)
            mass = (raw[..., :10] * raw[..., 10:20] if profile == "full" else raw[..., 36:]) * valid
            q = mass / mass.sum(2, keepdims=True).clip(min=1e-10)
            x, z = q[:, j, :, a], q[:, j, :, b]
            assert x.shape == (len(i), 3, 10)
            p = (x * z).sum(-1).mean(1)
            swap = (x * np.take_along_axis(z, rotation[:, None, :], axis=2)).sum(-1).mean(1)
            count = valid[j, :, a].sum(1)
            for control, ref in dict(rotated=swap, uniform=1 / count).items():
                loss = (p - y) ** 2
                old = (ref - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        model=profile,
                        control=control,
                        windows=len(i),
                        observed=w @ y,
                        predicted=w @ p,
                        brier=w @ loss,
                        reference=w @ old,
                        **interval(frame, w, old - loss),
                    )
                )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / "common.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
