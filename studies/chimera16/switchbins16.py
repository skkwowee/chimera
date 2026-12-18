"""Historical turns around consecutive single-observer sightings of one opponent.

Each four-frame block measures a pretrend, transition and subsequent turn
against a fixed bearing at the second sighting. Overlapping blocks recur.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def observations():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    x = h[:n, -9:]
    side = np.arange(10) // 5
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n] & (side[:, None] != side)
    unique = seen.sum(2) == 1
    src = seen.argmax(2)
    frames = []
    for k in range(2, 8):
        row, b = np.where(unique[:, k - 1] & unique[:, k])
        old = src[row, k - 1, b]
        new = src[row, k, b]
        candidate = (x[row, k + 1, :, 5] > 0) & (side == old[:, None] // 5) & ~seen[row, k - 2 : k + 2, :, b].any(1)
        i, c = np.where(candidate)
        assert (c != old[i]).all() and (c != new[i]).all()
        r = row[i]
        target = b[i]
        eye = x[r, k, c, :3].copy()
        eye[:, 2] += 64 - 18 * x[r, k, c, 11]
        body = x[r, k, target, :3].copy()
        body[:, 2] += 45 - 14 * x[r, k, target, 11]
        delta = body - eye
        bearing = delta / np.linalg.norm(delta, axis=1, keepdims=True).clip(min=1)
        yaw, pitch = np.deg2rad(x[r, k - 2 : k + 2, c, 3:5]).transpose(2, 0, 1)
        view = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
        error = np.rad2deg(np.arccos((view * bearing[:, None]).sum(2).clip(-1, 1)))
        pre, during, post = -np.diff(error, axis=1).T
        frames.append(
            pd.DataFrame(
                dict(
                    row=r,
                    step=k,
                    target=target,
                    observer=c,
                    changed=old[i] != new[i],
                    alive=x[r, k, old[i], 5] > 0,
                    pre=pre,
                    during=during,
                    post=post,
                    angle=error[:, 2],
                )
            )
        )
    t = pd.concat(frames, ignore_index=True)
    assert not t.duplicated(["row", "step", "observer", "target"]).any()
    return dev, x, seen, t


def main():
    dev, _, _, t = observations()
    rows = []
    for name, mask in (
        ("all", t.row >= 0),
        ("live_source", t.alive),
        ("steady", t.alive & (abs(t.pre) < 10)),
        ("last", t.step == 7),
    ):
        for changed in (False, True):
            g = t[mask & (t.changed == changed)]
            if not len(g):
                continue
            rows.append(
                dict(
                    sample=name,
                    changed=changed,
                    observations=len(g),
                    events=g.groupby(["row", "step", "target"]).ngroups,
                    windows=g.row.nunique(),
                    series=dev.series.iloc[g.row].nunique(),
                    angle=g.angle.mean(),
                    pre=g.pre.mean(),
                    transition=g.during.mean(),
                    post=g.post.mean(),
                    post_minus_pre=(g.post - g.pre).mean(),
                    pre15=(g.pre >= 15).sum(),
                    post15=(g.post >= 15).sum(),
                    pre_rate=(g.pre >= 15).mean(),
                    post_rate=(g.post >= 15).mean(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    table.to_csv(Path(__file__).parent / "development" / "switchbins.csv", index=False)


if __name__ == "__main__":
    main()
