"""Compare the very same turn toward an alternative opponent with no team sight."""

import numpy as np
import pandas as pd
from history16 import OUT
from switchbins16 import observations


def main():
    dev, x, seen, t = observations()
    t = t[t.alive].copy()
    r, k, a, b = t[["row", "step", "observer", "target"]].to_numpy().T
    i = np.arange(len(t))
    eye = x[r, k, a, :3].copy()
    eye[:, 2] += 64 - 18 * x[r, k, a, 11]
    body = x[r, k, :, :3].copy()
    body[:, :, 2] += 45 - 14 * x[r, k, :, 11]
    delta = body - eye[:, None]
    dist = np.linalg.norm(delta, axis=2).clip(min=1)
    yaw, pitch = np.deg2rad(x[r[:, None], k[:, None] + np.arange(-2, 2), a[:, None], 3:5]).transpose(2, 0, 1)
    view = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    error = np.rad2deg(np.arccos(((view[:, :, None] * (delta / dist[..., None])[:, None]).sum(-1)).clip(-1, 1)))
    pre, _, post = -np.diff(error, axis=1).transpose(1, 0, 2)
    np.testing.assert_allclose(post[i, b], t.post, atol=1e-3)
    angle = error[:, 2]
    gap = abs(angle - angle[i, b, None])
    space = abs(np.log(dist / dist[i, b, None]))
    prior = abs(pre - pre[i, b, None])
    ok = (x[r, k, :, 5] > 0) & (np.arange(10) // 5 == b[:, None] // 5)
    ok &= ~(seen[r, k - 1] | seen[r, k]).any(1)
    ok &= ~seen[r[:, None], k[:, None] + np.arange(-2, 2), a[:, None]].any(1)
    assert not ok[i, b].any()
    cost = gap + 20 * space + prior
    rows = []
    for name, mask in (("nearest", ok), ("matched", ok & (gap < 20) & (space < 0.7) & (prior < 10))):
        j = np.where(mask, cost, np.inf).argmin(1)
        t["contrast"] = post[i, b] - post[i, j]
        t["before"] = pre[i, b] - pre[i, j]
        for changed, g in t[mask.any(1)].groupby("changed"):
            u = g.groupby(["row", "step", "target"])[["contrast", "before"]].mean().groupby(level=0).mean()
            by = u.groupby(dev.series.to_numpy()[u.index]).mean()
            rows.append(
                dict(
                    match=name,
                    changed=changed,
                    observations=len(g),
                    windows=len(u),
                    series=len(by),
                    post=u.contrast.mean(),
                    pre=u.before.mean(),
                    net=(u.contrast - u.before).mean(),
                    positive_series=(by.contrast > by.before).sum(),
                )
            )
    table = pd.DataFrame(rows)
    print(table)
    table.to_csv(OUT / "switchalt.csv", index=False)


if __name__ == "__main__":
    main()
