"""Estimate potential teammate overlap on four map-clear rays, development only."""

import numpy as np
import pandas as pd
from convert16 import I, J, outcomes
from history16 import OUT, development, load_forecasts
from perception16 import channels


def overlap(start, end, foot, height, radius):
    # Project the blocker axis onto the sight line in XY. Also test nearest
    # points to the two spherical caps for sloped views.
    ray = end - start
    base = foot - start
    norm = (ray**2).sum(1).clip(min=1e-9)
    t = (ray[:, :2] * base[:, :2]).sum(1) / (ray[:, :2] ** 2).sum(1).clip(min=1e-9)
    lo = base[:, 2] + radius
    hi = base[:, 2] + height - radius

    def cap(z):
        return ((ray[:, :2] * base[:, :2]).sum(1) + z * ray[:, 2]) / norm

    out = []
    for left, right in ((0, 1), (1, np.inf)):
        test = np.stack([t, cap(lo), cap(hi)], 1).clip(left, right)
        pts = test[..., None] * ray[:, None]
        delta = pts - base[:, None]
        delta[:, :, 2] = pts[:, :, 2] - pts[:, :, 2].clip(lo[:, None], hi[:, None])
        out.append(((delta**2).sum(2) < radius**2).any(1))
    return np.stack(out, 1)


def main():
    _, h, _, _ = development()
    n = len(load_forecasts()[0])
    x = h[:n, -1]
    live = h[:, -1, :, 5] > 0
    mass, _ = outcomes(live[:, I] & live[:, J], 320)
    r, e = np.where(mass[:n] == 1)
    a, b = I[e], J[e]
    ids = np.arange(10)
    g, c = np.where(live[r] & (ids // 5 == b[:, None] // 5) & (ids != b[:, None]))
    r, a, b = r[g], a[g], b[g]
    data = np.load(OUT / "outcomes-local.npz")
    hit = data["damage"]
    t = hit[r, a, b]
    dt = hit[r, c, a].astype(int) - t
    seen = channels(h, True)["unimpaired"][r, 1, c, a]
    rays = np.load(OUT / "sight-local.npy")[r, 1, c, a]
    start = x[r, c, :3].copy()
    start[:, 2] += 64 - 18 * x[r, c, 11]
    end = x[r, a, :3].copy()
    end[:, 2] += 45 - 14 * x[r, a, 11]
    head = x[r, a, :3].copy()
    head[:, 2] += 64 - 18 * x[r, a, 11]
    diff = end - start
    off = np.column_stack([-diff[:, 1], diff[:, 0], np.zeros(len(c))])
    off *= 12 / np.linalg.norm(off, axis=1, keepdims=True).clip(min=1)
    foot = x[r, b, :3]
    height = 72 - 18 * x[r, b, 11]
    rows = []
    for radius in (12, 16):
        occ = np.stack([overlap(start, p, foot, height, radius) for p in (end, head, end + off, end - off)], 1)
        block = (occ & rays[:, :, None]).any(1)
        for subset, scope in (("unimpaired", seen), ("map_clear", rays.any(1))):
            for name, group in (
                ("all", np.ones_like(seen)),
                ("front", block[:, 0]),
                ("behind", block[:, 1] & ~block[:, 0]),
                ("neither", ~block.any(1)),
            ):
                k = (t <= 192) & scope & group
                rows.append(
                    dict(
                        radius=radius,
                        subset=subset,
                        group=name,
                        candidates=k.sum(),
                        windows=len(np.unique(r[k])),
                        fast=((dt[k] > 0) & (dt[k] <= 32)).sum(),
                        later=((dt[k] > 32) & (dt[k] <= 128)).sum(),
                        no_reply=((dt[k] <= 0) | (dt[k] > 128)).sum(),
                    )
                )
    table = pd.DataFrame(rows)
    assert (table.fast + table.later + table.no_reply == table.candidates).all()
    print(table.to_string(index=False))
    table.to_csv(OUT / "bodyblock.csv", index=False)


if __name__ == "__main__":
    main()
