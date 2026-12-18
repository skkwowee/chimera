"""Opposing listener speed around step onsets, with matched teammate controls.

Take four complete 125 ms intervals either side of the event, omitting
the straddling interval when off-grid. Compare one pair per onset, matched
on earlier speed, recent speed and radial movement. Descriptive only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def measurements(d):
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")[: len(d)]
    view = np.load(OUT / "pastview-local.npz")["possible"][: len(d), -5:]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][: len(d)]
    parts = []
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as z:
            onset, pose = z["onset"], z["pose"]
        a, b = np.where(onset[..., 0] > 0)
        t = 128 - onset[a, b, 0].astype(int)
        u = np.repeat(np.flatnonzero((t >= 32) & (t <= 96)), 5)
        if not len(u):
            continue
        j = b[u]
        i = 5 * (1 - j // 5) + np.arange(len(u)) % 5
        r = ix[a[u]]
        x = pose[a[u], j, :, i]
        y = pose[a[u], j, :, j]
        source = onset[a[u], j, 2:]
        radius = onset[a[u], j, 1]
        dist = np.linalg.norm(x[:, 1, 1:4] - source, axis=1)
        pre = t[u] // 8
        post = (t[u] + 7) // 8
        old = fine[r[:, None], pre[:, None] + np.arange(-4, 1), i[:, None]]
        new = fine[r[:, None], post[:, None] + np.arange(5), i[:, None]]
        exact = pre == post
        np.testing.assert_allclose(old[exact, -1, :3], x[exact, 1, 1:4], atol=0.01)

        def speed(p):
            return np.linalg.norm(np.diff(p[:, :, :2], axis=1), axis=2) * 8

        before, after = speed(old), speed(new)
        ok = (old[..., 5] > 0).all(1) & (new[..., 5] > 0).all(1) & (y[:, 1, 0] > 0) & (x[:, 1, 0] > 0)
        ok &= (before.max(1) < 500) & (after.max(1) < 500) & (radius > 0)
        stable = (old[:, 0, 5] == new[:, -1, 5]) & (y[:, 0, 0] == y[:, -1, 0])
        quiet = stable & ~view[r, :, i, j].any(1) & ~fire[r, :, i].any(1) & ~fire[r, :, j].any(1)
        radial = np.linalg.norm(old[:, [0, -1], :3] - source[:, None], axis=2)
        data = dict(
            series=series,
            event=10 * r + j,
            ct=i >= 5,
            dist=dist,
            gap=dist - radius,
            early=before[:, :2].mean(axis=1),
            recent=before[:, 2:].mean(axis=1),
            approach=2 * (radial[:, 0] - radial[:, 1]),
            exact=exact,
            quiet=quiet,
            wait=(post * 8 - t[u]) / 64,
        )
        for k in range(4):
            data[f"pre{k}"] = before[:, 3 - k]
            data[f"post{k}"] = after[:, k]
        parts.append(pd.DataFrame(data)[ok])
    return pd.concat(parts, ignore_index=True)


def matched(f, offset):
    gap = f.gap - offset
    a = f[(gap <= 0) & (gap >= -300)]
    b = f[(gap > 0) & (gap <= 300)]
    m = a.reset_index().merge(b.reset_index(), on="event", suffixes=("_a", "_b"))
    score = abs(m.dist_a - m.dist_b) / 300
    valid = np.ones(len(m), bool)
    for name, scale in [("early", 60), ("recent", 40), ("approach", 80)]:
        delta = abs(m[name + "_a"] - m[name + "_b"]) / scale
        valid &= delta <= 1
        score += delta
    m["score"] = score
    q = m[valid].sort_values("score").drop_duplicates("event")
    return q.index_a.to_numpy(), q.index_b.to_numpy()


def main():
    d = pd.read_csv(OUT.parent / "chimera12/rows.csv")
    f = measurements(d)
    rows = []
    moving = f.recent >= 80
    for label, mask in dict(
        all=f.dist >= 0, moving=moving, quiet=f.quiet, quiet_moving=moving & f.quiet, ct=f.ct, t=~f.ct, exact=f.exact
    ).items():
        for offset in [0, -300, 300]:
            a, b = matched(f[mask], offset)
            if len(a) == 0:
                continue
            inner, outer = f.loc[a].reset_index(drop=True), f.loc[b].reset_index(drop=True)
            assert (inner.event == outer.event).all()
            for k in range(4):

                def calc(g, k=k):
                    before = g[[f"pre{j}" for j in range(k + 1)]].mean(axis=1)
                    after = g[[f"post{j}" for j in range(k + 1)]].mean(axis=1)
                    return before, after, after - before

                p, q, m = calc(inner)
                u, v, n = calc(outer)
                by = (m - n).groupby(inner.series).agg(["sum", "size"]).to_numpy()
                ids = np.random.default_rng(16).integers(0, len(by), size=(2000, len(by)))
                numerator, denominator = by[ids].sum(1).T
                lo, hi = np.quantile(numerator / denominator, [0.025, 0.975])
                rows.append(
                    dict(
                        group=label,
                        offset=offset,
                        span_ms=125 * (k + 1),
                        pairs=len(a),
                        series=len(by),
                        wait_ms=1000 * inner.wait.mean(),
                        before=p.mean(),
                        after=q.mean(),
                        control_before=u.mean(),
                        control_after=v.mean(),
                        change=m.mean(),
                        control_change=n.mean(),
                        difference=(m - n).mean(),
                        lower=lo,
                        upper=hi,
                        slower=(by[:, 0] < 0).sum(),
                        bin_speed=inner[f"post{k}"].mean(),
                        control_speed=outer[f"post{k}"].mean(),
                        stopped=(inner[f"post{k}"] < 40).mean(),
                        control_stopped=(outer[f"post{k}"] < 40).mean(),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "finebrake.csv", index=False)
    print(
        table[(table.offset == 0) & table.group.isin(["all", "moving", "quiet_moving"])].round(3).to_string(index=False)
    )


if __name__ == "__main__":
    main()
