"""Paired adjacent-bin firing around primary pickups, scored development only.

Bins (t-32,t] at 64 ticks/s. Discard the pickup bin for time order. The
silent flag is a comparison group, never a receipt by a listener. Rounds
must reach the forecast tick, and a primary need not be the gun fired.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def compare(d, h, pick, fire, view):
    n, bins, slots = fire.shape
    assert slots == 10 and bins in (4, 8)
    assert pick.shape == (n, 8, 10, 6) and view.shape == (n, 9, 10, 10)
    start = 8 - bins
    # Exclude multiple same-bin pickups and bins without both flanks.
    r, b, i = np.where(pick[..., 0] == 1)
    paired = (b > start) & (b < 7)
    r, b, i = r[paired], b[paired], i[paired]
    lag, silent = pick[r, b, i, 1:3].T
    assert ((lag >= 0) & (lag < 32)).all() and np.isin(silent, [0, 1]).all()
    pos = pick[r, b, i, 3:]
    assert np.isfinite(pos).all()
    # The nine history frames are bin boundaries, with frame 8 at cutoff.
    frames = h[:, -9:]
    x = frames[r, b]
    end = frames[r, b + 1]
    before = fire[r, b - start - 1]
    during = fire[r, b - start]
    after = fire[r, b - start + 1]
    opponent = np.arange(10)[None, :] // 5 != i[:, None] // 5
    live = (x[..., 5] > 0) & (end[..., 5] > 0)
    eligible = opponent & live
    # Event location measured, opponent location approximated at preceding boundary.
    distance = np.linalg.norm(x[..., :3] - pos[:, None], axis=2)
    hidden = ~(view[r, b, :, i] | view[r, b + 1, :, i])
    survived = frames[r, b + 2, :, 5] > 0
    groups = {
        "picker": np.arange(10)[None, :] == i[:, None],
        "opponent": eligible,
        "hidden_opponent": eligible & hidden,
        "surviving_opponent": eligible & survived,
    }
    rows = []
    for group, keep in groups.items():
        for band, within in {
            "all": True,
            "under500": distance < 500,
            "500to1000": (distance >= 500) & (distance < 1000),
            "1000plus": distance >= 1000,
        }.items():
            if group == "picker" and band != "all":
                continue
            for code, tag in enumerate(("non_silent", "silent")):
                u, j = np.where(keep & within & (silent == code)[:, None])
                a = before[u, j]
                m = during[u, j]
                z = after[u, j]
                gap = (z > 0).astype(int) - (a > 0)
                series = pd.Series(gap).groupby(d.series.to_numpy()[r[u]]).mean()
                rows.append(
                    dict(
                        group=group,
                        distance=band,
                        flag=tag,
                        events=len(np.unique(u)),
                        windows=len(np.unique(r[u])),
                        pairs=len(u),
                        series=len(series),
                        before=(a > 0).sum(),
                        during=(m > 0).sum(),
                        after=(z > 0).sum(),
                        start=((a == 0) & (z > 0)).sum(),
                        stop=((a > 0) & (z == 0)).sum(),
                        shots_before=a.sum(),
                        shots_after=z.sum(),
                        change=gap.mean() if len(u) else np.nan,
                        series_change=series.mean(),
                        series_increase=(series > 0).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    assert out.loc[out.group == "picker", "events"].sum() == len(r)
    return out


def main():
    base = OUT.parent / "chimera12"
    d = pd.read_csv(base / "rows.csv")
    h = np.load(base / "history.npy", mmap_mode="r")
    n = len(d)
    pick = np.load(OUT / "pickclock-local.npy", mmap_mode="r")[:n]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:n]
    view = np.load(OUT / "pastview-local.npz")["possible"][:n]
    table = compare(d, h, pick, fire, view)
    print("Scored pickup bins, multi-event bins", (pick[..., 0] > 0).sum(), (pick[..., 0] > 1).sum())
    print(table[table.group.isin(["picker", "opponent"])].round(4).to_string(index=False))
    table.to_csv(OUT / "replypickfire.csv", index=False)


if __name__ == "__main__":
    main()
