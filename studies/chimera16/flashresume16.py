"""First firearm discharge around a sampled flash recovery crossing.

The crossing is the first frame with estimated time left at or below
a threshold after being above it. Recovery can precede the frame by
up to half a second, and the flash estimate itself is uncertain.
Controls are nearest live teammates without a positive flash report
during the two-second shot history. Selection is retrospective.
"""

import numpy as np
import pandas as pd
from flashstate16 import DEST, OUT, development, remaining
from history16 import load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    d, h, _, _ = development()
    np.testing.assert_array_equal(dev.win, d.win[:n])
    flash = np.load(DEST / "observed_local.npy", mmap_mode="r")[:n, :, :, 1]
    left = remaining(flash)[:, -5:]
    np.testing.assert_array_equal(left[:, -2:], np.load(OUT / "flashleft-local.npy")[:n])
    pos = h[:n, -5:, :, :3]
    live = h[:n, -5:, :, 5] > 0
    shots = np.load(OUT / "fireclock-local.npz")["counts"][:n] > 0
    assert shots.shape == (n, 4, 10)
    clean = ~(flash[:, -5:] > 0).any(1)
    rows = []
    for cutoff in (0, 0.25, 0.5, 1):
        exits = (left[:, :-1] > cutoff) & (left[:, 1:] <= cutoff) & live[:, 1:]
        r, u, a = np.where(exits[:, :3])
        t = u + 1
        # At t, the interval just ending is u, the following one is t.
        dist = np.linalg.norm(pos[r, t] - pos[r, t, a, None], axis=-1)
        candidate = clean[r] & live[r, t] & (np.arange(10) // 5 == a[:, None] // 5)
        assert not candidate[np.arange(len(a)), a].any()
        b = np.where(candidate, dist, np.inf).argmin(1)
        eligible = candidate.any(1)
        near = dist[np.arange(len(a)), b] <= 600
        alive = live[r, t + 1, a] & live[r, t + 1, b]
        for key, mask in [
            ("matched", eligible),
            ("near", eligible & near),
            ("stable", eligible & alive),
            ("near_stable", eligible & near & alive),
            ("prior_second", eligible & (t >= 2) & (left[r, t - 2, a] > cutoff)),
            ("center", eligible & (t == 2)),
        ]:
            i = r[mask]
            if not len(i):
                continue
            j = t[mask]
            x = a[mask]
            y = b[mask]
            before = shots[i, j - 1, x]
            after = shots[i, j, x]
            control_before = shots[i, j - 1, y]
            control_after = shots[i, j, y]
            both = ~before & ~control_before
            effect = (after.astype(int) - before) - (control_after.astype(int) - control_before)
            by = pd.Series(effect).groupby(dev.series.to_numpy()[i]).mean()
            row = dict(
                threshold=cutoff,
                group=key,
                pairs=len(i),
                windows=np.unique(i).size,
                series=len(by),
                positive=(by > 0).sum(),
                deaths=(~live[i, j + 1, x]).sum(),
                peer_deaths=(~live[i, j + 1, y]).sum(),
                before=before.sum(),
                after=after.sum(),
                peer_before=control_before.sum(),
                peer_after=control_after.sum(),
                contrast=effect.mean(),
                window_contrast=pd.Series(effect).groupby(i).mean().mean(),
                both_quiet=both.sum(),
                resume=(both & after).sum(),
                peer_resume=(both & control_after).sum(),
            )
            if key == "center":
                for name, slot in [("player", x), ("peer", y)]:
                    s = shots[i, :, slot]
                    first = np.where(s.any(1), s.argmax(1), 4)
                    for k, v in enumerate(("earlier", "crossing", "following", "later", "none")):
                        row[f"{name}_{v}"] = int((first == k).sum())
            rows.append(row)
    result = pd.DataFrame(rows)
    print(result[result.group.isin(["matched", "near", "center"])].round(3).to_string(index=False))
    result.to_csv(OUT / "flashresume.csv", index=False)


if __name__ == "__main__":
    main()
