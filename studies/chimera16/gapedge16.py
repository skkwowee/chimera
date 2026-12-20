"""One chronological 0.15 directional first-damage shift per scored round.
Compare current torso rays with +0.25 or +0.50 second projections. Either
means a change at one or both times relative to now. Favored refers to
the change, not absolute probability. Select one opening by minimum current
aim error before inspecting damage. Tied first pairs never get edge credit.
Static geometry ignores utility and does not show what a player perceived.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, load_forecasts


def main():
    dev = load_forecasts()[0]
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = dev.seconds.to_numpy()
    history = np.load(OUT.parent / "chimera12/history.npy", mmap_mode="r")
    sight = np.load(OUT / "sight-local.npy", mmap_mode="r")
    projected = np.load(OUT / "projectray-local.npy", mmap_mode="r")
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    side = np.arange(10) // 5
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaprace-{split}-local.npz")
        r = z["r"]
        assert len(r) == 8854 and r.max() < len(dev)
        shift = (z["forward"] - z["state"]) @ np.array([1.0, -1.0])
        order = np.lexsort((sec[r], rd[r]))
        crossings = order[abs(shift[order]) >= 0.15]
        a = crossings[np.unique(rd[r[crossings]], return_index=True)[1]]
        favored = (shift[a] < 0).astype(int)
        b = r[a]
        h = history[b, -1]
        theta = degrees(h)
        live = h[:, :, 5] > 0
        valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
        static = sight[b, -1, :, :, 0] & valid
        rays = projected[b, :, :, 0, :] & valid[..., None]
        own = favored[:, None, None] == side[None, :, None]
        g = gun[b, :, :, 0]
        times = np.where((g > 0) & (g <= 192), g, 193)
        first = times.min((1, 2))
        edges = (times == first[:, None, None]) & (first[:, None, None] <= 192)
        one = edges.sum((1, 2)) == 1
        ours = (edges & own).any((1, 2))
        theirs = (edges & ~own).any((1, 2))
        win = ours & ~theirs

        def closest(mask, theta=theta):
            error = np.where(mask, theta, np.inf).reshape(len(mask), -1)
            return error.min(1), error.argmin(1)

        for mode, future in dict(either=rays, half=rays[..., 1:]).items():
            opening = own & ~static & future.any(-1)
            closing = ~own & static & (~future).any(-1)
            angle, chosen = closest(opening)
            other, _ = closest(closing)
            opened = np.isfinite(angle)
            closed = np.isfinite(other)
            kind = np.select([opened & closed, opened, closed], ["mixed", "opening", "closing"], default="neither")
            match = (edges & opening).any((1, 2)) & one
            picked = edges.reshape(len(b), -1)[np.arange(len(b)), chosen] & opened & one
            assert (picked <= match).all()
            for key, m in dict(
                all=b >= 0,
                opening=kind == "opening",
                closing=kind == "closing",
                mixed=kind == "mixed",
                neither=kind == "neither",
                any_open=opened,
                aligned=angle <= 15,
                off_axis=opened & (angle > 15),
            ).items():
                if not m.any():
                    continue
                rows.append(
                    dict(
                        split=split,
                        horizon=mode,
                        group=key,
                        calls=m.sum(),
                        series=dev.series.iloc[b[m]].nunique(),
                        opening=opened[m].sum(),
                        closing=closed[m].sum(),
                        opening_pairs=opening[m].sum(),
                        aligned=(angle[m] <= 15).sum(),
                        closing_aligned=(other[m] <= 15).sum(),
                        median_open_deg=np.median(angle[m & opened]) if (m & opened).any() else np.nan,
                        median_close_deg=np.median(other[m & closed]) if (m & closed).any() else np.nan,
                        favored_first=win[m].sum(),
                        opposed_first=(theirs & ~ours)[m].sum(),
                        side_tie=(theirs & ours)[m].sum(),
                        none=(first[m] > 192).sum(),
                        unique_first=one[m].sum(),
                        unique_favored=(one & win)[m].sum(),
                        edge_match=match[m].sum(),
                        best_aim_match=picked[m].sum(),
                        edge_within_1s=(match & (first <= 64))[m].sum(),
                        median_matched_s=np.median(first[m & match]) / 64 if (m & match).any() else np.nan,
                        round_wins=(dev.win.to_numpy()[b[m]] == (favored[m] == 0)).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    assert (out.favored_first + out.opposed_first + out.side_tie + out.none == out.calls).all()
    out.to_csv(OUT / "gapedge.csv", index=False)
    print(out.query("horizon=='either'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
