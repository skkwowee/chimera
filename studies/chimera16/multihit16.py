"""Describe multi-target damage within five seconds of each development cut."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    live = h[:n, -1, :, 5] > 0
    past = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:] > 0
    with np.load(OUT / "outcomes-local.npz") as data:
        damage = data["damage"][:n]
    assert damage.max() <= 320 and damage.min() >= 0
    future = damage > 0
    assert not (future & ~live[:, None, :]).any()
    times = np.arange(4)[None, :, None]
    frames = []
    for side, tag in enumerate(("T", "CT")):
        own = slice(5 * side, 5 * side + 5)
        other = slice(5 * (1 - side), 5 * (1 - side) + 5)
        before = past[:, :, own, other]
        after = future[:, own, other]
        links = before.any(1)
        count = links.sum((1, 2))
        sources = links.any(2).sum(1)
        targets = links.any(1).sum(1)
        first = np.where(before.any(2), times, 4).min(1)
        last = np.where(before.any(2), times, -1).max(1)
        # One attacker and two victims with non-overlapping half-second hit bins.
        switch = (count == 2) & (sources == 1)
        ordered = switch & (np.where(last < 0, 4, last).min(1) < np.where(first == 4, -1, first).max(1))
        kind = np.select(
            [count == 0, count == 1, switch, (count == 2) & (targets == 1), count == 2],
            ["none", "one", "single", "converge", "disjoint"],
            default="many",
        )
        assert np.all((sources[kind == "disjoint"] == 2) & (targets[kind == "disjoint"] == 2))
        frames.append(
            pd.DataFrame(
                dict(
                    side=tag,
                    series=dev.series,
                    kind=kind,
                    ordered=ordered,
                    eligible=(live[:, own].sum(1) >= 1) & (live[:, other].sum(1) >= 2),
                    targets=after.any(1).sum(1),
                    against=future[:, other, own].any(1).sum(1) >= 2,
                    won=dev.win.to_numpy() == (side == 0),
                )
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    frame["multi"] = frame.targets >= 2
    assert len(frame) == 2 * n and frame.multi.sum() == frame.against.sum()
    rows = []
    for tag in ("both", "T", "CT"):
        side_data = frame if tag == "both" else frame[frame.side == tag]
        for subset, g in (("all", side_data), ("eligible", side_data[side_data.eligible])):
            for kind in ("all", "none", "one", "single", "converge", "disjoint", "many", "ordered"):
                a = g if kind == "all" else g[g.ordered] if kind == "ordered" else g[g.kind == kind]
                rows.append(
                    dict(
                        side=tag,
                        subset=subset,
                        pattern=kind,
                        windows=len(a),
                        series=a.series.nunique(),
                        multi=a.multi.sum(),
                        rate=a.multi.mean(),
                        against=a.against.sum(),
                        both_multi=(a.multi & a.against).sum(),
                        wins=a.won.sum(),
                        multi_wins=(a.multi & a.won).sum(),
                    )
                )
    t = pd.DataFrame(rows)
    for _, part in t.groupby(["side", "subset"]):
        for key in ("windows", "multi", "against", "wins", "multi_wins"):
            assert part.iloc[0][key] == part.iloc[1:-1][key].sum()
    print(t[(t.side == "both") | (t.pattern == "all")].round(4).to_string(index=False))
    t.to_csv(OUT / "multihit.csv", index=False)


if __name__ == "__main__":
    main()
