"""Describe a live teammate joining an existing damage link over the next two seconds."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    live = h[:n, -1, :, 5] > 0
    xyz = h[:n, -1, :, :3].astype(float)
    past = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:]
    r, a, b = np.where((past[:, -1] > 0) & live[:, :, None] & live[:, None, :])
    assert (a // 5 != b // 5).all()
    ids = np.arange(10)
    allies = live[r] & (ids // 5 == a[:, None] // 5) & (ids != a[:, None])
    i, c = np.where(allies & (allies.sum(1) >= 2)[:, None])
    row = r[i]
    target = b[i]

    def nearest(slot):
        distance = np.linalg.norm(xyz[r] - xyz[r, slot, None], axis=2)
        best = np.where(allies, distance, np.inf).min(1)
        return distance[i, c] == best[i], distance[i, c]

    near_a, da = nearest(a)
    near_b, db = nearest(b)
    earlier = past[row, :, c, :].any(1)
    same = earlier[np.arange(len(row)), target]
    any_hit = earlier.any(1)
    incoming = past[row, :, :, c].any((1, 2))
    with np.load(OUT / "outcomes-local.npz") as data:
        delay = data["damage"][row, c, target]
    join = (delay > 0) & (delay <= 128)
    all_rows = np.ones(len(row), bool)
    rows = []
    for previous, valid in (
        ("all", all_rows),
        ("same", same),
        ("no_same", ~same),
        ("other_only", any_hit & ~same),
        ("none", ~any_hit),
    ):
        for relation, match in (
            ("all", all_rows),
            ("near_A", near_a),
            ("far_A", ~near_a),
            ("near_B", near_b),
            ("far_B", ~near_b),
            ("both", near_a & near_b),
            ("A_only", near_a & ~near_b),
            ("B_only", near_b & ~near_a),
            ("neither", ~near_a & ~near_b),
        ):
            m = valid & match
            if not m.any():
                continue
            rows.append(
                dict(
                    previous=previous,
                    nearest=relation,
                    candidates=m.sum(),
                    links=np.unique(i[m]).size,
                    windows=np.unique(row[m]).size,
                    series=dev.series.iloc[row[m]].nunique(),
                    median_A=np.median(da[m]),
                    median_B=np.median(db[m]),
                    received_before=incoming[m].sum(),
                    joins=join[m].sum(),
                    rate=join[m].mean(),
                    links_joined=np.unique(i[m & join]).size,
                )
            )
    table = pd.DataFrame(rows)
    for _, group in table.groupby("previous"):
        for col in ("candidates", "joins"):
            assert group.iloc[0][col] == group[group.nearest.isin(["both", "A_only", "B_only", "neither"])][col].sum()
    print(
        table[(table.previous == "all") | (table.nearest.isin(["all", "both", "neither"]))]
        .round(4)
        .to_string(index=False)
    )
    table.to_csv(OUT / "joinclock.csv", index=False)


if __name__ == "__main__":
    main()
