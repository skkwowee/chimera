"""Describe the observer's exposure after firstturn16 sight onset.

Observer A sees B at t-0.5 and both survive to t. The incoming ray is
B eye to A torso. The outgoing sensitivity reverses that direction.
Frozen endpoints isolate geometric sufficiency, not intent or causality.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1][:n]
    side = np.arange(10) // 5
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n, -4:] & (side[:, None] != side)
    r, a = np.where(~seen[:, :2].any((1, 3)) & (seen[:, 2].sum(2) == 1) & (h[:, -1, :, 5] > 0))
    b = seen[r, 2, a].argmax(1)
    alive = h[r, -1, b, 5] > 0
    r, a, b = r[alive], a[alive], b[alive]
    mutual = seen[r, 2, b, a]
    pred = np.load(OUT / "fallcredit-maps-local.npz")["pred"][r]
    expected = np.where(a < 5, pred, 1 - pred)
    won = dev.win.to_numpy()[r] == (a < 5)
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    back = gun[r, b, a, 0]
    hit = gun[r, a, b, 0]
    hurt = (back > 0) & (back <= 64)
    dealt = (hit > 0) & (hit <= 64)
    cover = np.load(OUT / "covermotion-local.npy", mmap_mode="r")
    sight = np.load(OUT / "sight-local.npy", mmap_mode="r")
    rows = []
    for ray, i, j in (("incoming", b, a), ("outgoing", a, b)):
        z = cover[r, i, j]
        for t in (0, 1):
            np.testing.assert_array_equal(z[:, t, t], sight[r, t, i, j, 0])
        by_eye = ~z[:, 1, 0]
        by_body = ~z[:, 0, 1]
        observer, opponent = (by_body, by_eye) if ray == "incoming" else (by_eye, by_body)
        status = np.select(
            [~z[:, 0, 0], z[:, 1, 1], observer & opponent, observer, opponent],
            ["initially_blocked", "still_clear", "either_alone", "observer_only", "opponent_only"],
            default="joint_only",
        )
        for group, mask in (("all", r >= 0), ("mutual", mutual), ("oneway", ~mutual)):
            for role in np.unique(status[mask]):
                use = mask & (status == role)
                rows.append(
                    dict(
                        ray=ray,
                        group=group,
                        motion=role,
                        actors=use.sum(),
                        windows=len(np.unique(r[use])),
                        series=dev.series.iloc[r[use]].nunique(),
                        incoming_hits=hurt[use].sum(),
                        incoming_rate=hurt[use].mean(),
                        outgoing_hits=dealt[use].sum(),
                        wins=won[use].sum(),
                        expected_wins=expected[use].sum(),
                        residual=(won[use] - expected[use]).mean(),
                    )
                )
    table = pd.DataFrame(rows)
    assert table.actors.sum() == 4 * len(r)
    print(table[(table.ray == "incoming") | (table.group == "all")].round(4).to_string(index=False))
    table.to_csv(OUT / "breaksight.csv", index=False)


if __name__ == "__main__":
    main()
