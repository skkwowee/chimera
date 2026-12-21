"""Reassess the responder at +0.5 s, before HP changes.

Retain all five candidates and the original flashed targets. Require
unchanged HP for all ten, no gun damage through tick +32 and no plant.
The forecast window ends at +128. All models see the same original
resources, cues and flash reports. Vary the pose, aim and motion only.
"""

import numpy as np
import pandas as pd
from fusehunt16 import fit
from fuserisk16 import sets
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from popfire16 import design
from recoverfield16 import rays


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "popgrid-local.npz") as z:
        grid = dict(z)
    with np.load(OUT / "popfire-targets-local.npz") as z:
        targets = dict(z)
    with np.load(OUT / "popfield-local.npz") as z:
        field = dict(z)
    for src in (targets, field):
        for k in ("r", "tick"):
            np.testing.assert_array_equal(src[k], grid[k])
    np.testing.assert_array_equal(grid["offsets"][4:7], [0, 16, 32])
    sel, before, _, _ = design(grid, targets, field)
    x = grid["x"]
    keep = (x[:, 6, :, 5] == x[:, 4, :, 5]).all(1) & (targets["delay"] > 32) & (x[:, 6, :, 13] == 0).all(1)
    sel2 = sel[keep[sel]]
    fresh = {k: v[sel2] for k, v in grid.items() if k != "offsets"}
    t = {k: v[sel2] for k, v in targets.items()}
    r = t["r"]
    wall, smoke = rays(d.iloc[r].reset_index(drop=True), x[sel2, 6], fresh["clock"] + 0.5)
    # Preserve preflash state channels, only refresh coordinates and angles.
    fresh["x"][:, [0, 1, 3], :, :5] = x[sel2][:, [1, 4, 6], :, :5]
    check, after, _, _ = design(fresh, t, dict(wall=wall, smoke=smoke))
    np.testing.assert_array_equal(check, np.arange(len(r)))
    forms = dict(
        before=before["full"][keep[sel]],
        current=after["full"],
        old_aim=after["lag"],
        peer_aim=after["rotate"],
        peer_move=after["other"],
        old_move=after["earlier"],
        wrong_target=after["wrong"],
    )
    g = np.repeat(np.arange(len(r)), 5)
    y = np.where(t["helper"] >= 0, t["helper"] % 5, 5)
    label = np.eye(6)[y]
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        prob = {k: np.full((len(r), 6), np.nan) for k in forms}
        for a, b in sets(d, n, r, split):
            for k, v in forms.items():
                p = fit(v.reshape(len(g), -1), label[:, :5].reshape(-1, 1), g, a, b).reshape(-1, 5)
                prob[k][b] = np.c_[p, 1 - p.sum(1)]
        np.savez_compressed(
            OUT / f"popfollow-{split}-local.npz",
            sel=sel2[use],
            r=r[use],
            tick=t["tick"][use],
            current=prob["current"][use],
            before=prob["before"][use],
        )
        quiet = (t["emit"][:, :, 0] > 32).all(1)
        for scope, m in (("all", use), ("quiet", use & quiet), ("first", use & np.r_[True, r[1:] != r[:-1]])):
            diff = setup(d, r[m])
            loss = {k: ((v[m] - label[m]) ** 2).sum(1) for k, v in prob.items()}
            assert np.isfinite(list(loss.values())).all()
            for k, v in prob.items():
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=k,
                        n=m.sum(),
                        hits=(y[m] < 5).sum(),
                        picked=(v[m, :5].argmax(1) == y[m]).sum(),
                        brier=loss[k].mean(),
                        **diff(loss[k] - loss["current"]),
                    )
                )
    report = pd.DataFrame(rows)
    report.round(8).to_csv(OUT / "popfollow.csv", index=False)
    print(report.query("scope=='all'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
