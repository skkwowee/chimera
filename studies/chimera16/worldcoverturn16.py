"""Forecast teammates turning toward a surviving opponent after a kill. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, development, fit
from worldrefresh16 import OFF, ROOT
from worldrefresh16 import main as run
from worldreplysight16 import contacts


def follow(clocks, tick, actor, dead, current):
    d = development()[0].iloc[core()["r"]].reset_index(drop=True)
    future = np.zeros_like(current)
    assert OFF[6] == 16
    for (series, demo), ids in d.groupby(["series", "demo"]).indices.items():
        use = np.intersect1d(ids, clocks)
        if not len(use):
            continue
        with np.load(ROOT / f"{series}_{demo}.npz") as f:
            index = {(t, p, q): k for k, (t, p, q) in enumerate(zip(f["t"], f["p"], f["w"], strict=True))}
            take = [index[tick[i], actor[i], dead[i]] for i in use]
            x = f["x"][take]
            np.testing.assert_array_equal(x[:, 4], current[use])
            future[use] = x[:, 6]
    return future


def main(extension=None, prefix="worldcoverturn16"):
    rows = []
    audit = []
    cache = {}

    def study(
        split,
        meta,
        g,
        mask,
        w,
        fold,
        clocks,
        h,
        row,
        p,
        q,
        actor,
        dead,
        after,
        current,
        role,
        designs,
        second,
        lookup,
        tick,
        delta,
        *args,
    ):
        if not cache:
            cache["future"] = follow(clocks, tick, actor, dead, current)
            cache["now"] = contacts(row, p, q, tick, delta, current, after, designs)["flash"]
            cache["old"] = contacts(
                row, p, q, tick - 16, delta - 16, designs["motion"][0], after, {"update": designs["prior"]}
            )["flash"]
        future = cache["future"]
        index = np.full((len(g), 10, 10), -1)
        index[row, p, q] = np.arange(len(row))
        edge = np.flatnonzero(role[:, 2] & ~role[:, 0] & (designs["update"][:, -15] >= 0.1))
        r, a, b = row[edge], p[edge], q[edge]
        assert (a != actor[r]).all() and (a // 5 == actor[r] // 5).all()
        # Hold both locations fixed so locomotion alone cannot create a turn.
        gap = current[r, b, :3] - current[r, a, :3]
        gap[:, 2] -= 19

        def angle(angles):
            yaw, pitch = np.deg2rad(angles).T
            view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
            return np.rad2deg(np.arccos(((view * gap).sum(1) / np.linalg.norm(gap, axis=1).clip(1)).clip(-1, 1)))

        start = angle(current[r, a, 3:5])
        prior = angle(designs["motion"][0][r, a, 3:5])
        end = angle(future[r, a, 3:5])
        live = future[r, a, 5] > 0
        y = live & (start - end >= 10)

        def total(v):
            return np.bincount(r, v, minlength=len(g))

        n = total(np.ones(len(r)))
        use = mask & (n > 0)
        weights = w[:, r] / n[r]
        assert not weights[fold[r[mask[r]]], np.flatnonzero(mask[r])].any()
        x = designs["update"][edge, -16:]
        base = np.c_[np.ones(len(r)), x[:, :8], (prior - start) / 100, np.abs(prior - start) / 100]

        def cues(i):
            assert (i >= 0).all()
            line, aim = cache["now"][i, :2].T
            before = cache["old"][i, 0]
            return np.c_[line, aim, line * (1 - before), before]

        own = cues(edge)
        threat = cues(index[r, b, actor[r]])
        wrong = cues(index[r, rotate(after)[r, b], actor[r]])
        if extension is not None:
            return extension(
                rows,
                audit,
                split,
                meta,
                g,
                mask,
                w,
                fold,
                r,
                a,
                b,
                base,
                own,
                threat,
                wrong,
                start,
                end,
                live,
                y,
                row,
                p,
                q,
                role,
                current,
                future,
                tick,
            )
        losses = {}
        new = threat[:, 2] > 0

        def model(name, mat):
            co = fit(mat, y, np.arange(len(r)), weights, True, pen=30)
            prob = expit((mat * co[fold[r]]).sum(1))
            err = (prob - y) ** 2
            losses[name] = (total(err) / n.clip(1))[:, None]
            for group, subset in [("all", mask[r]), ("new", mask[r] & new)]:
                audit.append(
                    dict(
                        split=split,
                        model=name,
                        group=group,
                        pairs=subset.sum(),
                        turns=y[subset].sum(),
                        expected=prob[subset].sum(),
                        deaths=(~live[subset]).sum(),
                        brier=err[subset].mean(),
                    )
                )

        model("inertia", base)
        model("own", np.c_[base, own])
        model("threat", np.c_[base, own, threat])
        model("wrong", np.c_[base, own, wrong])
        model("joint", np.c_[base, own, threat, own[:, 0:1] * threat])
        tests = [("own", "inertia"), ("threat", "own"), ("threat", "wrong"), ("joint", "threat"), ("joint", "own")]
        compare(rows, meta, g, use, 16, "turn", split, losses, tests, ["turn"])
        print(split, use.sum(), y[mask[r]].sum(), flush=True)

    run(study, motion=True)
    for key, data in [("scores", rows), ("audit", audit)]:
        pd.DataFrame(data).to_csv(OUT / f"{prefix}_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
