"""Stationary attackers, bomb focus and two paths to CT victory at first activation."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapfinish16 import OUT, compare, data, designs, folds, grid, labels, store


def main():
    b, d, src, n, _ = data()
    with np.load(store("tap")) as a, np.load(store("ray")) as ray:
        take = a["actual"]
        o = {k: a[k][take] for k in a.files}
        z = {k: ray[k][take] for k in ray.files}
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = dict(zip(code[n["r"]], src, strict=True))
    mapped = np.array([lookup[c] for c in code[n["r"]]])
    for (_, tr, te), (_, m, f) in zip(folds(b, src), folds(b, mapped), strict=True):
        assert (tr == m).all() and (te == f).all()
    y0 = labels(d, o)
    assert not y0[:, 3].any()
    y = np.c_[1 - y0[:, 1], y0[:, 0], 1 - d.win.to_numpy()[o["r"]]].astype(float)
    j = o["j"]
    ix = np.arange(len(j))
    r = o["r"]
    f = o["x"][:, 32]
    live = f[:, :5, 0] > 0
    helpers = (f[:, 5:, 0] > 0) & (j[:, None] != np.arange(5, 10))
    focus = np.exp(-z["angle0"][:, 5:, :5] / 15 - z["flash0"][:, 5:, None]) * helpers[:, :, None] * live[:, None, :]
    state = np.c_[designs(o, z)["current"], focus.max((1, 2))]
    move = np.linalg.norm(f[:, :5, 2:5] - o["x"][:, 16, :5, 2:5], axis=2) * live
    speed = move.max(1) / 64
    aim = np.exp(-z["angle0"][ix, :5, j] / 15 - z["flash0"][:, :5]) * live
    prior = np.exp(-z["angle-16"][ix, :5, j] / 15 - z["flash-16"][:, :5]) * live
    clear = z["wall0"][ix, :5, j] & ~z["smoke0"][ix, :5, j] & live
    steady = np.minimum(aim, prior)
    still = move < 8
    locked = (aim * still).max(1)
    attack = np.c_[state, speed]
    angles = np.c_[aim.max(1), steady.max(1)]
    combined = np.c_[attack, angles]
    models = dict(
        state=state,
        attack=attack,
        angle=np.c_[state, angles],
        combined=combined,
        watch=np.c_[combined, locked, (steady * still).max(1)],
    )
    assert (y[:, 1] <= y[:, 2]).all()
    print("clear", clear.any(1).sum(), "still and focused", (locked > np.exp(-1)).sum())
    for m in [speed < 0.125, speed >= 0.125]:
        print(
            "n,stop finish win, focus, clear",
            m.sum(),
            y[m].sum(0),
            aim[m].max(1).mean(),
            clear[m].any(1).sum(),
            flush=True,
        )
    active = (o["x"][ix, 32:, j, 0] > 0) & (o["x"][ix, 32:, j, 1] > 0) & o["valid"][:, 32:]
    stop = np.where(active.all(1), active.shape[1], (~active).argmax(1))
    np.testing.assert_array_equal(stop < 64, y[:, 0])
    rows = []
    flags = []
    for k, tr, te in folds(b, np.array([lookup[c] for c in code[r]])):
        assert not tr[te, ix].any()
        losses = {}
        wins = {}
        for name, x in models.items():
            pen = np.full((len(tr), x.shape[1] + 1), 15.0)
            pen[:, :10] = 5
            p = np.stack([grid(x, label * 0.998 + 0.001, tr, pen)[te, ix] for label in y.T], 1)
            if name in ("state", "attack", "combined"):
                flag = p[:, 0] >= 0.5
                hit = flag & (stop < 64)
                flags.append(
                    dict(
                        split=k[:-1],
                        model=name,
                        total=len(r),
                        flagged=flag.sum(),
                        hits=hit.sum(),
                        false_alarms=(flag & ~hit).sum(),
                        lead_ticks=np.median(stop[hit]),
                        timely=(hit & (stop >= 16)).sum(),
                        predicted=p[flag, 0].mean(),
                        observed=hit.sum() / flag.sum(),
                        wins_after_early_stop=y[hit, 2].sum(),
                    )
                )
            losses[name] = (p - y) ** 2
            fail = tr & (y[:, 1] == 0)
            recovery = grid(x, y[:, 2] * 0.998 + 0.001, fail, pen)[te, ix]
            wins[name] = (p[:, 2:3] - y[:, 2:3]) ** 2
            wins[name + "path"] = ((p[:, 1] + (1 - p[:, 1]) * recovery - y[:, 2]) ** 2)[:, None]
        for scope, m in dict(all=r >= 0, blocked=~clear.any(1)).items():
            compare(
                rows,
                d,
                r,
                m,
                0,
                scope,
                k[:-1],
                losses,
                [("attack", "state"), ("combined", "angle"), ("combined", "attack"), ("watch", "combined")],
                ["stop64", "finish", "win"],
            )
            compare(
                rows,
                d,
                r,
                m,
                0,
                scope,
                k[:-1],
                wins,
                [(a + "path", a) for a in models] + [("attackpath", "statepath"), ("attackpath", "state")],
                ["win"],
            )
    pd.DataFrame(flags).to_csv(OUT / "crocoiteeuclaseaixtapwatchflags.csv", index=False, float_format="%.8f")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtapwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
