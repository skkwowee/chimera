"""Defuse interruption at active landmarks with changing teammate cover."""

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
    active = (o["x"][ix, :, j, 0] > 0) & (o["x"][ix, :, j, 1] > 0)
    assert active[:, 32].all()
    np.testing.assert_array_equal(active[:, 32:96].all(1), y0[:, 1])
    rows = []
    for lag in [0, 16, 32]:
        t = 32 + lag
        keep = active[:, 32 : t + 1].all(1) & (o["x"][:, t, :5, 0] > 0).any(1)
        assert o["valid"][keep, 16 : t + 1].all()
        r = o["r"][keep]
        q = dict(o, x=o["x"][keep, lag:], age=o["age"][keep] + lag, j=j[keep], kit=o["kit"][keep])
        ray = {k + str(a): z[k + str(lag + a)][keep] for k in ["angle", "wall", "smoke", "flash"] for a in [0, -16]}
        base = designs(q, ray)["current"]

        def cover(a, keep=keep, t=t, ray=ray):
            f = o["x"][keep, t + a]
            mate = (f[:, 5:, 0] > 0) & (np.arange(5, 10) != j[keep, None])
            focus = np.exp(-ray["angle" + str(a)][:, 5:, :5] / 15 - ray["flash" + str(a)][:, 5:, None])
            focus *= mate[:, :, None] & (f[:, None, :5, 0] > 0)
            return focus.max(1)

        before, now = cover(-16), cover(0)
        lost = (before - now).clip(0) * (o["x"][keep, t, :5, 0] > 0)
        gained = (now - before).clip(0)
        delta = np.c_[lost.max(1), gained.max(1)]
        f = o["x"][keep, t]
        old = o["x"][keep, t - 16]
        move = np.linalg.norm(f[:, :, 2:5] - old[:, :, 2:5], axis=2) / 64
        move *= f[:, :, 0] > 0
        me = j[keep]
        idx = np.arange(len(r))
        own = move[idx, me]
        move[idx, me] = 0
        motion = np.c_[own, move[:, :5].max(1), move[:, 5:].max(1)]
        state = np.c_[base, now.max(1)]
        models = dict(
            base=base,
            state=state,
            change=np.c_[state, delta],
            motion=np.c_[state, motion],
            full=np.c_[state, motion, delta],
        )
        if lag == 0:
            earlier = o["x"][keep, 0]
            stale = np.linalg.norm(old[idx, me, 2:5] - earlier[idx, me, 2:5], axis=1) / 64
            live = f[:, :5, 0] > 0
            prev = (np.linalg.norm(old[:, :5, 2:5] - earlier[:, :5, 2:5], axis=2) * live).max(1) / 64
            dest = f[idx, me, None, 2:5]
            closing = (
                np.linalg.norm(old[:, :5, 2:5] - dest, axis=2) - np.linalg.norm(f[:, :5, 2:5] - dest, axis=2)
            ) / 64
            approach = np.where(live, closing, -np.inf).max(1)
            cues = (o["cue"][keep, 17:33, :5, :2].any(1) & live[:, :, None]).any(1)
            models.update(
                past=np.c_[state, prev],
                closing=np.c_[state, approach],
                sound=np.c_[state, cues],
                joint=np.c_[state, motion[:, 1], approach, cues],
            )
            print("stop vs hold mean peak displacement", [motion[y[keep, 0] == h, 1].mean() * 64 for h in [1, 0]])
            models.update(
                actor=np.c_[state, own],
                others=np.c_[state, motion[:, 1:]],
                stale=np.c_[state, stale],
                attack=np.c_[state, motion[:, 1]],
                helper=np.c_[state, motion[:, 2]],
            )
        supported = (f[:, 5:, 0] > 0).sum(1) > 1
        print(lag, len(r), supported.sum(), (lost.max(1) > 0.25).sum(), y[keep].sum(0), flush=True)
        for k, tr, te in folds(b, np.array([lookup[c] for c in code[r]])):
            assert not tr[te, idx].any()
            losses = {}
            for name, x in models.items():
                pen = np.full((len(tr), x.shape[1] + 1), 15.0)
                pen[:, :10] = 5
                p = np.stack([grid(x, label * 0.998 + 0.001, tr, pen)[te, idx] for label in y[keep].T], 1)
                losses[name] = (p - y[keep]) ** 2
            tests = [("state", "base"), ("change", "state"), ("motion", "state"), ("full", "motion")]
            if lag == 0:
                tests.extend(
                    [
                        ("attack", "past"),
                        ("closing", "attack"),
                        ("sound", "state"),
                        ("joint", "attack"),
                        ("joint", "sound"),
                    ]
                )
                tests.extend(
                    [(a, "state") for a in ["actor", "others", "attack", "helper"]]
                    + [("actor", "stale"), ("motion", "actor"), ("motion", "others")]
                )
            for scope, mask in dict(all=r >= 0, supported=supported).items():
                compare(rows, d, r, mask, lag, scope, k[:-1], losses, tests, ["stop64", "finish", "win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtapguard.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
