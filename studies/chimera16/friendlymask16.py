"""Gunfire timing at opposing blocked step onsets in development. Neither hearing nor masking is observed."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from retaliatescore16 import evaluate
from routeeconomy16 import features


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    z = np.load(OUT / "pulsefeatures-local.npz")
    x = z["core"]
    r, e = np.where(x[..., 2] > 0)
    i = e // 5
    j = 5 * (1 - i // 5) + e % 5
    pre = z["before"][r, e, 1] * 90
    post = z["actual"][r, e, 1] * 90
    alt = z["bearing"][r, e, 1] * 90
    angle = np.degrees(np.arccos(x[r, e, 5].clip(-1, 1)))
    distance = -700 * np.log(x[r, e, 3])
    pose = np.zeros((len(d), 10, 10, 5), np.float32)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as f:
            pose[ix] = f["pose"][:, :, 1, :, :5]
    u = pose[r, j]
    a = np.arange(len(r))
    s = np.arange(10)
    ally = (s // 5 == i[:, None] // 5) & (s != i[:, None]) & (u[:, :, 0] > 0)
    near = ally & (np.linalg.norm(u[:, :, 1:4] - u[a, i, None, 1:4], axis=2) <= 800)
    counts = np.load(OUT / "pulsefine-local.npy", mmap_mode="r")[r, j]
    lag = (x[r, e, 4] * 128).astype(int)
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    # Check two complete 32-tick bins against an independent parser.
    for offset, cols in [(63, slice(0, 4)), (64, slice(5, 9))]:
        q = lag == offset
        assert q.any()
        np.testing.assert_array_equal(counts[q, :, cols].sum(2), fire[r[q], 1 if offset == 63 else 2])
    delta = u[a, j, None, 1:3] - u[:, :, 1:3]
    error = abs((np.degrees(np.arctan2(delta[:, :, 1], delta[:, :, 0])) - u[:, :, 4] + 180) % 360 - 180)
    onaxis = (near & (error <= 30) & (counts[:, :, 2:7].sum(2) > 0)).any(1)
    close = (counts * near[:, :, None]).sum(1)
    far = (counts * (ally & ~near)[:, :, None]).sum(1)
    before = close[:, 1] > 0
    during = close[:, 2:7].sum(1) > 0
    after = close[:, 7] > 0
    own = counts[a, i].sum(1) > 0
    source = counts[a, j].sum(1) > 0
    quiet = ~own & ~source
    first = (close[:, 3] > 0) & (close[:, 4:6].sum(1) == 0)
    last = (close[:, 5] > 0) & (close[:, 3:5].sum(1) == 0)
    remote = far[:, 2:7].sum(1) > 0
    # Standardize no-overlap cases to the exposed distribution on common strata.
    strata = pd.factorize(
        pd.MultiIndex.from_arrays([angle // 15, distance // 200, pre // 10, near.sum(1).clip(max=2)])
    )[0]
    rows = []
    for group, g in [("scored", r < n), ("extra", r >= n)]:
        for label, test, control in [
            ("overlap", during, ~during),
            ("aligned", quiet & during & onaxis, quiet & ~during),
            ("offaxis", quiet & during & ~onaxis, quiet & ~during),
            ("quiet", quiet & during, quiet & ~during),
            ("prior", quiet & during & ~before & ~after, quiet & before & ~during & ~after),
            ("later", quiet & during & ~before & ~after, quiet & after & ~during & ~before),
            ("remote", quiet & during & ~remote, quiet & remote & ~during),
            ("order", quiet & first, quiet & last),
        ]:
            l = g & test
            o = g & control
            assert not (l & o).any()
            left = np.bincount(strata, weights=l)[strata]
            right = np.bincount(strata, weights=o)[strata]
            for mode, w in [
                ("raw", l.astype(float)),
                ("raw_control", o.astype(float)),
                ("matched", l * (right > 0)),
                ("matched_control", o * left / right.clip(min=1)),
            ]:
                if not w.sum():
                    continue

                def avg(v, w=w):
                    return np.average(v, weights=w)

                rows.append(
                    dict(
                        group=group,
                        contrast=label,
                        arm=mode,
                        pairs=(w > 0).sum(),
                        mass=w.sum(),
                        windows=len(np.unique(r[w > 0])),
                        pre=avg(pre),
                        post=avg(post),
                        turn=avg(post > 13.5),
                        net=avg(post - pre),
                        specific=avg(post - alt),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "friendlymask.csv", index=False)
    state, preplant = features(d, h)

    def pack(*items):
        v = np.zeros((len(d), len(items)))
        np.add.at(v, r, np.column_stack(items) * np.where(i < 5, 1.0, -1.0)[:, None])
        return v

    base = np.c_[
        state["clock_linear"],
        pack(
            np.ones(len(r)),
            distance / 1000,
            angle / 180,
            pre / 90,
            near.sum(1),
            own,
            source,
            before,
            after,
            remote,
            during,
        ),
    ]
    common = np.c_[base, pack(post / 90)]
    models = dict(base=base, common=common)
    for name, mask in dict(
        aligned=quiet & during & onaxis,
        offaxis=quiet & during & ~onaxis,
        overlap=during,
        prior=before,
        later=after,
        remote=remote,
        quiet=quiet & during,
    ).items():
        models[name] = np.c_[common, pack(mask * post / 90)]
    models["other"] = np.c_[common, pack(during * alt / 90)]
    evaluate(d, models, preplant, np.bincount(r, minlength=len(d)) > 0, "friendlywins.csv")


if __name__ == "__main__":
    main()
