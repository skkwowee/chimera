"""Competing horizontal bearings around an obstructed enemy step and a nearby teammate shot."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from retaliatescore16 import evaluate
from routeeconomy16 import features


def wrap(x):
    return (x + 180) % 360 - 180


def bearing(x):
    return np.degrees(np.arctan2(x[..., 1], x[..., 0]))


def main(check=False):
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    pulse = np.load(OUT / "pulsefeatures-local.npz")
    r, e = np.where(pulse["core"][..., 2] > 0)
    i = e // 5
    j = 5 * (1 - i // 5) + e % 5
    fire = np.load(OUT / "pulsefine-local.npy", mmap_mode="r")[r, j]
    s = np.arange(10)
    ally = (s // 5 == i[:, None] // 5) & (s != i[:, None])
    fired = fire[:, :, 2:7].sum(2) > 0
    keep = (ally & fired).any(1)
    r, e, i, j, fire, ally, fired = (x[keep] for x in (r, e, i, j, fire, ally, fired))
    u = np.zeros((len(r), 10, 5))
    prior = np.zeros((len(r), 10))
    yaw = np.zeros((len(r), 4))
    step = np.zeros((len(r), 5))
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        q = np.flatnonzero(np.isin(r, ix))
        a = np.searchsorted(ix, r[q])
        np.testing.assert_array_equal(ix[a], r[q])
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as f:
            pose = f["pose"][a, j[q]]
            u[q] = pose[:, 1, :, :5]
            prior[q] = pose[:, 0, :, 4]
            yaw[q] = pose[np.arange(len(q)), :, i[q], 4]
            step[q] = f["onset"][a, j[q]]
    a = np.arange(len(r))
    delta = u[:, :, 1:4] - u[a, i, None, 1:4]
    dist = np.linalg.norm(delta, axis=2)
    eligible = ally & (u[:, :, 0] > 0) & (dist <= 800)
    k = np.where(eligible & fired, dist, np.inf).argmin(1)
    ok = (eligible & fired).any(1)
    r, e, i, j, fire, fired, eligible, k, step, yaw, u, delta, dist = (
        v[ok] for v in (r, e, i, j, fire, fired, eligible, k, step, yaw, u, delta, dist)
    )
    a = np.arange(len(r))
    lag = step[:, 0].astype(int)
    assert ((lag >= 33) & (lag <= 128)).all()
    t = 7 - lag // 32
    view = np.load(OUT / "pastview-local.npz")["possible"]
    old = prior[ok][a, k]
    sees = view[r, t, i, k]
    tracks = view[r, t, k, j]
    quiet = (fire[a, i].sum(1) + fire[a, j].sum(1)) == 0
    early = fire[a, k, 2:4].sum(1) > 0
    late = fire[a, k, 5:7].sum(1) > 0
    same = fire[a, k, 4] > 0
    other = eligible & ~fired
    peer = np.where(other, abs(dist - dist[a, k, None]), np.inf).argmin(1)
    paired = other.any(1)
    peer = np.where(paired, peer, k)
    angles = np.column_stack(
        [bearing(step[:, 2:] - u[a, i, 1:4]), bearing(delta[a, k]), u[a, k, 4], bearing(delta[a, peer]), u[a, peer, 4]]
    )
    offset = wrap(angles - yaw[:, 1, None])
    err = abs(wrap(angles[:, :, None] - yaw[:, None, :]))
    before = (err[:, :, 0] - err[:, :, 1]).clip(-90, 90)
    post = (err[:, :, 1] - err[:, :, 3]).clip(-90, 90)
    np.testing.assert_allclose(post[:, 0], pulse["actual"][r, e, 1] * 90, atol=0.001)
    net = post - before
    rows = []
    for target, b in [("gunner", 1), ("parallel", 2)]:
        separate = abs(wrap(angles[:, 0] - angles[:, b])) >= 45
        balanced = separate & (offset[:, 0] * offset[:, b] < 0) & (abs(abs(offset[:, 0]) - abs(offset[:, b])) <= 30)
        for group, g in [("scored", r < n), ("extra", r >= n)]:
            for label, m in dict(
                separate=separate,
                quiet=quiet & separate,
                balanced=balanced,
                early=separate & early & ~late & ~same,
                late=separate & ~early & late & ~same,
                seen=separate & sees,
                unseen=separate & ~sees,
                tracks=separate & tracks,
                paired=separate & paired,
            ).items():
                q = g & m
                if not q.any():
                    continue
                rows.append(
                    dict(
                        group=group,
                        target=target,
                        scope=label,
                        pairs=q.sum(),
                        windows=np.unique(r[q]).size,
                        step_pre=before[q, 0].mean(),
                        step_post=post[q, 0].mean(),
                        ally_pre=before[q, b].mean(),
                        ally_post=post[q, b].mean(),
                        step_net=net[q, 0].mean(),
                        ally_net=net[q, b].mean(),
                        peer_net=net[q, b + 2].mean() if label == "paired" else np.nan,
                        step_turn=(post[q, 0] > 13.5).mean(),
                        ally_turn=(post[q, b] > 13.5).mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "cuechoice.csv", index=False)
    state, pre = features(d, h)

    def pack(*items):
        z = np.zeros((len(d), len(items)))
        np.add.at(z, r, np.column_stack(items) * np.where(i < 5, 1.0, -1.0)[:, None])
        return z

    base = np.c_[
        state["clock_linear"],
        pack(
            np.ones(len(r)),
            dist[a, k] / 800,
            quiet,
            early,
            late,
            sees,
            tracks,
            paired,
            *np.cos(np.deg2rad(offset)).T,
            *(before.T / 90),
        ),
    ]
    common = np.c_[base, pack(post[:, 0] / 90)]
    if check:
        from lanecheck16 import test

        test(d, pre, base, common, pack, r, i, j, k, delta, u, eligible, fired, angles, yaw, post, t, view)
        return
    models = dict(base=base, common=common)
    for name, b in [("gunner", 1), ("parallel", 2)]:
        models[name] = np.c_[common, pack(post[:, b] / 90)]
        models[name + "_paired"] = np.c_[common, pack(paired * post[:, b] / 90)]
        models[name + "_peer"] = np.c_[common, pack(paired * post[:, b + 2] / 90)]
        models[name + "_seen"] = np.c_[common, pack(sees * post[:, b] / 90)]
    err_old = abs(wrap(old[:, None] - yaw))
    oldgain = (err_old[:, 1] - err_old[:, 3]).clip(-90, 90)
    models["prior_direction"] = np.c_[common, pack(oldgain / 90)]
    models["change"] = np.c_[common, pack((post[:, 2] - oldgain) / 90)]
    for name, mask in dict(
        preceding=early & ~same & ~late,
        following=late & ~same & ~early,
        unseen=~sees,
        reverse=view[r, t, k, i],
        single=(eligible & fired).sum(1) == 1,
    ).items():
        models[name] = np.c_[common, pack(mask * post[:, 2] / 90)]
    evaluate(d, models, pre, np.bincount(r, minlength=len(d)) > 0, "cuechoicewins.csv")


if __name__ == "__main__":
    import sys

    main("--check" in sys.argv)
