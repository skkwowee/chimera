"""After hits in ticks 1..8, measure turns and displacement from +8 to +16. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldavengehittime16 import OUT, compare, core, development, hits, run, wrapper
from worldrefresh16 import OFF, ROOT


def midpoint(tick, actor, dead, current, now, ids):
    assert OFF[5] == 8 and OFF[6] == 16
    d = development()[0].iloc[core()["r"]].reset_index(drop=True)
    mid = np.zeros_like(current)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        use = np.intersect1d(ix, ids)
        if not len(use):
            continue
        with np.load(ROOT / f"{series}_{demo}.npz") as f:
            lookup = {(t, p, q): j for j, (t, p, q) in enumerate(zip(f["t"], f["p"], f["w"], strict=True))}
            take = [lookup[tick[i], actor[i], dead[i]] for i in use]
            x = f["x"][take]
            np.testing.assert_array_equal(x[:, 4], current[use])
            np.testing.assert_array_equal(x[:, 6], now[use])
            mid[use] = x[:, 5]
    np.testing.assert_array_equal(mid[ids, :, 5] > 0, now[ids, :, 5] > 0)
    return mid


def check(
    rows,
    split,
    meta,
    g,
    use,
    mat,
    real,
    wrong,
    features,
    model,
    stock_only,
    *,
    tick,
    current,
    u,
    s,
    v,
    sign,
    total,
    cache,
    actor,
    dead,
):
    now = cache["inputs"][0]
    if "mid" not in cache:
        cache["mid"] = midpoint(tick, actor, dead, current, now, np.unique(u))
    mid = cache["mid"]
    outgoing, _ = hits(tick, u, s, v)
    early = outgoing[:, 1] - mat[:, 13]
    assert early.min() > -1e-8
    anchor = early > 1e-8
    late = mat[:, 13] > 0
    np.testing.assert_array_equal(anchor | late, outgoing[:, 1] > 0)
    eligible = use & (total(anchor) > 0)
    peer = rotate(now[:, :, 5] > 0)

    def response(i, j, other):
        a = peer[u, i] if other else i
        gap = mid[u, j, :3] - mid[u, i, :3]
        gap[:, 2] -= 19
        unit = gap / np.linalg.norm(gap, axis=1).clip(1)[:, None]

        def aim(frame):
            yaw, pitch = np.deg2rad(frame[u, a, 3:5]).T
            view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
            return np.exp(-np.rad2deg(np.arccos((unit * view).sum(1).clip(-1, 1))) / 15)

        axis = gap[:, :2] / np.linalg.norm(gap[:, :2], axis=1).clip(1)[:, None]
        move = (now[u, a, :2] - mid[u, a, :2]) / 32
        return np.c_[
            aim(now) - aim(mid), (axis * move).sum(1), np.abs(axis[:, 0] * move[:, 1] - axis[:, 1] * move[:, 0])
        ]

    def pool(a):
        return np.column_stack([total(sign * anchor * col) for col in a.T])

    shooter = pool(response(s, v, False))
    victim = pool(response(v, s, False))
    fake = pool(response(v, s, True))
    x = features(mat[:, 10], real)[:, [0, 1, 2, 3, 6]]
    controls = np.c_[x, total(sign * early), total(sign * mat[:, 13]), total(sign * anchor), total(sign * late)]

    def masked(sel):
        return features(mat[:, 10] * ~sel, real)[:, [0, 1, 2, 3, 6]]

    designs = dict(
        aligned=x,
        noEarly=masked(anchor),
        noLate=masked(late),
        noFollow=masked(anchor & late),
        base=controls,
        victim=np.c_[controls, victim],
        shooter=np.c_[controls, shooter],
        both=np.c_[controls, victim, shooter],
        wrong=np.c_[controls, fake],
        turn=np.c_[controls, victim[:, 0]],
        move=np.c_[controls, victim[:, 1:]],
    )
    tests = (
        [("aligned", k) for k in ["noEarly", "noLate", "noFollow"]]
        + [(k, "base") for k in ["victim", "shooter", "both", "turn", "move"]]
        + [("victim", "wrong")]
    )
    for strength in (10, 30, 90):
        scores = {key: model(a, strength)(a) for key, a in designs.items()}
        for name, sel in [("all", use), ("early", eligible)]:
            compare(rows, meta, g, sel, 16, f"{name}{strength}", split, scores, tests, ["winner"])
    print(
        split,
        "early, late, same pair followup, swappable",
        eligible.sum(),
        (use & (total(late) > 0)).sum(),
        (use & (total(anchor & late) > 0)).sum(),
        (use & (total(anchor & (peer[u, v] != v)) > 0)).sum(),
        flush=True,
    )


def experiment(split, meta, g, mask, w, fold, clocks, h, row, p, q, actor, dead, *args, cache, rows):
    callback = partial(check, cache=cache, actor=actor, dead=dead)
    wrapper(
        split, meta, g, mask, w, fold, clocks, h, row, p, q, actor, dead, *args, cache=cache, rows=rows, check=callback
    )


if __name__ == "__main__":
    rows = []
    run(partial(experiment, cache={}, rows=rows), motion=True)
    pd.DataFrame(rows).to_csv(OUT / "worldavengereact16_scores.csv", index=False, float_format="%.10f")
