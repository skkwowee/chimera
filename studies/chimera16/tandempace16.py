"""Closing speed across enemy pairs before a plant or a round finish.

Compute line-of-centers velocities individually, clipping movement
and discounting distant pairs. Record one-sided and mutual approaches
and the number of enemies that could be closing on the same target.
Keep the earlier exchange distribution fixed and refit only the two
count regressions. Compare with the original cutoff model. Speed and
density are included even when the vector assignments are changed.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import group, labels
from breachgrid16 import grid
from breachvalue16 import verdict
from commitjoint16 import data
from history16 import OUT, development, load_forecasts
from passagegrid16 import read
from passagevalue16 import score
from replymix16 import load
from tandemflow16 import run
from tandemvalue16 import assess, tactical, truth
from volleyfirst16 import folds


def pace(g, h, kind):
    live = g["live"]
    r = g["r"]
    n = len(r)
    raw = h[r, -5:, :, :3]
    step = np.diff(raw, axis=1) / 125
    length = np.linalg.norm(step, axis=3)
    step /= length.clip(min=1)[..., None]
    side = np.arange(10) // 5
    active = live[:, :, None] & live[:, None, :] & (side[None, :, None] != side[None, None, :])
    values = []
    for k in [2, 3]:
        pos = raw[:, k + 1]
        delta = pos[:, None] - pos[:, :, None]
        dist = np.linalg.norm(delta, axis=-1)
        near = np.exp(-dist / 900) * active
        axis = delta / dist.clip(min=1)[..., None]
        vel = step[:, k]
        speed = length[:, k].clip(max=1) * live

        def project(v, axis=axis):
            return (v[:, :, None] * axis).sum(3)

        movement = project(vel)
        if kind == "swap":
            movement = project(vel[np.arange(n)[:, None], g["peer"]])
        elif kind == "lag":
            movement = project(step[:, k - 2])
        approach = movement.clip(min=0)
        rival = approach.transpose(0, 2, 1)

        def total(z):
            return z.reshape(n, 2, 5).sum(-1)

        def peak(z):
            return z.reshape(n, 2, 5).max(-1)

        exposure = (near * rival).sum(2)
        rush = (near * approach).sum(2)
        p = [
            total(speed),
            total((near * speed[:, None]).sum(2)),
            total((near * speed[:, :, None]).sum(2)),
            total(near.sum(2)),
            peak(near.sum(2)),
        ]
        if kind != "speed":
            p.extend(
                [
                    total((near * movement).sum(2)),
                    total(rush),
                    peak(exposure),
                    peak(rush),
                    total(exposure**2),
                    total((near * approach * rival).sum(2)),
                    total((near * rival * movement.clip(max=0)).sum(2)),
                    total(exposure * g["health"]),
                    total(rush * g["carrier"]),
                    total(np.sort(near * rival, axis=2)[:, :, -2]),
                ]
            )
        values.append(np.stack(p, axis=2))
    return values[0] + values[1]


def main(kind="pace"):
    d, h, _, _ = development()
    z = labels()
    b = grid()
    g, _ = data()
    t = read()
    r = z["r"]
    dev = load_forecasts()[0]
    tag = "tandem" + kind
    with np.load(OUT / "tandemgrid-local.npz") as f:
        for y in [f, g, b, t]:
            np.testing.assert_array_equal(r, y["r"])
        x = np.concatenate([f["base"], f["view"], f["cues"], pace(g, h, kind)], axis=2)
    rows = []
    for split in ["strict", "maps", "teams", "extra"] if kind == "pace" else ["strict"]:
        run(d, len(dev), z, b, x, split, tag)
        use, _ = folds(d, r, len(dev), split)
        ix = r[use]
        y = t["win"][use]
        bank = dict(full=load("tandemflow", split, ix)["full"], new=load(tag, split, ix)["full"])
        term = load("tandemgrid", split, ix)["term"]
        if kind != "pace":
            bank["pace"] = load("tandempace", split, ix)["full"]
        target, ok = truth(z, use, y)
        pairs = [("new", "full")] if kind == "pace" else [("pace", "new"), ("new", "full")]
        pred = tactical(group(z["before"][use]), bank, term)
        frame = d.iloc[ix]
        rows.extend(assess(frame, target, ok, pred, pairs, split))
        pay = load("anchorvalue", split, ix)["q"]
        win = {k: (pay * v).sum((1, 2)) + term[:, 1] for k, v in bank.items()}
        ref = load("tandemvalue", split, ix)
        np.testing.assert_allclose(win["full"], ref["full"])
        win.update(state=ref["state"], previous=ref["previous"])
        comp = pairs + [("new", "previous")]
        rows.extend(score(frame, y, win, comp, split))
        if split in ("teams", "maps"):
            for rec in verdict(dev, split, ix, win, comp):
                rows.append(dict(task="benchmark", **rec))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{tag}.csv", index=False)
    print(df.query("split=='strict'").iloc[:, :8].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
