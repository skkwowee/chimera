"""Distinguish movement of a separated player from subsequent group movement."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import update
from openingref15 import predict
from quietgate15 import gate
from repeatimpact15 import references
from stackmark15 import inputs
from swing15 import DEST, weights


def role(h, a, side, mode):
    start = 5 * side
    p = h[:, :, start : start + 5, :3] / 1000
    other = h[:, :, 5 - start : 10 - start, :3] / 1000
    # Rank at minus four seconds using only the first half of the current history.
    extent = a[:, :9, start : start + 5, 2].mean(1)
    if mode == "near":
        idx = extent.argmin(1)
    else:
        idx = extent.argmax(1)
        if mode == "peer":
            idx = (idx + 1) % 5
    sel = np.arange(len(h))
    mask = idx[:, None] != np.arange(5)
    loc = p[sel, 8, idx]
    old = p[sel, 0, idx]
    now = p[sel, -1, idx]
    leader = np.linalg.norm(loc - old, axis=1)
    drift = np.linalg.norm(now - loc, axis=1)
    gap = np.linalg.norm(p[:, 8] - loc[:, None], axis=2)
    later = np.linalg.norm(p[:, -1] - loc[:, None], axis=2)

    def closest(z):
        return np.where(mask, z, np.inf).min(1)

    mate = closest(gap)
    progress = mate - closest(later)
    group = ((gap - later) * mask).sum(1) / 4
    rival = np.linalg.norm(other[:, 8] - loc[:, None], axis=2).min(1)
    response = rival - np.linalg.norm(other[:, -1] - loc[:, None], axis=2).min(1)
    return np.c_[
        leader, drift, mate, rival, progress, group, response, leader * progress, leader * response, drift * group
    ]


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    ref = references(d, h, y, dev, m, x)
    a = np.load(DEST / "openplayer-local-aligned.npy", mmap_mode="r")
    usable = (h[:, -1, :, 5] > 0).all(1) & (a[:, -1, :, 7] > 0).all(1)
    assert usable[:n].sum() == 4000
    ix = np.flatnonzero(usable)
    pos = h[ix]
    memory = a[ix]
    order = [2, 0, 3, 1, 4, 7, 6, 5, 9, 8]
    views_by_role = {}
    for mode in ("far", "near", "peer"):
        for side in (0, 1):
            val = role(pos, memory, side, mode)
            if mode != "peer":
                np.testing.assert_allclose(
                    role(pos[:200, :, order], memory[:200, :, order], side, mode), val[:200], atol=1e-5
                )
            z = np.zeros((len(d), val.shape[1]))
            z[ix] = val
            views_by_role[mode, side] = z
    blocks = {"t": views_by_role["far", 0], "ct": views_by_role["far", 1]}
    for mode in ("far", "near", "peer"):
        blocks[mode] = np.c_[views_by_role[mode, 0], views_by_role[mode, 1]]
    blocks["before"] = np.c_[blocks["t"][:, [0, 2, 3]], blocks["ct"][:, [0, 2, 3]]]
    displacement = np.linalg.norm(pos[:, [0, 8], :, :3] - pos[:, [8, 16], :, :3], axis=-1).reshape(len(ix), 2, 2, 5)
    travel = np.zeros((len(d), 12))
    travel[ix] = np.stack([displacement.min(3), displacement.mean(3), displacement.max(3)], -1).reshape(len(ix), -1)
    state = np.c_[x, travel, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        for task, t in (
            ("change", np.where(y < 3, y != 1, -1)),
            ("direction", np.where(np.isin(y, [0, 2]), y == 2, -1)),
            ("win", d.win.to_numpy()),
        ):
            shifts = predict(d, state, blocks, usable, t, n, split)
            models = {"candidate": m["candidate"]["win"][:, 1]} if task == "win" else ref
            truth = t[:n] if task == "win" else np.eye(5)[y[:n]]
            for block, q in models.items():
                losses = {"base": ((q - truth) ** 2).reshape(n, -1).sum(1)}
                for key, delta in shifts.items():
                    p = update(q, delta, task)
                    losses[key] = ((p - truth) ** 2).reshape(n, -1).sum(1)
                for ctrl, key in (
                    ("base", "far"),
                    ("base", "t"),
                    ("base", "ct"),
                    ("near", "far"),
                    ("peer", "far"),
                    ("before", "far"),
                ):
                    diff = losses[ctrl] - losses[key]
                    by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            block=block,
                            control=ctrl,
                            recipe=key,
                            reference=w @ losses[ctrl],
                            brier=w @ losses[key],
                            quiet=w @ (quiet * diff),
                            maps=(by > 0).sum(),
                            **interval(dev, w, diff),
                        )
                    )
            print(split, task, flush=True)
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "leadspace.csv", index=False)


if __name__ == "__main__":
    main()
