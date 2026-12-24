"""Past-only spectator inputs and separate half-second transition targets."""

import numpy as np
from crocoiteeuclaseaixfit16 import data, folds
from crocoiteeuclaserelayweight16 import store
from fuseclock16 import rounds


def assemble(n, f, ray):
    x = n["x"]
    frame = x[:, -1]
    pos = frame[:, :, 2:5]
    live = frame[:, :, 0] > 0
    assert np.array_equal(live, f["live"])
    yaw, pitch = np.deg2rad(frame[:, :, 5:7]).transpose(2, 0, 1)
    side = np.broadcast_to(np.arange(10) >= 5, live.shape)
    bomb = (n["bomb"][:, None] - pos) / 1000
    static = np.stack(
        [
            live,
            side,
            frame[:, :, 0] / 100,
            frame[:, :, 7],
            np.cos(yaw),
            np.sin(yaw),
            np.sin(pitch),
            ray["flash0"].clip(0, 3) / 3,
            np.linalg.norm(bomb, axis=-1),
        ],
        -1,
    )
    static = np.concatenate([static, bomb], -1)
    history = []
    for i, end in [(0, 16), (1, 32)]:
        old = x[:, i]
        new = x[:, 1] if i == 0 else frame
        history.extend(
            [
                (new[:, :, 2:5] - old[:, :, 2:5]) / 64,
                np.sin(np.deg2rad(new[:, :, 5:7] - old[:, :, 5:7])),
                (old[:, :, :1] - new[:, :, :1]) / 100,
                n["cue"][:, end - 16 : end].any(1),
            ]
        )
    history = np.concatenate(history, -1).clip(-2, 2)
    delta = pos[:, None] - pos[:, :, None]
    dist = np.linalg.norm(delta, axis=-1)
    opponent = side[:, :, None] != side[:, None]
    angle = np.exp(-ray["angle0"] / 15)
    clear = ray["wall0"] & ~ray["smoke0"]
    edge = np.stack(
        [
            opponent,
            np.exp(-dist / 700),
            angle,
            angle.transpose(0, 2, 1),
            clear,
            ray["smoke0"],
            clear * angle,
            ray["wall32"] & ~ray["smoke32"],
        ],
        -1,
    )
    edge = np.concatenate([edge, delta / dist.clip(1)[..., None]], -1)
    global_state = np.c_[f["access"], f["sight"], f["sound"]]
    return static, history, edge, live, global_state


def targets(d, n, f):
    y = np.zeros((len(n["r"]), 2, 10, 6), "f")
    for rid, start, _, frames, events in rounds(d):
        j = np.flatnonzero(n["r"] == rid)
        if not len(j):
            continue
        t = n["tick"][j] - start
        assert (t >= 32).all()
        np.testing.assert_allclose(frames[t], n["x"][j, -1])
        np.testing.assert_array_equal(events[t[:, None] + np.arange(-31, 1)][:, :, :, [4, 6]], n["cue"][j])
        for h in range(2):
            ticks = t[:, None] + np.arange(1, 33) + 32 * h
            flags = events[ticks.clip(max=len(frames) - 1)] & (ticks < len(frames))[:, :, None, None]
            y[j, h, :, 0] = flags[:, :, :, 4].any(1)
            y[j, h, :, 1] = flags[:, :, :, 6].any(1)
            y[j, h, :, 2] = f["delay"][j] <= 32 * (h + 1)
            # The cached begin-event channel is empty. Use rising edges of live defuse state.
            states = frames[(t[:, None] + np.arange(32 * h, 32 * h + 33)).clip(max=len(frames) - 1)]
            active = (states[:, :, :, 1] > 0) & (states[:, :, :, 0] > 0)
            y[j, h, :, 3] = (active[:, 1:] & ~active[:, :-1]).any(1)
            hp = frames[ticks.clip(max=len(frames) - 1), :, 0]
            valid = (ticks < len(frames)) & np.any(hp > 0, axis=2)
            y[j, h, :, 4] = ((hp < frames[t, None, :, 0]) & valid[:, :, None]).any(1)
            fut = n["future"][j, 4 * h + 3]
            y[j, h, :, 5] = np.linalg.norm(fut[:, :, 2:5] - frames[t, :, 2:5], axis=2).clip(max=240) / 240
    y[:, 1, :, 4] = np.maximum(y[:, 0, :, 4], y[:, 1, :, 4])
    mask = np.broadcast_to(f["live"][:, None, :, None], y.shape).copy()
    mask[:, :, :, 5] &= n["future"][..., 0][:, [3, 7]] > 0
    assert np.array_equal(y[:, :, :, 2], f["delay"][:, None, :] <= np.array([32, 64])[None, :, None])
    assert ((y[:, :, :, :5] * mask[:, :, :, :5]).sum((0, 2)) > 0).all()
    return y, mask


def panel():
    b, d, src, n, f = data()
    with np.load(store("grid")) as a, np.load(store("ray")) as ray:
        for key in ["r", "tick"]:
            np.testing.assert_array_equal(a[key], n[key])
        inputs = assemble(n, f, ray)
    y, mask = targets(d, n, f)
    r = n["r"]
    splits = {}
    for k, tr, te in folds(b, src):
        assert (b[k + "te"][:, src].sum(0) == 1).all() and not tr[te, np.arange(len(r))].any()
        _, i, rev = np.unique(r, return_index=True, return_inverse=True)
        assert (te[i[rev]] == te).all() and (tr[:, i[rev]] == tr).all()
        splits[k[:-1]] = (tr, te)
    arrays = (*inputs, y, mask, d.win.to_numpy()[r])
    assert all(np.isfinite(a).all() for a in arrays)
    print("snapshots rounds series", len(r), len(np.unique(r)), d.series.iloc[r].nunique(), flush=True)
    return d, r, splits, arrays


if __name__ == "__main__":
    panel()
