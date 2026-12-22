"""Crocidolite. How close is the crosshair to a moving target?

For every opposing pair measure offsets in the viewer's horizontal
and vertical axes at target depth, in game units. Use eye, chest
and lower torso proxies. Gate with current smoke-aware sampled
lines and facing. These are approximate aim features, not actual
hitboxes or traces. Compare to the initial clock. Estimate how
the closest approach changes if movement continues for eight
ticks with fixed aim or four with continuing angular velocity.
Use current lines for those short extrapolations. No additional
collision tests. At the initial clock use zero change.

Couple proximity to readiness, recent shooting and estimated
gun or step cues. The existing input grid, including its own
angle and motion features, remains in every arm. Blank is a
matched-width control. Old uses only the initial extra features.
Shift cycles the recipient of each directed extra block among
living opponents. Aim, trace and cue are parts of the added
block. Use Flat throughout. Development only.
"""

import time
from hashlib import sha256

import numpy as np
from crocidolitefinish16 import (
    CACHE,
    SEEDS,
    bank,
    development,
    extras,
    fit,
    grid,
    groups,
    local,
    pack,
    read,
    targets,
    tensor,
    torch,
)
from pyrolusitecue16 import eye, vectors

FILE = CACHE / "crocidoliteaim-view-local.npz"
MAIN = ("full", "blank", "aim")
TEST = ("old", "shift", "trace", "cue", "no_cue", "no_trace")


def measure(x, y):
    direct = vectors(x)
    yaw = np.deg2rad(x[:, 3])
    horizontal = np.c_[-np.sin(yaw), np.cos(yaw), np.zeros(len(x), "f")]
    vertical = np.cross(direct, horizontal)
    point = eye(y) - eye(x)

    def dot(p, q):
        return (p * q).sum(1)

    ahead = dot(point, direct) > 0
    side = dot(point, horizontal)
    height = dot(point, vertical)
    mid = height - (19 - 4 * y[:, 11]) * vertical[:, 2]
    low = height - (35 - 10 * y[:, 11]) * vertical[:, 2]
    head = np.hypot(side, height)
    chest = np.hypot(side, mid)
    body = np.minimum.reduce([head, chest, np.hypot(side, low)])
    return (
        np.column_stack(
            [
                np.exp(-head / 8),
                np.exp(-head / 24),
                np.exp(-chest / 16),
                np.exp(-body / 14),
                np.exp(-abs(side) / 15),
                np.exp(-abs(height) / 10),
                np.tanh(mid / 20) * np.exp(-body / 60),
                np.tanh(side / 20) * np.exp(-body / 60),
            ]
        )
        * ahead[:, None]
    )


def aim(z, b):
    r, i, j = np.where(b["possible"])
    slot = local(z)
    left = slot[r, i]
    right = slot[r, j + 5]
    x = z["state"]
    old = z["anchor"][r]
    assert (z["tick"][r] - z["tick"][old] == z["dt"][r]).all()
    packed = []
    for side, (u, v) in enumerate(((left, right), (right, left))):
        a, c = x[r, u], x[r, v]
        past, then = x[old, u], x[old, v]
        dt = z["dt"][r].clip(8)

        def extrapolate(t, turn, a=a, c=c, past=past, then=then, dt=dt):
            p = a.copy()
            q = c.copy()
            p[:, :3] += (a[:, :3] - past[:, :3]) * (t / dt[:, None])
            q[:, :3] += (c[:, :3] - then[:, :3]) * (t / dt[:, None])
            if turn:
                p[:, 3:5] += (((a[:, 3:5] - past[:, 3:5] + 180) % 360 - 180) * (t / dt[:, None])).clip(-15, 15)
            return measure(p, q)[:, [0, 3]]

        head = measure(a, c)
        val = b["base"][r, i, j, 6 + 26 * side : 32 + 26 * side]
        line = val[:, 21:22]
        now = head * line
        delta = (
            np.c_[head[:, [0, 3]] - measure(past, then)[:, [0, 3]], extrapolate(8, False), extrapolate(4, True)] * line
        )
        cue = b["cue"][r, i, j, 6 * side : 6 * side + 6]
        recent = np.c_[val[:, 6], val[:, 11], val[:, 12], cue[:, 0], cue[:, 3]]
        interaction = (now[:, [0, 3], None] * recent[:, None, :]).reshape(len(r), 10)
        packed.append((now, delta, interaction))
    blocks = []
    for pair in zip(*packed, strict=True):
        a = np.zeros((*b["possible"].shape, 2, pair[0].shape[1]), "f")
        a[r, i, j] = np.stack(pair, 1)
        blocks.append(a)
    return blocks


def augment(z, b, key, current, history, interaction):
    def keep(v, k):
        ok = (
            key in ("full", "old", "shift", k)
            or (key == "no_trace" and k != "trace")
            or (key == "no_cue" and k != "cue")
        )
        return v if ok else np.zeros_like(v)

    a = np.concatenate([keep(current, "aim"), keep(history, "trace"), keep(interaction, "cue")], 4)
    if key == "old":
        a = a[z["anchor"]] * b["possible"][..., None, None]
    if key == "shift":
        r, i, j = np.where(b["possible"])
        order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5

        def rotate(ok):
            return (np.arange(5) + 1 + ok[:, order].argmax(2)) % 5

        col = rotate(b["possible"].any(1))[r, j]
        row = rotate(b["possible"].any(2))[r, i]
        a[r, i, j, 0] = a[r, i, col, 0]
        a[r, i, j, 1] = a[r, row, j, 1]
    assert np.isfinite(a).all()
    return a.reshape(len(z["r"]), 5, 5, -1)


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    joint, _, _ = targets(z)
    actual = pack(joint)[:, :, :21]
    b = bank(z)
    mask = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    live = tensor(mask)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    extra = extras(z, b)
    current, history, interaction = aim(z, b)
    original = grid(z, b, "flat", extra)
    for key in MAIN + TEST:
        block = augment(z, b, key, current, history, interaction)
        x = tensor(np.concatenate([original, block], 3))
        y = tensor(joint)
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, y, tr, te, "flat", seed) for seed in SEEDS]).mean(0).cpu().numpy()
            q = pack(q)
            p = q[:, :, :21]
            np.testing.assert_allclose(p.sum(2), 1, atol=2e-6)
            assert (p[:, :, :20].reshape(-1, 10, 2, 5, 2).sum((2, 4))[~mask] < 1e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            h = z["dt"] == 16
            cost = ((p - actual) ** 2).sum((1, 2))
            print(s, key, round(time.monotonic() - start, 2), cost[h].mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
