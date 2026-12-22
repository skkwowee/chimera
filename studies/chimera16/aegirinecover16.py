"""Aegirine. Does another player cover the same target?

Keep the Riebeckite 61 paths to individual gun injuries, kills and
survival. Add weapon readiness over 4, 8, 16 and 32 ticks, intersect
it with current pose, exposure and recent fire. For each living pair
pool the four other teammates' support against that particular foe.
Both teams contribute. Refit with no extra features, clocks alone,
no clocks on teammates, stale or rotated readiness, target-agnostic
support, movement and activity controls. All original item fields
remain current in every arm. No direct hearing or intention labels.
Train on all development clocks and save +250 ms only.
"""

import time
from hashlib import sha256

import numpy as np
from riebeckiteready16 import (
    CACHE,
    SEEDS,
    augment,
    bank,
    columns,
    development,
    extras,
    fit,
    grid,
    groups,
    loadkit,
    local,
    pack,
    read,
    targets,
    tensor,
    torch,
)

FILE = CACHE / "aegirinecover-paths-local.npz"
MAIN = ("cover", "empty", "clock", "direct", "stage")
TEST = ("open", "peer", "stale", "pool", "wrong", "mute", "borrow")


def readiness(z, kit, key):
    key = key if key in ("peer", "stale") else "kit"
    v = columns(z, kit, key)[np.arange(len(z["r"]))[:, None], local(z)]
    loaded = v[..., 8] > 0
    delay = v[..., 17] * 64
    return loaded, delay


def field(z, b, kit, key):
    loaded, delay = readiness(z, kit, key)

    def sides(v, a, c):
        return np.concatenate([v[..., a], v[..., c].transpose(0, 2, 1)], 1)

    line = sides(b["base"], 29, 55)
    tight = sides(b["base"], 30, 56)
    flash = sides(b["base"], 11, 37)
    ready = (delay[..., None] <= np.array([4, 8, 16, 32])) * loaded[..., None]
    clear = line * (1 - flash)
    event = sides(b["base"], 17, 43)
    gate = ready[:, :, None, :].astype("f")
    block = np.concatenate(
        [
            np.broadcast_to(gate, (*line.shape, 4)),
            gate * clear[..., None],
            gate * event[..., None],
            gate * tight[..., None],
        ],
        3,
    )
    if key == "open":
        gate = np.ones_like(gate)
    front = np.concatenate(
        [
            gate * clear[..., None],
            gate * tight[..., None],
            gate * event[..., None] * clear[..., None],
            clear[..., None],
            tight[..., None],
        ],
        3,
    )
    return block, front


def excluding(v):
    # Two teams by five shooters by five possible targets.
    a = v.reshape(len(v), 2, 5, 5, -1)
    high = a.max(2, keepdims=True)
    second = np.partition(a, 3, axis=2)[:, :, 3:4]
    other = np.where(a == high, second, high)
    return other.reshape(v.shape)


def cover(z, b, kit, key):
    block, front = field(z, b, kit, key)
    other = excluding(front)
    if key == "pool":
        other = np.broadcast_to(other.max(2, keepdims=True), other.shape)
    if key in ("clock", "empty"):
        other = np.zeros_like(other)
    if key == "empty":
        block = np.zeros_like(block)
    v = np.concatenate([block, other], 3)
    return np.concatenate([v[:, :5], v[:, 5:].transpose(0, 2, 1, 3)], 3) * b["possible"][..., None]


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
    m = z["dt"] == 16
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    extra = extras(z, b)
    kit = loadkit(z)
    original = grid(z, b, "flat", extra)
    weapon = augment(z, b, "kit", kit)
    for key in MAIN + TEST:
        use = grid(z, b, key, extra) if key in ("wrong", "mute", "borrow") else original
        block = cover(z, b, kit, key)
        x = tensor(np.concatenate([use, weapon, block], 3))
        method = key if key in ("stage", "direct") else "flat"
        y = tensor(actual if method == "direct" else joint)
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, y, tr, te & m[None], method, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            if method != "direct":
                q = pack(q)
            p = q[:, :, :21]
            np.testing.assert_allclose(p.sum(2), 1, atol=2e-6)
            assert (p[:, :, :20].reshape(-1, 10, 2, 5, 2).sum((2, 4))[~mask[m]] < 1e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            cost = ((p - actual[m]) ** 2).sum((1, 2))
            print(s, key, round(time.monotonic() - start, 2), cost.mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
