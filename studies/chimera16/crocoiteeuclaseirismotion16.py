"""Predict an observable approach within half a second of a kill near a known drop."""

import numpy as np
from crocoiteeuclaseagatecover16 import rotate
from crocoiteeuclaseflanknet16 import fit
from crocoiteeuclaseirispath16 import FILE as PATH
from crocoiteeuclaseirispath16 import OUT, ground, load
from crocoiteeuclasejaderole16 import ACTION, SPLITS, torch

FILE = OUT / "crocoiteeuclaseirismotion-local.npz"


def project(v, direction):
    return (v * direction).sum(-1) / np.linalg.norm(direction, axis=-1).clip(1)


def heading(x):
    ang = np.deg2rad(x[:, :, 3])
    return np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], 2)


def sample():
    b, z, d, plan = load()
    active, _ = ground(b, z)
    with np.load(PATH) as bank:
        path = dict(bank)
    np.testing.assert_array_equal(path["s"], b["s"][active])
    return b, z, d, active, path


def inputs(b, z, active, path):
    s = path["s"]
    x = z["x"][s]
    live = b["alive"][active]
    age = path["age"]
    q, p = np.where(live)
    point = path["point"][:, None]
    direction = point - x[:, 4, :, :3]
    aim = heading(x[:, 4])
    route = path["toward"][:, 4]
    speed = x[:, 4, :, :3] - x[:, 3, :, :3]
    past = x[:, 4, :, :3] - x[:, 1, :, :3]
    stale = x[:, 1, :, :3] - x[:, 0, :, :3]
    stale[x[:, 0, :, 5] <= 0] = 0
    near = np.exp(-path["line"][:, 4] / 800)
    site = np.exp(-path["route"][:, 4] / 800)
    who = (p < 5).astype(float)

    def both(v):
        return np.c_[v, v * who[:, None]]

    common = np.c_[
        np.ones(len(q)),
        near[q, p],
        site[q, p],
        age[q] == 0,
        np.exp(-age[q] / 320),
        (near * live)[:, :5].max(1)[q],
        (near * live)[:, 5:].max(1)[q],
        x[q, 4, p, 5] / 100,
    ]
    face = np.stack([project(aim, direction), project(aim, route)], 2)

    def movement(v):
        return np.stack([project(v, direction), project(v, route), np.linalg.norm(v, axis=-1)], 2).clip(-2, 2)

    current = np.dstack([movement(speed / 4), movement(past / 64)])
    old = movement(stale / 64)
    peer = rotate(live)[q, p]
    with np.load(ACTION) as f:
        contact = f["geometry"][active]
        cue = f["recent"][active]
        early = f["past"][active]
        states = f["base"][active][:, :, 7:11]
    base = both(np.c_[common, face[q, p]])
    moving = np.c_[base, both(current[q, p])]
    view = np.c_[moving, contact[q, p], states[q, p]]
    designs = dict(
        place=both(common),
        face=base,
        move=moving,
        view=view,
        stale=np.c_[base, both(old[q, p])],
        wrong=np.c_[base, both(current[q, peer])],
        cue=np.c_[view, cue[q, p]],
        past=np.c_[view, early[q, p]],
        peer=np.c_[view, cue[q, peer]],
    )
    assert z["off"][8] == 32
    y = (path["line"][q, 4, p] - path["line"][q, 8, p] >= 40) & path["live"][q, 8, p] & (z["remaining"][s[q]] >= 32)
    return q, p, y, designs


def main():
    b, z, d, active, path = sample()
    q, p, y, designs = inputs(b, z, active, path)
    print(len(q), y.sum())
    out = dict(q=q, p=p, y=y)
    for split in SPLITS:
        tr = b[split + "_tr"][:, active][:, q]
        te = b[split + "_te"][:, active][:, q]
        for name, x in designs.items():
            out[split + "_" + name] = fit(
                x[:, None], np.ones((len(x), 1), bool), y[:, None], tr, te, penalty=8, independent=True
            )[:, 0]
        print(split, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
