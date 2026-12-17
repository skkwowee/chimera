"""Do teammates turn toward a specific opponent after a new directed cue?"""

import sys

import numpy as np
from adapter16 import run
from history16 import DEST, OUT
from social16 import peer_index


def features(h, links):
    assert links.shape == (*h.shape[:3], 10)
    ids = np.arange(10)
    ally = (ids[:, None] // 5 == ids // 5) & (ids[:, None] != ids)
    enemy = ids[:, None] // 5 != ids // 5
    onset = links[:, 1:] & ~links[:, :-1] & enemy
    data = np.zeros((3, len(h), 5, 10, 14), np.float32)
    rows = np.arange(len(h))[:, None]
    for t in range(12, 17):
        before = h[:, t - 1]
        now = h[:, t]
        active = before[..., 5] > 0
        candidate = onset[:, t - 2] & active[:, :, None] & active[:, None, :]
        rotation = peer_index(active)
        for k, edges in enumerate((candidate, candidate.transpose(0, 2, 1))):
            # Require a unique opposing player for the source, choose nearest other allied source.
            delta = before[:, None, :, :3] - before[:, :, None, :3]
            d = np.linalg.norm(delta, axis=-1)
            ok = ally & (edges.sum(2) == 1)[:, None, :]
            src = np.where(ok, d, np.inf).argmin(2)
            target = edges.argmax(2)[rows, src]
            alt = rotation[rows, target]
            use = ok.any(2) & (target != alt) & (now[..., 5] > 0)
            near = np.exp(-d[rows, ids, src] / 600)

            def facing(v):
                yaw, pitch = np.deg2rad(v[..., 3:5]).transpose(2, 0, 1)
                return np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)

            look = facing(before)
            end = facing(now)
            for m, j in enumerate((target, alt, target)):
                line = before[rows, j, :3] - before[..., :3]
                dist = np.linalg.norm(line, axis=2)
                axis = line / dist.clip(min=1)[..., None]
                start = (look * axis).sum(-1)
                turn = ((end - look) * axis).sum(-1)
                move = ((now[..., :3] - before[..., :3]) * axis).sum(-1) / 120
                block = np.stack([np.ones_like(near), near, np.exp(-dist / 600), start, turn, move, near * turn], -1)
                if m == 2:
                    block[..., 4:] = 0
                data[m, :, t - 12, :, 7 * k : 7 * k + 7] = block * use[..., None]
    assert np.isfinite(data).all()
    return dict(person=data[0], peer=data[1], event=data[2], empty=np.zeros_like(data[0]))


def builder(h):
    if "--spot" in sys.argv:
        links = np.load(OUT / "spots-local.npy", mmap_mode="r")
    else:
        links = np.zeros((*h.shape[:3], 10), bool)
        links[:, 1:] = np.load(DEST / "contact_local.npy", mmap_mode="r") > 0
    return features(h, links)


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, builder, "spotaim" if "--spot" in sys.argv else "cueaim")
