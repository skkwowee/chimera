"""Disentangle other sight lines, aim and crossfire geometry from reverse attention."""

import numpy as np
from crocoiteeuclasekiteguard16 import degrees, rotate
from crocoiteeuclaselarchnet16 import DATA, OUT, SPLITS, fit, labels, load, torch
from crocoitefeednet16 import events

FILE = OUT / "crocoiteeuclaselarchlane-local.npz"


def features(b, z, a):
    q, p, v = a["q"], a["p"], a["rival"]
    s = b["s"]
    x = z["x"][s, 4]
    r = q[:, None]
    j = v[:, None]
    ally = p[:, None] // 5 * 5 + np.arange(5)
    peers = a["peers"]
    angles = degrees(x)
    prior = degrees(z["x"][s, 1])
    live = b["alive"]
    vision = z["view"][s, 3]
    wall = vision | z["veil"][s, 3]
    ready = peers & (x[r, ally, 14] <= 0)
    valid = ready & vision[r, ally, j]

    def aim(theta):
        return np.exp(-theta / 35) * valid

    exact = aim(angles[r, ally, j])
    old = aim(prior[r, ally, j])
    # Assign a living teammate's orientation without changing positions or rays.
    swapped = x.copy()
    swapped[:, :, 3:5] = x[np.arange(len(x))[:, None], rotate(live), 3:5]
    wrong = aim(degrees(swapped)[r, ally, j])
    np.testing.assert_allclose(exact.max(1), a["full"][:, 1], atol=1e-6)
    center = x[r, j, :3]
    local = x[r, ally, :3] - center
    focal = x[r, p[:, None], :3] - center

    def norm(u):
        return np.linalg.norm(u, axis=2)

    separation = (1 - (local * focal).sum(2) / (norm(local) * norm(focal)).clip(1)) / 2
    across = (separation * valid).max(1)
    base = a["base"]
    cover = a["full"]
    near = np.c_[base, cover[:, 0]]
    rays = np.c_[near, valid.sum(1), valid.any(1)]
    reverse = np.c_[rays, cover[:, 3:]]
    direct = np.c_[rays, cover[:, 1:3]]
    both = np.c_[reverse, cover[:, 1:3]]
    count = events(dict(r=z["r"][s], t=z["t"][s]))

    def sensory(low, high):
        cues = []
        for k, scale in (("step", 650), ("shot", 1600), ("give", 1600)):
            observed = count(k, low, high) > 0
            cue = observed[r, ally] * peers * np.exp(-norm(local) / scale)
            cues.extend([cue.max(1), (cue * exact).max(1)])
        return np.stack(cues, 1)

    fresh = sensory(-16, 0)
    return dict(
        near=near,
        ray=rays,
        reverse=reverse,
        direct=direct,
        both=both,
        sham=np.c_[reverse, wrong.max(1), wrong.sum(1)],
        prior=np.c_[reverse, old.max(1), old.sum(1)],
        cross=np.c_[both, across, (separation * exact).max(1), base[:, 13] * across],
        wall=np.c_[near, (ready & wall[r, ally, j]).sum(1), (ready & wall[r, ally, j]).any(1)],
        sound=np.c_[both, fresh],
        stale=np.c_[both, sensory(-48, -32)],
    )


def main():
    b, z, d, _ = load()
    with np.load(DATA) as f:
        a = dict(f)
    q = a["q"]
    design = features(b, z, a)
    out = {}
    for split in SPLITS:
        tr = b[split + "_tr"][:, q]
        te = b[split + "_te"][:, q]
        for key, y in labels(a).items():
            for name, v in design.items():
                out[split + "_" + key + "_" + name] = fit(
                    v[:, None],
                    np.ones((len(q), 1), bool),
                    y[:, None],
                    tr,
                    te,
                    penalty=8,
                    independent=True,
                    iterations=30,
                    limit=1.25,
                )[:, 0]
            print(split, key, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
