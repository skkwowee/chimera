"""Movement, firing and sound proxies for impending carrier damage."""

import numpy as np
from crocoiteeuclasekitepair16 import OUT, SPLITS, degrees, features, fit, load, rotate, torch
from crocoitefeednet16 import events

FILE = OUT / "crocoiteeuclasekitecue-local.npz"


def designs(z, sight):
    v = features(z, sight)
    x = z["x"][:, 3]
    old = z["x"][:, 1]
    ct = np.arange(5, 10)
    idx = np.arange(len(x))[:, None]
    w = z["w"][:, None]
    live = x[:, :, 5] > 0
    wrong = rotate(live)[:, 5:] - 5
    base = v["direct"]

    def expanded(u):
        return np.broadcast_to(u, base.shape[:2])

    def norm(u):
        return np.linalg.norm(u, axis=-1)

    delta = x[idx, w, :3] - x[:, 5:, :3]
    dist = norm(delta)

    def move(h, duration):
        prior = z["x"][:, h]
        vel = (x[:, :, :3] - prior[:, :, :3]) * 16 / duration
        vel *= np.minimum(1, 72 / norm(vel).clip(1))[:, :, None]
        c = vel[:, 5:]
        a = vel[idx, w]

        def close(u):
            return (u * delta).sum(2) / dist.clip(1) / 64

        return np.stack([norm(c) / 64, expanded(norm(a) / 64), close(c), close(a), norm(c - a) / 64], 2)

    motion = move(1, 16)
    theta = degrees(x)[idx, ct, w]
    previous = degrees(old)[idx, ct, w]
    lock = np.exp(-theta / 12) * sight[:, 3, :, :, 0][idx, ct, w] * (x[:, 5:, 14] <= 0)
    turn = (previous - theta).clip(-45, 45) / 45
    pose = np.stack([x[:, 5:, 9], x[:, 5:, 10], x[:, 5:, 11], expanded(x[idx, w, 14] > 0), lock, turn], 2)
    count = events(z)

    def cues(lo, hi):
        parts = []
        for name, scale in (("shot", 1600), ("step", 650), ("give", 1600)):
            y = count(name, lo, hi) > 0
            parts.extend([y[:, 5:], expanded(y[idx, w]) * np.exp(-dist / scale)])
        return np.stack(parts, 2).astype(float)

    now = cues(-32, 0)
    past = cues(-64, -32)
    return dict(
        pose=np.dstack([base, pose]),
        motion=np.dstack([base, motion]),
        tick=np.dstack([base, move(2, 1)]),
        wrong=np.dstack([base, motion[idx, wrong]]),
        recent=np.dstack([base, now]),
        past=np.dstack([base, past]),
        shot=np.dstack([base, now[:, :, :2]]),
        step=np.dstack([base, now[:, :, 2:4]]),
        full=np.dstack([base, motion, pose, now]),
        dry=np.dstack([base, motion, pose]),
    )


def main():
    z, y, sight, d = load()
    assert not y["tie"].any()
    live = z["x"][:, 3, 5:, 5] > 0
    lab = (y["first"][:, None] == np.arange(5)) & y["hurt"][:, None]
    fields = designs(z, sight)
    out = {}
    for split in SPLITS:
        for name, x in fields.items():
            out[split + "_" + name] = fit(
                x, live, lab, y[split + "_tr"], y[split + "_te"], penalty=6, iterations=50, limit=0.75
            )
        print(split, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
