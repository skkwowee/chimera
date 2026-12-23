"""Project rival attention and covering lines without using future movement."""

import numpy as np
from crocoiteeuclasejaderole16 import load
from crocoiteeuclasekiteguard16 import degrees, rotate
from crocoiteeuclasezincitefinal16 import OUT, RAY
from crocoitefeednet16 import events

FILE = OUT / "crocoiteeuclasenovadata-local.npz"


def main():
    b, z, _, _ = load()
    s = b["s"]
    x = z["x"][s, 4]
    live = b["mask"]
    n = np.arange(len(s))[:, None, None]
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    slots = rotate(b["alive"])

    def rev(v):
        return v[:, j, i % 5]

    def other(v):
        return v[:, 5 * (i // 5) + (i + np.arange(1, 5)) % 5].max(2)

    angle = degrees(x)[n, i, j]
    clear = (x[:, :, 14, None] <= 0) & live
    current = z["view"][s, 3][n, i, j]
    count = events(dict(r=z["r"][s], t=z["t"][s]))

    def activity(end):
        return [count(k, end - 16, end) > 0 for k in ("shot", "step", "give")]

    recent = activity(-1)

    def build(ray, flags=recent):
        aim = np.exp(-angle / 25) * clear * ray
        incoming = rev(aim)
        # For victim i, shooter j, strongest other ally covering j and strongest rival target for j.
        help0 = other(aim)
        distract = other(incoming)
        base = [
            incoming,
            help0,
            distract,
            incoming / (0.15 + incoming + distract),
            incoming * help0,
            incoming * distract,
        ]
        cues = []
        for v in flags:
            cues.extend([other(aim * v[:, :, None]), other(incoming * v[:, :, None])])
        return np.stack(base + cues, -1) * live[..., None]

    with np.load(RAY) as f:
        weight = np.array([0.45, 0.35, 0.2])
        ray = f["instant"] @ weight
        full = build(ray)
        out = dict(
            full=full,
            now=build(current),
            reverse=build(f["reverse"] @ weight),
            old=build(ray, activity(-33)),
            peer=build(ray, [v[np.arange(len(s))[:, None], slots] for v in recent]),
            wrong=full[n, i, slots[n, j] % 5],
            geometry=full.copy(),
            base=np.zeros_like(full),
        )
        out["geometry"][..., 6:] = 0
    for k, v in out.items():
        assert not v[~live].any()
        print(k, v.shape, v.sum())
    np.savez(FILE, **{k: v.astype("f") for k, v in out.items()})


if __name__ == "__main__":
    main()
