"""Does simultaneous activity support two disjoint duels or a reply against one shooter?"""

import numpy as np
from crocoiteeuclasearcbranch16 import ALLOW, ROLE, G, V
from crocoiteeuclaseglintcount16 import SPLITS, data, fit, load, load_data, pooled, store


def support(f, action):
    # Use pre-read cues for both hypothetical events.
    x = f["geometry"]
    near, ray, smoke, aim = x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 3]
    u = action[:, :, :8]
    movement = f["motion"][:, :, 0]
    ready = np.stack(
        [
            near,
            ray,
            aim,
            f["aim"],
            movement,
            u[:, :, 5],
            u[:, :, 7],
            u[:, :, 0] * u[:, :, 5],
            (1 - smoke) * aim * u[:, :, 1],
            u[:, :, 4] * near,
        ],
        2,
    )
    ready *= f["mask"][:, :, None]
    rules = np.stack(
        [ALLOW & ROLE[:, :, 0], ALLOW & ROLE[:, :, 1], ALLOW & ~ROLE[:, :, 0] & ~ROLE[:, :, 1] & (G[:, None] != V)], 2
    )
    cols = []
    for allowed in rules.transpose(2, 0, 1):
        values = []
        for start in range(0, len(ready), 128):
            p = ready[start : start + 128]
            a = p[:, :, None, :] * p[:, None, :, :] * allowed[None, :, :, None]
            values.append(np.c_[a.max((1, 2)), a.sum((1, 2))])
        cols.append(np.vstack(values))
    return np.hstack(cols)


def main():
    b, z, _, _ = load()
    f = data()
    _, designs = load_data()
    s, flags = designs["flags"]
    _, _, x = pooled(f, s, flags)
    keep = f["keep"]
    first, second = f["times"].T < 193
    out = {}
    for name, action in (
        ("link", f["action"]),
        ("wrong", f["wrong"]),
        ("reverse", f["action"][:, :, [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]]),
    ):
        design = np.c_[x, support(f, action)]
        for split in SPLITS:
            for tag, target in (("hit", first), ("second", second)):
                tr = b[split + "_tr"] & keep
                te = b[split + "_te"]
                out[split + "_" + name + "_" + tag] = (fit(design, target, tr, s.shape[1]) * te).sum(0)
        print(name)
    np.savez(store("cross"), **out)


if __name__ == "__main__":
    main()
