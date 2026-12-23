"""Future angle labels only. No future pose enters the model's inputs."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasemicanet16 import OUT, data
from crocoitefeednet16 import degrees, sample

FILE = OUT / "crocoiteeuclaserubyangle-local.npz"


def main():
    b = data()
    z = sample()
    s = b["s"]
    np.testing.assert_array_equal(z["off"][4:], np.arange(0, 33, 8))
    np.testing.assert_array_equal(z["hs"][3:], np.arange(0, 33, 8))
    n = np.arange(len(s))[:, None, None]
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    perm = rotate(b["alive"])

    def read(h, frozen=False):
        x = z["x"][s, h + 4].copy()
        if frozen:
            x[:, :, 3:5] = z["x"][s, 4, :, 3:5]
        valid = (z["remaining"][s] >= 8 * h) & (z["t"][s] + 8 * h < z["plant"][s])
        live = (x[:, :, 5] > 0) & b["alive"] & valid[:, None]
        angle = degrees(x)
        line = z["view"][s, h + 3] & (x[:, :, 14, None] <= 0) & live[:, :, None] & live[:, None, :]
        danger = b["mask"] & line[n, j, i] & (angle[n, j, i] < 25) & (angle[n, i, j] > 45)
        aim = line & (angle <= 25)
        # For each potential attacker, does anyone on the other side cover them?
        cover = (aim & (i // 5 != np.arange(10) // 5)).any(1)
        return danger, danger & ~cover[n, j]

    initial = read(0)
    out = {}
    for name, frozen in [("open", False), ("frozen", True)]:
        future = [read(h, frozen) for h in range(1, 5)]
        out[name] = np.stack([v[1] for v in future], -1) & ~initial[1][..., None]
        if not frozen:
            out["danger"] = np.stack([v[0] for v in future], -1) & ~initial[0][..., None]
            out["wrong"] = out[name][n, i, perm[n, j] % 5]
    for name, v in out.items():
        q = v.any(-1)
        assert not q[~b["mask"]].any()
        print(name, q.sum(), q.any((1, 2)).sum(), (q & b["y"].astype(bool)).sum(), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
