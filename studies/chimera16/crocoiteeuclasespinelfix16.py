"""Future angle labels only. No future pose enters the model's inputs."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasemicanet16 import OUT, data
from crocoitefeednet16 import degrees, sample

FILE = OUT / "crocoiteeuclasespinelfix-local.npz"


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
        attack = b["mask"] & line[n, j, i] & (angle[n, j, i] < 25)
        away = angle[n, i, j] > 45
        aim = line & (angle <= 25)
        # Exclude the focal defender even in mixed camera states.
        cover = (aim & (i // 5 != np.arange(10) // 5)).sum(1)
        return attack, away, cover[n, j] == aim[n, i, j]

    def event(p):
        return p[0] & p[1] & p[2]

    eligible = b["mask"] & ~event(read(0))
    raw = [read(h) for h in range(1, 5)]
    frozen = [read(h, True) for h in range(1, 5)]

    def path(swap):
        return eligible[..., None] & np.stack(
            [event([a if k not in swap else c[k] for k, a in enumerate(x)]) for x, c in zip(raw, frozen, strict=True)],
            -1,
        )

    actual = path([])
    with np.load(OUT / "crocoiteeuclaserubyangle-local.npz") as a:
        np.testing.assert_array_equal(actual, a["open"])
        np.testing.assert_array_equal(path([0, 1, 2]), a["frozen"])
    delayed = actual.any(-1) & ~actual[..., 0]
    sustain = (actual[..., 1:] & actual[..., :-1]).any(-1)
    out = dict(
        eligible=eligible,
        actual=actual,
        open=actual.any(-1),
        delayed=delayed,
        sustain=sustain,
        lethal=actual.any(-1) & b["y"].astype(bool),
        latekill=delayed & b["y"].astype(bool),
        wrong=eligible & delayed[n, i, perm[n, j] % 5],
    )
    for name, swap in [("attack", [0]), ("away", [1]), ("cover", [2]), ("still", [0, 1, 2])]:
        v = path(swap)
        out[name] = v.any(-1) & ~v[..., 0]
        out[name + "change"] = delayed & ~v.any(-1)
    for name, v in out.items():
        if name in ("eligible", "actual"):
            continue
        q = v
        assert not q[~b["mask"]].any()
        print(name, q.sum(), q.any((1, 2)).sum(), (q & b["y"].astype(bool)).sum(), flush=True)
    with np.load(OUT / "crocoiteeuclasespinelangle-local.npz") as old:
        for name in out:
            if not name.startswith(("away", "cover")):
                np.testing.assert_array_equal(out[name], old[name])
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
