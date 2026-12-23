"""Landmark-only competing danger cues for delayed angle review."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasetopazbank16 import OUT, load
from crocoitefeednet16 import degrees, events

FILE = OUT / "crocoiteeuclasetopazcue-local.npz"
MODES = ("pad", "hp", "hit", "aim", "joint", "wrong", "old", "back", "sound", "line")


def main():
    b, z, d, _ = load()
    s = b["s"]
    np.testing.assert_array_equal(z["off"][[1, 4]], [-16, 0])
    np.testing.assert_array_equal(z["hs"][[0, 3]], [-16, 0])
    n, i, k = np.where(b["mask"])
    j = 5 * (1 - i // 5) + k
    perm = rotate(b["alive"])
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)

    def build(mode):
        h = 1 if mode == "old" else 4
        end = -16 if h == 1 else 0
        x = z["x"][s, h]
        a = degrees(x)
        left = perm[n, i] if mode == "wrong" else i
        right = j
        if mode == "back":
            left, right = j, i
        hp = x[n, left, 5]
        hit = count("take", end - 16, end, clock)[n, left] > 0
        aim = a[n, right, left]
        low = hp < 50
        close = aim < 5
        ready = ~(hit | low | close)
        seen = z["view"][s, h - 1][n, right, left] & (x[n, right, 14] <= 0)
        dist = np.linalg.norm(x[n, left, :3] - x[n, right, :3], axis=1)

        def cue(name, scale):
            return (count(name, end - 24, end, clock)[n, right] > 0) * np.exp(-dist / scale)

        fire = cue("shot", 1600)
        step = cue("step", 650)
        v = np.stack(
            [
                low,
                1 - hp / 100,
                hit,
                close,
                np.exp(-aim / 5),
                ready,
                seen,
                seen * close,
                fire,
                step,
                fire * ready,
                step * ready,
            ],
            1,
        )
        ix = dict(
            hp=[0, 1], hit=[2], aim=[3, 4], joint=list(range(6)), line=list(range(8)), sound=list(range(12)), pad=[]
        ).get(mode, list(range(6)))
        v[:, ~np.isin(np.arange(12), ix)] = 0
        out = np.zeros((*b["mask"].shape, 12), "f")
        out[n, i, k] = v
        return out

    out = {mode: build(mode) for mode in MODES}
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
