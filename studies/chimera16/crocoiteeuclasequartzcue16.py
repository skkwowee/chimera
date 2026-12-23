"""Teammate readiness to return fire at the possible shooter.
Only landmark and earlier demo fields enter these summaries."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasemicanet16 import OUT, data
from crocoitefeednet16 import degrees, events, sample

FILE = OUT / "crocoiteeuclasequartzcue-local.npz"
MODES = ("pad", "space", "ready", "react", "move", "wrong", "old", "actor", "mute")


def main():
    b = data()
    z = sample()
    s = b["s"]
    np.testing.assert_array_equal(z["off"][[1, 4]], [-16, 0])
    np.testing.assert_array_equal(z["hs"][[0, 3]], [-16, 0])
    before = z["x"][s, 1]
    now = z["x"][s, 4]
    hold = now.copy()
    hold[:, :, 3:5] = before[:, :, 3:5]
    a = degrees(now)

    def focus(x):
        return np.exp(-degrees(x) / 25)

    gain = focus(now) - focus(hold)
    motion = focus(hold) - focus(before)
    dist = np.linalg.norm(before[:, :, None, :3] - before[:, None, :, :3], axis=-1)
    here = np.linalg.norm(now[:, :, None, :3] - now[:, None, :, :3], axis=-1)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    r, i, k = np.where(b["mask"])
    j = 5 * (1 - i // 5) + k
    perm = rotate(b["alive"])
    line = z["view"][s, 3] & (now[:, :, 14, None] <= 0) & b["alive"][:, :, None]
    prior = z["view"][s, 0] & (before[:, :, 14, None] <= 0)
    seen = prior & (degrees(before) <= 55)
    busy = (count("take", -16, 0, clock) > 0) | (count("shot", -16, 0, clock) > 0)

    def build(mode):
        end = -40 if mode == "old" else -16

        def signal(name, scale):
            return (count(name, end - 24, end, clock) > 0)[:, None, :] * np.exp(-dist / scale)

        turn = motion if mode == "move" else gain
        who = perm[r, i] if mode == "actor" else i
        rival = perm[r, j] if mode == "wrong" else j
        mates = 5 * (who[:, None] // 5) + (who[:, None] + np.arange(1, 5)) % 5
        n = r[:, None]
        v = rival[:, None]
        live = b["alive"][n, mates]
        near = np.exp(-here[n, mates, who[:, None]] / 600)
        close = np.exp(-here[n, mates, v] / 1000)
        aim = np.exp(-a[n, mates, v] / 25)
        ray = line[n, mates, v]
        clear = now[n, mates, 14] <= 0
        turn = turn[n, mates, v].clip(min=0)
        step = signal("step", 650)[n, mates, v]
        shot = signal("shot", 1600)[n, mates, v]
        hurt = signal("give", 1600)[n, mates, v]

        def peak(x):
            return (live * x).max(1)

        fields = [
            live.mean(1),
            peak(near),
            peak(close),
            peak(near * close),
            peak(clear * aim),
            peak(ray),
            peak(ray * aim),
            peak(ray * aim * near),
            peak(aim * near * (~busy[n, mates]) * clear),
            peak(aim * clear * close),
            peak(turn * clear),
            peak(turn * near),
            peak(turn * seen[n, mates, v]),
            peak(turn * step),
            peak(turn * shot),
            peak(turn * hurt),
        ]
        x = np.stack(fields, 1)
        x[:, {"pad": 0, "space": 4, "ready": 10, "mute": 13}.get(mode, 16) :] = 0
        out = np.zeros((*b["mask"].shape, 16), "f")
        out[r, i, k] = x
        return out

    out = {k: build(k) for k in MODES}
    for k in ("move", "old", "mute"):
        np.testing.assert_array_equal(out[k][..., :10], out["react"][..., :10])
    assert all(np.isfinite(x).all() for x in out.values())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
