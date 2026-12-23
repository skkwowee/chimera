"""Pre-landmark joint camera responses to the same third opponent.
The current candidate shooter is excluded as a distraction source."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasemicanet16 import OUT, data
from crocoitefeednet16 import degrees, events, sample

FILE = OUT / "crocoiteeuclasezirconcue-local.npz"
MODES = ("blank", "cover", "same", "different", "move", "old", "wrong", "free", "step", "shot", "sight", "damage")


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
    base = degrees(before)
    dist = np.linalg.norm(before[:, :, None, :3] - before[:, None, :, :3], axis=-1)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    player = np.arange(10)
    ally = (player[:, None] // 5 == player // 5) & (player[:, None] != player)
    r, i, k = np.where(b["mask"])
    j = 5 * (1 - i // 5) + k
    source = (player // 5 != i[:, None] // 5) & (player != j[:, None]) & b["alive"][r]
    perm = rotate(b["alive"])

    def partner(x):
        return (x[:, None, :, :] * ally[None, :, :, None]).max(2)

    line = z["view"][s, 3] & (now[:, :, 14, None] <= 0) & b["alive"][:, :, None]
    cover = partner(line & (a <= 25))[r, i, j]
    prior = z["view"][s, 0] & (before[:, :, 14, None] <= 0)
    seen = prior & (base <= 55)
    free = ~cover

    def build(mode):
        end = -40 if mode == "old" else -16

        def signal(name, scale):
            return (count(name, end - 24, end, clock) > 0)[:, None, :] * np.exp(-dist / scale)

        step = signal("step", 650) * (dist <= 1100)
        shot = signal("shot", 1600)
        damage = signal("give", 1600)
        cue = {"step": step, "shot": shot, "free": np.ones_like(step), "sight": seen, "damage": damage}.get(
            mode, np.maximum(step, shot)
        )
        if mode == "wrong":
            cue = np.take_along_axis(cue, perm[:, None, :], axis=2)
        response = (motion if mode == "move" else gain).clip(min=0) * cue * b["alive"][:, :, None]
        own = response[r, i] * source
        other = partner(response)[r, i] * source
        shared = np.minimum(own, other).max(1)
        if mode == "different":
            best = own.argmax(1)
            nextbest = own.copy()
            nextbest[np.arange(len(best)), best] = 0
            alt = np.minimum(own.max(1), np.where(player == best[:, None], 0, other).max(1))
            shared = np.maximum(alt, np.minimum(nextbest.max(1), other[np.arange(len(best)), best]))
        x = np.stack(
            [
                cover,
                free * (a[r, i, j] > 45),
                own.max(1),
                other.max(1),
                shared,
                shared * free,
                shared * free * (a[r, i, j] > 45),
                shared * line[r, j, i],
            ],
            1,
        )
        if mode in ("blank", "cover"):
            x[:, 0 if mode == "blank" else 2 :] = 0
        out = np.zeros((*b["mask"].shape, x.shape[1]), "f")
        out[r, i, k] = x
        print(mode, (shared > 0.03).sum(), flush=True)
        return out

    out = {k: build(k) for k in MODES}
    for k in ("same", "different"):
        assert np.isfinite(out[k]).all()
    np.testing.assert_array_equal(out["same"][..., :4], out["different"][..., :4])
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
