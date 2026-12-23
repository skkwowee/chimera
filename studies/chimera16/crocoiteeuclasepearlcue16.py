"""Triplet cue competition. For an observer and candidate opponent, compare
that opponent with other live enemies. All events precede the final turn."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasemicanet16 import OUT, data
from crocoitefeednet16 import degrees, events, sample

FILE = OUT / "crocoiteeuclasepearlcue-local.npz"
MODES = ("pad", "step", "stale", "wrong", "fixed", "source", "approach", "shot", "hidden", "visible", "turn")


def main():
    b = data()
    s = b["s"]
    z = sample()
    before = z["x"][s, 1]
    now = z["x"][s, 4]
    np.testing.assert_array_equal(z["off"][[1, 4]], [-16, 0])
    assert z["hs"][0] == -16
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    perm = rotate(b["alive"])
    n = np.arange(len(s))[:, None, None]
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    rival = (i // 5 != np.arange(10) // 5) & b["alive"][:, None, :]
    dist = np.linalg.norm(before[:, :, None, :3] - before[:, None, :, :3], axis=-1)
    old = degrees(before)
    seen = z["view"][s, 0] * (before[:, :, 14, None] <= 0) * (old <= 55)
    hold = now.copy()
    hold[:, :, 3:5] = before[:, :, 3:5]
    pose = np.exp(-degrees(hold) / 18)
    gain = np.exp(-degrees(now) / 18) - pose

    def build(mode):
        end = -48 if mode == "stale" else -16

        def sound(name, scale):
            src = count(name, end - 24, end, clock) > 0
            if mode == "wrong":
                src = np.take_along_axis(src, perm, axis=1)
            return src[:, None, :] * np.exp(-dist / scale)

        pulse = sound("step", 650)
        if mode == "shot":
            pulse = sound("shot", 1600)
        if mode == "hidden":
            pulse = pulse * (1 - seen)
        if mode == "visible":
            pulse = pulse * seen
        if mode == "turn":
            pulse = np.exp(-dist / 650)
        weight = pulse * rival
        turn = (pose - np.exp(-old / 18)) if mode == "fixed" else gain
        if mode == "source":
            turn = gain * 0
        if mode == "approach":
            after = np.linalg.norm(now[:, :, None, :3] - now[:, None, :, :3], axis=-1)
            turn = np.tanh((dist - after) / 50)

        def pair(obs, target):
            own = weight[n, obs, target]
            change = turn[n, obs, target]
            other = weight[n, obs] * (np.arange(10) != target[..., None])
            improvement = other * turn[n, obs]
            return np.stack(
                [own, own * change, other.max(-1), improvement.max(-1), improvement.min(-1), other.max(-1) * change], -1
            )

        return np.concatenate([pair(i, j), pair(j, i)], -1).astype("f")

    out = {m: build(m) for m in MODES if m != "pad"}
    out["pad"] = out["step"] * 0
    for v in out.values():
        v[~b["mask"]] = 0
        assert np.isfinite(v).all()
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
