"""Contrast estimated step range, prior movement and another teammate turning."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasemicanet16 import OUT, data
from crocoitefeednet16 import degrees, events, sample

FILE = OUT / "crocoiteeuclasequartzfriend-local.npz"
MODES = ("pad", "ally", "blank", "rotate", "team", "center", "stale", "inert", "speed", "wrong", "independent", "self")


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
    assert z["off"][0] == -32

    hold = now.copy()
    hold[:, :, 3:5] = before[:, :, 3:5]
    pose = np.exp(-degrees(hold) / 18)
    gain = np.exp(-degrees(now) / 18) - pose

    def build(mode):
        pulse = (count("step", -40, -16, clock) > 0)[:, None, :] * np.exp(-dist / 650)
        near = dist <= 1100
        weight = pulse * rival * near
        # Other friendly observers turning toward the same opponent.
        motion = pose - np.exp(-degrees(before) / 18)
        # Hold the observer's step features fixed in every contrast.
        signal = gain
        if mode == "stale":
            earlier = before.copy()
            earlier[:, :, 3:5] = z["x"][s, 0, :, 3:5]
            signal = np.exp(-degrees(before) / 18) - np.exp(-degrees(earlier) / 18)
        if mode == "inert":
            signal = motion
        if mode == "speed":
            signal = np.abs(gain).max(2, keepdims=True)
        if mode == "wrong":
            signal = np.take_along_axis(gain, perm[:, :, None], axis=1)
        strength = np.exp(-dist / 650) * rival * near if mode == "independent" else weight
        response = strength * signal * b["alive"][:, :, None]
        mates = (i // 5 == np.arange(10) // 5) & (i != np.arange(10))
        support = (response[:, None, :, :] * mates[None, :, :, None]).max(2)
        turn = support
        mean = support.sum(-1, keepdims=True) / rival.sum(-1, keepdims=True).clip(1)
        if mode == "team":
            turn = rival * mean
        if mode == "center":
            turn = support - rival * mean
        if mode == "self":
            turn = np.maximum(response, 0)
        if mode == "blank":
            turn = turn * 0
        if mode == "rotate":
            turn = np.take_along_axis(turn, perm[:, None, :], axis=2)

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
    out["pad"] = out["ally"] * 0
    with np.load(OUT / "crocoiteeuclasepearlrange-local.npz") as old:
        out["ally"][~b["mask"]] = 0
        np.testing.assert_array_equal(out["ally"], old["ally"])
    for v in out.values():
        v[~b["mask"]] = 0
        assert np.isfinite(v).all()
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
