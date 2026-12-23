"""Contrast estimated step range, prior movement and another teammate turning."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasemicanet16 import OUT, data
from crocoitefeednet16 import degrees, events, sample

FILE = OUT / "crocoiteeuclaserubypeak-local.npz"
MODES = (
    "blank",
    "peak",
    "ally",
    "rotate",
    "amplify",
    "swap",
    "count",
    "killer",
    "victim",
    "near",
    "far",
    "reverse",
    "move",
)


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
        # Hold the observer's step features fixed in every contrast.
        signal = gain
        strength = weight
        if mode == "move":
            signal = pose - np.exp(-degrees(before) / 18)
        if mode == "reverse":
            signal = -gain
        if mode == "count":
            signal = np.full_like(gain, 0.1)
        if mode in ("near", "far"):
            exposed = z["view"][s, 0] * (before[:, :, 14, None] <= 0) * (degrees(before) <= 55)
            signal = gain * (exposed if mode == "near" else 1 - exposed)
        response = strength * signal * b["alive"][:, :, None]
        mates = (i // 5 == np.arange(10) // 5) & (i != np.arange(10))
        support = (response[:, None, :, :] * mates[None, :, :, None]).max(2)
        turn = support
        peak = support.max(-1, keepdims=True) * rival
        if mode not in ("ally", "rotate", "amplify", "swap"):
            turn = peak
        if mode == "blank":
            turn = turn * 0
        if mode in ("rotate", "swap"):
            turn = np.take_along_axis(turn, perm[:, None, :], axis=2)
        if mode in ("amplify", "swap"):
            factor = np.sqrt((peak**2).sum(-1, keepdims=True) / (turn**2).sum(-1, keepdims=True).clip(1e-40))
            turn = turn * factor
            np.testing.assert_allclose(np.linalg.norm(turn, axis=2), np.linalg.norm(peak, axis=2), atol=1e-6)
        same = b["killer"][:, None] // 5 == i.T // 5
        if mode in ("killer", "victim"):
            turn = turn * (same if mode == "killer" else ~same)[:, :, None]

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

    with np.load(OUT / "crocoiteeuclasequartzpeak-local.npz") as old:
        for k in MODES[:4]:
            out[k][~b["mask"]] = 0
            np.testing.assert_array_equal(out[k], old[k])
    for v in out.values():
        v[~b["mask"]] = 0
        assert np.isfinite(v).all()
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
