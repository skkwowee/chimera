"""Contrast estimated step range, prior movement and another teammate turning."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasemicanet16 import OUT, data
from crocoitefeednet16 import degrees, events, sample

FILE = OUT / "crocoiteeuclaserubycontact-local.npz"
MODES = ("blank", "peak", "clean", "busy", "without", "on", "seen", "hidden", "sham", "flag", "clear", "remote")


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
    np.testing.assert_array_equal(z["hs"][:4], [-16, -8, -1, 0])
    exposed = np.zeros_like(rival)
    for h in range(4):
        x = z["x"][s, h + 1]
        exposed |= z["view"][s, h] & (degrees(x) <= 55) & (x[:, :, 14, None] <= 0)
    fired = np.logical_or.reduce([count(k, -16, 0, clock) > 0 for k in ("shot", "give", "take")])
    busy = fired[:, None, :] | fired[:, :, None] | exposed
    killer = np.arange(10)[None, None, :] == b["killer"][:, None, None]
    pair = killer | killer.transpose(0, 2, 1)
    flash = (z["x"][s, 1:5, :, 14] > 0).any(1)[:, :, None]
    flags = dict(
        clear=~flash,
        flag=flash,
        remote=~flash & ~busy,
        clean=~busy,
        busy=busy,
        without=~pair,
        on=pair,
        seen=exposed,
        hidden=~exposed,
        sham=~busy,
    )

    def build(mode):
        pulse = (count("step", -40, -16, clock) > 0)[:, None, :] * np.exp(-dist / 650)
        near = dist <= 1100
        weight = pulse * rival * near
        # Other friendly observers turning toward the same opponent.
        # Hold the observer's step features fixed in every contrast.
        signal = gain
        strength = weight
        signal = signal * flags.get(mode, True)
        if mode == "sham":
            strength = (
                np.take_along_axis((count("step", -40, -16, clock) > 0), perm, axis=1)[:, None, :]
                * np.exp(-dist / 650)
                * rival
                * near
            )
        response = strength * signal * b["alive"][:, :, None]
        mates = (i // 5 == np.arange(10) // 5) & (i != np.arange(10))
        support = (response[:, None, :, :] * mates[None, :, :, None]).max(2)
        turn = support.max(-1, keepdims=True) * rival
        if mode == "blank":
            turn = turn * 0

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

    with np.load(OUT / "crocoiteeuclaserubypeak-local.npz") as old:
        for k in MODES[:2]:
            out[k][~b["mask"]] = 0
            np.testing.assert_array_equal(out[k], old[k])
    for v in out.values():
        v[~b["mask"]] = 0
        assert np.isfinite(v).all()
    for one, two in [("clean", "busy"), ("without", "on"), ("seen", "hidden"), ("flag", "clear")]:
        np.testing.assert_allclose(np.maximum(out[one], out[two]), out["peak"])
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
