"""Directed engagement competition at the landmark. Reverse shooter-first
links into the victim-first convention only at output."""

import numpy as np
from crocoiteeuclaseberylgatejoint16 import MAP, OUT, inputs, rotate
from crocoitefeednet16 import degrees, events, sample

FILE = OUT / "crocoiteeuclaseonyxedgecue-local.npz"
MODES = (
    "pad",
    "direct",
    "edge",
    "wrong",
    "flat",
    "react",
    "move",
    "old",
    "reverse",
    "mute",
    "sight",
    "steps",
    "fire",
    "hurt",
)


def main():
    b = inputs()
    z = sample()
    s = b["s"]
    u = z["x"][s, 4]
    prev = z["x"][s, 1]
    np.testing.assert_array_equal(z["off"][[1, 4]], [-16, 0])
    hold = u.copy()
    hold[:, :, 3:5] = prev[:, :, 3:5]
    n = np.arange(len(u))[:, None, None]
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    mask = b["mask"]
    assert np.array_equal(mask, b["alive"][:, :, None] & b["alive"][n, j])
    with np.load(MAP) as f:
        side = f["side"].any(-1)
    view = z["view"][s, 3][n, i, j]
    smoke = z["veil"][s, 3][n, i, j]
    clear = u[:, :, 14, None] <= 0

    def aim(x):
        return np.exp(-degrees(x)[n, i, j] / 25)

    focus = aim(u)
    gain = focus - aim(hold)
    motion = aim(hold) - aim(prev)
    dist = np.linalg.norm(prev[n, i, :3] - prev[n, j, :3], axis=-1)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    prior = z["view"][s, 0][n, i, j] & (prev[:, :, 14, None] <= 0) & (degrees(prev)[n, i, j] <= 55)
    perm = rotate(b["alive"])

    def reverse(v):
        return v[n, j, i % 5]

    np.testing.assert_array_equal(reverse(reverse(focus)), focus)

    def fields(mode):
        end = -40 if mode == "old" else -16

        def pulse(name, scale):
            return (count(name, end - 24, end, clock)[n, j] > 0) * np.exp(-dist / scale)

        step = pulse("step", 650)
        shot = pulse("shot", 1600)
        hurt = pulse("give", 1600)
        signal = {"steps": step, "fire": shot, "hurt": hurt, "sight": prior, "mute": np.maximum(prior, hurt)}.get(
            mode, np.maximum.reduce([prior.astype(float), step, shot, hurt])
        )
        turn = {"move": motion, "reverse": -gain}.get(mode, gain).clip(min=0)
        response = turn * signal * mask * clear
        if mode in ("edge", "direct", "pad", "wrong", "flat"):
            response *= 0
        visibility = np.where(view, 1, np.where(side, 0.5, 0))
        readiness = np.minimum(1, focus * visibility + 0.6 * response) * mask * clear
        p = readiness if mode == "flat" else readiness / np.maximum(1, readiness.sum(2, keepdims=True))
        mates = 5 * (i // 5) + (i + np.arange(1, 5)) % 5
        redundant = 1 - (1 - p[:, mates]).prod(2)
        exclusive = (p * (1 - redundant)).sum(2)
        danger = reverse(1 - (1 - p) * (1 - redundant))[:, :, 0]
        np.testing.assert_allclose(
            reverse(1 - (1 - p) * (1 - redundant)), np.broadcast_to(danger[:, :, None], p.shape), atol=1e-6
        )
        value = exclusive if mode != "wrong" else exclusive[np.arange(len(p))[:, None], perm]
        lost = danger * value
        victim = value[n, j]
        retaliation = reverse(redundant)
        vulnerable = 1 - retaliation
        direct = [p, reverse(p), p - reverse(p), focus * mask * clear * smoke]
        graph = [
            redundant,
            retaliation,
            p * vulnerable,
            p * victim,
            p * vulnerable * victim,
            p * value[:, :, None],
            lost[n, j],
            np.broadcast_to(lost[:, :, None], p.shape),
        ]
        x = np.stack(direct + graph, -1)
        if mode == "pad":
            x[:] = 0
        if mode == "direct":
            x[..., 4:] = 0
        team = np.stack([danger, value, lost, p.sum(2), (p * vulnerable).sum(2), response.sum(2)], -1)
        team *= b["alive"][:, :, None]
        return (reverse(x) * mask[..., None]).astype("f"), team.astype("f")

    out = {}
    for mode in MODES:
        out[mode], out[mode + "_team"] = fields(mode)
        print(mode, out[mode].shape, flush=True)
    assert all(np.isfinite(x).all() for x in out.values())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
