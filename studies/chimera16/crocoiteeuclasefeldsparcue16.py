"""Directed engagement competition at the landmark. Reverse shooter-first
links into the victim-first convention only at output."""

import numpy as np
from crocoiteeuclaseberylgatejoint16 import MAP, OUT, inputs, rotate
from crocoitefeednet16 import degrees, events, sample

FILE = OUT / "crocoiteeuclasefeldsparcue-local.npz"
MODES = ("pad", "pair", "cover", "wrong", "react", "old", "move", "sight", "fire", "steps", "hurt")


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
    mates = 5 * (i // 5) + (i + np.arange(1, 5)) % 5
    ray = u[n, i, :3] - u[n, j, :3]
    ray = ray / np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1)
    spread = np.sqrt(np.clip((1 - (ray[:, :, None] * ray[:, mates]).sum(-1)) / 2, 0, 1))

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
        turn = motion if mode == "move" else gain
        react = np.maximum(turn, 0) * signal
        if mode in ("pair", "cover", "wrong", "pad"):
            react *= 0
        now = view * focus * clear * mask
        nextline = side * (~view) * clear * mask * np.minimum(1, focus + 0.8 * react)
        new = now * (~prior)
        incoming = reverse(now)
        free = np.exp(-2 * np.maximum(incoming.sum(2, keepdims=True) - incoming, 0))

        def help(v, angular=False):
            a = v[:, mates]
            return (a * spread if angular else a).max(2)

        h = help(now)
        fresh = help(new)
        late = help(nextline)
        safe = help((now + 0.5 * nextline) * free, True)
        reactive = help(react * (view | side) * clear * mask)
        if mode == "wrong":
            h, fresh, late, safe, reactive = [
                a[np.arange(len(a))[:, None], perm] for a in (h, fresh, late, safe, reactive)
            ]
        exposed = incoming * (1 - now)
        pair = [now, nextline, new, free * now]
        cover = [
            h,
            fresh,
            late,
            safe,
            h * exposed,
            fresh * incoming,
            late * incoming,
            safe * incoming,
            reactive,
            reactive * incoming,
        ]
        x = np.stack(pair + cover, -1)
        if mode == "pad":
            x[:] = 0
        if mode == "pair":
            x[..., 4:] = 0
        team = (x * mask[..., None]).sum(2)
        return (reverse(x) * mask[..., None]).astype("f"), team.astype("f")

    out = {}
    for mode in MODES:
        out[mode], out[mode + "_team"] = fields(mode)
        print(mode, out[mode].shape, flush=True)
    assert all(np.isfinite(x).all() for x in out.values())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
