"""Swap viewing direction at fixed positions and rays. Build two-phase response features."""

import numpy as np
from crocoiteeuclasequilldata16 import degrees, events
from crocoiteeuclasereednet16 import CLOCKS, file, load, path, rotate


def angles(x, direction):
    a = x.copy()
    a[:, :, 3:5] = direction
    return np.exp(-degrees(a) / 22)


def overlay(x, aim, live, raw):
    near = np.exp(-np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3) / 700)
    i = np.arange(10)
    near *= live[:, :, None] & live[:, None, :] & ((i[:, None] // 5) != (i // 5))
    back = aim.transpose(0, 2, 1)
    rival = (back + 0.25 * near + 0.5 * aim).argmax(2)

    def take(m):
        return np.take_along_axis(m, rival[:, :, None], axis=2)[:, :, 0]

    v = raw.copy()
    v[:, :, [12, 13, 14, 15, 18, 19]] = np.stack(
        [aim.max(2), aim.sum(2), back.max(2), back.sum(2), take(aim), take(back)], axis=2
    )
    return v * live[:, :, None]


def main():
    b, z, _, _ = load()
    s = b["s"]
    live = b["alive"]
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    rot = rotate(live)
    row = np.arange(len(s))[:, None]
    i = np.arange(10)
    enemy = live[:, :, None] & live[:, None, :] & (i[:, None] // 5 != i // 5)
    ally = live[:, :, None] & live[:, None, :] & (i[:, None] // 5 == i // 5) & (i[:, None] != i)
    out = {}
    with np.load(path("data")) as f:
        a = dict(f)
    for h in CLOCKS:
        j = str(h) + "_"
        end = np.searchsorted(z["off"], h)
        mid = np.searchsorted(z["off"], h // 2)
        start = z["x"][s, 4]
        before = z["x"][s, mid]
        x = z["x"][s, end]
        raw = a[j + "base"]
        use = a[j + "valid"] & a["ok"]
        view = z["view"][s, end - 1] & enemy
        clear = x[:, :, 14, None] <= 0
        direction = x[:, :, 3:5]
        old = start[:, :, 3:5]
        earlier = before[:, :, 3:5]
        delta = direction - old
        now = angles(x, direction)
        for tag, orient in dict(
            now=direction, locked=old, mid=earlier, swap=old + delta[row, rot], reverse=old - delta
        ).items():
            feat = overlay(x, angles(x, orient) * view * clear, live, raw)
            if tag == "now":
                np.testing.assert_allclose(feat[use], raw[use], atol=2e-6)
            out[j + tag] = feat
        for tag, gate in dict(flash=view, smoke=(view | z["veil"][s, end - 1]) & clear & enemy).items():
            v = overlay(x, now * gate, live, raw)
            if tag == "flash":
                v[:, :, 6] = 0
            else:
                bare = (view | z["veil"][s, end - 1]) & enemy
                v[:, :, 16] = bare.sum(1)
                v[:, :, 17] = bare.sum(2)
            out[j + tag] = v
        ray = z["view"][s, mid - 1] & enemy
        observed = ray & (before[:, :, 14, None] <= 0)
        distance = np.linalg.norm(before[:, :, None, :3] - before[:, None, :, :3], axis=3)
        near = np.exp(-distance / 700) * enemy
        gain = (now - angles(x, earlier)).clip(0, 1) * enemy * clear
        previous = angles(before, earlier) * observed

        def build(mode, gain=gain, observed=observed, near=near, view=view, previous=previous, h=h):
            parts = []

            def add(g):
                parts.extend([g.max(2), g.max(1)])

            add(gain * view)
            add(gain * observed)
            add(gain * near)
            add(gain * previous.transpose(0, 2, 1))
            for name in ("step", "shot", "give"):
                t = h // 2 if mode != "prior" else -16
                flag = count(name, t - 16, t) > 0
                if mode == "wrong":
                    flag = flag[row, rot]
                source = near * flag[:, None, :]
                add(source)
                add(source * gain)
                add(source * gain * (~observed))
            cover = gain * view
            target = previous.transpose(0, 2, 1)
            rival = target.argmax(2)
            help = cover.transpose(0, 2, 1)[row, rival]
            parts.append((help * ally).max(2) * target.max(2))
            return np.stack(parts, axis=2)

        for mode in ("cue", "wrong", "prior"):
            out[j + mode] = build(mode)
        out[j + "seen"] = observed
        out[j + "gain"] = gain
        print(h, use.sum())
    np.savez(file("turn"), **out)


if __name__ == "__main__":
    main()
