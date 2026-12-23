"""Estimated line loss and subsequent alignment to a historical position, for spectator study."""

import numpy as np
from crocoiteeuclasequilldata16 import events
from crocoiteeuclasereedturn16 import angles, rotate
from crocoiteeuclasevergenet16 import load, local, store


def follow(observer, target, yaw):
    eye = observer[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * observer[:, :, 11]
    body = target[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * target[:, :, 11]
    diff = body[:, None] - eye[:, :, None]
    az, el = np.deg2rad(yaw).transpose(2, 0, 1)
    forward = np.stack([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), -np.sin(el)], 2)
    dot = (diff * forward[:, :, None]).sum(3) / np.linalg.norm(diff, axis=3).clip(1)
    return np.exp(-np.rad2deg(np.arccos(dot.clip(-1, 1))) / 22)


def main():
    b, z, _, _ = load()
    s = b["s"]
    live = b["alive"]
    rot = rotate(live)
    row = np.arange(len(s))[:, None]
    i = np.arange(10)
    enemy = live[:, :, None] & live[:, None, :] & (i[:, None] // 5 != i // 5)
    ally = live[:, :, None] & live[:, None, :] & (i[:, None] // 5 == i // 5) & (i[:, None] != i)
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    with np.load(local("data")) as f:
        bank = dict(f)
    out = {}

    def pose(t):
        n = np.searchsorted(z["off"], t)
        assert z["hs"][n - 1] == z["off"][n] == t
        x = z["x"][s, n]
        vis = z["view"][s, n - 1] & enemy
        # Require a rough field of view for the historical visual cue.
        return x, vis, vis & (angles(x, x[:, :, 3:5]) > np.exp(-52 / 22))

    for h in (0, 16, 32):
        before, _, v0 = pose(h - 16)
        mid, _, v1 = pose(h - 8)
        end, clear, _ = pose(h)
        active = enemy & ~clear
        valid = (mid[:, :, 5] > 0) & (before[:, :, 5] > 0)
        active &= valid[:, :, None] & valid[:, None, :]
        scale = 1 - (bank[str(h) + "_remain"] / 2).clip(0, 1)
        previous = 1 - (bank[str(h - 16) + "_remain"] / 2).clip(0, 1)
        seen = v0 * previous[:, :, None]
        support = (ally.astype("f") @ seen).clip(0, 1) * (1 - seen)
        heading = end[:, :, 3:5]
        np.testing.assert_allclose(follow(end, end, heading), angles(end, heading), atol=1e-6)
        shot = count("shot", h - 32, h - 16) > 0
        step = count("step", h - 32, h - 16) > 0
        damage = count("give", h - 32, h - 16) > 0
        dist = np.linalg.norm(before[:, :, None, :3] - before[:, None, :, :3], axis=3)
        near = np.exp(-dist / 850) * active
        for mode in ("past", "current", "reverse", "wrong", "stale"):
            target = end if mode == "current" else before
            aim = follow(end, target, heading)
            old = follow(end, target, before[:, :, 3:5])
            gain = (old - aim if mode == "reverse" else aim - old).clip(0, 1)
            pieces = {}

            def pool(w, aim=aim, gain=gain, scale=scale):
                q = w * scale[:, :, None]
                return np.stack(
                    [w.max(2), w.max(1), (q * aim).max(2), (q * aim).max(1), (q * gain).max(2), (q * gain).max(1)], 2
                )

            pieces["near"] = pool(near)
            pieces["seen"] = pool(active * seen)
            pieces["ally"] = pool(active * support)
            for label, event in (("shot", shot), ("step", step), ("give", damage)):
                if mode == "wrong":
                    event = event[row, rot]
                if mode == "stale":
                    event = count(label, h - 64, h - 48) > 0
                pieces[label] = pool(near * event[:, None, :])
            key = str(h) + "_"
            out[key + mode] = np.dstack(list(pieces.values())).astype("f")
            if mode == "past":
                out[key + "logged"] = np.stack(
                    [
                        active,
                        active & (seen > 0),
                        active & (support > 0),
                        active & shot[:, None, :],
                        active & step[:, None, :],
                        active & damage[:, None, :],
                    ],
                    3,
                )
                out[key + "gain"] = gain
                out[key + "aim"] = aim
                out[key + "mid"] = v1
        print(h, active.sum())
    np.savez(store("memory"), **out)


if __name__ == "__main__":
    main()
