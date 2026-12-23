"""First opposing gun casualty, measured repeatedly before any further roster change."""

import numpy as np
from crocoiteeuclaseopalinerace16 import order
from crocoiteeuclasepearldata16 import OUT, degrees, events, load, rotate

CLOCKS = (0, 8, 16, 24, 32)


def path(name):
    return OUT / ("crocoiteeuclasequill" + name + "-local.npz")


def main():
    b, z, _, _ = load()
    s = b["s"]
    live = b["alive"]
    n = np.arange(len(s))[:, None]
    i = np.arange(10)
    shooter = b["killer"]
    victim, gun, times, _, _ = order(b)
    tie = (times[:, 0] <= 128) & (times[:, 0] == times[:, 1])
    ok = ~tie
    y = (i == victim[:, 0, None]) & (times[:, 0, None] <= 128) & ok[:, None]
    assert not y[~live].any()
    out = dict(y=y, ok=ok, lag=times[:, 0], live=live, killer=shooter)
    same = i[:, None] // 5 == i // 5
    opposing = live[:, :, None] & live[:, None, :] & ~same
    allies = live[:, :, None] & live[:, None, :] & same & (i[:, None] != i)
    perm = rotate(live)
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    for h in CLOCKS:
        index = np.searchsorted(z["off"], h)
        assert z["off"][index] == z["hs"][index - 1] == h
        x = z["x"][s, index]
        active = x[:, :, 5] > 0
        valid = (active == live).all(1) & (z["remaining"][s] > h) & (z["plant"][s] > z["t"][s] + h) & (times[:, 0] > h)
        if not h:
            valid = np.ones(len(s), bool)
        prefix = str(h) + "_"
        view = z["view"][s, index - 1] & opposing
        angle = degrees(x)
        clear = x[:, :, 14] <= 0
        aim = np.exp(-angle / 22) * view * clear[:, :, None]
        incoming = aim.transpose(0, 2, 1)
        dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
        near = np.exp(-dist / 700) * opposing
        danger = incoming + 0.25 * near + 0.5 * aim
        rival = danger.argmax(2)

        def mx(v):
            return v.max(2)

        def selected(v, rival=rival):
            return np.take_along_axis(v, rival[:, :, None], axis=2)[:, :, 0]

        bulk = np.stack(
            [
                np.ones_like(live),
                np.broadcast_to(i < 5, live.shape),
                shooter[:, None] == i,
                x[:, :, 5] / 100,
                x[:, :, 6] / 100,
                x[:, :, 7] / 4500,
                x[:, :, 14] > 0,
                opposing.sum(2) / 5,
                allies.sum(2) / 4,
                mx(near),
                near.sum(2),
                mx(np.exp(-dist / 700) * allies),
                mx(aim),
                aim.sum(2),
                mx(incoming),
                incoming.sum(2),
                view.sum(1),
                view.sum(2),
                selected(aim),
                selected(incoming),
            ],
            2,
        )
        out[prefix + "base"] = bulk * live[:, :, None]
        out[prefix + "valid"] = valid
        print(h, valid.sum(), (valid & ok).sum(), y[valid].sum())
        past = z["x"][s, index - 1]
        speed = np.linalg.norm(x[:, :, :2] - past[:, :, :2], axis=2) * 64 / (h - z["off"][index - 1])
        speed = (speed / 300).clip(0, 1.5)
        out[prefix + "move"] = np.stack([speed, mx(incoming * speed[:, None]), mx(near * speed[:, None])], 2)

        def activity(change, end, count=count, perm=perm, near=near, incoming=incoming, aim=aim):
            parts = []
            for event in ("shot", "step", "give"):
                flag = count(event, end - 16, end) > 0
                if change:
                    flag = flag[n, perm]
                parts.extend([flag, mx(incoming * flag[:, None]), mx(near * flag[:, None]), mx(aim * flag[:, None])])
            return np.stack(parts, 2)

        for name, swap, end in (("cue", False, h), ("wrong", True, h), ("prior", False, h - 32)):
            out[prefix + name] = activity(swap, end)
        for name, j in (("help", rival), ("sham", perm[n, rival])):
            toward = incoming[n, j, :]
            back = aim[n, j, :]
            a = mx(toward * allies)
            c = mx(back * allies)
            out[prefix + name] = np.stack([a, c, a * mx(incoming), c * mx(incoming)], 2)
        out[prefix + "shot"] = count("shot", 0, h) > 0
        out[prefix + "step"] = count("step", 0, h) > 0
        out[prefix + "damage"] = (x[:, :, 5] < z["x"][s, 4, :, 5]) & live
    for name, v in out.items():
        assert np.isfinite(v).all(), name
    np.savez(path("data"), **out)


if __name__ == "__main__":
    main()
