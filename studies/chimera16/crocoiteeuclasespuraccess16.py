"""Route and kit substitution under hypothetical first loss and return kill."""

import numpy as np
from crocoiteeuclasespurfield16 import relay, rotate, store


def blocks(f, n, a):
    live = f["live"]
    i = np.arange(len(live))
    slot = np.arange(10)
    r = i[:, None]
    kit = a["kit"]
    remain = 41 - n["age"] / 64
    dist = a["route"][:, 1]

    def best(path, kits, seconds):
        ct = live[:, 5:]
        slack = seconds[:, None] - np.maximum(path[:, 5:] - 60, 0) / 230 - np.where(kits[:, 5:], 5, 10)
        margin = np.where(ct, slack, -20)
        arrival = np.exp(-path / 900) * live
        value = arrival[:, 5:]
        ordered = np.sort(margin, axis=1)
        fast = ordered[:, -1]
        return np.c_[
            fast.clip(-8, 10) / 10,
            fast < 0,
            ordered[:, -2].clip(-8, 10) / 10,
            value.max(1),
            value.sum(1),
            arrival[:, :5].max(1),
            arrival[:, :5].sum(1),
            (value * kits[:, 5:]).max(1),
        ]

    out = {
        name: best(path, items, time)
        for name, path, items, time in [
            ("route", dist, kit, remain),
            ("line", a["line"][:, 1], kit, remain),
            ("clock", dist, kit, remain - 1),
            ("wrong", dist, kit[r, rotate(live)], remain),
            ("lag", a["route"][:, 0], kit, remain),
        ]
    }

    # Matrix of role loss per individual slot. Hold team availability and position fixed.
    def cost(path, kits):
        reach = live * np.exp(-path / 900)
        ready = remain[:, None] - 1 - (path - 60).clip(0) / 230 - np.where(kits, 5, 10)
        slack = live * (ready.clip(-5, 10) + 5) / 15 * (slot >= 5)

        def difference(value):
            rv = value.reshape(-1, 2, 5)
            fallback = (rv[:, :, None, :] * ~np.eye(5, dtype=bool)).max(3)
            return (rv.max(2, keepdims=True) - fallback).reshape(-1, 10)

        nonlast = (live.reshape(-1, 2, 5).sum(2) > 1).repeat(5, 1)
        return (
            np.stack([difference(reach), difference(slack), kits * 1.0, reach, a["gear"], n["x"][:, -1, :, 0] / 100], 2)
            * nonlast[:, :, None]
        )

    out["cost"] = cost(dist, kit)
    out["straight"] = cost(a["line"][:, 1], kit)
    out["rotate"] = out["cost"][r, rotate(live)]
    return out


def main():
    with np.load(relay("grid")) as n, np.load(relay("roster")) as f, np.load(store("data")) as a:
        out = blocks(f, n, a)
        assert all(np.isfinite(v).all() for v in out.values())
        print("slack", out["route"][:, 1].sum(), "rotated", out["wrong"][:, 1].sum())
        np.savez(store("access"), **out)


if __name__ == "__main__":
    main()
