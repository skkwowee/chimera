"""Closest future approach to a fixed heading in 125 ms steps."""

import numpy as np
from crocoiteeuclasexylemdata16 import G, V, rotate
from crocoiteeuclasezenithnet16 import OUT, load, prior


def store(key):
    return OUT / ("crocoiteeuclasearc" + key + "-local.npz")


def crossing(x, angles, step, relative=False):
    p = x[:, :, :3].copy()
    p[:, :, 2] += 64 - 18 * x[:, :, 11]
    h, e = np.deg2rad(angles).transpose(2, 0, 1)
    axis = np.stack([np.cos(h) * np.cos(e), np.sin(h) * np.cos(e), -np.sin(e)], 2)[:, :, None]
    offset = p[:, None] - p[:, :, None]
    vel = step[:, None] - (step[:, :, None] if relative else 0)
    rate = np.cross(vel, axis)
    speed2 = (rate**2).sum(3)

    def approach(z, scale):
        d = offset.copy()
        d[:, :, :, 2] -= z
        miss = np.cross(d, axis)
        t = (-(miss * rate).sum(3) / speed2.clip(1e-6)).clip(0, 4)
        distance = np.linalg.norm(miss + t[:, :, :, None] * rate, axis=3)
        front = ((d + vel * t[:, :, :, None]) * axis).sum(3) > 0
        a = front * np.exp(-distance / scale)
        return a, a * np.exp(-t), a * (1 - np.exp(-np.sqrt(speed2) / 12))

    return np.stack([*approach(0, 9), *approach(23 - 6 * x[:, None, :, 11], 14)], 3)


def main():
    b, z, _, _ = load()
    row = np.arange(len(b["s"]))[:, None]
    rot = rotate(b["alive"])
    out = {}
    with np.load(prior("data")) as f:
        for t in (16, 32):
            k = str(t) + "_"
            mid, x = [z["x"][b["s"], np.where(z["off"] == u)[0].item()] for u in (t - 8, t)]
            step = x[:, :, :3] - mid[:, :, :3]
            ang = x[:, :, 3:5]
            gate = f[k + "range"][:, :, 2] * f[k + "slots"][:, :, 24] * f["mask"]
            for name, h, v in (
                ("cross", ang, step),
                ("reverse", ang, -step),
                ("frozen", mid[:, :, 3:5], step),
                ("wrong", x[row, rot, 3:5], step),
                ("relative", ang, step),
            ):
                raw = crossing(x, h, v, name == "relative")
                valid = np.zeros(raw.shape[:3], "f")
                valid[:, G, V] = gate
                q = raw * valid[:, :, :, None]
                out[k + name] = np.concatenate([q[:, G, V], q[:, V, G]], 2).astype("f")
                if name == "cross":
                    threat = np.maximum(q[:, :, :, 1], q[:, :, :, 4])
                    back = threat.sum(1)[:, G] - threat[:, V, G]
                    focus = threat.sum(1)[:, V] - threat[:, G, V]
                    direct = threat[:, G, V]
                    out[k + "team"] = np.stack(
                        [back, focus, direct * back, direct * focus, back * focus, threat[:, V, G] * focus], 2
                    ).astype("f")
            print(t, gate.sum())
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(store("data"), **out)


if __name__ == "__main__":
    main()
