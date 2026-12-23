"""One camera decision per living player. Mirror yaw and fit
shared directional heads on both reflections. Inputs stop at +32."""

import numpy as np
from crocoiteeuclaseturn16 import RAW, ROOT, development, events, fit, g, rotate, sample, torch
from crocoitekyanitenet16 import FILE as NET

FILE = ROOT / "crocoiteeuclasechoice-local.npz"
NAMES = ["quarter", "half", "second", "first", "kill", "lost", "safe"]


def wrap(x):
    return (x + 180) % 360 - 180


def data(z):
    with np.load(NET) as a, np.load(RAW) as b:
        s = a["s"]
        np.testing.assert_array_equal(s, b["s"])
        q, u = np.where(a["live"])
        perm = rotate(a["live"])
        x = b["x"][q, :9, u]
        ix = a["q"] * 10 + a["u"]

        def group(y, j):
            return np.bincount(ix, weights=y[:, j], minlength=10 * len(s))[q * 10 + u] > 0

        kill = group(a["y"], 8)
        safe = group(a["y"], 9)
        ix = a["q"] * 10 + a["v"]
        lost = group(a["y"], 8)
        assert x.shape == (len(q), 9, 15)
        delta = wrap(x[:, :, 3] - x[:, :1, 3])
        live = x[:, :, 5] > 0
        step = np.arange(9)

        def cross(sign):
            return np.where(live & (sign * delta >= 20), step, 99).min(1)

        left, right = cross(1), cross(-1)

        def targets(f, r):
            return np.c_[f <= 2, f <= 4, f <= 8, f < r, kill, lost, safe]

        out = dict(
            q=q,
            s=s,
            u=u,
            y=np.stack([targets(left, right), targets(right, left)], 1).astype("f"),
            delta=delta,
            first=np.minimum(left, right),
        )
    count = events(z)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    i = s[q]
    now = z["x"][i, 8]
    cur = now[np.arange(len(q)), u]
    ids = np.arange(10)
    opponent = (ids // 5 != u[:, None] // 5) & (now[:, :, 5] > 0)
    mate = (ids // 5 == u[:, None] // 5) & (ids != u[:, None]) & (now[:, :, 5] > 0)

    def local(pos):
        gap = pos[:, :, :3] - pos[np.arange(len(q)), u, None, :3]
        theta = np.deg2rad(wrap(np.rad2deg(np.arctan2(gap[:, :, 1], gap[:, :, 0])) - cur[:, 3, None]))
        return np.linalg.norm(gap, axis=2), np.sin(theta), np.cos(theta)

    dist, side, ahead = local(now)
    ray = z["view"][i, 7, u]
    seen = ray & (ahead >= 0.707) & (cur[:, 14, None] <= 0)
    out["visible"] = seen.any(1)

    def make(mode):
        fixed = [cur[:, 5:8], cur[:, 8].clip(0, 30), cur[:, 9:12], cur[:, 14] > 0, cur[:, 4], u < 5, u == z["p"][i]]
        signed = []

        def bearing(strength, direction=side):
            fixed.append(strength.max(1))
            signed.append((strength * direction).sum(1))

        for j in (4, 6, 7):
            old = z["x"][i, j]
            past = old[np.arange(len(q)), u]
            yaw = wrap(cur[:, 3] - past[:, 3])
            if mode == "still":
                yaw *= 0
            fixed.append(abs(yaw))
            signed.append(yaw)
            # Displacement of self in the current camera basis.
            gap = cur[:, :2] - past[:, :2]
            ang = np.deg2rad(cur[:, 3])
            lateral = gap[:, 1] * np.cos(ang) - gap[:, 0] * np.sin(ang)
            signed.append(lateral if mode != "still" else lateral * 0)
            fixed.append(np.linalg.norm(gap, axis=1) if mode != "still" else lateral * 0)
        for mask in (opponent, mate):
            weight = mask * np.exp(-dist / 800)
            if mode == "solo" and mask is mate:
                weight *= 0
            bearing(weight)
            fixed.append((weight * ahead).sum(1))
        bearing(ray * opponent)
        bearing(seen * opponent)
        for t in (0, 16, 32):
            fixed.extend([count(key, t - 16, t, clock)[q, u] > 0 for key in ("take", "shot")])
            h = t - 16 if mode == "stale" else t
            for kind, radius in (("step", 500), ("shot", 1300)):
                event = count(kind, h - 16, h, clock) > 0
                if mode == "wrong":
                    event = event[np.arange(len(s))[:, None], perm]
                strength = opponent * event[q] * np.exp(-dist / radius)
                if mode == "mute" or (mode in ("shot", "step") and mode != kind):
                    strength *= 0
                if mode == "unsigned":
                    bearing(strength, side * 0)
                else:
                    bearing(strength)
        f = np.column_stack(fixed)
        h = np.column_stack(signed)
        return np.stack([np.c_[f, h], np.c_[f, -h]], 1).astype("f")

    return out, make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = data(z)
    s = np.repeat(a["s"][a["q"]], 2)
    y = a["y"]
    print(y.sum((0, 1)), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "mute", "step", "shot", "wrong", "stale", "unsigned", "solo", "still", "direct"):
            x = make(mode).reshape(len(s), -1)
            target = y.reshape(len(s), -1).copy()
            if mode == "direct":
                target[:, :4] = 0
            a[split + "_" + mode] = fit(x, target, tr[:, s], te[:, s], 691, True).sum(0).reshape(y.shape)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
