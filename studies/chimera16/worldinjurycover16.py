"""Reciprocal exposure and attacker retargeting at +16. Development only."""

import numpy as np
from crocoiteonsetrays16 import cast
from worldinjuryturn16 import OUT, main, rotate


def cover(d, z, u, s, after, mid, now, rays, current, end, clear, arc, focus):
    i, j = z["i"][u], z["j"][u]

    def reverse(x, ray):
        yaw, pitch = np.deg2rad(x[u, i, 3:5]).T
        view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]

        def bearing(target):
            vector = x[u, target, :3] - x[u, i, :3]
            vector[:, 2] -= 19
            return vector / np.linalg.norm(vector, axis=1).clip(1)[:, None]

        mate, injured = bearing(s), bearing(j)
        active = x[u, i, 14] < 0.1
        back = ray[u, i, s, 0] & active
        locked = ray[u, i, j, 0] * active * focus(view, injured)
        return np.c_[back, back * focus(view, mate), arc(view, mate), locked, ray[u, i, s, 1]], arc(mate, injured)

    initial = cast(d, z, 0)
    middle = cast(d, z, 8)
    before, _ = reverse(after, initial)
    during, _ = reverse(mid, middle)
    final, angle = reverse(now, rays)
    base = np.c_[current, now[u, i, 8].clip(0, 30) / 30, now[u, i, 14].clip(0, 1), final[:, 3]]
    reverse_features = np.c_[before, final[:, [0, 1, 2, 4]]]
    bilateral = np.c_[base, reverse_features]
    ready = end * clear
    geo = rays[u, s, i, 0]
    opened = geo & ~initial[u, s, i, 0]
    history = np.c_[
        initial[u, s, i, 0],
        middle[u, s, i, 0],
        initial[u, s, i, 1],
        middle[u, s, i, 1],
        after[u, s, 14].clip(0, 1),
        mid[u, s, 14].clip(0, 1),
        opened,
        opened * ready,
        during[:, 0:2],
    ]
    spread = 1 - np.cos(angle)
    cross = np.c_[spread, ready * spread, ready * final[:, 3], ready * final[:, 1], ready * spread * final[:, 3]]
    key = 4 * u + 2 * geo.astype(int) + clear
    peer = rotate(key)
    np.testing.assert_array_equal(key[peer], key)
    print(
        "opened, sustained, swappable opened",
        opened.sum(),
        (geo & ~opened).sum(),
        (opened & ~opened[peer]).sum(),
        flush=True,
    )
    variants = dict(
        current=current,
        base=base,
        reverse=bilateral,
        history=np.c_[bilateral, history],
        peer=np.c_[bilateral, history[peer]],
        path=np.c_[bilateral, history, cross],
    )
    tests = [
        ("base", "current"),
        ("reverse", "base"),
        ("history", "reverse"),
        ("history", "peer"),
        ("path", "history"),
        ("path", "current"),
    ]
    target = np.zeros((len(z["r"]), 10))
    lag = np.zeros(len(target))
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for k in np.unique(u):
        r = z["r"][k]
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - z["t"][k]
        ok = (
            (dt > 16)
            & (dt <= 64)
            & (kind == 0)
            & (gun == 1)
            & (hp > 0)
            & (a == z["i"][k])
            & (b >= 0)
            & (b < 10)
            & (b // 5 == z["j"][k] // 5)
            & (b != z["j"][k])
        )
        if ok.any():
            lag[k] = dt[ok].min()
            target[k, b[ok & (dt == lag[k])]] = 1
    assert target.sum() == target[u, s].sum()
    y = target[u, s] / target.sum(1)[u].clip(1)
    return variants, tests, [("retarget", y, lag, target.sum(1) <= 1)]


if __name__ == "__main__":
    main(cover, "worldinjurycover16")
