"""Competing exchange outcomes and motion-controlled source ablations."""

import numpy as np
from crocoitephenakiteroll16 import RAW, ROOT, data, development, fit, g, sample, torch

FILE = ROOT / "crocoitespodumenenet-local.npz"
NAMES = ["safe", "traded", "lost", "scrap", "quiet", "dead", "kill", "engage", "damage", "turn", "new", "loss"]


def outcomes(y):
    loss, dead, damage, kill, safe, traded = y[:, :6].T
    lost = dead * (1 - kill)
    fight = (loss > 0) | (damage > 0) | (kill > 0)
    scrap = fight * (1 - kill) * (1 - dead)
    labels = np.c_[safe, traded, lost, scrap, ~fight, dead, kill, fight, damage, y[:, 11], y[:, 9], loss]
    assert np.all(labels[:, :5].sum(1) == 1)
    return labels.astype("f")


def history(z, a):
    q, j, u, s = a["q"], a["j"], a["u"], a["s"]
    with np.load(RAW) as b:
        np.testing.assert_array_equal(s, b["s"])
        np.testing.assert_array_equal(z["off"][4:8], np.arange(0, 32, 8))
        x = np.concatenate([z["x"][s, 4:8], b["x"]], axis=1)
    path = x[q[:, None], 4 * j[:, None] + np.arange(5), u[:, None]]
    now = x[q, 4 * j + 4]
    delta = np.diff(path[:, :, :5], axis=1)
    delta[:, :, 3:] = (delta[:, :, 3:] + 180) % 360 - 180
    yaw = np.radians(path[:, -1:, 3])
    dx, dy, dz, spin, pitch = delta.transpose(2, 0, 1)
    along = dx * np.cos(yaw) + dy * np.sin(yaw)
    cross = dy * np.cos(yaw) - dx * np.sin(yaw)
    speed = np.hypot(dx, dy)
    move = np.c_[along, cross, dz, speed, spin, np.abs(spin), pitch]
    gap = np.linalg.norm(now[:, :, :3] - path[:, -1:, :3], axis=2)
    enemy = u[:, None] // 5 != np.arange(10) // 5
    mate = ~enemy & (u[:, None] != np.arange(10))
    live = now[:, :, 5] > 0
    team = []
    for side in (mate & live, enemy & live):
        for h in (1, 4):
            prior = x[q, 4 * j + 4 - h]
            v = np.linalg.norm(now[:, :, :3] - prior[:, :, :3], axis=2)
            team.extend([(side * v).sum(1), (side * v * np.exp(-gap / 500)).max(1)])
    return np.c_[move, np.column_stack(team)].astype("f")


def build(z):
    a, make = data(z)
    a["y"] = outcomes(a["y"])
    motion = history(z, a)
    base = make("full")

    def design(mode):
        core = make(mode) if mode in ("stale", "wrong", "solo", "mute") else base.copy()
        for b in (-18, -9):
            for h in {
                "ally": [5],
                "enemy": [4],
                "others": [4, 5],
                "own": [3],
                "steps": [3, 4, 5],
                "shots": [0, 1, 2],
                "outside": [1, 2, 4, 5],
            }.get(mode, []):
                core[:, b + h] = 0
        return np.c_[core, motion if mode != "static" else motion * 0]

    return a, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    i = a["s"][a["q"]]
    print(a["y"].sum(0), flush=True)
    inputs = {
        k: make(k)
        for k in (
            "full",
            "static",
            "enemy",
            "ally",
            "others",
            "own",
            "steps",
            "shots",
            "outside",
            "wrong",
            "stale",
            "solo",
            "mute",
        )
    }
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*inputs.items(), ("direct", inputs["full"]), ("branches", inputs["full"])]:
            y = a["y"].copy()
            if mode == "direct":
                y[:, :5] = 0
            if mode == "branches":
                y[:, 5:] = 0
            a[split + "_" + mode] = fit(x, y, tr[:, i], te[:, i], 907, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
