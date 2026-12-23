"""Directional response over the first 16 ticks following a kill.
Freeze the killer bearing at the event to isolate observer movement."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoitefeednet16 import ROOT, build, degrees, development, events, fit, g, sample, torch

FILE = ROOT / "crocoitefeedturn-motion-local.npz"


def features(z):
    a, make = build(z, 16)
    q, w = a["q"], a["w"]
    p = z["p"][q]
    zero = z["x"][:, 4]
    end = z["x"][:, 6]
    other = rotate(end[:, :, 5] > 0)[q, w]
    enemy = rotate(end[:, :, 5] > 0)[q, p]
    eligible = (other != w) & (enemy != p)
    a["controls"] = eligible
    key = z["r"][q].astype(np.int64) * 100
    count = events(z)

    def pulse(w, start, end):
        clock = (key + w) * 10**7 + z["t"][q]
        return np.stack([count(name, start, end, clock) > 0 for name in ("step", "shot", "give", "take")], 1)

    def trajectory(u, v, h):
        pre = z["x"][:, 4 + h]
        post = z["x"][:, 6 + h]
        origin = pre[q, u, :3]
        diff = pre[q, v, :3] - origin
        distance = np.linalg.norm(diff, axis=1).clip(1)
        delta = post[q, u, :3] - origin
        along = (diff * delta).sum(1) / distance
        speed = np.linalg.norm(delta, axis=1)
        facing = pre.copy()
        facing[:, :, 3:5] = post[:, :, 3:5]
        before = degrees(pre)[q, u, v]
        after = degrees(facing)[q, u, v]
        change = before - after
        turn = np.exp(-after / 12) - np.exp(-before / 12)
        sight = z["view"][q, 3 + h, u, v]
        later = z["view"][q, 5 + h, u, v]
        return np.c_[
            along,
            speed,
            np.sqrt((speed**2 - along**2).clip(0)),
            change,
            turn,
            sight & ~later,
            ~sight & later,
            along * (~sight),
            turn * (~sight),
        ]

    # At -16 use frame 1, at 0 frame 4 and at +16 frame 6.
    def prior():
        pre = z["x"][:, 1]
        origin = pre[q, w, :3]
        diff = pre[q, p, :3] - origin
        distance = np.linalg.norm(diff, axis=1).clip(1)
        delta = zero[q, w, :3] - origin
        along = (diff * delta).sum(1) / distance
        speed = np.linalg.norm(delta, axis=1)
        facing = pre.copy()
        facing[:, :, 3:5] = zero[:, :, 3:5]
        before = degrees(pre)[q, w, p]
        after = degrees(facing)[q, w, p]
        turn = np.exp(-after / 12) - np.exp(-before / 12)
        sight = z["view"][q, 0, w, p]
        later = z["view"][q, 3, w, p]
        return np.c_[
            along,
            speed,
            np.sqrt((speed**2 - along**2).clip(0)),
            before - after,
            turn,
            sight & ~later,
            ~sight & later,
            along * (~sight),
            turn * (~sight),
        ]

    full = trajectory(w, p, 0)
    pre = prior()
    ally = trajectory(other, p, 0)
    opposite = trajectory(w, enemy, 0)
    noise = pulse(p, -16, 0)
    fake = pulse(enemy, -16, 0)
    late = pulse(p, 0, 16)
    base = make("full")

    def design(mode):
        path = {"prior": pre, "ally": ally, "enemy": opposite}.get(mode, full)
        gate = {"late": late, "fake": fake}.get(mode, noise)
        interaction = (path[:, :5, None] * gate[:, None, :]).reshape(len(q), -1)
        return np.c_[
            base,
            path * (mode != "base"),
            gate * (mode not in ("base", "motion")),
            interaction * (mode not in ("base", "motion", "add")),
        ].astype("f")

    return a, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = features(z)
    q = a["q"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "base", "motion", "add", "ally", "enemy", "prior", "late", "fake"):
            if split != "strict" and mode in ("late", "fake", "enemy"):
                continue
            a[split + "_" + mode] = fit(design(mode), a["y"], tr[:, q], te[:, q], 742, True).sum(0)
        print(split, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
