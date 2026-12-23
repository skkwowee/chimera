"""At +32 predict first pair damage in disjoint timing bins. Compare
relative facing and weapon readiness with other available opponents."""

import numpy as np
from crocoiteonairpair16 import degrees, events
from crocoitepreaimphys16 import ROOT, at, development, fit, g, prepare, sample, torch

FILE = ROOT / "crocoitepreaimcombat-clock-local.npz"


def build(z):
    a, make = prepare(z)
    s, w, p, v, give, take = [a[k] for k in ("s", "w", "p", "v", "give", "take")]
    x = at(z, 32)[s]
    live = x[:, :, 5] > 0
    idx = np.arange(len(s))
    count = events(z)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    view = z["view"][s, 7]
    enemy = np.arange(10) // 5 != np.arange(10)[:, None] // 5
    theta = degrees(x)
    aim = np.exp(-theta / 10) * view * (x[:, :, 14, None] <= 0)
    wrong = []

    def weapon(k):
        return np.c_[
            x[idx, k, 8] == 0, x[idx, k, 9:11], x[idx, k, 14].clip(0, 3), x[idx, k, 7] < 1800, x[idx, k, 7] > 5000
        ]

    def evidence(k, log):
        return np.column_stack([count(name, h - 8, h, clock[idx, k]) for name in log for h in (0, 8, 16, 24, 32)])

    def side(k, l):
        other = live & enemy[k] & (np.arange(10) != l[:, None])
        team = live & ~enemy[k] & (np.arange(10) != k[:, None])
        gap = np.linalg.norm(x[:, :, :3] - x[idx, k, None, :3], axis=2)
        peer = np.where(team, gap, np.inf).argmin(1)
        wrong.append(np.where(team.any(1), peer, k))
        attack = aim[idx, k] * other
        danger = aim[idx, :, k] * other
        return np.c_[
            team.sum(1),
            other.sum(1),
            attack.max(1),
            danger.max(1),
            attack.sum(1),
            danger.sum(1),
            (other * view[idx, k]).sum(1),
            (other * view[idx, :, k]).sum(1),
            (other * np.exp(-gap / 400)).sum(1),
            (team * np.exp(-gap / 400)).sum(1),
            (team * aim[idx, :, l]).max(1),
            (team * aim.max(1)).sum(1),
        ]

    pressure = np.c_[side(w, p), side(p, w)]
    arms = np.c_[weapon(w), weapon(p)]
    fake = np.c_[weapon(wrong[0]), weapon(wrong[1])]
    audio = np.c_[evidence(w, ["shot", "step"]), evidence(p, ["shot", "step"])]
    lag = audio.reshape(len(s), -1, 5)[:, :, ::-1].reshape(len(s), -1)
    damage = np.c_[evidence(w, ["take", "give"]), evidence(p, ["take", "give"])]
    core = make("full")
    # Class 0 includes no damage and ties. Keep exact order for distinct hits.
    bins = np.searchsorted([48, 64, 96], np.minimum(give, take))
    cell = np.where(give == take, 0, 1 + bins + 4 * (give > take))
    a.update(cell=cell, labels=np.c_[a["y"][:, :4], np.eye(9)[cell], a["y"][:, 11:18]].astype("f"))

    def design(mode):
        return np.c_[
            core,
            pressure * (mode not in ("base", "alone")),
            (fake if mode == "wrong" else arms) * (mode not in ("base", "noarms")),
            (lag if mode == "time" else audio) * (mode not in ("base", "mute")),
            damage * (mode not in ("base", "nodamage")),
        ].astype("f")

    return a, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = build(z)
    s = a["s"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "base", "alone", "noarms", "wrong", "time", "mute", "nodamage", "direct"):
            if split != "strict" and mode not in ("full", "base", "alone", "noarms"):
                continue
            x = design(mode)
            y = a["labels"] if mode != "direct" else a["labels"][:, :1]
            pred = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (338, 339)], 0)
            a[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:3], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
