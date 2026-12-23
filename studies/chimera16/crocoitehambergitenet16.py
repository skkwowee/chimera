"""What does the opening duel location explain about camera direction?
Hold the seed, widths, folds and actor history fixed for every test."""

import numpy as np
from crocoiteazuriteduel16 import degrees, rotate
from crocoiteeuclaseshot16 import ROOT, audio, data, development, fit, g, sample, torch

FILE = ROOT / "crocoitehambergitenet-local.npz"


def positions(z, a):
    s = a["s"]
    q, u = a["q"], a["u"]
    i = s[q]
    k = z["p"][i]
    w = z["w"][i]
    same = k // 5 == u // 5
    now = z["x"][i, 8, u]
    death = z["x"][i, 3, w]
    assert (death[:, 5] > 0).all()
    history = []
    team = []
    for j in range(1, 9):
        x = z["x"][s, j]
        aim = (degrees(x) <= 45) & z["view"][s, j - 1] & (x[:, :, 14, None] <= 0) & (x[:, :, 5, None] > 0)
        view = aim[q, :, k]
        history.append(view[np.arange(len(q)), u])
        group = np.arange(10) // 5 == u[:, None] // 5
        team.append((view & group).any(1))

    def last(frames):
        ticks = np.where(np.column_stack(frames), np.arange(1, 9), 0).max(1)
        return z["x"][i, ticks, k], ticks > 0

    selfpos, own = last(history)
    teampos, told = last(team)
    victim = ~same
    wrong = rotate(z["x"][s, 8, :, 5] > 0)[q, k]
    a.update(same=same, own=own, told=told, killer=k, dead=w)

    def encode(pos, valid):
        vec = pos[:, :3] - now[:, :3]
        angle = np.arctan2(vec[:, 1], vec[:, 0]) - np.deg2rad(now[:, 3])
        side = np.sin(angle) * valid
        weight = np.exp(-np.linalg.norm(vec, axis=1) / 1300) * valid
        fixed = np.c_[valid, weight, np.cos(angle) * valid]
        signed = np.c_[side, side * weight, side * same, side * weight * same]
        return np.stack([np.c_[fixed, signed], np.c_[fixed, -signed]], 1).astype("f")

    loc = z["x"][i, 8, k]
    ally = same & (u != k)
    bearing = encode(loc, u != k)
    dead = encode(death, u >= 0)
    alternatives = dict(
        killer=bearing,
        ally=encode(loc, ally),
        enemy=encode(loc, victim),
        death=encode(z["x"][i, 3, k], u != k),
        swap=encode(z["x"][i, 8, wrong], u != k),
        own=encode(np.where(same[:, None], loc, selfpos), ally | own),
        team=encode(np.where(same[:, None], loc, teampos), ally | told),
    )

    def design(mode):
        first = alternatives.get(mode, bearing * 0)
        second = dead if mode in ("dead", "both", "deadshot", "bothshot", "teamdead") else dead * 0
        if mode in ("both", "bothshot", "killshot"):
            first = bearing
        if mode == "teamdead":
            first = alternatives["team"]
        return np.concatenate([first, second], 2)

    return design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = data(z)
    src = audio(z, a)
    geo = positions(z, a)
    base = make("mute")
    shot = src(base, "shot")
    i = a["s"][a["q"]]
    s = np.repeat(i, 2)
    y = a["y"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in (
            "base",
            "shot",
            "killer",
            "dead",
            "both",
            "deadshot",
            "killshot",
            "bothshot",
            "swap",
            "death",
            "own",
            "team",
            "teamdead",
            "ally",
            "enemy",
        ):
            x = (
                np.concatenate([shot if mode.endswith("shot") else base, geo(mode)], axis=2)
                .reshape(len(s), -1)
                .astype("f")
            )
            a[split + "_" + mode] = fit(x, y.reshape(len(s), -1), tr[:, s], te[:, s], 719, True).sum(0).reshape(y.shape)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
