"""Test whether recent movement accounts for the step signal. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldbroad16 import OUT, core, development
from worldemission16 import signals
from worldpretrade16 import main as run


def main():
    activity = []

    def extension(split, row, p, q, tick, after, designs, istrade, early, second, unique, total, cache, assess):
        if "signals" not in cache:
            d = development()[0]
            r = core()["r"]
            cache["signals"] = [signals(d, {"tick": tick - offset}, r) for offset in (17, 33)]
        (recent, available), (older, _) = cache["signals"]
        assert available[unique].all()
        aim = designs["one"][:, -14]
        before = designs["prior"][:, -14]
        fired = recent[row, p, 0]
        prev = cache["history"][0][:, 1:]
        fire = np.c_[cache["flash"], prev, prev * istrade[:, None], aim, before, fired, fired * aim, fired * before]
        peer = rotate(after)
        prior, one = designs["motion"]
        delta = (one[:, :, :2] - prior[:, :, :2]) / 60
        gap = one[row, q, :2] - one[row, p, :2]
        axis = gap / np.linalg.norm(gap, axis=1).clip(1)[:, None]

        def movement(actor):
            vel = delta[row, actor]
            speed = np.linalg.norm(vel, axis=1)
            approach = (vel * axis).sum(1)
            across = np.abs(vel[:, 0] * axis[:, 1] - vel[:, 1] * axis[:, 0])
            return np.c_[speed, speed * aim, approach, across, approach * aim, across * aim]

        def step(cue, actor):
            flag = cue[row, actor, 1]
            return np.c_[flag, flag * aim]

        own = step(recent, p)
        moved = movement(p)
        other = peer[row, p]
        speed = moved[:, 0] * 60 * 64 / 15
        first = np.isin(row, unique) & istrade
        assert len(np.unique(row[first] * 10 + p[first])) == first.sum()
        for low, high in [(0, 80), (80, 160), (160, np.inf)]:
            for flag in [0, 1]:
                use = first & (speed >= low) & (speed < high) & (own[:, 0] == flag)
                activity.append(
                    dict(
                        split=split,
                        speed_min=low,
                        step=flag,
                        candidates=use.sum(),
                        trades=(early & use).sum(),
                        later=(second & ~early & use).sum(),
                    )
                )
        z = np.c_[fire, moved]
        assess("fire", fire)
        assess("steps", np.c_[fire, own])
        assess("move", z)
        assess("speed", np.c_[fire, moved[:, :2]])
        assess("both", np.c_[z, own])
        assess("older", np.c_[z, step(older, p)])
        assess("peer", np.c_[z, step(recent, other)])
        assess("target", np.c_[z, step(recent, q)])
        assess("wrongmove", np.c_[fire, movement(other), own])
        return (
            [("both", key) for key in ["fire", "steps", "move", "older", "peer", "target", "wrongmove"]]
            + [("move", key) for key in ["steps", "speed", "fire"]]
            + [("steps", "fire")]
        )

    run(extension, "worldsteptrade16", motion=True)
    pd.DataFrame(activity).to_csv(OUT / "worldsteptrade16_activity.csv", index=False)


if __name__ == "__main__":
    main()
