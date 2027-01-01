"""Separate aim rotation from displacement at frozen opening alerts."""

import numpy as np
import pandas as pd
from competition16 import degrees
from worldrelayarrow16 import OUT, evaluate


def tracking(original, poses, line):
    base, selected, bank = original
    x = bank["forward"]
    now = poses[:, -1]
    a, b = np.divmod(np.arange(25), 5)
    b += 5

    def pair(v):
        return np.stack([v[:, a, b], v[:, b, a]], axis=2)

    angle = degrees(now)
    np.testing.assert_allclose(pair(np.exp(-angle / 16)), x[:, :25, 2:4], atol=1e-6)

    def add(*columns):
        extra = np.concatenate([pair(v) for v in columns], axis=2)
        return np.concatenate([x[:, :, :-2], np.pad(extra, ((0, 0), (0, 2), (0, 0))), x[:, :, -2:]], axis=2)

    def history(k, swap=False):
        old = poses[:, k]
        frozen = now.copy()
        slots = np.arange(10)
        donor = 5 * (slots // 5) + (slots + 1) % 5 if swap else slots
        frozen[:, :, 3:5] = old[:, donor, 3:5]
        prior = degrees(old)
        fixed = degrees(frozen)
        turn = ((fixed - angle) / 30).clip(-1, 1)
        motion = ((prior - fixed) / 30).clip(-1, 1)
        held = (fixed <= 5) & (angle <= 5)
        return turn, motion, held

    turn, move, hold = history(4)
    longturn, longmove, longhold = history(1)
    wrong, _, wronghold = history(4, True)
    return (
        base,
        selected,
        dict(
            forward=x,
            prior=add(line, line * np.exp(-degrees(poses[:, 1]) / 16)),
            turn=add(turn, hold),
            motion=add(move),
            both=add(move, turn, hold),
            peer=add(move, wrong, wronghold),
            long=add(longmove, longturn, longhold),
            all_history=add(move, turn, hold, longmove, longturn, longhold, line),
        ),
    )


def run():
    df = evaluate(tracking)
    old = pd.read_csv(OUT / "worldrelayarrow16_scores.csv")
    for key in ["shooter", "edge", "conditional_logloss", "expected"]:
        np.testing.assert_allclose(df[df.model == "forward"][key], old[old.model == "forward"][key], atol=1e-7)
    print(
        df[df.policy == "sixth"][
            ["split", "model", "conditional_logloss", "delta", "low", "high", "shooter", "edge"]
        ].to_string(index=False)
    )
    df.to_csv(OUT / "worldrelaytrack16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
