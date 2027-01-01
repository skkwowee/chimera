"""Do persistent projected lines and recent slowing improve opening alerts?"""

import numpy as np
import pandas as pd
from worldrelaycrossing16 import OUT, evaluate


def features(bank, pos, i, j):
    forward = bank["forward"]
    u = np.arange(len(i))
    assert pos.shape == (len(i), 3, 10, 3)

    def persistence(x):
        near, far = x[:, -4:-2], x[:, -2:]
        return np.minimum(near, far)

    stay = persistence(forward)
    now = forward[:, 4:6]
    print(
        "both probes, near only, far only",
        (stay > 0).any(1).sum(),
        *(((stay == 0) & (x > 0)).any(1).sum() for x in [forward[:, -4:-2], forward[:, -2:]]),
    )

    def motion(a, b):
        v = np.diff(pos[u, :, a, :2], axis=1)
        direction = pos[u, -1, b, :2] - pos[u, -1, a, :2]
        direction /= np.linalg.norm(direction, axis=1, keepdims=True).clip(min=1)
        lateral = np.abs(v[:, :, 0] * direction[:, None, 1] - v[:, :, 1] * direction[:, None, 0]) / 32
        return lateral[:, 0], lateral[:, 1]

    def change(a, b):
        old, new = motion(a, b)
        return np.c_[new, (old - new).clip(min=0), (new - old).clip(min=0)]

    def peer(a):
        return 5 * (a // 5) + (a + 1) % 5

    real = np.c_[change(i, j), change(j, i)]
    wrong = np.c_[change(peer(i), j), change(peer(j), i)]
    sustained = np.c_[forward, stay, stay * now]
    return dict(
        forward=forward,
        sustained=sustained,
        reverse=np.c_[forward, persistence(bank["reverse"]), persistence(bank["reverse"]) * now],
        motion=np.c_[sustained, real],
        peer=np.c_[sustained, wrong],
        interaction=np.c_[sustained, real, stay * real[:, [1, 4]]],
    )


def run():
    df = evaluate(features, "forward")
    old = pd.read_csv(OUT / "worldrelaycrossing16_scores.csv")
    for col in ["brier", "calls", "hits", "early", "expected"]:
        np.testing.assert_allclose(df[df.model == "forward"][col], old[old.model == "forward"][col], atol=1e-7)
    print(
        df[df.divisor != 21][
            ["split", "model", "divisor", "brier", "calls", "hits", "early", "half", "delta", "low", "high"]
        ].to_string(index=False)
    )
    df.to_csv(OUT / "worldrelaysustain16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
