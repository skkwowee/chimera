"""Which part of the formation helped? Strict development refits.

Compare team vs the same paired features with no formation block,
only the player and opponent kinematics, or only allied formation
features. Product of forward position and closing speed enters only
team. Compare actual ally movement and facing to a one-second lag,
keeping the I and J kinematics and all support features current.
All variants are run after inspection of Shoal results.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import pandas as pd
import torch
from history16 import OUT, development
from shoalnet16 import data, path, train
from shoalscore16 import checks, event, label
from triggergrid16 import EDGES

KEYS = ("noform", "duel", "fan", "lagteam", "lagduel")
ALLY = [0, 1, 2, 3, 8, 9]
PAIR = [4, 5, 6]


def design(b, key):
    v = b["form"].copy()
    if key in ("lagteam", "lagduel"):
        ix = ALLY if key == "lagteam" else PAIR
        v[:, :, ix] = b["lag"][:, :, ix]
        v[:, :, 7] = v[:, :, 5] * v[:, :, 1]
    else:
        cols = {"noform": [], "duel": PAIR, "fan": ALLY}[key]
        v[:, :, ~np.isin(np.arange(10), cols)] = 0
    return dict(b, form=v)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    z, b = data()
    for k in KEYS:
        train(z, design(b, k), k, "strict")
    mask = z["strict_test"].any(0)
    assert mask.all()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    rows = []
    for j, tag in enumerate(("p260", "hit260")):
        y = label(
            z["pos"][:, j],
            np.searchsorted(EDGES if j == 0 else [64], z["delay"][:, j], side="right"),
            4 if j == 0 else 2,
        )
        bank = {}
        for k in ("team", "path", "blank", *KEYS):
            with np.load(path("strict", k)) as f:
                np.testing.assert_array_equal(f["r"], z["r"])
                bank[k] = event(f[tag].astype(float), y)
        tests = [(k, "team") for k in KEYS] + [("noform", k) for k in ("fan", "duel")] + [("path", "noform")]
        checks(rows, "strict", frame, ("kill", "damage")[j], bank, tests, mask)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "shoalpart.csv", index=False, float_format="%.10f")
    print(t.query("task=='ordered'").iloc[:, :14].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
