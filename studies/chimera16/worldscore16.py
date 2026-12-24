"""Round-balanced paired comparisons on pre-defuse development snapshots."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from worlddata16 import panel
from worldnet16 import fit


def main(split, steps, seeds):
    d, r, splits, arrays = panel()
    y, valid, win = arrays[-3:]
    losses = {}
    transitions = {}
    for mode in ["direct", "aux", "latent", "world", "swap", "silent"]:
        pred = np.mean([fit(arrays, r, splits[split], mode, seed, steps) for seed in seeds], 0)
        losses[mode] = (pred[:, :1] - win[:, None]) ** 2
        if mode not in ["direct", "latent"]:
            err = (pred[:, 1:].reshape(y.shape) - y) ** 2
            transitions[mode] = (err * valid).sum(2) / valid.sum(2).clip(1)
        print(mode, np.mean(losses[mode] / np.bincount(r)[r, None]) * len(r) / len(np.unique(r)), flush=True)
    rows = []
    compare(rows, d, r, r >= 0, 0, "grid", split, losses, [("world", k) for k in losses if k != "world"], ["win"])
    for h in range(2):
        for i, label in enumerate(["gun", "step", "death", "defuse_start", "hp_loss", "displacement"]):
            scores = {k: a[:, h, i, None] for k, a in transitions.items()}
            compare(
                rows,
                d,
                r,
                valid[:, h, :, i].any(1),
                32 * (h + 1),
                "grid",
                split,
                scores,
                [("world", k) for k in scores if k != "world"],
                [label],
            )
    result = pd.DataFrame(rows)
    result["steps"] = steps
    result["seeds"] = "-".join(map(str, seeds))
    print(result.head(5).to_string(index=False))
    result.to_csv(Path("outputs/chimera16") / f"world16_{split}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["maps", "teams", "strict"], default="maps")
    p.add_argument("--steps", type=int, default=220)
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 43])
    main(**vars(p.parse_args()))
