"""Compare adjusted competition probabilities and round odds."""

import numpy as np
import pandas as pd
from crocoiteeuclasepearlscore16 import OUT, SPLITS, TAIL, events, load, losses, path, score, shift, table, truth, units


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    label, _, valid = truth(b)
    obs = np.eye(11)[label]
    target = events(np.repeat(obs[:, None], 4, axis=1))[:, 0]
    plan = units(dict(r=ids), r, dict(all=valid))
    rows = []
    with np.load(path("blend")) as f, np.load(TAIL) as tail:
        for split in SPLITS:
            k = split + "_"
            v = table(b, split, label, valid)
            base = (v * f[k + "reference"]).sum(1)
            costs = {}
            for j in f:
                if not j.startswith(k):
                    continue
                p = f[j]
                ev = events(np.repeat(p[:, None], 4, axis=1))[:, 0]
                win = shift(tail[k + "finish"], (v * p).sum(1), base, 1)
                costs[j[len(k) :]] = np.c_[
                    ((p - obs) ** 2).sum(1),
                    -np.log((p * obs).sum(1).clip(1e-12)),
                    (ev[:, 1:] - target[:, 1:]) ** 2,
                    losses(b["win"], win),
                ]
            for ref in ("reference", "project_mix"):
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "blend",
                    costs,
                    ["joint", "log", "second", "trade", "streak", "both", "win", "win_log"],
                    ref,
                )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepearlcompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
