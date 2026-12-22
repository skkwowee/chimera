"""Schefferite. Sound reaction and layered view scores.

Compare 64-tick probabilities and roster-price integration. All
sound comparisons exclude missing sound demos. Step subset requires
one distance-qualified step in either direction to any living
opponent from any living ally, including the shooter. First is one
reading per round. Series resampling conditions on predictions.
Development only. Each comparison uses aligned queries and folds.
"""

import numpy as np
import pandas as pd
from johannsenitenet16 import development, e, g, m
from johannsenitescore16 import losses, price
from schefferitelayer16 import FILE as LAYER
from schefferitescore16 import FILE, scopes
from schefferitesound16 import FILE as SOUND


def main():
    with np.load(FILE) as f:
        z = dict(f)
    d = development()[0]
    r = z["r"]
    meta = d.iloc[r].reset_index(drop=True)
    rows = []
    keys = ["give", "take", "kill", "death", "target", "source", "victim", "killer", "joint_win", "linked"]
    rich = dict(z, core=np.c_[z["core"], z["margin"]])
    splits = {split: price(rich, cv)[1] for split, cv in g.clocks(d, dict(r=np.array([], int)), r)}
    for panel, file in (("sound", SOUND), ("sight", LAYER)):
        with np.load(file) as f:
            q = dict(f)
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], q[k])
        if panel == "sight":
            seq = [
                ("wall", "raw"),
                ("screen", "hard"),
                ("hard", "separate"),
                ("raw", "veil"),
                ("veil", "separate"),
                ("raw", "separate"),
                ("raw", "layer"),
                ("separate", "layer"),
                ("track", "layer"),
            ]
            groups = scopes(z)
        else:
            seq = [
                ("quiet", "both"),
                ("quiet", "history"),
                ("history", "both"),
                ("gun", "both"),
                ("step", "both"),
                ("old", "both"),
                ("wrong", "both"),
            ]
            available = q["available"].astype(bool)
            groups = dict(
                all=np.flatnonzero(available),
                first=e.first_crossing(z, available.astype(float), 0.5),
                step=np.flatnonzero(available & q["step"].any(1)),
            )
        for split, law in splits.items():
            arms = {k.split("_")[1]: v for k, v in q.items() if k.startswith(split + "_")}
            if panel == "sight":
                arms.update({k: z[split + "_" + k] for k in ("screen", "track", "wall") if split + "_" + k in z})
                for a, b in (("wall", "raw"), ("screen", "hard")):
                    if a in arms and b in arms:
                        np.testing.assert_array_equal(arms[a], arms[b])
            loss = {k: losses(z, v, law) for k, v in arms.items()}
            for scope, i in groups.items():
                if scope == "new":
                    continue
                for a, b in seq:
                    if a not in loss or b not in loss or b in ("raw", "hard"):
                        continue
                    if scope != "all" and split != "strict" and a not in ("raw", "quiet"):
                        continue
                    g.summarize(rows, meta.iloc[i], panel, split, scope, a + "_vs_" + b, keys, loss[a][i], loss[b][i])
            print(panel, split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "schefferiteprobe.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
