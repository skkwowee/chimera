"""Break down exact pickup into recovery, then identity given recovery.
Recovered-only rows are retrospective diagnostic slices."""

import numpy as np
import pandas as pd
from crocoiteescortpick16 import FILE as BASE
from crocoiteescortpick16 import OUT, mass, score, units
from crocoiteescortrace16 import FILE, development, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f, np.load(BASE) as b:
        u, y = f["u"], f["y"]
        np.testing.assert_array_equal(u, b["u"])
        ids, r = np.unique(z["r"][u], return_inverse=True)
        one = np.eye(6)[y]
        many = b["many"]
        collected = y != 5
        board = units(dict(r=ids), r, dict(all=y >= 0, many=many, instant=b["age"] == 0, old=b["age"] > 64))
        conditional = units(dict(r=ids), r, dict(picked=collected, choice=collected & many))
        print(len(u), collected.sum(), (collected & many).sum(), flush=True)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pred = {k[len(key) :]: f[k] for k in f.files if k.startswith(key)}
            for k in ("nav", "move"):
                pred["prior" + k] = mass(b[key + k][:, 2], b["r"], b["w"], len(y))
            cost = {}
            who = {}
            for k, v in pred.items():
                loss = -np.log(v[np.arange(len(y)), y].clip(1e-10))
                cost[k] = np.c_[((v - one) ** 2).sum(1), loss, (v[:, 5] - one[:, 5]) ** 2, v.argmax(1) != y]
                c = v[:, :5] / v[:, :5].sum(1, keepdims=True).clip(1e-10)
                who[k] = np.c_[((c - one[:, :5]) ** 2).sum(1), c.argmax(1) != y]
            nearest = b["nearest"]
            who["nearest"] = np.c_[((np.eye(5)[nearest] - one[:, :5]) ** 2).sum(1), nearest != y]
            for ref in ("move", "priormove"):
                score(rows, d, board, split, "board", cost, ["six", "log", "none", "error"], ref)
                score(rows, d, conditional, split, "conditional", who, ["who", "error"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteescortparts.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
