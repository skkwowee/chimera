"""Compare damage race and subsequent outcomes on identical qualifying reads."""

import numpy as np
import pandas as pd
from crocoiteeuclasejoltwin16 import score, units
from crocoiteeuclaseknellanswer16 import OUT, SPLITS, data, store

TARGET = ["victim", "shooter", "chain", "win"]


def main():
    b, d, v = data()
    ids, r = np.unique(v["r"], return_inverse=True)
    groups = units(dict(r=ids), r, dict(all=r >= 0))
    _one = units(dict(r=ids), r, dict(later=v["delay"] == 192))
    times = units(dict(r=ids), r, dict(fresh=v["lag"] <= 8, old=v["lag"] > 32))
    rows = []
    y = v["targets"]
    with np.load(store("pulse")) as f:
        for split in SPLITS:
            vals = {}
            for key in f:
                if not key.startswith(split + "_"):
                    continue
                p = f[key]
                diff = (p[:, :7] - v["roles"]) ** 2
                vals[key[len(split) + 1 :]] = np.c_[
                    diff.sum(1), diff[:, 1:4], ((p[:, 7:11] - v["tempo"]) ** 2).sum(1), (p[:, 11:] - y) ** 2
                ]
            labels = ["race", "repeat", "self", "ally", "time", *TARGET]
            for ref in ("age250", "watch250"):
                score(rows, d, groups, split, "aim", vals, labels, ref)
            score(
                rows,
                d,
                times,
                split,
                "age",
                {k: vals[k] for k in ("age250", "watch250", "range250", "duel250", "pulse250")},
                labels,
                "age250",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseknellaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
