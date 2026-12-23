"""Paired round scoring after controlling for team and duel aim."""

import numpy as np
import pandas as pd
from crocoitecoststate16 import FILE, development, g, sample
from crocoitecosttrade16 import OUT, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, first, win, live = [f[k] for k in ("s", "first", "win", "live")]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(dict(r=ids), r, dict(all=s >= 0, first=first, intact=first & live.all(1)))
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for tag in ("base", "extra"):
                key = split + "_" + tag + "_"
                pred = {k.removeprefix(key): f[k] for k in f.files if k.startswith(key)}
                pred["prior"] = f[split + "_base_count"]
                loss = {k: ((v - win) ** 2)[:, None] for k, v in pred.items()}
                score(rows, d, plan, split, tag, loss, ["win"], "count")
                for name in ("aim", "both"):
                    score(
                        rows,
                        d,
                        plan,
                        split,
                        tag + "_swap",
                        {k: v for k, v in loss.items() if k.startswith(name) or k in ("role", "prior")},
                        ["win"],
                        name,
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitecostaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
