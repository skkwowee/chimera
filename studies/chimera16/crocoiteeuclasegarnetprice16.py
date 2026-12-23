"""Does a signed gun loss have the same price at every manpower level?
Effect modifiers use the current roster only. Integrate at held forecasts."""

import numpy as np
import pandas as pd
from crocoitecontestvalue16 import m
from crocoiteeuclasegarnetfield16 import FILE as FIELD
from crocoiteeuclasegarnetscore16 import BOARD, OUT, SIDE, SPLITS, distribution, load, losses, score


def main():
    rows = []
    b, z, d, plan = load()
    x = b["state"]
    win = b["win"]
    count = b["alive"].sum(1)
    balance = b["alive"] @ SIDE
    margin = b["y"].any(2) @ SIDE

    def features(a):
        # Output shape [landmark, scenario, modifier].
        n = count[:, None]
        delta = balance[:, None]
        return 4 * np.stack(
            [
                a,
                a * (7 - n) / 3,
                a * (n <= 4),
                a * np.abs(delta) / 2,
                np.abs(a) * delta / 2,
                a * np.maximum(0, np.abs(a) - 1),
            ],
            2,
        )

    label = features(margin[:, None])[:, 0]
    grid = features(np.broadcast_to(np.arange(-5, 6), (len(x), 11)))
    with np.load(FIELD) as f, np.load(BOARD) as c:
        for split in SPLITS:
            key = split + "_"
            tables = {k: np.zeros((len(win), 11)) for k in ("roster", "extended")}
            for tr, te in zip(b[key + "tr"], b[key + "te"], strict=True):
                xx, st = m.transform(x, tr)
                xt = st(x[te])
                for k, h in (("roster", 3), ("extended", 6)):
                    w = m.logistic(np.c_[xx, label[tr, :h]], win[tr], penalty=120)
                    tables[k][te] = m.expit((xt @ w[:-h])[:, None] + grid[te, :, :h] @ w[-h:])
            tables["constant"] = c[key + "base_table"]
            raw = f[key + "field"].astype(float)
            pp = dict(field=raw[:, 55:], product=distribution(raw[:, :10]), solo=f[key + "solo"][:, 55:])
            costs = {
                k + "_" + name: losses(win, (table * mass).sum(1))
                for name, mass in pp.items()
                for k, table in tables.items()
            }
            costs["direct"] = losses(win, c[key + "base"])
            score(rows, d, plan, split, "price", costs, ["win", "nll"], "constant_field")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasegarnetprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
