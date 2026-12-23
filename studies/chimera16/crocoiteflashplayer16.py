"""One vote per opening over its live player-update pairs."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import FILE, NAMES, development, g, m, sample
from crocoiteflashvalue16 import clocks, score, units


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f:
        s, h, q, u, y = [f[k] for k in ("s", "h", "q", "u", "y")]
        b, r, masks = clocks(z, s, h)
        duel = (u == z["i"][s[q]]) | (u == z["j"][s[q]])
        ok = masks["all"][q]
        groups = dict(all=ok, outside=ok & ~duel, duel=ok & duel, t=ok & (u < 5), ct=ok & (u >= 5))
        plans = units(b, r[q], groups)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {k.removeprefix(split + "_"): f[k] for k in f.files if k.startswith(split + "_")}
            direct = bank.pop("direct", None)
            loss = {k: (v.astype(float) - y) ** 2 for k, v in bank.items()}
            score(rows, d, plans, split, "actor", loss, NAMES, "full")
            if direct is not None:
                score(
                    rows,
                    d,
                    plans,
                    split,
                    "direct",
                    dict(full=loss["full"][:, :1], direct=(direct - y[:, :1]) ** 2),
                    ["dead"],
                    "full",
                )
            for scope, mask in groups.items():
                for j, name in enumerate(NAMES):
                    rows.append(
                        dict(
                            panel="rate",
                            scope=scope,
                            split=split,
                            design="full",
                            endpoint=name,
                            n=mask.sum(),
                            observed=y[mask, j].mean(),
                            forecast=bank["full"][mask, j].mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteflashplayer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
