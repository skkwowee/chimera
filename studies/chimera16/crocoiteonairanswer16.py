"""Forecast damage in the next 96 ticks after a half-second update.
Score both bearings within a matched pair before averaging over rounds."""

import numpy as np
import pandas as pd
from crocoiteonairpair16 import OUT, score, units
from crocoiteonairreact16 import FILE, development, g, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f:
        a = f["a"]
        n = len(a)
        ids, r = np.unique(z["r"][a], return_inverse=True)
        y = f["y"].astype(float)
        screen = f["screened"]
        turn = f["turn"] >= 12
        plan = units(dict(r=ids), r, dict(all=a >= 0, screen=screen))
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = {k.removeprefix(split + "_"): f[k].astype(float) for k in f.files if k.startswith(split + "_")}
            direct = pred.pop("direct")
            loss = {k: ((v - y) ** 2).reshape(2, n, -1).mean(0) for k, v in pred.items()}
            score(rows, d, plan, split, "react", loss, ["reply", "give", "shot", "dead"], "full")
            score(
                rows,
                d,
                plan,
                split,
                "direct",
                dict(full=loss["full"][:, :1], direct=((direct - y[:, :1]) ** 2).reshape(2, n, 1).mean(0)),
                ["reply"],
                "full",
            )
        for label, sel in dict(all=a >= 0, screen=screen).items():
            for name, mask in dict(toward=turn[:n], away=~turn[:n], either=turn[:n] | turn[n:], both=a >= 0).items():
                v = sel & mask
                rows.append(
                    dict(
                        panel="observed",
                        scope=label,
                        design=name,
                        n=v.sum(),
                        shooter=y[:n, 0][v].sum(),
                        other=y[n:, 0][v].sum(),
                        give=y[:n, 1][v].sum(),
                        dead=y[:n, 3][v].sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonairanswer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
