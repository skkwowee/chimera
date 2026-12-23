"""Forecast changes in viewing direction to an opponent's fixed bearing.
A bearing can be shared by several players. No attribution of knowledge."""

import numpy as np
import pandas as pd
from crocoiteflashvalue16 import clocks, score, units
from crocoitestrideturn16 import FILE, NAMES, development, g, m, sample


def plans(z, f):
    s, h, q, u, v = [f[k] for k in ("s", "h", "q", "u", "v")]
    b, r, masks = clocks(z, s, h)
    ok = masks["all"][q]
    duel = (u == z["i"][s[q]]) | (u == z["j"][s[q]])
    quiet = ok & ~duel & f["quiet"]
    steady = quiet & f["stationary"]
    foot = f["foot"]
    gun = f["gun"]
    return (
        b,
        r[q],
        dict(
            all=ok,
            quiet=quiet,
            steady=steady,
            steps=steady & foot & ~gun,
            shots=steady & gun,
            near=steady & (f["range"] < 800),
            neither=steady & ~gun & ~foot,
        ),
    )


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f:
        b, r, mask = plans(z, f)
        y = f["y"].astype(float)
        plan = units(b, r, mask)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {k.removeprefix(split + "_"): f[k].astype(float) for k in f.files if k.startswith(split + "_")}
            direct = bank.pop("direct", None)
            loss = {k: (v - y) ** 2 for k, v in bank.items()}
            score(rows, d, plan, split, "turn", loss, NAMES, "full")
            if direct is not None:
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "direct",
                    dict(direct=(direct - y[:, :1]) ** 2, full=loss["full"][:, :1]),
                    ["turn"],
                    "full",
                )
            for name, a in mask.items():
                for j, label in enumerate(NAMES):
                    rows.append(
                        dict(
                            panel="rate",
                            split=split,
                            scope=name,
                            design="full",
                            endpoint=label,
                            n=a.sum(),
                            observed=y[a, j].mean(),
                            forecast=bank["full"][a, j].mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitestridelook.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
