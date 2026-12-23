"""Audit first round odds and player trade Brier under same-side controls."""

import numpy as np
import pandas as pd
from crocoitecosttrade16 import OUT, score, units
from crocoitecostvalue16 import FILE, NET, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(NET) as n:
        s, first, win, live, hidden = [f[k] for k in ("s", "first", "win", "live", "hidden")]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        q, w, y = n["q"], n["w"], n["y"]
        slots = units(dict(r=ids), r[q], dict(all=q >= 0, hidden=hidden[q, w], rest=~hidden[q, w]))
        plan = units(dict(r=ids), r, dict(all=s >= 0, first=first, intact=first & live.all(1)))
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):

            def bank(a, split=split):
                return {k.removeprefix(split + "_"): a[k].astype(float) for k in a.files if k.startswith(split + "_")}

            p = bank(n)
            score(
                rows,
                d,
                slots,
                split,
                "player",
                {k: (v[:, :2] - y[:, :2]) ** 2 for k, v in p.items()},
                ["trade", "avenged"],
                "full",
            )
            v = bank(f)
            loss = {k: ((a - win) ** 2)[:, None] for k, a in v.items()}
            score(rows, d, plan, split, "odds", loss, ["win"], "count")
            for name in ("cover", "gear", "full"):
                test = {
                    k: a for k, a in loss.items() if k.startswith(name) or (name == "full" and k.startswith("link"))
                }
                score(rows, d, plan, split, "cost", test, ["win"], name)
                for key in test:
                    if key == name:
                        continue
                    diff = np.abs(v[name] - v[key])[first]
                    rows.append(
                        dict(
                            panel="shift",
                            scope="first",
                            design=key,
                            split=split,
                            n=len(diff),
                            changed=(diff > 1e-8).sum(),
                            mean=diff.mean(),
                            large=(diff >= 0.005).sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitecostchecker.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
