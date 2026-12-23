"""Price the +32 landmark before any requirement for a later recovery.
Compare updating only the original pair versus the remaining live players."""

import numpy as np
import pandas as pd
from crocoitecontestvalue16 import context
from crocoiteescrowvalue16 import distribution
from crocoitefrontfirst16 import earliest, integrate, score, units
from crocoitefrontten16 import FILE, NAMES, OUT, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, i, j, q, w, y, live, view, has = [f[k] for k in ("s", "i", "j", "q", "w", "y", "live", "view", "has")]
        h = np.full_like(s, 32)
        x, pressure, win, _ = context(z, d, s, h, j)
        first = earliest(z, s, h, i, j, s >= 0)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        duel = (np.arange(10) == i[:, None]) | (np.arange(10) == j[:, None])
        role = duel[q, w]
        open_ = view[q, w].any(1)
        plan = units(
            dict(r=ids),
            r[q],
            dict(all=q >= 0, duel=role, others=~role, blocked=~open_, open=open_, peer=has, first=first[q]),
        )

        def pack(v):
            u = np.zeros(live.shape)
            u[q, w] = v
            return u

        balance = pack(y[:, 0]) @ np.where(np.arange(10) < 5, -1, 1) + 5
        intact = live.all(1)
        clock = (z["t"][s] + 32 - z["start"][s]) / 64
        base = dict(
            all=s >= 0, first=first, intact=first & intact, early=first & (clock <= 45), late=first & (clock > 45)
        )
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            direct = bank.pop("direct")
            loss = {k: (a - y) ** 2 for k, a in bank.items()}
            score(rows, d, plan, split, "player", loss, NAMES, "full")
            score(
                rows,
                d,
                plan,
                split,
                "direct",
                dict(full=loss["full"][:, :1], direct=(direct - y[:, :1]) ** 2),
                ["dead"],
                "full",
            )
            prob = {k: pack(a[:, 0]) for k, a in bank.items()}
            prob["direct"] = pack(direct[:, 0])
            prob["duel"] = np.where(duel, prob["full"], prob["none"])
            prob["others"] = np.where(duel, prob["none"], prob["full"])
            pred = {}
            for name, mat in (("board", x), ("pressure", pressure)):
                price, table = integrate(mat, win, (tr[:, s], te[:, s]), balance, 11)
                pred[name] = price
                for mode, v in prob.items():
                    pred[name + "_" + mode] = (distribution(v) * table).sum(1)
            shift = pred["pressure_full"] - pred["pressure"]
            masks = base.copy()
            for cut in (0.025, 0.05, 0.075, 0.1):
                masks[f"shift{cut}"] = earliest(z, s, h, i, j, np.abs(shift) >= cut)
            for scope, mask in masks.items():
                if not mask.any():
                    continue
                rows.append(
                    dict(
                        panel="calls",
                        scope=scope,
                        split=split,
                        n=mask.sum(),
                        possible=len(ids),
                        elapsed=np.median(clock[mask]),
                        alive=live[mask].sum(1).mean(),
                        shift=np.abs(shift[mask]).mean(),
                        observed=(np.sign(shift[mask]) * (win[mask] - pred["pressure"][mask])).mean(),
                    )
                )
            units_ = units(dict(r=ids), r, masks)
            score(
                rows,
                d,
                units_,
                split,
                "round",
                {k: ((a - win) ** 2)[:, None] for k, a in pred.items()},
                ["win"],
                "pressure_full",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitefrontprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
