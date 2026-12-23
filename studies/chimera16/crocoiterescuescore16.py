"""Evaluate held series on the first all-alive opening. One vote per round."""

import numpy as np
import pandas as pd
from crocoitepivothelp16 import responses
from crocoitepivotscore16 import m, score, units
from crocoiterescuenet16 import FILE, NAMES, development, g, layout, sample
from crocoitewhowindow16 import FILE as WINDOW


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    keep = masks["hidden"]
    select = np.searchsorted(np.flatnonzero(keep), take)
    scopes = units(b, r, dict(all=u >= 0, t=u < 5, ct=u >= 5))
    rows = []
    with np.load(WINDOW) as h:
        lag = h["first"][take] - 16
    with np.load(FILE) as f:
        np.testing.assert_array_equal(w[keep], f["w"])
        np.testing.assert_array_equal(slot[keep], f["slot"])
        y = f["y"][select]
        hit, clean, protect, trade, death = responses(z, b, r, u)
        np.testing.assert_array_equal(trade, y[:, 1])
        np.testing.assert_array_equal(np.isfinite(hit), y[:, 7])
        for split, (_, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                k.removeprefix(split + "_"): f[k][te[:, w[keep]].argmax(0)[select], select].astype(float)
                for k in f.files
                if k.startswith(split + "_")
            }
            one = bank.pop("single")
            loss = {k: (p - y) ** 2 for k, p in bank.items()}
            score(rows, d, scopes, split, "event", loss, NAMES, "full")
            score(
                rows,
                d,
                scopes,
                split,
                "direct",
                dict(single=(one - y[:, 2:3]) ** 2, full=loss["full"][:, 2:3]),
                ["before"],
                "full",
            )
            for mode in ("full", "zero", "single"):
                p = one[:, 0] if mode == "single" else bank[mode][:, 2]
                order = np.lexsort((u, -p, r))
                top = order[np.unique(r[order], return_index=True)[1]]
                for cut in (0, 0.05, 0.1, 0.2, 0.3):
                    use = top[p[top] >= cut]
                    if not len(use):
                        continue
                    good = use[y[use, 2] > 0]
                    rows.append(
                        dict(
                            panel="alert",
                            scope="opening",
                            design=mode,
                            split=split,
                            n=len(use),
                            cut=cut,
                            hits=len(good),
                            forecast=p[use].mean(),
                            aim=y[use, 5].sum(),
                            late=y[use, 3].sum(),
                            reply=y[use, 7].sum(),
                            trade=trade[use].sum(),
                            lead=np.median(lag[good]) / 64 if len(good) else np.nan,
                        )
                    )
                    if mode == "full" and split == "strict" and cut == 0.1:
                        for event in (2, 3, None):
                            sub = use[y[use, event] > 0] if event is not None else use[y[use, 8] == 0]
                            if len(sub):
                                a = sub[0]
                                j = r[a]
                                print(
                                    d.iloc[b["r"][j]][["demo", "round"]].tolist(),
                                    b["t"][j],
                                    b["i"][j],
                                    b["j"][j],
                                    u[a],
                                    p[a],
                                    y[a],
                                    lag[a],
                                    hit[a],
                                    death[a],
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterescuescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
