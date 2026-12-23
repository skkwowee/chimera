"""Plant bookmarks for spectator replay. Eligibility uses the
forecast clock and feed state only. Evaluate at most once per round."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoitejasperprice16 import FILE, ROUTE, development, sample
from crocoitejasperrace16 import FILE as EARLY


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(ROUTE) as f, np.load(FILE) as a, np.load(EARLY) as b:
        s = f["s"]
        for v in (a, b):
            np.testing.assert_array_equal(s, v["s"])
        ids, r = np.unique(z["r"][s], return_inverse=True)
        tick = z["t"][s] + 32
        held, active, zone = f["held"].transpose(2, 0, 1)
        early = held.any(1) & ~(held & zone).any(1) & ~active.any(1)
        wait = f["wait"]
        y = f["y"]
        print("early", early.sum(), len(np.unique(r[early])), flush=True)
        for split in ("strict", "teams", "maps"):
            for label, col in (("eight", 1), ("sixteen", 2), ("eventual", 3)):
                for mode in ("base", "still", "race"):
                    key = split + "_" + mode
                    prob = a[key + "plant"] if col == 3 else b[key][:, col]
                    for name, mask in (("all", s >= 0), ("early", early), ("drop", f["drop"][:, 0] > 0)):
                        for cut in (0.2, 0.35, 0.5, 0.65, 0.8):
                            j = np.flatnonzero(mask & (prob >= cut))
                            if not len(j):
                                continue
                            j = j[np.lexsort((tick[j], r[j]))]
                            group = j[np.unique(r[j], return_index=True)[1]]
                            hit = group[y[group, col] == 1]
                            miss = group[y[group, col] == 0]
                            if not len(hit):
                                continue
                            rows.append(
                                dict(
                                    split=split,
                                    design=mode,
                                    scope=name,
                                    endpoint=label,
                                    cut=cut,
                                    n=len(group),
                                    hits=len(hit),
                                    possible=len(np.unique(r[mask])),
                                    expected=prob[group].mean(),
                                    observed=len(hit) / len(group),
                                    lead=np.median(wait[hit] / 64),
                                    early=(wait[hit] > 256).sum(),
                                    later=y[miss, 3].sum(),
                                    win=y[group, 4].mean(),
                                )
                            )
                            if (
                                split == "strict"
                                and mode == "still"
                                and label == "sixteen"
                                and name == "early"
                                and cut == 0.5
                            ):
                                for sel in (hit, miss):
                                    for q in sel[:3]:
                                        print(
                                            d.iloc[ids[r[q]]][["demo", "round"]].tolist(),
                                            tick[q],
                                            prob[q],
                                            wait[q] / 64,
                                            y[q, 3:],
                                            held[q].argmax(),
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoitejasperreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
