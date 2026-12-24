"""First joint spectator alerts, including no-plant false alarms."""

import numpy as np
import pandas as pd
from crocoiteeuclasenorthnet16 import SPLITS
from crocoiteeuclaseorbitgear16 import OUT, north, store


def main():
    with np.load(north("nav")) as f:
        r, t, lag = f["r"], f["t"], f["plant"]
    total = len(np.unique(r))
    rows = []
    with (
        np.load(north("clock")) as c,
        np.load(store("gear")) as g,
        np.load(store("net")) as a,
        np.load(store("survive")) as u,
        np.load(store("first")) as f,
    ):
        i, j = u["i"], u["j"]
        for split in SPLITS:
            k = split + "_"
            soon = c[k + "carry"][:, 1]
            for name in ("blast", "defuse", "slot", "slotWrong", "first"):
                slot = np.full(len(r), -1, int)
                if name == "first":
                    m = np.zeros((len(r), 5))
                    m[i, j] = f[k + "cue"]
                    slot = m.argmax(1)
                    p = soon * a[k + "roster20"][:, 1] * m.max(1)
                    y = np.zeros_like(m, bool)
                    y[i, j] = f["first"]
                    truth = y[np.arange(len(r)), slot]
                elif name.startswith("slot"):
                    m = np.zeros((len(r), 5))
                    m[i, j] = u[k + "plant_" + ("path" if name == "slot" else "wrong")]
                    slot = m.argmax(1)
                    p = soon * m.max(1)
                    y = np.zeros_like(m, bool)
                    y[i, j] = u["y"]
                    truth = y[np.arange(len(r)), slot]
                else:
                    pred = a[k + ("role120" if name == "blast" else "roster20")]
                    p = soon * pred[:, 3 if name == "blast" else 0]
                    truth = g[name]
                for cut in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65):
                    h = np.flatnonzero(p >= cut)
                    h = h[np.lexsort((t[h], r[h]))]
                    h = h[np.unique(r[h], return_index=True)[1]]
                    if not len(h):
                        continue
                    hit = h[truth[h]]
                    delay = lag[hit] / 64
                    rows.append(
                        dict(
                            split=split,
                            name=name,
                            cut=cut,
                            total=total,
                            n=len(h),
                            everCorrectRounds=len(np.unique(r[truth])),
                            hit=len(hit),
                            miss=len(h) - len(hit),
                            slow=(lag[h] > 768).sum(),
                            wrongSlot=(~truth[h] & g["blast" if name.startswith("slot") else "touch"][h]).sum()
                            if name.startswith("slot") or name == "first"
                            else 0,
                            predicted=p[h].mean(),
                            observed=truth[h].mean(),
                            lead=np.median(delay) if len(hit) else np.nan,
                            early=(delay >= 5).sum(),
                        )
                    )
                    if split == "strict" and cut == 0.35:
                        for group in (hit, h[(~truth[h]) & (lag[h] <= 768)], h[(lag[h] > 768)]):
                            for q in group[:3]:
                                print(
                                    name,
                                    r[q],
                                    t[q],
                                    round(p[q], 4),
                                    slot[q] + 5 if slot[q] >= 0 else -1,
                                    lag[q],
                                    int(g["blast"][q]),
                                    int(g["defuse"][q]),
                                    int(truth[q]),
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseorbitalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
