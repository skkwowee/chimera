"""Check named attribution against deterministic nearest and closest crosshair rules."""

import numpy as np
import pandas as pd
from crocoiteeuclasechallisbase16 import data, folds, read, store, weave
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, src, n, f, *_ = data()
    a = read("data", weave)
    z = read("credit", store)
    s = read("shift", store)
    size = len(src)
    r = n["r"]
    tick = n["tick"]
    live = f["live"]
    dt = z["sent"]
    first = dt.min(1)
    rows = []
    ids = np.arange(10)
    legal = live[:, :, None] & live[:, None, :] & (ids[:, None] // 5 != ids // 5)
    xyz = a["x"][:size, -1, :, 2:5]
    dist = np.linalg.norm(xyz[:, None] - xyz[:, :, None], axis=3)
    visible = a["wall0"][:size] & ~a["smoke0"][:size]
    aim = np.exp(-a["angle0"][:size] / 15) * (1 - a["flash0"][:size, :, None] / 2).clip(0, 1)
    scores = {"nearest": -dist, "angle": aim, "sight": aim * (visible + 0.01), "old": -a["angle32"][:size]}
    for k, _, _ in folds(b, src):
        shift = s[k + "now"][:size, 0] - s[k + "direct"][:size, 0]
        mates = live & ((ids >= 5) == (shift < 0)[:, None])
        gain = z[k + "swing"] * np.sign(shift[:, None])
        who = np.where(mates, gain, -1).argmax(1)
        row = np.arange(size)

        def correct(j, row=row):
            return (dt[row, j] == first) & (first <= 64) & ((dt == first[:, None]).sum(1) == 1)

        vals = {"named": correct(who).astype(float)[:, None]}
        for key, q in scores.items():
            player = np.where(legal & mates[:, :, None], q, -1e8).max(2).argmax(1)
            vals[key] = correct(player).astype(float)[:, None]
        idx = np.flatnonzero((abs(shift) >= 0.04) & (mates.sum(1) > 1))
        order = idx[np.lexsort((tick[idx], r[idx]))]
        selected = order[np.unique(r[order], return_index=True)[1]]
        for cut in [0, 0.02]:
            mask = np.zeros(size, bool)
            mask[selected] = True
            mask &= gain[row, who] > cut
            lead = first[mask & correct(who)] / 64
            compare(rows, d, r, mask, 0, str(cut), k[:-1], vals, [("named", tag) for tag in scores], ["accuracy"])
            for line in rows[-len(scores) :]:
                line.update(
                    median=np.median(lead), quarter=sum(lead >= 0.25), hits=len(lead), false=mask.sum() - len(lead)
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechallisrank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
