"""Compare projected simultaneous gun access in first local 2v1s.
Overlap weights are recomputed in each resample of whole series."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelistscore16 import development
from crocoiteeuclaseduelisttrio16 import FILE, GRID, KIT, OUT, sample, sequences, state
from crocoiteeuclasepeelcontrast16 import contrasts


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(KIT) as kit:
        v = sequences(a, b, z, kit)
        q = v["q"]
        ix = v["ix"]
        solo = v["solo"]
        order = np.lexsort((solo, v["j"], q))
        first = np.zeros(len(q), bool)
        first[order[np.unique(q[order], return_index=True)[1]]] = True
        series = d.series.to_numpy()[z["r"][a["s"][q]]]
        _, _, loaded, wait, *_ = state(kit, 1)
        ready = loaded[ix, solo] & (wait[ix, solo] <= 8)
        face = b["x"][v["lone"][:, None], v["allies"] % 5]
        danger = (face[:, :, 18] > 0).any(1)
        aim = (face[:, :, 21] >= np.exp(-15 / 12)).any(1)
        low = a["hp"][ix, solo] <= 0.5
        strata = ready.astype(int) + 2 * danger + 4 * aim + 8 * low + 16 * v["seen"]
        y = v["outcome"]
        names = ["contact", "double_hit", "first_hit", "kill", "loss", "trade", "enemy_hp", "own_hp", "swing", "win"]
        for tag, code in (("raw", q * 0), ("matched", strata)):
            contrasts(rows, series, tag, first, v["both"], code, y, names)
    pd.DataFrame(rows).rename(columns={"covered": "both", "control": "other"}).to_csv(
        OUT / "crocoiteeuclaseduelistmatch.csv", index=False, float_format="%.10f"
    )


if __name__ == "__main__":
    main()
