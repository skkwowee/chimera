"""Monazite. Sample all ten guns at every development injury.

Use only the injury tick and 16 ticks earlier. Restore the wounded
side first and compare all living hit points and loaded ammunition
against the Salal poses. Local cache without outcome labels.
"""

import numpy as np
import pandas as pd
from salalbank16 import FILE
from zoisitekit16 import COLS, OUT, development, read_demo, sources

BANK = OUT / "monazitekit-local.npz"


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = {k: f[k] for k in ("r", "e", "clock", "order", "pos", "live")}
    r = t["r"]
    with np.load(OUT / "refugegrid-local.npz") as f:
        start = f["start"][t["e"]]
        np.testing.assert_array_equal(f["tick"][t["e"]], t["clock"])
    groups = d.iloc[r].groupby((d.series.astype(str) + "/" + d.demo).to_numpy()[r]).indices
    files = {k: p for p, k in sources() if k in groups}
    assert len(files) == len(groups) == 83
    x = np.zeros((len(r), 2, 10, len(COLS)), "f")
    item = np.empty((len(r), 2, 10), "U48")
    for num, (k, idx) in enumerate(groups.items(), 1):
        a, b = read_demo(files[k], start[idx], t["clock"][idx])
        ix = (np.arange(len(idx))[:, None, None], np.arange(2)[None, :, None], t["order"][idx, None, :])
        x[idx], item[idx] = a[ix], b[ix]
        for j, h in enumerate((1, 3)):
            live = t["pos"][idx, :, h, 5] > 0
            for src, dst in [(10, 5), (8, 8)]:
                np.testing.assert_array_equal(np.nan_to_num(x[idx, j, :, src])[live], t["pos"][idx, :, h, dst][live])
        print(num, len(idx), flush=True)
    code, names = pd.factorize(item.ravel(), sort=True)
    out = dict(e=t["e"], x=x, code=code.reshape(item.shape).astype("i2"), items=np.asarray(names, dtype=str))
    if BANK.exists():
        with np.load(BANK) as f:
            for k, v in out.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **out)


if __name__ == "__main__":
    main()
