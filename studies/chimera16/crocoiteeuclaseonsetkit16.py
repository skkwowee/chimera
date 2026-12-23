"""Decision and previous quarter-second active weapon clocks. Development only."""

import numpy as np
import pandas as pd
from crocoiteeuclasefirenet16 import development
from crocoiteeuclaseonsetinput16 import ROOT, grid, sample
from zoisitekit16 import read_demo, sources

FILE = ROOT / "crocoiteeuclaseonsetkit-local.npz"


def main():
    z = sample()
    s, q, j, path = grid(z)
    d = development()[0]
    r = z["r"][s[q]]
    start = z["start"][s[q]]
    tick = z["t"][s[q]] + 32 * (j + 1)
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    groups = pd.Series(names).groupby(names).indices
    files = {key: p for p, key in sources() if key in groups}
    assert len(groups) == len(files)
    bank = ROOT / "euclase_onset_kit"
    bank.mkdir(exist_ok=True)
    data = None
    items = np.empty((len(q), 2, 10), "U48")
    for num, (name, ix) in enumerate(groups.items()):
        dest = bank / (name.replace("/", "_") + ".npz")
        if not dest.exists():
            x, guns = read_demo(files[name], start[ix], tick[ix])
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(tmp, tick=tick[ix], r=r[ix], x=x, guns=guns)
            tmp.replace(dest)
        with np.load(dest) as a:
            np.testing.assert_array_equal(a["tick"], tick[ix])
            np.testing.assert_array_equal(a["r"], r[ix])
            x = a["x"]
            items[ix] = a["guns"]
        if data is None:
            data = np.empty((len(q), *x.shape[1:]), "f")
        data[ix] = x
        for src, dst in ((10, 5), (8, 8)):
            expected = path[ix][:, [2, 4]]
            live = expected[:, :, :, 5] > 0
            np.testing.assert_array_equal(np.nan_to_num(x[:, :, :, src])[live], expected[:, :, :, dst][live])
        print(num + 1, len(groups), flush=True)
    np.savez(FILE, s=s, q=q, j=j, tick=tick, x=data, guns=items)


if __name__ == "__main__":
    main()
