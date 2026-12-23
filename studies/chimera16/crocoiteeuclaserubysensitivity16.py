"""Influence of one series and high activations on pooled turn estimates."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalscore16 import PRICE, load, losses, score
from crocoiteeuclasequartzfresh16 import FILE as FRESH
from crocoiteeuclaserubyalert16 import FILE, OUT, SPLITS
from crocoiteeuclaserubypeak16 import FILE as CUE
from crocoitefeedscore16 import units


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    series = d.series.to_numpy()[ids][r].astype(str)
    with np.load(CUE) as c:
        peak = c["peak"][:, :, :, [1, 5, 7, 11]].max((1, 2, 3))
    high = peak > 0.1
    largest = np.argmax(peak)
    drop = series == series[5729]
    assert str(series[5729]) == "2391774"
    print(largest, peak[largest], peak[5729], drop.sum())
    masks = dict(omitseries=~drop, omitround=r != r[5729], lower=~high, active=peak > 1e-6)
    plans = units(dict(r=ids), r, masks)
    rows = []
    with np.load(PRICE) as f:
        for name, path in [("original", FILE), ("fresh", FRESH)]:
            with np.load(path) as a:
                for split in SPLITS:
                    key = split + "_"
                    val = {}
                    for mode in (
                        ["peak", "blank", "ally", "swap", "amplify", "count", "killer", "victim"]
                        if name == "original"
                        else ["peak", "blank", "ally"]
                    ):
                        p = (a[key + mode][:, 39:] * f[key + "volume_price"]).sum(1)
                        val[mode] = losses(b["win"], p)
                        if mode in ("peak", "blank"):
                            print(name, split, mode, p[5729], b["win"][5729])
                    score(rows, d, plans, split, name, val, ["win", "log"], "blank")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaserubysensitivity.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
