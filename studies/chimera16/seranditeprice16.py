"""Serandite. Compare tactical forecasts to direct and multitask Field.
Use an identical development pair tensor. Chain pricing additionally
uses established resources. Include the older focal direct model.
"""

import numpy as np
import pandas as pd
from seranditedirect16 import FILE as DIRECT
from seranditescore16 import FILE, development, forecast, g, m, read, scopes


def main():
    z, net, arms = read(FILE)
    with np.load(DIRECT) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
        field = dict(f)
    rows = []
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        base = field[split + "_0"].astype(float)
        focal = net[split + "_real"].astype(float)
        for h in (64, 128, 256, 512):
            key = split + "_" + str(h)
            c = forecast(z, arms[key], h, cv)[0]
            a = field[key].astype(float)
            pairs = [
                ("direct_chain", base, c),
                ("direct_aux", base, a),
                ("aux_chain", a, c),
                ("direct_focal", base, focal),
                ("blend", (focal + base) / 2, (focal + c) / 2),
                ("blend_aux", (focal + a) / 2, (focal + c) / 2),
                ("add_aux", (focal + c) / 2, (focal + c + a) / 3),
            ]
            for scope, i in scopes(z).items():
                for tag, x, y in pairs:
                    g.summarize(
                        rows,
                        meta.iloc[i],
                        "win",
                        split,
                        scope,
                        tag,
                        ["h" + str(h)],
                        ((x - z["win"]) ** 2)[i, None],
                        ((y - z["win"]) ** 2)[i, None],
                    )
            print(
                split,
                h,
                [round(((v - z["win"]) ** 2).mean(), 7) for v in (base, a, c, focal, (focal + c) / 2)],
                flush=True,
            )
    pd.DataFrame(rows).to_csv(m.OUT / "seranditeprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
