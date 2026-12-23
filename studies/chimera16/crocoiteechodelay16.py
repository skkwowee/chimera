"""Probe cue age, yaw momentum and directional conflict. The
endpoint is a signed yaw departure at +32 ticks. Restrict to gaps
of 20 to 150 degrees for the scored source. Step without shots
requires no enemy gun emission in the window. Separate stillness
and rotation using the preceding quarter second. Same models
and fixed forecast weights in every slice.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, m, plans
from crocoiteechogeo16 import FILE
from crocoiteechonet16 import targets, wrap
from crocoiteechoscore16 import masks


def main():
    d, z, bank = data(FILE)
    y = targets(z, d)[:, :, 0, :2]
    units, h = masks(d, z)
    moving = abs(wrap(z["x"][:, 2, :, 3] - z["x"][:, 1, :, 3])) >= 5
    present = h[:, :, :, 0] > 0
    side = h[:, :, :, 3] < 0
    clash = side[:, :, 0] != side[:, :, 1]
    rows = []
    for j, kind in enumerate(("shot", "step")):
        a = h[:, :, j]
        ix = side[:, :, j, None].astype(int)

        def select(x, ix=ix):
            return np.take_along_axis(x, ix, 2)[:, :, 0]

        anchor = (
            units["quiet" + kind] & (a[:, :, 4] <= np.cos(np.deg2rad(20))) & (a[:, :, 4] >= np.cos(np.deg2rad(150)))
        )
        early = a[:, :, 2] < 0.375
        other = present[:, :, 1 - j]
        for split in ("strict", "teams", "maps"):
            keys = ("full", "none", "wrong", "older", "nostep", "noshot")
            err = {k: (select(bank[split + "_" + k][:, :, 0, :2]) - select(y)) ** 2 for k in keys}
            for key, cut in dict(
                all=anchor,
                still=~moving,
                moving=moving,
                recent=early,
                older=~early,
                single=~other,
                conflict=other & clash,
                agree=other & ~clash,
                stillrecent=~moving & early,
                stillolder=~moving & ~early,
            ).items():
                mask = anchor & cut
                if mask.sum() < 20:
                    continue
                r, reduce = plans(z, mask.any(1))["round"]
                scores = {k: reduce(((v * mask).sum(1) / mask.sum(1).clip(1))[:, None]) for k, v in err.items()}
                for k, v in scores.items():
                    if k != "full":
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            kind,
                            split,
                            key,
                            k + "_vs_full",
                            ["toward"],
                            v,
                            scores["full"],
                        )
                if split == "strict":
                    print(kind, key, len(r), {k: round(float(v.mean()), 6) for k, v in scores.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteechodelay.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
