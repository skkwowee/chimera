"""Compare pre-emission motion to motion after the selected cue.
Use cues 9 to 15 ticks old so the +8..+16 interval ends before
emission and the +24..+32 interval starts after. The decision is
at +32 relative to impact. Require 20..150 degree separation.
These are descriptive slices of held predictions, not causal tests.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, m, plans
from crocoiteechogeo16 import FILE
from crocoiteechonet16 import poses, targets, wrap
from crocoiteechoscore16 import masks


def main():
    d, z, bank = data(FILE)
    y = targets(z, d)[:, :, 0, :2]
    units, h = masks(d, z)
    off, x = poses(z)
    a, b, c, e = x[:, :, :, 3][:, np.searchsorted(off, [8, 16, 24, 32])].transpose(1, 0, 2)
    pre = abs(wrap(b - a)) >= 3
    post = abs(wrap(e - c)) >= 3
    rows = []
    for j, kind in enumerate(("shot", "step")):
        q = h[:, :, j]
        ix = (q[:, :, 3] < 0).astype(int)[:, :, None]

        def choose(x, ix=ix):
            return np.take_along_axis(x, ix, 2)[:, :, 0]

        keep = (
            units["quiet" + kind]
            & (q[:, :, 4] <= np.cos(np.deg2rad(20)))
            & (q[:, :, 4] >= np.cos(np.deg2rad(150)))
            & (q[:, :, 2] >= 9 / 32)
            & (q[:, :, 2] <= 15 / 32)
        )
        for split in ("strict", "teams", "maps"):
            err = {
                k: (choose(bank[split + "_" + k][:, :, 0, :2]) - choose(y)) ** 2
                for k in ("full", "none", "wrong", "older", "noshot", "nostep")
            }
            for key, cut in dict(
                all=keep,
                before=pre,
                after=post,
                starts=~pre & post,
                continues=pre & post,
                stops=pre & ~post,
                quiet=~pre & ~post,
            ).items():
                mask = keep & cut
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
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteechoorder.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
