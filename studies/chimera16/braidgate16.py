"""Diagnostic of where a half-logit update changes the held full benchmark.

Keep the full cohort, clock weights and endpoints. Gates are chosen
after seeing development differences. The controls separate current
geometry, possible vision, recent exposure and quiet hidden clocks.
A static line does not imply either player saw the other.
"""

import numpy as np
import pandas as pd
from braidblend16 import path
from braidwin16 import update
from gaplift16 import references
from history16 import OUT, development
from order16 import weights
from pressmatch16 import compare
from strandgrid16 import grid


def main():
    d = development()[0]
    g = grid()
    rows = []
    for split in ["strict", "teams", "maps", "extra"]:
        with np.load(path(split)) as f:
            m = f["use"]
            frame = d.iloc[m]
            y = frame.win.to_numpy()
            w = weights(frame)
            wide = f["wide"][m]
            full = f["pressure"][m]
        ref = dict(wide=wide)
        if split in ["teams", "maps"]:
            ref.update(references(split, y, w))
        ray = ~g["hidden"][m]
        sight = g["aim"][m, :, 1].any(1)
        recent = g["signals"][m, :, 5].any(1)
        assert not (sight & ~ray).any()
        gates = dict(
            all=m[m],
            ray=ray,
            sight=sight,
            recent=recent,
            blocked=ray & ~sight,
            hidden=~ray,
            cold=~ray & g["quiet"][m],
            pre_ray=ray & ~g["post"][m],
            post_ray=ray & g["post"][m],
        )
        for label, p in ref.items():
            q = update(p, full, wide)
            assert (q[(p == 0) | (p == 1)] == p[(p == 0) | (p == 1)]).all()
            for k, gate in gates.items():
                v = np.where(gate, q, p)
                for name, u in [("base", p), ("all", q)]:
                    if k == "all" and name == "all":
                        continue
                    rows.append(
                        dict(
                            split=split,
                            anchor=label,
                            ref=name,
                            gate=k,
                            selected=gate.sum(),
                            weight=w @ gate,
                            **compare(frame, y, u, v, w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "braidgate.csv", index=False)
    print(
        df.query("anchor=='candidate' and ref=='base'")[
            ["split", "gate", "selected", "weight", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
