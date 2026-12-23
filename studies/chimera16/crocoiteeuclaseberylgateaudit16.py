"""Descriptive counts per eligible helper, not independent trials."""

import numpy as np
import pandas as pd
from crocoiteeuclaseberylgatespace16 import OUT, RAY, dataset


def main():
    c = dataset()
    with np.load(RAY) as f:
        q = dict(f)
    v = q["nowview"]
    smoke = q["nowveil"]
    wall = ~(v | smoke)
    side = q["side1"] | q["side-1"] | q["side2"] | q["side-2"]
    move = q["both1"] | q["both2"]
    enemy = q["escape1"] | q["escape-1"] | q["escape2"] | q["escape-2"]
    valid = (c["unique"] & ~c["prior"])[:, None] & c["live"]
    rows = []
    for surface, mask in dict(clear=v, smoke=smoke, solid=wall, all=True).items():
        for scope, keep in dict(
            all=True,
            flash=q["flash"],
            side=side,
            no_side=~side,
            moving=move,
            still=~move,
            escape=enemy,
            no_escape=~enemy,
            was_clear=q["oldview"],
            was_smoke=q["oldveil"],
        ).items():
            ix = mask & keep & valid
            hits = c["winner"] & ix
            rows.append(
                dict(
                    surface=surface,
                    scope=scope,
                    candidates=ix.sum(),
                    contacts=ix.any(1).sum(),
                    rounds=len(np.unique(c["rid"][ix.any(1)])),
                    first=hits.sum(),
                    before=(hits & c["before"][:, None]).sum(),
                    after=(hits & c["after"][:, None]).sum(),
                    traded=(hits & c["traded"][:, None]).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseberylgateaudit.csv", index=False)


if __name__ == "__main__":
    main()
