"""Check head-turn signal where the ally lacks an open line and has not fired."""

import numpy as np
import pandas as pd
from crocoitepivotaim16 import FILE, at, degrees, development, sample
from crocoitepivothelp16 import events, opening, prepare, refresh, responses
from crocoitepivotscore16 import curves, m, score, units
from crocoitepivottransfer16 import FILE as ORIGINAL


def main():
    d = development()[0]
    z = sample()
    b, r, u, _ = prepare(z)
    hit, clean, protect, trade, death = responses(z, b, r, u)
    q = opening(z)[0][r]
    i = b["i"][r]
    y = np.isfinite(hit).astype(float)
    count = events(z)
    own = count("shot", -32, 16)[q, u] == 0
    quiet = own & (count("take", -32, 16)[q, u] == 0)
    earlier = refresh(z)[q, 0, u, i, 0]
    old = at(z, -1)[q]
    row = np.arange(len(r))
    initial = degrees(old)[row, u, i]

    def turn(h):
        locked = old.copy()
        locked[:, :, 3:5] = at(z, h)[q, :, 3:5]
        return initial - degrees(locked)[row, u, i]

    changed = (initial >= 20) & (turn(16) >= 10)
    scope = units(b, r, dict(all=own | ~own, quiet=quiet, away=quiet & (initial >= 20), turn=changed, hidden=~earlier))
    rows = []
    with np.load(FILE) as f, np.load(ORIGINAL) as h:
        for split in ("strict", "teams", "maps"):
            ps = curves(f, b, split)
            baseline = curves(h, b, split)
            ps["prior"] = baseline["full"]
            ps["prior_seq"] = baseline["sequence"]
            loss = {k: ((v - y) ** 2)[:, None] for k, v in ps.items()}
            score(rows, d, scope, split, "frozen", loss, ["hit"], "full")
            for name, mask in dict(all=own | ~own, turn=changed, away=quiet & (initial >= 20), quiet=quiet).items():
                rows.append(
                    dict(
                        panel="rates",
                        split=split,
                        scope=name,
                        n=mask.sum(),
                        hits=y[mask].sum(),
                        protect=protect[mask].sum(),
                        trade=trade[mask].sum(),
                        forecast=ps["full"][mask].mean(),
                        observed=y[mask].mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepivotturn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
