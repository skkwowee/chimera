"""Check whether the last sampled line helps outside immediate re-engagement.
Use held-out predictions without calibrating against the test rows."""

import numpy as np
import pandas as pd
from crocoitebearingpair16 import FILE, development, g, k, sample
from crocoitebondscore16 import OUT, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        q, w, p, s, y = [f[key] for key in ("q", "w", "p", "s", "y")]
        u = s[q]
        r = z["r"][u]
        ids, idx = np.unique(r, return_inverse=True)
        tick = z["t"][u]
        key = k.events()["pair"]

        def recent(i, j):
            clock = (100 * r.astype(np.int64) + 10 * i + j) * 10**7 + tick
            return np.searchsorted(key, clock, "right") > np.searchsorted(key, clock - 512, "left")

        fought = recent(w, p) | recent(p, w)
        involvement = (z["p"][u] == p) | (z["p"][u] == w)
        own = f["own_seen"]
        team = f["team_seen"] & ~own

        def plan(mask):
            return units(
                dict(r=ids),
                idx,
                dict(
                    all=mask,
                    clean=mask & ~fought,
                    neutral=mask & ~involvement,
                    strict=mask & ~involvement & ~fought,
                    prior=mask & fought,
                ),
            )

        checks = dict(own=plan(own), ally=plan(team))
        for name, mask in (("own", own), ("ally", team)):
            for scope, sel in (("all", mask), ("clean", mask & ~fought), ("strict", mask & ~fought & ~involvement)):
                rows.append(
                    dict(
                        panel="count",
                        scope=scope,
                        design=name,
                        n=sel.sum(),
                        rounds=len(np.unique(r[sel])),
                        exchange=y[sel, 0].sum(),
                        quick=y[sel, 1].sum(),
                    )
                )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for name, ref, keys in (
                ("own", "own", ["base", "ownage", "ownwrong", "now", "own"]),
                ("ally", "full", ["age", "wrong", "base", "full", "now"]),
            ):
                loss = {
                    key: (f[split + "_" + key][:, :2].astype(float) - y[:, :2]) ** 2
                    for key in keys
                    if split + "_" + key in f
                }
                score(rows, d, checks[name], split, name, loss, ["contact", "quick"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitebearingaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
