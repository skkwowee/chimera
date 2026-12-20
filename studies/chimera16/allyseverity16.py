"""Victim-side outcome residuals after same-shooter exchange by +32 ticks.
Use frozen impactvalue16 state scores cross-fitted before selecting groups.
State includes HP after injury, death, prior HP, head hit, live equipment,
armor, shooter HP, range, clock and side. Race is an observed outcome.
Report injury means and leave-one-series-out contrasts, with and without
allyresult16 matching. Exclude tied races. Descriptive, not causal.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from impacthelper16 import candidates
from order16 import weights


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, _, hit, lag, _ = candidates(d, h)
    data = np.load(OUT / "retaliate-local.npz")
    incoming = data["race"][r[idx], j[idx], k, 1]
    events, start = np.unique(idx, return_index=True)
    keep = r[events] < n
    a = np.minimum.reduceat(np.where(hit, lag, 33), start)[keep]
    b = np.minimum.reduceat(np.where(incoming > 0, incoming, 33), start)[keep]
    take = events[keep]
    all_y = d.win.to_numpy()[r] == (j < 5)
    assert (r < n).sum() == 1594 and len(take) == 1549
    w = weights(d.iloc[r[r < n]].reset_index(drop=True))
    r, j = r[take], j[take]
    y = all_y[take].astype(float)
    age, _, prev, left = data["event"][r, j, :4].T
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, 15 - age // 8]
    alive = (pose[:, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    phase = h[r, 15 - age // 32, 0, 13]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    ser = d.series.to_numpy()[r]
    race = dict(helper=a < b, incoming=b < a, neither=(a == 33) & (b == 33))
    tick = d.seconds.to_numpy()[r] * 64 - age
    order = np.lexsort((j, tick, rd))
    first = np.isin(np.arange(len(r)), order[np.unique(rd[order], return_index=True)[1]])
    key = np.unique(np.c_[j // 5, phase, alive, np.digitize(prev, [50, 100])], axis=0, return_inverse=True)[1].ravel()
    ref = pd.read_csv(OUT / "impactvalue.csv")
    match = pd.read_csv(OUT / "allyresult.csv")
    rows = []
    for split in ("teams", "maps"):
        state = np.load(OUT / f"impactvalue-{split}-local.npz")["state"]
        check = ref.query("split==@split and scope=='all' and model=='direct' and control=='state'").iloc[0]
        np.testing.assert_allclose(w @ ((all_y[: len(w)] - state) ** 2), check.brier + check.gain)
        p = state[take]
        residual = y - p
        for scope, m in dict(all=a > 0, first=first, lethal=left == 0, nonlethal=left > 0).items():
            for label, ctrl in [("helper", "incoming"), ("helper", "neither"), ("incoming", "neither")]:
                i = np.flatnonzero(m & race[label])
                q = np.flatnonzero(m & race[ctrl])
                for mode in ("raw", "bands"):
                    pairs = (rd[i, None] != rd[q]) & (key[i, None] == key[q])

                    def contrast(allow, i=i, q=q, mode=mode, pairs=pairs, p=p, residual=residual):
                        use = allow[i]
                        controls = allow[q]
                        if mode == "bands":
                            good = pairs & controls
                            use = use & good.any(1)
                            good = good[use]
                            if not use.any():
                                return None
                            wt = (good / good.sum(1, keepdims=True)).mean(0)
                        else:
                            if not use.any() or not controls.any():
                                return None
                            wt = controls / controls.sum()
                        u = i[use]
                        return dict(
                            n=len(u),
                            controls=(wt > 0).sum(),
                            rounds=np.unique(rd[u]).size,
                            rate=y[u].mean(),
                            reference=wt @ y[q],
                            forecast=p[u].mean(),
                            control_forecast=wt @ p[q],
                            death=(left[u] == 0).mean(),
                            control_death=wt @ (left[q] == 0),
                            diff=y[u].mean() - wt @ y[q],
                            residual_gap=residual[u].mean() - wt @ residual[q],
                        )

                    result = contrast(m)
                    if result is None:
                        continue
                    if mode == "bands" and scope in ("all", "first"):
                        target = match.query("scope==@scope and hp=='bands' and race==@label and control==@ctrl").iloc[
                            0
                        ]
                        np.testing.assert_allclose(result["diff"], target["diff"])
                    drops = [contrast(m & (ser != s)) for s in np.unique(ser)]
                    vals = [v["residual_gap"] for v in drops if v is not None]
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            mode=mode,
                            race=label,
                            control=ctrl,
                            **result,
                            omit_low=min(vals),
                            omit_high=max(vals),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allyseverity.csv", index=False)
    print(out.query("split=='maps' and race=='helper'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
