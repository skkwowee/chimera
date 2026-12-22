"""Wavellite. Predict the first fight with a server-wide lead.
Integrate outcomes from both quiet and active branches. Rank first
alerts within a round with no eligibility condition on future activity.
Use Variscite Gate's original pair-specific probability unchanged
as a deliberately different warning rule on this stricter target.
All frozen probability comparisons use Before. Development only.
"""

import numpy as np
import pandas as pd
from variscitegate16 import path as gate
from variscitescore16 import (
    OUT,
    REV,
    SPLITS,
    K,
    V,
    bootstrap,
    compare,
    contacts,
    development,
    first,
    load,
    read,
    scores,
    targets,
    unordered,
)
from wavellitehush16 import MAIN, TEST, path, update


def main():
    z, _ = load()
    t = update(z, targets(z))
    d = development()[0]
    recent, future = contacts(z)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    leadtime = t["lag"].copy()
    for j in np.flatnonzero(t["phase"] == 2):
        _, tick, a, _, w, k, _ = ev[lo[j] : hi[j]].T
        dt = tick - z["tick"][j]
        shot = (dt > 0) & (k == 2) & (w > 0) & (a >= 0)
        leadtime[j] = dt[shot].min(initial=leadtime[j])
    rows = []
    alerts = []
    for s in SPLITS:
        i, ref, _ = read(z, s, "before", path)
        pool = {}
        phase = t["phase"][i]
        e = t["edge"][i].clip(max=49)
        r = z["r"][i]
        for key in MAIN + ("gate",) + (TEST if s == "strict" else ()):
            j, p, w = read(z, s, key, gate if key == "gate" else path)
            np.testing.assert_array_equal(j, i)
            pool[key] = scores(z, t, i, p, w, ref)
            pair = p[:, 2].sum(-1)
            for mode in ("pair", "fight"):
                a = pair if mode == "pair" else unordered(pair)
                correct = (e == a.argmax(1)) | ((mode == "fight") & (REV[e] == a.argmax(1)))
                yes = (phase == 2) & correct
                prob = a.max(1)
                for cut in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
                    ids = np.flatnonzero(prob >= cut)
                    if not len(ids):
                        continue
                    g = ids[first(r[ids], z["tick"][i[ids]], prob[ids])]
                    if len(g) < 10:
                        continue
                    h = g[yes[g]]
                    stat = bootstrap(d, r[g])(yes[g].astype(float))
                    local = (future[i, V[e]] >= 64) & (future[i, K[e]] >= 64)
                    lead = leadtime[i[h]]
                    assert (lead >= 64).all()
                    alerts.append(
                        dict(
                            split=s,
                            mode=mode,
                            cut=cut,
                            key=key,
                            eligible=len(np.unique(r)),
                            n=len(g),
                            forecast=prob[g].mean(),
                            rate=yes[g].mean(),
                            low=stat["low"],
                            high=stat["high"],
                            hits=len(h),
                            false=len(g) - len(h),
                            early=(future[i[g]].min(1) < 64).sum(),
                            other=((phase[g] == 1) & correct[g] & local[g]).sum(),
                            damage=np.median(t["lag"][i[h]]) / 64 if len(h) else np.nan,
                            lead=np.median(lead) / 64 if len(h) else np.nan,
                        )
                    )
        cases = [("before", k) for k in ("after", "gate") + (TEST if s == "strict" else ())]
        compare(rows, d, z, t, i, s, pool, cases, recent)
    df = pd.DataFrame(rows + alerts)
    df.to_csv(OUT / "wavellitestage.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='clean'").to_string(index=False))


if __name__ == "__main__":
    main()
