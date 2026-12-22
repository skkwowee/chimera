"""Xenotime. Revisit the same first alerts with another assignment.

Each round stops at the first 20 percent named intervention forecast
from the selection model. At that same pause compare the new ranking
and calibration, without filtering on the second model's confidence.
Lead ends at either marked player's next firearm discharge or opposing
gun damage including encounters outside the selection. A second pass
restricts the initial selection to pairs with neither in the prior
32 ticks. Coverage counts the full round sample in both cases.
All first-hit observations are checked against Wavellite and all
first-action times against Unakite. Development only.
"""

import numpy as np
import pandas as pd
from unakitescore16 import contacts
from xenotimescore16 import (
    OUT,
    SPLITS,
    assignment_inputs,
    bootstrap,
    development,
    external,
    first,
    focus,
    load,
    read,
    roles,
    targets,
)


def main():
    z, _ = load()
    t = targets(z)
    a, d = focus(z, t)
    role = assignment_inputs(a, d)["role"]
    frame = development()[0]
    prev, nextact = contacts(z)
    active = z["active"]
    np.testing.assert_array_equal(np.minimum(t["shots"], t["lag"])[active], nextact[active])
    rows = []
    for s in SPLITS:
        bank = {}
        for k in ["react", "direct", "base"]:
            i, p, _ = read(z, s, k)
            bank[k] = roles(z, d, i, p).sum((1, 3))
        bank["wavellite"] = external(z, d, i, s, role)
        h = z["i"][i]
        b = d["b"][i]
        r = z["r"][i]
        pick = {k: 5 * (h // 5) + p.argmax(1) for k, p in bank.items()}
        right = {k: ((x == d["who"][i]) & d["y"][i]) for k, x in pick.items()}
        early = {k: np.minimum(nextact[i, b], nextact[i, x]) for k, x in pick.items()}
        for selector in ("react", "wavellite"):
            q = bank[selector].max(1)
            for quiet in (False, True):
                ok = d["eligible"][i] & (q >= 0.2)
                if quiet:
                    ok &= ~(prev[i, b] | prev[i, pick[selector]])
                g = np.flatnonzero(ok)
                j = g[first(r[g], z["tick"][i[g]], q[g])]
                assert len(j) == len(np.unique(r[j]))
                stat = bootstrap(frame, r[j])
                for k, p in bank.items():
                    pos = right[k][j]
                    lead = early[k][j[pos]]
                    score = p.max(1)[j]
                    role_id = pick[k][j]
                    original = bank[selector].max(1)[j]
                    base = right[selector][j]
                    assert d["mates"][i[j], role_id].all()
                    diff = pos.astype(float) - base
                    val = stat(diff)
                    rows.append(
                        dict(
                            split=s,
                            selector=selector,
                            quiet=int(quiet),
                            model=k,
                            n=len(j),
                            rounds=len(np.unique(r)),
                            hit=pos.sum(),
                            false=(~pos).sum(),
                            same=(role_id == pick[selector][j]).sum(),
                            won=(diff > 0).sum(),
                            lost=(diff < 0).sum(),
                            rate=pos.mean(),
                            mean=score.mean(),
                            brier=((pos - score) ** 2).mean(),
                            prior=((base - original) ** 2).mean(),
                            half=(lead >= 32).sum(),
                            one=(lead >= 64).sum(),
                            median=np.median(lead) / 64,
                            **val,
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "xenotimecalls.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and quiet==0").to_string(index=False))


if __name__ == "__main__":
    main()
