"""Jadeite. Does the death gap persist away from 30 degrees?

Exactly two threats in the angular bins. Include separately
thresholded groups and the projection overlap subsets. Use
affected player's team for observer win rates. Compare selective
replacements in the injury path law under frozen round prices.
Wide applies Angle only to current wide threats. More includes
all multiple threats. Soon also includes projected overlap. These
development comparisons were motivated by earlier results.
"""

import numpy as np
import pandas as pd
from aegirinescore16 import exposure
from enstatitefan16 import geometry
from jadeitescore16 import (
    OLD,
    OUT,
    SAVE,
    assess_one,
    bank,
    collect,
    context,
    development,
    forecasts,
    injury,
    label,
    loadkit,
    read,
    selected,
    subsets,
    terms,
    truth,
)


def bins(z, m, mask):
    r = exposure(z, bank(z), loadkit(z))[0][m]
    ok = r[:, :, :, None] & r[:, :, None, :] & ~np.eye(5, dtype=bool)
    dot = geometry(z)[m]
    extent = np.rad2deg(np.arccos(np.where(ok, dot, 1).min((2, 3))))
    np.testing.assert_array_equal(extent >= 30, mask["wide"])
    out = {
        "two_" + str(a): mask["two"] & (extent >= a) & (extent < b) for a, b in ((0, 15), (15, 30), (30, 60), (60, 181))
    }
    out.update({"spread_" + str(a): mask["two"] & (extent >= a) for a in (15, 30, 45, 60)})
    for a in ("wide", "tight"):
        for b in ("broken", "persist"):
            out[a + "_" + b] = mask["two"] & mask[a] & mask[b]
    out.update({k: mask[k] for k in ("cross", "persist", "broken", "forming", "three", "wide_two", "tight_two")})
    return out


def main():
    z = read()
    m = z["dt"] == 16
    mask = subsets(z, m)
    sets = bins(z, m, mask)
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    dead = terms(collect(truth(z))[m, :, :31])["death"]
    win = z["win"][m].astype(float)
    team = np.eye(36)[label(z, *injury(z)[:2])[0][m]]

    def perspective(p):
        return np.where(np.arange(10) < 5, 1 - p[:, None], p[:, None])

    rows = []
    for s in ("strict", "teams", "maps"):
        raw = forecasts(z, m, s)
        cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
        with np.load(SAVE) as f:
            rates = f[s + "_base_rates"]
        q = {k: v.astype(float) for k, v in raw.items()}
        wide = mask["wide"]
        more = mask["cross"]
        for name, h in (("wide", wide), ("more", more), ("soon", more | mask["forming"])):
            q[name] = np.where(h[..., None], q["angle"], q["augite"])
        q["half"] = (q["angle"] + q["augite"]) / 2
        joint = {k: context(v, cross)[2] for k, v in q.items()}
        odds = {k: (v * rates).sum(1) for k, v in joint.items()}
        death = {k: terms(v[:, :, :31])["death"] for k, v in q.items()}
        for tag, h in sets.items():
            i, j = np.where(h)
            if not len(i):
                continue
            for key in raw:
                y = dead[i, j]
                p = death[key][i, j]
                rows.append(
                    dict(
                        split=s,
                        scope="actor",
                        task=tag,
                        model=key,
                        n=len(i),
                        rounds=len(np.unique(here["r"][i])),
                        series_n=fr.iloc[i].series.nunique(),
                        deaths=y.sum(),
                        win=perspective(win)[i, j].mean(),
                        estimated=perspective(odds[key])[i, j].mean(),
                        observed=y.mean(),
                        forecast=p.mean(),
                        score=np.mean((p - y) ** 2),
                    )
                )
        for tag, h in (("live", mask["live"]), ("cross", more), ("wide", wide), ("soon", more | mask["forming"])):
            for task, y, p in (("team", team, joint), ("win", win, odds)):
                assess_one(rows, here, fr, s, h.any(1), tag, task, y, p, "augite")
        print(s, {k: round(float(np.mean((p - win) ** 2)), 8) for k, p in odds.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "jadeitegate.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
