"""Dioptase. At injury call a further HP loss with survival by two seconds.

First threshold crossing per round. Timed from first subsequent gun
damage where present. Empty timing for utility-only damage. No outcome
selection for calls. Development spectator forecasts only.
"""

import numpy as np
import pandas as pd
from allanitescore16 import v
from dioptasefit16 import path as where
from dioptasescore16 import OUT, base, data, path, price, project, read
from monaziteear16 import EARLY
from monazitenet16 import read as weapons


def calls():
    z = data()
    t = z["t"]
    p = read(z, "strict", "factor", path)
    old = read(z, "strict", "direct", path)
    z["p"] = p
    hp, w, s = project(z, p, "factor")
    z["after"] = hp
    table = price(z, "strict")[0]
    z["price"] = (table * p["count"]).sum(1)
    z["original"] = (table * read(z, "strict", "ready", base)["count"]).sum(1)
    z["item"] = weapons(t)[1][:, 1]
    with np.load(where("strict")) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        c = dict(f)
    with np.load(EARLY) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        z["shot"], z["hurt"] = f["event"][:, 0, :, :2].transpose(2, 0, 1)
    z["zone"] = s * c["access"]
    z["arrived"] = c["target"]
    z["near"] = c["current"]
    live = t["live"]
    for key, cut, allow in [
        ("wound", 0.35, live),
        ("helper", 0.25, live & ~t["roles"][:, :, :2].any(2)),
        ("approach", 0.18, live & ~c["current"] & (c["access"] > 0.3)),
    ]:
        q = np.where(allow, w, -1)
        score = q.max(1)
        rows = np.flatnonzero(score >= cut)
        ix = rows[v.first(z["r"][rows], t["clock"][rows], score[rows])]
        j = q[ix].argmax(1)
        other = np.where(allow, old["wound"], -1)[ix].argmax(1)
        y = z["wound"]
        yield dict(
            z=z,
            key=key,
            cut=cut,
            rounds=np.unique(z["r"][allow.any(1)]).size,
            rows=ix,
            j=j,
            ok=y[ix, j],
            prior=y[ix, other],
            p=score[ix],
            lead=z["hurt"][ix, j],
            shot=z["shot"][ix, j],
            death=z["loss"][ix, j] > 0,
            won=(z["y"][ix] > 0) == (j < 5),
        )


def main():
    out = []
    for g in calls():
        ok = g["ok"]
        lead = g["lead"][ok]
        valid = lead <= 128
        out.append(
            dict(
                task=g["key"],
                threshold=g["cut"],
                eligible=g["rounds"],
                calls=len(ok),
                coverage=len(ok) / g["rounds"],
                hits=ok.sum(),
                miss=(~ok).sum(),
                pred=g["p"].mean(),
                rate=ok.mean(),
                old=g["prior"].sum(),
                died=g["death"].sum(),
                timed=valid.sum(),
                median=np.median(lead[valid]) / 64,
                half=(valid & (lead >= 32)).sum(),
                second=(valid & (lead >= 64)).sum(),
                before_shot=(valid & (lead >= 64) & (g["shot"][ok] >= 64)).sum(),
                won=g["won"][ok].sum(),
            )
        )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "dioptasecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
