"""Hiddenite. First forecast of a fatal first gun hit on ticks 129 to 320.

At the injury, score all living slots. Quiet requires no estimated
opposing screen and no personal gunfire or gun damage in the last
half second. Fragile restricts to current HP <=30. First alert per
list and round. Death before the window is a miss. Clean timing
measures personal quiet before the first hit window. All alerts
are retrospective spectator tools, development only.
"""

import numpy as np
import pandas as pd
from allanitescore16 import v
from hiddenitelate16 import load, target
from monaziteear16 import EARLY
from monazitenet16 import read as weapons
from prehnitescore16 import LAW, OUT, data, old, path, price, project, read


def calls():
    z = data()
    t = z["t"]
    p = read(z, "strict", "race", path)
    a = read(z, "strict", "factor", old)
    z["late"] = load(z, "strict")
    _, _, z["got"], z["fatal"], z["gap"] = target(t).transpose(2, 0, 1)
    z["p"] = p
    z["after"] = project(z, p, "factor")[0]
    z["item"] = weapons(t)[1][:, 1]
    table = price(z, "strict")[0]
    z["current"] = (p["count"] * table).sum(1)
    z["previous"] = (a["count"] * table).sum(1)
    with np.load(EARLY) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        z["shot"], z["hurt"] = f["event"][:, 0, :, :2].transpose(2, 0, 1)
    live = t["live"]
    team = np.arange(10) // 5
    cross = team[:, None] != team
    view = t["geom"][:, 3, :, :, 3].astype(bool)
    z["view"] = (view & cross).any(2)
    active = t["signal"][:, :, :4][:, :, :, [0, 2, 3]].any((2, 3))
    quiet = live & ~active & ~z["view"] & ~t["roles"][:, :, :2].any(2)
    z["edges"] = p["count"] @ LAW
    values = z["late"]["first"]
    label = z["fatal"].astype(bool)
    for key, cut, allow in [
        ("late", 0.08, live),
        ("quiet", 0.05, quiet),
        ("fragile", 0.08, live & (z["hp"] <= 0.30)),
    ]:
        q = np.where(allow, values, -1)
        prob = q.max(1)
        rows = np.flatnonzero(prob >= cut)
        ix = rows[v.first(z["r"][rows], t["clock"][rows], prob[rows])]
        j = q[ix].argmax(1)
        ok = label[ix, j]
        side = j // 5
        leadtime = z["gap"][ix, j]
        first = np.minimum.reduce([leadtime, z["shot"][ix, j], z["hurt"][ix, j]])
        assert ((leadtime[ok] > 128) & (leadtime[ok] <= 320)).all()
        prev = np.where(allow, z["late"]["direct"], -1)[ix].argmax(1)
        yield dict(
            prior=label[ix, prev],
            early=z["loss"][ix, j],
            key=key,
            cut=cut,
            rounds=len(np.unique(z["r"][allow.any(1)])),
            z=z,
            rows=ix,
            j=j,
            ok=ok,
            p=prob[ix],
            tick=leadtime,
            first=first,
            side=side,
            won=(z["y"][ix] > 0) == (side == 0),
            traded=z["labels"]["returned"][ix].any(1),
        )


def main():
    rows = []
    for g in calls():
        ok = g["ok"]
        tick = g["tick"][ok]
        rows.append(
            dict(
                task=g["key"],
                cut=g["cut"],
                eligible=g["rounds"],
                calls=len(ok),
                coverage=len(ok) / g["rounds"],
                hits=ok.sum(),
                false=(~ok).sum(),
                pred=g["p"].mean(),
                rate=ok.mean(),
                median=np.median(tick) / 64,
                clean_half=(g["first"][ok] >= 32).sum(),
                clean_second=(g["first"][ok] >= 64).sum(),
                prior=g["prior"].sum(),
                early=g["early"].sum(),
                trade_hits=g["traded"][ok].sum(),
                won_hit=g["won"][ok].sum(),
                won_miss=g["won"][~ok].sum(),
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "hiddenitecalls.csv", index=False, float_format="%.10f")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
