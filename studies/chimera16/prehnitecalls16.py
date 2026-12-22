"""Prehnite. When a side is likely to lose the exchange.

First forecast above a fixed cutoff in each development round. Favor
the side expected to suffer fewer new losses by tick 128. Also name
the most threatened player among those still alive and among those
who had no estimated enemy view or personal involvement. Report time
to first loss for team calls and named loss for personal calls. For
the quiet list also check whether the gun stayed quiet and the player
was unhurt for at least a second. Spectator-only replay filters.
"""

import numpy as np
import pandas as pd
from allanitescore16 import v
from monaziteear16 import EARLY
from monazitenet16 import read as weapons
from prehnitescore16 import LAW, OUT, data, old, path, price, project, read


def calls():
    z = data()
    t = z["t"]
    p = read(z, "strict", "race", path)
    a = read(z, "strict", "factor", old)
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
    loss = z["loss"].reshape(-1, 2, 5).sum(2)
    fewer = loss < loss[:, ::-1]
    z["edges"] = p["count"] @ LAW
    lead = z["edges"][:, [2, 0]]
    actual = z["loss"].astype(bool)
    for key, cut, allow, values, label in [
        ("edge", 0.60, np.ones_like(fewer), lead, fewer),
        ("risk", 0.70, live, p["death"], actual),
        ("quiet", 0.15, quiet, p["death"], actual),
    ]:
        q = np.where(allow, values, -1)
        prob = q.max(1)
        rows = np.flatnonzero(prob >= cut)
        ix = rows[v.first(z["r"][rows], t["clock"][rows], prob[rows])]
        j = q[ix].argmax(1)
        ok = label[ix, j]
        if key == "edge":
            side = j
            leadtime = np.where(live, t["dt"], 999)[ix].min(1)
            first = leadtime
        else:
            side = j // 5
            leadtime = t["dt"][ix, j]
            first = np.minimum.reduce([leadtime, z["shot"][ix, j], z["hurt"][ix, j]])
        assert ((leadtime[ok] > 0) & (leadtime[ok] <= 128)).all()
        yield dict(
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
                half=(tick >= 32).sum(),
                second=(tick >= 64).sum(),
                clean=(g["first"][ok] >= 64).sum() if g["key"] != "edge" else np.nan,
                trade_hits=g["traded"][ok].sum(),
                won_hit=g["won"][ok].sum(),
                won_miss=g["won"][~ok].sum(),
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "prehnitecalls.csv", index=False, float_format="%.10f")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
