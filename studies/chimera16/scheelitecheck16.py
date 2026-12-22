"""Scheelite. Is the closest rival plausibly threatening this player?

Count eligible races, unique first hit records and winning sides.
Facing requires a projected clear unsmoked ray within 30 degrees at
one of six samples through 1.5 seconds and a ready unflashed rival now.
Compare projections against frozen rays within those prefix strata.
Rays, proximity and readiness are estimates. Even the facing stratum
does not identify protection or intent. Development.
"""

import numpy as np
import pandas as pd
from benitoiteall16 import RAYS
from scheelitescore16 import OUT, SPLIT, read, record, setup, target


def danger(z, b, u):
    with np.load(RAYS) as f:
        np.testing.assert_array_equal(f["tick"], z["tick"])
        rays = f["rays"][u]
    n = len(u)
    row = np.arange(n)[:, None]
    a = b["rival"]
    order = z["order"][u]
    slot = order[row, a]
    self_slot = order % 5
    ray = rays[row, slot // 5, np.where(slot < 5, slot % 5, self_slot), np.where(slot < 5, self_slot, slot % 5)]
    light, smoke, aim = np.moveaxis(ray.astype("f"), -1, 0)
    x = z["pos"][u, 2][row, slot]
    ready = (x[..., 14] <= 0) & (x[..., 8] > 0) & (x[..., 9] == 0)
    clear = (light > 0) & (smoke == 0)
    watch = (aim >= np.exp(-30 / 18)) & clear & ready[..., None]
    return dict(
        facing=watch.any(-1),
        now=watch[..., 0],
        opening=~watch[..., 0] & watch.any(-1),
        blocked=~clear.any(-1),
        other=clear.any(-1) & ~watch.any(-1),
    )


def main():
    z, b, u, fr, use = setup()
    groups = danger(z, b, u)
    obs = target(b)[..., :4].sum(-1)
    own = b["win_t"][:, None] == (np.arange(10) < 5)
    rows = []
    for s in SPLIT:
        p = read(u, s, "clock")
        q = read(u, s, "still")

        def assess(prob, index=16):
            d = prob[..., index : index + 10] - obs
            score = (d * d).sum(-1) + d.sum(-1) ** 2
            return {k: (score * v * b["eligible"]).sum(1) for k, v in groups.items()}

        record(rows, s, fr, use, assess(p), dict(still=assess(q), head=assess(p, 26)))
        if s != "strict":
            continue
        for scope, take in use.items():
            for tag, v in groups.items():
                eligible = v & take[:, None] & b["eligible"]
                screen = eligible & b["y"][..., 2]
                i, j = np.where(screen)
                unique = np.unique(
                    np.c_[z["r"][u[i]], z["tick"][u[i]] + b["lag"][i, j], b["src"][i, j], b["rival"][i, j]], axis=0
                )
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        task=tag,
                        ref="count",
                        n=eligible.sum(),
                        screen=len(i),
                        unique=len(unique),
                        safe=b["y"][..., 3][screen].sum(),
                        late=b["y"][..., 4][screen].sum(),
                        conversion=b["y"][..., 5][screen].sum(),
                        wins=own[screen].sum(),
                        loss=b["y"][..., 0][eligible].sum(),
                        trade=b["y"][..., 7][eligible].sum(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scheelitecheck.csv", index=False, float_format="%.9f")
    print(df.query("scope=='all' and ref=='count'").to_string(index=False))


if __name__ == "__main__":
    main()
