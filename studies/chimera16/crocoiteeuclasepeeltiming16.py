"""Observed sequence counts. Overlapping exposures are retained.
A teammate kill is not assumed to have saved a player."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoiteeuclasepeelresponse16 import PAIRS, targets


def flags(a):
    support = a["support"] > 0
    usable = a["loaded_ally"][:, :, None] & (a["wait_ally"][:, :, None] <= np.arange(4) * 16 + 8)
    sight = support.any((1, 2))
    armed = (support & usable).any((1, 2))
    focus = ((a["focus"] > np.exp(-15 / 12)) & usable).any((1, 2))
    return dict(
        all=a["q"] >= 0,
        none=~sight,
        sight=sight,
        blocked=sight & ~armed,
        armed=armed,
        focus=focus,
        late=armed & ~(support & usable)[:, :, 0].any(1),
    )


def limited(a):
    return ~a["loaded"] | (a["wait"] > 16)


def main():
    rows = []
    with np.load(PAIRS) as a:
        y = targets(a).sum(1)
        q = a["q"]
        ix = a["ix"]
        r = a["r"]
        active = a["incoming"][:, 0] > 0
        lock = limited(a)
        danger = a["loaded_enemy"] & (a["wait_enemy"] <= 8)
        hit = a["hit_ally"].min(1)
        enemy = a["hit_enemy"]
        death = a["kill_enemy"]
        ally = a["kill_ally"].min(1)
        data = flags(a)
        for scope, sel in dict(
            all=q >= 0,
            now=active,
            limited=lock,
            open=~lock,
            race=lock & danger,
            mutual=active & (a["returning"][:, 0] > 0),
        ).items():
            for name, mask in data.items():
                m = sel & mask
                if not m.any():
                    continue
                rows.append(
                    dict(
                        scope=scope,
                        cover=name,
                        n=m.sum(),
                        rounds=len(np.unique(q[m])),
                        clocks=len(np.unique(r[m])),
                        players=len(np.unique(ix[m])),
                        help=(hit[m] <= 64).sum(),
                        first=((hit[m] < enemy[m]) & (hit[m] <= 64)).sum(),
                        enemy=(enemy[m] <= 64).sum(),
                        death=(death[m] <= 64).sum(),
                        all_death=a["actor_y"][m, 1].sum(),
                        kill_self=(a["kill_self"][m] <= 64).sum(),
                        kill_ally=(ally[m] <= 64).sum(),
                        trade=y[m, 5].sum(),
                        survive=y[m, 6].sum(),
                        prevent=y[m, 3].sum(),
                        mean_loss=a["actor_y"][m, 2].mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepeeltiming.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
