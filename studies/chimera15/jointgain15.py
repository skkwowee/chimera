"""Count series where probability forecasts for both movement and team change improve."""

import sys

import numpy as np
import pandas as pd
from actor15 import MODES as ACTORS
from candidate15 import construct
from clipmatch15 import MODES as CLIPS
from curriculum15 import MODES as CURRICULUM
from dense15 import MODES as DENSE
from factorstate15 import MODES as FACTORS
from health15 import MODES as HEALTH
from motiongain15 import motion
from movecontext15 import MODES as CONTEXT
from retrieval15 import MODES as RETRIEVAL
from sixscene15 import change, update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def main(study):
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(y, labels[: len(d)])
    states, idx = targets(frame, h, r)
    t = states[: len(d), :, 1]
    active = h[: len(d), -1, :, 5] > 0
    np.testing.assert_array_equal(t >= 0, active & (idx[: len(d), None] >= 0))
    use = (t > 0).any(1)
    assert (y[use] < 3).all()
    base = construct(m["candidate"])["both"]

    def losses(prefix, key):
        p = np.load(DEST / f"{prefix}-players-{key}.npy")
        _, move = motion(p, active, t)
        q = np.load(DEST / f"{prefix}-{key}.npy")[:, :, [0, 2]].sum(2)
        team = (change(update(base, q)) - (y != 1)) ** 2
        return np.stack((move, team), axis=1)

    control = losses("permutationbase", "partial")
    rows = []
    for key in dict(
        dense=DENSE,
        health=HEALTH,
        curriculum=CURRICULUM,
        factorstate=FACTORS,
        movecontext=CONTEXT,
        retrieval=RETRIEVAL,
        clipmatch=CLIPS,
        actor=ACTORS,
        compactactor=ACTORS,
    )[study]:
        gain = control - losses(study, key)
        for group, mask in [("linked", use), ("ten", use & active.all(1))]:
            w = weights(d[mask])
            weighted = gain[mask] * w[:, None]
            s = pd.DataFrame(weighted).groupby(d.series.to_numpy()[mask]).sum().to_numpy()
            assert len(s) == 16 and np.isfinite(s).all()
            np.testing.assert_allclose(s.sum(0), weighted.sum(0))
            rows.append(
                dict(
                    recipe=key,
                    group=group,
                    windows=mask.sum(),
                    series=len(s),
                    movement_gain=s[:, 0].sum(),
                    team_gain=s[:, 1].sum(),
                    movement_better=(s[:, 0] > 0).sum(),
                    team_better=(s[:, 1] > 0).sum(),
                    both=(s > 0).all(1).sum(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / f"{study}_jointgain.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
