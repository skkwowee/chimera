"""Do opponent emissions forecast a new shot? Development spectators.
Refit exclusively on living players with no logged shots or HP loss
in the last two seconds. Exclude demos lacking the player sound stream.
Hold own steps and geometry fixed. Reassign the full exposure history
to a living teammate. Evaluate also without a current open enemy ray.
"""

import numpy as np
import pandas as pd
from fusebehavior16 import features, labels
from fusepush16 import events
from fuserisk16 import sets
from gapdouble16 import setup
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from recoverrace16 import binary


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, t, _, live, models, _ = features()
    shooting = labels(r, t)[:, :, 2]
    ev = events(d)
    with np.load(OUT / "fusepulse-local.npz") as z:
        cue = z["cues"]
        wall = z["wall"] & ~z["smoke"]
    side = np.arange(10) // 5
    open_ray = (wall & (side[:, None] != side) & live[:, None]).any(2)
    available = np.array([ev[j][2] for j in r])
    quiet = live & (cue[:, :, :, 0].sum(1) == 0) & (cue[:, :, :, 2].sum(1) == 0) & available[:, None]
    i, j = np.where(quiet)
    y = shooting[i, j]
    peer = rotate(live)[i, j]

    def read(cols, slot):
        return np.log1p(cue[i, :, slot, cols].reshape(len(i), -1))

    def join(*args):
        return np.column_stack(args)

    own = join(models["sight"][i, j], read(1, j))
    pool = join(own, read(slice(5, 7), j))
    here = read(slice(3, 5), j)
    remote = read(slice(3, 5), peer)
    forms = dict(
        own=own,
        pool=pool,
        step=join(pool, here[:, 1::2]),
        gun=join(pool, here[:, 0::2]),
        full=join(pool, here),
        other=join(pool, remote),
        older=join(pool, here[:, :4]),
        newer=join(pool, here[:, 4:]),
    )
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r[i] >= n) == (split == "extra")
        pred = {k: np.full(len(i), np.nan) for k in forms}
        for a, b in sets(d, n, r, split):
            for k, x in forms.items():
                pred[k][b[i]] = binary(x, y, a[i], b[i])
        assert all(np.isfinite(v[use]).all() for v in pred.values())
        for scope, mask in dict(all=use, blocked=use & ~open_ray[i, j], peers=use & (peer != j)).items():
            diff = setup(d, r[i[mask]])
            truth = y[mask]
            loss = {k: (v[mask] - truth) ** 2 for k, v in pred.items()}
            for k, v in pred.items():
                row = dict(
                    split=split,
                    scope=scope,
                    model=k,
                    n=len(truth),
                    events=truth.sum(),
                    rate=truth.mean(),
                    forecast=v[mask].mean(),
                    brier=loss[k].mean(),
                )
                for ref in ("own", "pool", "other", "older", "gun"):
                    row.update({ref + "_" + f: g for f, g in diff(loss[ref] - loss[k]).items()})
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusefresh.csv", index=False)
    print(
        out.query("model=='full'")[
            [
                "split",
                "scope",
                "n",
                "rate",
                "brier",
                "own_gain",
                "own_low",
                "own_high",
                "pool_gain",
                "other_gain",
                "other_low",
                "other_high",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
