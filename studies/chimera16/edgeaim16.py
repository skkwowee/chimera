"""Which member of an opposing pair would deal first firearm damage?

Fit direction on unique first hits only, then evaluate every T-CT pair
at every test clock. The conditional audit uses the true first pair
after prediction for diagnosis only. Compare player equipment, recent
cues and hypothetical side steps with the teammate attribution removed.
"""

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from edgepick16 import read, sides
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from scipy.special import expit


def direction(z, g):
    a, b = sides(z["state"])
    c, d = sides(z["cue"])
    left, right = sides(z["side"])
    forward, back = sides(z["forward"])

    def stack(*v):
        return np.stack(v, axis=2).astype("f")

    diff = a - b
    base = stack(
        a[:, :, 26],
        *[diff[:, :, k] for k in (2, 5, 7, 9, 11, 13, 18, 20, 22)],
        forward[:, :, 0] - back[:, :, 0],
        forward[:, :, 5] - back[:, :, 5],
        forward[:, :, 3] - back[:, :, 3],
        diff[:, :, 2] * a[:, :, 4],
    )
    ready = g["live"]
    idx = g["peer"]
    np.testing.assert_array_equal(idx, rotate(ready))

    def equip(m):
        i, j = np.indices((5, 5)).reshape(2, 25)
        r = np.arange(len(m))[:, None]
        gun = np.load(OUT / "readystate-local.npy", mmap_mode="r")[g["r"], -1]

        def participant(k):
            f = gun[r, m[:, k]]
            return np.stack(
                [f[:, :, 0] >= 4, f[:, :, 0] == 4, f[:, :, 2] > 0, f[:, :, 1] > 0, f[:, :, 0] == 1, f[:, :, 0] == 2],
                axis=2,
            ).astype("f")

        p, q = participant(i), participant(j + 5)
        return np.concatenate([p - q, stack(a[:, :, 2] * p[:, :, 0] - b[:, :, 2] * q[:, :, 0], diff[:, :, 24])], 2)

    changes = c - d
    cues = stack(*[changes[:, :, k] for k in (0, 2, 4, 6, 8, 10, 11)])
    lateral = stack(*[(left - right)[:, :, k] for k in (0, 2, 4, 8)])

    def join(*cols):
        return np.concatenate([base, *cols], axis=2)

    own = equip(np.broadcast_to(np.arange(10), idx.shape))
    return dict(
        base=base,
        equip=join(own),
        cue=join(own, cues),
        side=join(own, cues, lateral),
        peer=join(equip(idx), cues, lateral),
    )


def target(t):
    a, b = sides(t["top"])
    one = t["top"].sum(1) == 1
    return one, (a | b).argmax(1), a.any(1)


def run(x, t, tr, te):
    one, k, y = target(t)
    fit = tr & one
    model = fitlog(x[fit, k[fit]].astype(float), y[fit], 0.15)
    return expit(x[te] @ model.coef_[0] + model.intercept_[0])


def main():
    from commitwave16 import data

    d = development()[0]
    n = len(load_forecasts()[0])
    z, t = read()
    r = z["r"]
    g, _ = data()
    np.testing.assert_array_equal(r, g["r"])
    mats = direction(z, g)
    known, k, y = target(t)
    pred = {kk: np.zeros((len(r), 25)) for kk in mats}
    for a, b in partners(d, r, n, "both", True):
        for name, x in mats.items():
            pred[name][b] = run(x, t, a, b)
    assert all(((v > 0) & (v < 1)).all() for v in pred.values())
    np.savez(OUT / "edgeaim-local.npz", r=r, **pred)
    rows = []
    for scope, m in dict(
        all=known,
        core=known & (r < n),
        extra=known & (r >= n),
        late=known & (t["first"] > 64),
        hidden=known & ~z["state"][:, :, 13].any(1),
    ).items():
        f = d.iloc[r[m]]
        w = np.ones(len(f)) / len(f)
        for name, ref in [("equip", "base"), ("cue", "equip"), ("side", "cue"), ("side", "peer"), ("side", "base")]:
            p = pred[name][m, k[m]]
            q = pred[ref][m, k[m]]
            cost = (p - y[m]) ** 2
            v = (q - y[m]) ** 2 - cost
            rows.append(
                dict(
                    scope=scope,
                    model=name,
                    ref=ref,
                    n=len(f),
                    accuracy=((p >= 0.5) == y[m]).mean(),
                    brier=cost.mean(),
                    gain=v.mean(),
                    **compare(f, v, w),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "edgeaim.csv", index=False)


if __name__ == "__main__":
    main()
