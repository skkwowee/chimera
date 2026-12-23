"""Preplant approach forecast at +16. Compare coordinated movement with
teammate lines toward the same defenders. Rotate living non-focal T slots
or CT slots before matching lines, leaving candidate and route totals fixed.
Development spectator geometry cannot establish awareness or intent.
"""

import numpy as np
import pandas as pd
from crocoitemapentry16 import approach, at, degrees, development, events, g, m, plans, prepare, rays, refresh, sample
from crocoitemapsitenet16 import cohort, inventory
from seleniteview16 import roll


def designs(d, z, r, u, s, base):
    n = len(r)
    k = np.arange(n)
    a = at(z, 16)[r]
    prev = at(z, -16)[r]
    live = a[:, :, 5] > 0
    other = live.copy()
    other[k, u] = False
    partner = other[:, :5]
    peer = roll(other)
    kit = inventory(z)[np.searchsorted(np.flatnonzero(cohort(z)), r)]
    holder = kit[:, :5, 0] > 0
    core = np.c_[base, holder[k, u], kit[k, u, 12] == 3]

    def route(p):
        out = approach(d, dict(x=np.repeat(p[:, None], 2, axis=1), r=z["r"][r], live=live))
        return out[k, :, s, 0]

    now = route(a)
    change = now - route(prev)
    own = change[k, u]
    progress = change[:, :5] * partner
    reach = now[:, :5] * partner
    gap = np.linalg.norm(a[:, :5, :3] - a[k, u, None, :3], axis=2)
    near = np.exp(-gap / 700) * partner
    signals = events(z)
    movement = np.c_[
        near.max(1),
        near.sum(1),
        progress.max(1),
        progress.sum(1),
        (progress * near).sum(1),
        progress.sum(1) * own,
        (reach * near).max(1),
        (reach * holder).max(1),
        (progress * holder).sum(1),
        (signals("shot", -16, 16)[r, :5] * near).sum(1),
        (signals("step", -16, 16)[r, :5] * near).sum(1),
    ]

    def angles(p, v):
        ang = np.exp(-degrees(p) / 12)
        sight = v[:, :5, 5:, 0] & live[:, :5, None] & live[:, None, 5:]
        pressure = sight * ang[:, :5, 5:] * (p[:, :5, 14, None] <= 0)
        danger = sight[k, u] * ang[k, 5:, u] * (p[:, 5:, 14] <= 0)
        return sight, pressure, danger

    current = angles(a, refresh(z)[r, 1])
    past = angles(at(z, -1)[r], rays(z)[r, 2])

    def cover(mode):
        sight, pressure, danger = past if mode == "past" else current
        q = peer[:, :5] if mode == "wrong_t" else np.arange(5)[None, :]
        j = peer[:, 5:] - 5 if mode == "wrong_ct" else np.arange(5)[None, :]

        def reindex(x):
            return x[k[:, None, None], q[:, :, None], j[:, None, :]] * partner[:, :, None]

        line = reindex(sight)
        fire = reindex(pressure)
        exposed = sight[k, u, None, :]
        threat = danger[:, None, :]

        def strongest(*v):
            return np.column_stack([x.max(axis=(1, 2)) for x in v])

        return np.c_[
            line.any(2).sum(1),
            fire.sum((1, 2)),
            strongest(
                line * near[:, :, None],
                fire * near[:, :, None],
                fire * reach[:, :, None],
                fire * progress[:, :, None],
                line * exposed,
                fire * exposed,
                line * threat,
                fire * threat,
                line * now[:, None, 5:],
                fire * now[:, None, 5:],
            ),
        ]

    out = dict(base=core, movement=np.c_[core, movement], still=np.c_[core, cover("full")])
    for name in ("full", "wrong_t", "wrong_ct", "past"):
        out[name] = np.c_[core, movement, cover(name)]
    return out


def main():
    d, z = development()[0], sample()
    r, u, s, arms, y, _ = prepare(d, z)
    xx = designs(d, z, r, u, s, arms["full"])
    n = len(z["r"])
    size = np.bincount(r, minlength=n)
    units = plans(z, size > 0)

    def aggregate(loss):
        return np.column_stack([np.bincount(r, weights=a, minlength=n) for a in loss.T]) / size.clip(1)[:, None]

    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        preds = {}
        for name, x in xx.items():
            if split != "strict" and name in ("past", "still"):
                continue
            assert np.isfinite(x).all()
            p = np.zeros_like(y)
            for tr, te in zip(*cv, strict=True):
                h, t = tr[r], te[r]
                train, st = m.transform(x, h)
                coef = np.column_stack([m.logistic(train, w[h], penalty=65) for w in y.T])
                p[t] = m.expit(st(x[t]) @ coef)
            preds[name] = p
        for scope, (rr, reduce) in units.items():
            err = {k: reduce(aggregate((p - y) ** 2)) for k, p in preds.items()}
            for k, v in err.items():
                if k != "full":
                    g.summarize(
                        rows,
                        d.iloc[rr].reset_index(drop=True),
                        "cover",
                        split,
                        scope,
                        k + "_vs_full",
                        ["t128", "t256"],
                        v,
                        err["full"],
                    )
            g.summarize(
                rows,
                d.iloc[rr].reset_index(drop=True),
                "cover",
                split,
                scope,
                "base_vs_movement",
                ["t128", "t256"],
                err["base"],
                err["movement"],
            )
            if scope == "round":
                print(split, len(rr), {k: v.mean(0).round(6).tolist() for k, v in err.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepathcover.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
