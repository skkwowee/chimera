"""Development-only conversion forecast issued at the first observed opening, after the wound."""

from functools import partial

import numpy as np
import pandas as pd
from competition16 import degrees
from crocoiteeuclaseaixopening16 import OUT, audit, compare, fit, folds, main, rounds
from crocoiteeuclasequiverally16 import next_damage
from rippleflash16 import ROOT, clock


def detail(b, d, index, a, i, j, r, t, h, v, seen, features, core, near, speed, targets, earliest):
    times = np.stack([next_damage(a, i, np.full_like(j, s), j) for s in range(10)], 1)
    hit = times.min(1)
    when = np.where(seen.any(1), seen.argmax(1) * 8, 9999)
    take = when < hit[h]
    h, v, when = h[take], v[take], when[take]
    u = j[h]
    tick = t[h] + when
    first = t[h] == earliest[r[h]]
    r = r[h]
    row = np.arange(len(h))
    y = (times[h, v] == hit[h]) & (hit[h] <= 128)
    assert len(h) == 361 and y.sum() == 103
    pose = np.zeros((len(h), 2, 10, 14), "f")
    for rid, start, _, frames, _ in rounds(d):
        ids = np.flatnonzero(r == rid)
        offset = tick[ids, None] - start + np.array([-8, 0])
        f = frames[offset]
        pose[ids, :, :, :5] = f[:, :, :, 2:7]
        pose[ids, :, :, 5] = f[:, :, :, 0]
        pose[ids, :, :, 11] = f[:, :, :, 7]
    now = pose[:, 1]
    assert (now[row, v, 5] > 0).all() and (now[row, u, 5] > 0).all()
    archive = np.vstack([np.load(ROOT / f"{s}_{m}.npy") for s, m in d.groupby(["series", "demo"]).indices])
    duration, age, _, _ = clock(dict(r=r, tick=tick + 1), archive, 0)
    flash = (duration - age / 64).clip(0, 1)
    angle = degrees(now)
    old = degrees(pose[:, 0])

    def focus(x):
        return np.exp(-x / 12)

    gap = np.linalg.norm(now[row, v, :3] - now[row, u, :3], axis=1)
    movement = np.linalg.norm(now[:, :, :3] - pose[:, 0, :, :3], axis=2)
    state = np.c_[
        when / 64,
        u // 5,
        now[row, u, 5] / 100,
        now[row, v, 5] / 100,
        np.log1p(gap),
        movement[row, u] / 32,
        movement[row, v] / 32,
    ]
    attacker = focus(angle[row, v, u])
    defender = focus(angle[row, u, v])
    both = np.c_[state, attacker, defender]
    models = dict(
        state=state,
        aim=np.c_[state, attacker],
        reverse=np.c_[state, defender],
        both=both,
        old=np.c_[state, focus(old[row, v, u]), focus(old[row, u, v])],
        flash=np.c_[both, flash[row, v], flash[row, u]],
    )
    print("flash", sum(flash[row, v] > 0), sum(flash[row, u] > 0))
    rows = []
    alerts = []
    for k, tr, te in folds(b, np.array([index[rid] for rid in r])):
        assert not tr[te, row].any()
        w = tr.astype("f") / np.bincount(r)[r].astype("f")
        pred = {name: fit(x, y, w, te) for name, x in models.items()}
        vals = {name: np.c_[(p - y) ** 2, -np.log(np.where(y, p, 1 - p).clip(1e-8))] for name, p in pred.items()}
        for scope, mask in dict(all=h >= 0, first=first).items():
            compare(
                rows,
                d,
                r,
                mask,
                0,
                scope,
                k[:-1],
                vals,
                [
                    ("aim", "state"),
                    ("aim", "reverse"),
                    ("both", "aim"),
                    ("both", "state"),
                    ("both", "old"),
                    ("flash", "both"),
                ],
                ["brier", "log"],
            )
            if k == "strict_":
                for model in ("aim", "both"):
                    p = pred[model]
                    for threshold in (0, 0.5, 0.7):
                        flag = mask & (p >= threshold)
                        correct = flag & y
                        alerts.append(
                            dict(
                                scope=scope,
                                model=model,
                                threshold=threshold,
                                eligible=mask.sum(),
                                positives=sum(y & mask),
                                alerts=flag.sum(),
                                hits=correct.sum(),
                                mean=p[flag].mean(),
                                median_ticks=np.median((hit[h] - when)[correct]),
                            )
                        )
                    if scope == "first" and model == "aim":
                        for select in (mask & y, mask & ~y):
                            z = np.argmax(np.where(select, p, -1))
                            print("example", r[z], tick[z], u[z], v[z], p[z], times[h[z], v[z]] - when[z])
    pd.DataFrame(alerts).to_csv(OUT / "crocoiteeuclaseaixconvertrates.csv", index=False, float_format="%.10f")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixconvert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(partial(audit, detail=detail))
