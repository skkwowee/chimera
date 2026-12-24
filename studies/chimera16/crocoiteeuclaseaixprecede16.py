"""Same-opponent opening before first firearm damage. Future rays are labels only."""

from functools import partial

import numpy as np
import pandas as pd
from crocoiteeuclaseaixopening16 import OUT, audit, compare, fit, folds, main
from crocoiteeuclasequiverally16 import next_damage


def detail(b, d, index, a, i, j, r, t, h, v, seen, features, core, near, speed, targets, earliest):
    times = np.stack([next_damage(a, i, np.full_like(j, s), j) for s in range(10)], 1)
    hit = times.min(1)
    np.testing.assert_array_equal(hit <= 128, targets["hit"])
    direct = times[h, v]
    opened = seen.any(1)
    when = np.where(opened, seen.argmax(1) * 8, 9999)
    match = (direct == hit[h]) & (hit[h] <= 128) & targets["other"][h]
    ordered = match & (when < direct)

    def anypair(mask):
        return np.bincount(h, mask, minlength=len(i)) > 0

    print(
        "overlap, same, ordered",
        sum(anypair(opened) & targets["other"]),
        anypair(match & opened).sum(),
        anypair(ordered).sum(),
    )
    records = []
    for scope, take in dict(all=h >= 0, first=t[h] == earliest[r[h]]).items():
        for name, flag in dict(
            open=opened, prehit=opened & (when < hit[h]), projected=features[:, 0].any(1), reverse=features[:, 1].any(1)
        ).items():
            alert = flag & take
            correct = alert & ordered
            lead = direct[correct] - (when[correct] if name in ("open", "prehit") else 0)
            records.append(
                dict(
                    scope=scope,
                    signal=name,
                    pairs=take.sum(),
                    positives=sum(ordered & take),
                    alerts=alert.sum(),
                    correct=correct.sum(),
                    median_ticks=np.median(lead) if lead.size else np.nan,
                )
            )
    for select in (ordered, opened & (when < hit[h]) & ~ordered):
        ids = np.flatnonzero(select & features[:, 0].any(1) & (t[h] == earliest[r[h]]))
        if len(ids):
            z = ids[0]
            print(
                "example r tick helper enemy opening firsthit direct",
                r[h[z]],
                t[h[z]],
                j[h[z]],
                v[z],
                when[z],
                hit[h[z]],
                direct[z],
            )
    print(pd.DataFrame(records))
    pd.DataFrame(records).to_csv(OUT / "crocoiteeuclaseaixprecederates.csv", index=False)
    base = np.c_[core[h], near, speed]
    designs = dict(base=base, forward=np.c_[base, features[:, 0]], reverse=np.c_[base, features[:, 1]])
    y = dict(ordered=ordered, firsthit=match, open=opened)
    rows = []
    for k, tr, te in folds(b, np.array([index[rid] for rid in r[h]])):
        assert not tr[te, np.arange(len(h))].any()
        w = tr.astype("f") / np.bincount(r[h])[r[h]].astype("f")
        vals = {
            tag: np.stack([(fit(x, label, w, te) - label) ** 2 for label in y.values()], 1)
            for tag, x in designs.items()
        }
        for scope, take in dict(all=h >= 0, first=t[h] == earliest[r[h]]).items():
            compare(rows, d, r[h], take, 0, scope, k[:-1], vals, [("forward", "base"), ("forward", "reverse")], list(y))
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixprecede.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(partial(audit, detail=detail))
