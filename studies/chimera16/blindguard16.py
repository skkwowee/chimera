"""Do teammates facing the specific unseen threat improve a historical round forecast?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from retaliatescore16 import evaluate
from routeeconomy16 import features
from social16 import peer_index


def main(parts=False, diagnostic=None):
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    view = np.load(OUT / "pastview-local.npz")["possible"]
    s = np.arange(10)
    opposing = s[:, None] // 5 != s // 5
    r, t, e, a = np.where(view[:, -5:] & ~view[:, -5:].swapaxes(2, 3) & opposing)
    t = t + 4
    live = h[:, -9:, :, 5] > 0
    assert live[r, t, e].all() and live[r, t, a].all()
    ally = (s // 5 == a[:, None] // 5) & (s != a[:, None]) & live[r, t]
    good = ally.any(1)
    r, t, e, a, ally = (v[good] for v in (r, t, e, a, ally))
    peer = peer_index(live[r, t])[np.arange(len(r)), e]
    swap = e != peer
    x = h[r, t + 8]
    idx = np.arange(len(r))
    sign = np.where(a < 5, 1.0, -1.0)

    def yawerr(pos, observer, target):
        v = pos[idx, target, :2] - pos[idx, observer, :2]
        return abs((np.degrees(np.arctan2(v[:, 1], v[:, 0])) - pos[idx, observer, 3] + 180) % 360 - 180)

    enemy_error = yawerr(x, e, a)
    danger = enemy_error <= 15
    distance = np.linalg.norm(x[idx, a, :3] - x[idx, e, :3], axis=1)

    def coverage(target, frame):
        z = h[r, frame + 8]
        v = z[idx, target, None, :2] - z[:, :, :2]
        err = abs((np.degrees(np.arctan2(v[:, :, 1], v[:, :, 0])) - z[:, :, 3] + 180) % 360 - 180)
        seen = view[r, frame, :, target] & ally
        ready = seen & (err <= 15)
        hidden = ready & ~view[r, frame, target, :]
        return seen.any(1), ready.any(1), hidden.any(1), np.where(seen, err, 360).min(1) < enemy_error

    seen, ready, hidden, faster = coverage(e, t)
    rot_sight, rotated, _, rot_fast = coverage(peer, t)
    _, lag, _, _ = coverage(e, t - 2)
    _, prev, _, _ = coverage(e, t - 1)
    # Count how many helpers are oriented at any visible enemy, regardless of identity.
    who, b, j = np.where(view[r, t] & ally[:, :, None] & (s // 5 == e[:, None] // 5)[:, None, :])
    delta = x[who, j, :2] - x[who, b, :2]
    angle = abs((np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) - x[who, b, 3] + 180) % 360 - 180)
    pooled = np.bincount(who[angle <= 15], minlength=len(r)) > 0
    assert not (ready & ~pooled).any()

    def pack(*fields):
        out = np.zeros((len(d), len(fields)))
        np.add.at(out, r, np.column_stack(fields) * sign[:, None] / 5)
        return out

    state, pre = features(d, h)
    base = np.c_[
        state["clock_linear"],
        pack(
            np.ones(len(r)),
            danger,
            np.exp(-distance / 700),
            x[idx, e, 5] / 100,
            x[idx, a, 5] / 100,
            ally.sum(1) / 4,
            t == 8,
            swap,
        ),
    ]
    total = (view[r, t] & ally[:, :, None] & (s // 5 == e[:, None] // 5)[:, None, :]).sum((1, 2))
    count = np.bincount(who[angle <= 15], minlength=len(r))
    previously = view[r, t - 1, e, a]
    reverse = view[r, t - 1, a, e]
    hazard = (view[r, t, e, :] & (s // 5 == a[:, None] // 5)).sum(1)
    common = np.c_[
        base, pack(pooled, pooled & danger, total, count, previously, reverse, hazard, np.exp(-enemy_error / 10))
    ]
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    quiet = ~fire[r].any((1, 2))
    models = dict(base=base, common=common)
    for name, z in dict(
        sight=seen,
        sight_matched=seen & swap,
        sight_rotated=rot_sight & swap,
        faster=faster,
        faster_matched=faster & swap,
        faster_rotated=rot_fast & swap,
        quiet=seen & quiet,
        weaker=seen & ~faster,
        ready=ready,
        hidden=hidden,
        exposed=ready & ~hidden,
        matched=ready & swap,
        rotated=rotated & swap,
        lag=lag,
        new=ready & ~prev,
        held=ready & prev,
        latest=ready & (t == 8),
    ).items():
        models[name] = np.c_[common, pack(z, z & danger)]
    event = np.bincount(r, minlength=len(d)) > 0
    if parts in ("focus", "health"):
        from focuscount16 import audit

        audit(
            d,
            base,
            pre,
            event,
            pack,
            r,
            t,
            e,
            a,
            peer,
            live,
            view,
            hazard,
            h if parts == "health" else None,
            diagnostic,
        )
        return
    if parts:
        tests = dict(base=base, common=base)
        for name, cols in dict(
            support=[pooled, pooled & danger, total, count],
            history=[previously, reverse],
            focus=[hazard],
            aim=[np.exp(-enemy_error / 10)],
            full=[
                pooled,
                pooled & danger,
                total,
                count,
                previously,
                reverse,
                hazard,
                np.exp(-enemy_error / 10),
                seen,
                seen & danger,
            ],
            twoway=[previously & reverse],
            surprise=[~previously & ~reverse],
        ).items():
            tests[name] = np.c_[base, pack(*cols)]
        evaluate(d, tests, pre, event, "blindparts.csv", sensitivity=True)
        return
    rows = []
    for name, phase in [("pre", pre), ("post", ~pre)]:
        for cohort, mask in [("scored", r < n), ("extra", r >= n)]:
            for tag, m in dict(all=r >= 0, aimed=danger, multiple=swap, current=t == 8).items():
                q = phase[r] & mask & m
                rows.append(
                    dict(
                        phase=name,
                        cohort=cohort,
                        scope=tag,
                        links=q.sum(),
                        windows=np.unique(r[q]).size,
                        pooled=pooled[q].sum(),
                        faster=faster[q].sum(),
                        changed=(ready[q] != rotated[q]).sum(),
                        quiet_sight=(seen[q] & quiet[q]).sum(),
                        sight=seen[q].sum(),
                        ready=ready[q].sum(),
                        hidden=hidden[q].sum(),
                        new=(ready[q] & ~prev[q]).sum(),
                        alternate=rotated[q & swap].sum(),
                    )
                )
        evaluate(d, models, phase, event, "blindguard-" + name + ".csv", sensitivity=True)
    pd.DataFrame(rows).to_csv(OUT / "blindguard.csv", index=False)


if __name__ == "__main__":
    import sys

    main("health" if "--health" in sys.argv else "focus" if "--focus" in sys.argv else "--parts" in sys.argv)
