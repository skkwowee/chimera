"""Zeolite. Evaluate firing patterns, first injury and outcome.

The unit of prediction is one team at one decision. Sum multiclass
Brier including null, average eligible sides within each pause,
then average pauses. The attacking side must deliver the first
opposing gun damage for that side after no discharge by that side
during +1..63. Both sides can qualify. Neither opponents' gunfire
nor previous damage taken disqualifies. Product removes dependence
after ensembling. Feasible first assigns all no-shot probability to
the branch without early outgoing damage, up to its capacity, then
allocates proportionally across later damage or none. Fixed model
paired series bootstrap on overlapping development refits.
"""

import numpy as np
import pandas as pd
from rubyscore16 import bootstrap, development, first
from zeolitenet16 import MAIN, OUT, SETS, SIZE, SPLITS, TEST, K, V, load, path, targets


def read(z, s, key, src=path):
    with np.load(src(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["active"] & z["test"][s].any(0)))
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        v = f["pred"]
    p = v[:, :4212].reshape(-1, 2, 6, 351)
    sets = v[:, 4212:4276].reshape(-1, 2, 32)
    same = v[:, 4276:4376].reshape(-1, 2, 2, 25)
    for n in range(6):
        np.testing.assert_allclose(p[:, :, n].sum(2), sets[:, :, n == SIZE].sum(2), atol=2.0e-6)
    for side in range(2):
        live = z["live"][i, side * 5 : side * 5 + 5]
        assert not sets[:, side][((~live) @ SETS.T) > 0].any()
    return i, (p, sets, same, v[:, -1])


def truth(z, t, i):
    code = t["code"][i]
    group = t["pattern"][i]
    sets = np.eye(32, dtype="f")[group]
    p = np.zeros((len(i), 2, 6, 351), "f")
    p[np.arange(len(i))[:, None], np.arange(2), SIZE[group], code] = 1
    individual = SETS[group].repeat(5, axis=2)
    same = p[:, :, :, :350].sum(2).reshape(-1, 2, 2, 25, 7).sum(4) * individual[:, :, None]
    return p, sets, same, z["frame"].win.to_numpy(float)[i]


def unpack(p):
    return p[:, :, :, :350].reshape(-1, 2, 6, 2, 25, 7)


def summaries(data):
    p, sets, same, win = data
    law = unpack(p)
    by = law.sum(2)
    early, late = by[:, :, 0].sum(3), by[:, :, 1].sum(3)
    total = early + late
    clear = law[:, :, 0, 1]
    event = clear.sum(3)
    size = p.sum(3)
    personal = sets @ SETS
    fixed = np.minimum(size[:, :, 0] / (1 - early.sum(2)).clip(1.0e-7), 1.0)
    return dict(
        quiet=event,
        quiet_rate=event.sum(2),
        quiet_full=clear,
        quiet_hitter=event.reshape(-1, 2, 5, 5).sum(3),
        quiet_safe=clear[:, :, :, 4],
        quiet_trade=clear[:, :, :, 6],
        quiet_convert=clear[:, :, :, 2:].sum(3),
        early=early,
        late=late,
        first=total,
        timing=by.sum(4),
        fate=by,
        trade=by[:, :, :, :, 6].sum(2),
        safe=by[:, :, :, :, 4].sum(2),
        finish=by[:, :, :, :, 4:].sum((2, 4)),
        sets=sets,
        count=size,
        member=personal,
        multiple=size[:, :, 2:].sum(2),
        joint=p,
        already=same[:, :, 1],
        new=late - same[:, :, 1],
        busy=law[:, :, 2:].sum((2, 3, 5)),
        impossible=(early - same[:, :, 0]).sum(2),
        product=late * size[:, :, :1],
        feasible=late * fixed[:, :, None],
        win=np.repeat(win[:, None], 2, axis=1),
    )


def metric(a, b):
    diff = (a - b).astype(float)
    if diff.ndim == 2:
        return diff**2
    diff = diff.reshape(len(diff), 2, -1)
    return (diff**2).sum(2) + diff.sum(2) ** 2


def errors(data, y):
    v = summaries(data)
    out = {}
    for k, x in v.items():
        if k == "impossible":
            out[k] = x
        elif k == "member":
            out[k] = ((x - y[k]) ** 2).mean(2)
        else:
            out[k] = metric(x, y["quiet" if k in ("product", "feasible") else k])
    return out


def panels(z, i):
    n = len(i)
    alive = z["live"][i].reshape(n, 2, 5)
    hero = np.arange(2) == z["i"][i, None] // 5
    active = z["history"][i][:, :, :, [0, 2, 3]].reshape(n, 2, -1).any(2)
    sound = z["packet"][i].reshape(n, 2, -1).any(2)
    screen = z["geom"][i, 1][:, V, K, 3].reshape(n, 2, 25).any(2)
    j = first(z["r"][i], z["tick"][i], -np.arange(n))
    return dict(
        all=alive.any(2),
        killer=hero,
        respond=~hero,
        fresh=~active,
        hidden=sound & ~screen & ~active,
        many=alive.sum(2) >= 3,
        first=np.repeat(np.isin(np.arange(n), j)[:, None], 2, axis=1),
    )


def compare(rows, z, i, d, s, pool, cases):
    for scope, use in panels(z, i).items():
        if s != "strict" and scope not in ("all", "fresh", "many"):
            continue
        j = np.flatnonzero(use.any(1))
        if len(j) < 40:
            continue
        w = use[j] / use[j].sum(1, keepdims=True)
        stat = bootstrap(d, z["r"][i[j]])
        for key, ref in cases:
            for task, val in pool[key].items():
                if task in ("product", "feasible"):
                    continue
                if ref == "flat" and task not in (
                    "late",
                    "early",
                    "first",
                    "fate",
                    "trade",
                    "safe",
                    "timing",
                    "finish",
                    "win",
                ):
                    continue
                if scope != "all" and task not in ("quiet", "late", "sets", "count", "already"):
                    continue
                controls = [(ref, pool[ref][task])]
                if task == "quiet" and ref == "parallel":
                    controls.extend((k, pool[key][k]) for k in ("product", "feasible"))
                for source, base in controls:
                    a = (base[j] * w).sum(1)
                    b = (val[j] * w).sum(1)
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            model=key,
                            ref=source,
                            task=task,
                            n=len(j),
                            teams=use.sum(),
                            base=a.mean(),
                            score=b.mean(),
                            **stat(a - b),
                        )
                    )


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        keys = MAIN + (TEST if s == "strict" else ())
        for key in keys:
            i, data = read(z, s, key)
            if not pool:
                y = summaries(truth(z, t, i))
            pool[key] = errors(data, y)
        compare(rows, z, i, d, s, pool, [("squad", k) for k in keys[1:]])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "zeolitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='quiet'").to_string(index=False))


if __name__ == "__main__":
    main()
