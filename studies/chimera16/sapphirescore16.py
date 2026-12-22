"""Sapphire. Development-only scores for losing a one-player advantage.

Primary path has four classes. First net movement either fails to
erase the advantage in five seconds, erases it with no further change
for two seconds, erases it with a recovery first or goes through to
a deficit first. Do not select on any future action or time remaining.
Clean requires at least a second before any new gunshot and first
change. Fixed-law series intervals. Refit panels overlap.
"""

import numpy as np
import pandas as pd
from rubyscore16 import bootstrap, development, equal, first, names, sides, unpack
from rubyscore16 import read as previous
from sapphirenet16 import MAIN, OUT, SPLITS, TEST, load, path, targets


def read(z, s, key, location=path):
    return previous(z, s, key, location)


def panels(z, t, i):
    a = np.arange(len(i))
    g = a[t["ahead"][i]]
    m = z["live"][i].reshape(-1, 2, 5).sum(2)
    f = first(z["r"][i[g]], z["tick"][i[g]], -g)
    return dict(
        ahead=g,
        first=g[f],
        opening=g[m[g].sum(1) == 9],
        middle=g[m[g].sum(1) < 9],
        post=g[z["plant"][i[g]].astype(bool)],
        all=a,
    )


def collapse(z, i, p):
    h = z["i"][i] // 5
    return p.reshape(-1, 3, 2, 5, 6, 4)[np.arange(len(i)), :, h]


def values(z, i, p):
    q = collapse(z, i, p)
    finish = q.sum((1, 2, 3))
    return dict(
        drop=finish.sum(1),
        wait=finish[:, 0],
        back=finish[:, 1] + finish[:, 2],
        answer=finish[:, 1],
        through=finish[:, 3],
        late=q[:, 1:].sum((1, 2, 3, 4)),
        clean=q[:, 2].sum((1, 2, 3)),
        trade=p[np.arange(len(i)), :, z["i"][i], :5].sum((1, 2, 3)),
        teammate=(q.sum((1, 3, 4)) * (np.arange(5) != z["i"][i, None] % 5)).sum(1),
    )


def truth(z, t, i):
    victim = t["victim"][i]
    drop = victim // 5 == z["i"][i] // 5
    end = t["end"][i]
    return dict(
        drop=drop,
        wait=drop & (end == 0),
        back=drop & np.isin(end, [1, 2]),
        answer=drop & (end == 1),
        through=drop & (end == 3),
        late=drop & (t["lag"][i] >= 64),
        clean=drop & (t["phase"][i] == 2),
        trade=(victim == z["i"][i]) & (t["source"][i] < 10),
        teammate=drop & (victim != z["i"][i]),
    )


def rate(z, t, i, q, w):
    p = unpack(q)
    victim = t["victim"][i]
    source = t["source"][i]

    def cat(a, y):
        return (a * a).sum(1) + 1 - 2 * a[np.arange(len(a)), y]

    def joint(a, y):
        return cat(np.c_[a, 1 - a.sum(1)], y)

    own = np.where(victim < 10, 1 - victim // 5, 2)
    named = p[:, :, :, :5].sum((1, 4))
    role = np.where(source < 10, victim * 5 + source % 5, 50)
    labels = truth(z, t, i)
    chances = values(z, i, p)
    out = {k: (v - labels[k]) ** 2 for k, v in chances.items()}
    fate = ("wait", "back", "through")
    out["path"] = sum(out[k] for k in fate) + out["drop"]
    out.update(
        side=joint(sides(p), own),
        full=cat(q, t["code"][i, 0]),
        time=joint(p.sum((2, 3, 4)), t["phase"][i]),
        victim=joint(p.sum((1, 3, 4)), victim),
        shooter=joint(names(p), source),
        pair=joint(named.reshape(-1, 50), role),
        ending=joint(p.sum((1, 2, 3)), t["end"][i]),
        win=(w - z["frame"].win.to_numpy(float)[i]) ** 2,
    )
    for key, where in (("clean", t["phase"][i] == 2), ("late", t["phase"][i] >= 1)):
        start = 2 if key == "clean" else 1
        law = p[:, start:, :, :5].sum((1, 4))
        out[key + "_pair"] = joint(law.reshape(-1, 50), np.where(where, role, 50))
    return out


def compare(z, d, t, i, s, pool, cases, rows):
    for scope, g in panels(z, t, i).items():
        if len(g) < 20:
            continue
        stat = bootstrap(d, z["r"][i[g]])
        for model, ref in cases:
            for task, vals in pool[model].items():
                if scope != "ahead" and task not in ("side", "drop", "late", "clean", "pair", "path", "win", "full"):
                    continue
                if ref == "equal" and task not in ("full", "victim", "pair", "shooter"):
                    continue
                if scope == "all" and task in ("drop", "late"):
                    continue
                a = pool[ref][task][g]
                b = vals[g]
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        ref=ref,
                        model=model,
                        task=task,
                        n=len(g),
                        base=a.mean(),
                        score=b.mean(),
                        **stat(a - b),
                    )
                )
                if scope == "ahead" and task == "path":
                    print(s, model, ref, a.mean(), b.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        keys = MAIN + (TEST if s == "strict" else ())
        for key in keys:
            i, q, w = read(z, s, key)
            pool[key] = rate(z, t, i, q, w)
            if key == "relay":
                pool["equal"] = rate(z, t, i, equal(z, i, q), w)
        compare(z, d, t, i, s, pool, [("relay", k) for k in keys[1:] + ("equal",)], rows)
    pd.DataFrame(rows).to_csv(OUT / "sapphirescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
