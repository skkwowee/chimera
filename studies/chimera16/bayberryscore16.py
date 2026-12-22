"""Bayberry. Clock-balanced named collector and first exchange scores.

Full sums over six collector and fifty-one fight states, including nulls.
Distinct requires a pickup AND a different teammate in the first fight.
All other clocks enter a shared null. New masks the initiating duel even
when the direction reverses. Same counts a collector who personally
fights. A teammate's involvement does not establish covering intent.
Product holds both marginals fixed, with independence given release.
Positive gains favor Coupled at impact and Fresh at updates. Primary
panels are ground at impact vs Parallel and +64 all vs Stale. Updated
models keep the same five-second end from impact. Whole-series intervals
are paired with forecasts fixed. No validation or confirmation clocks.
"""

import numpy as np
import pandas as pd
from bayberrynet16 import MAIN, OUT, SPLITS, TEST, data, development, outcomes, path
from bayberryupdate16 import MAIN as LATER
from bayberryupdate16 import TEST as CONTROLS
from bayberryupdate16 import path as later
from bayberryupdate16 import update
from cedarview16 import first
from rotateroute16 import bootstrap


def read(t, s, key, source=path):
    with np.load(source(s, key)) as f:
        for k in ("e", "r"):
            np.testing.assert_array_equal(f[k], t[k])
        p = f["pred"].astype(float)
    return dict(table=p[:, :306].reshape(-1, 6, 51), late=p[:, 306:311], death=p[:, 311:361], drop=p[:, 361])


def independent(p):
    q = p["table"].copy()
    u = p["drop"]
    q[:, -1, -1] -= 1 - u
    joint = q.sum(1, keepdims=True) * q.sum(2, keepdims=True) / u[:, None, None].clip(1.0e-12)
    joint[:, -1, -1] += 1 - u
    for k in (1, 2):
        np.testing.assert_allclose(joint.sum(k), p["table"].sum(k), atol=4.0e-6)
    return dict(p, table=joint)


def labels(t, b, v):
    who = b["who"]
    fight = v["y"][:, 16]
    killer = v["y"][:, 17]
    actor = fight // 10
    has = (fight < 50) & (who < 5)
    rival = fight // 2 % 5
    start = np.minimum(t["i"], t["j"]) * 5 + np.maximum(t["i"], t["j"]) - 5
    fresh = has & (fight // 2 != start)
    other = has & (actor != who)
    return dict(
        who=who,
        mark=51 * who + fight,
        hit=fight,
        kill=killer,
        actor=actor,
        side=np.where(fight < 50, fight % 2, 2),
        first=start,
        fresh=fresh,
        other=other,
        same=has & (actor == who),
        both=has,
        enemy=np.where(has, rival, 5),
        different=np.where(other, who * 5 + actor, 25),
        cthit=has & (fight % 2 == 1),
        dealt=other & (fight % 2 == 0),
        late=np.where(v["y"][:, 14] % 2 == 1, who, 5),
    )


def score(y, p):
    def bl(x, k, pad=True):
        q = x.reshape(len(x), -1)
        if pad:
            q = np.c_[q, 1 - q.sum(1)]
        return 1 + np.einsum("ij,ij->i", q, q) - 2 * q[np.arange(len(k)), k]

    table = p["table"]
    first = table.sum(1)
    full = table[:, :5, :50]
    a = full.reshape(len(table), 5, 5, 5, 2)
    allies = a.sum((3, 4))
    different = allies * (1 - np.eye(5))
    distinct = full * (np.arange(5)[:, None] != np.arange(50) // 10)
    new = full * (np.arange(50)[None, None, :] // 2 != y["first"][:, None, None])
    name = y["who"] * 50 + y["hit"]
    return dict(
        full=bl(table, y["mark"], False),
        contact=bl(first, y["hit"], False),
        kill=bl(p["death"], y["kill"]),
        pickup=bl(table.sum(2), y["who"], False),
        late=bl(p["late"], y["late"]),
        side=bl(first[:, :50].reshape(-1, 25, 2).sum(1), y["side"]),
        sequence=bl(full, np.where(y["both"], name, 250)),
        distinct=bl(distinct, np.where(y["other"], name, 250)),
        new=bl(new, np.where(y["fresh"], name, 250)),
        helper=bl(different, y["different"]),
        defender=bl(a.sum((1, 2, 4)), y["enemy"]),
        other=(different.sum((1, 2)) - y["other"]) ** 2,
        same=(np.trace(allies, axis1=1, axis2=2) - y["same"]) ** 2,
        cthit=(full[:, :, 1::2].sum((1, 2)) - y["cthit"]) ** 2,
        dealt=(distinct[:, :, ::2].sum((1, 2)) - y["dealt"]) ** 2,
    )


def main():
    d = development()[0]
    rows = []
    for initial in (True, False):
        if initial:
            t, b = data()
            v = outcomes(t, b)
            groups = dict(ground=~b["held"] & b["active"], held=b["held"])
            source, base, keys, control = path, "coupled", MAIN[1:], TEST
        else:
            t, b, v = update()
            groups = dict(
                half=v["age"] == 32,
                second=v["age"] == 64,
                original=(v["age"] == 64) & ~b["was"],
                recent=(v["age"] == 64) & b["was"],
            )
            source, base, keys, control = later, "fresh", LATER[1:], CONTROLS
        y = labels(t, b, v)
        masks = {}
        for name, m in groups.items():
            ix = np.flatnonzero(m)
            k = ix[first(t["r"][ix], t["clock"][ix], -ix)]
            for scope, i in (("all", ix), ("first", k)):
                masks[name, scope] = (i, bootstrap(d, t["r"][i]))
            print(name, len(ix), sum(y["both"][ix]), sum(y["other"][ix]), sum(y["fresh"][ix]), flush=True)
        for s in (*SPLITS, "clean"):
            pred = read(t, s, base, source)
            a = score(y, pred)
            for key in keys + ("product",) + (control if s == "strict" else ()):
                ref = independent(pred) if key == "product" else read(t, s, key, source)
                q = score(y, ref)
                for (name, scope), (i, stat) in masks.items():
                    if scope == "first" and (key != keys[0] or name in ("recent", "original")):
                        continue
                    if name in ("recent", "original") and key != keys[0]:
                        continue
                    for task, value in a.items():
                        if key == "product" and task in ("contact", "kill", "pickup", "late", "side"):
                            continue
                        if (scope == "first" or name in ("original", "recent")) and task not in (
                            "full",
                            "sequence",
                            "distinct",
                            "pickup",
                        ):
                            continue
                        loss = value[i]
                        comp = q[task][i]
                        rows.append(
                            dict(
                                split=s,
                                group=name,
                                scope=scope,
                                task=task,
                                ref=key,
                                n=len(i),
                                score=loss.mean(),
                                base=comp.mean(),
                                **stat(comp - loss),
                            )
                        )
                        if scope == "all" and name in ("ground", "second") and task == "full":
                            print(s, name, key, loss.mean(), comp.mean(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "bayberryscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
