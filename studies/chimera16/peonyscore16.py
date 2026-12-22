"""Peony. Joint Brier on personal kill, time and follow-up. No kill
is one class. Forecasts are fixed during whole-series resampling.
Hero tasks concern the first personal kill being a trade of the
original killer. They apply only to players on the victim's team.
"""

import numpy as np
import pandas as pd
from heatherscore16 import bootstrap, development
from orchidscore16 import masks
from peonynet16 import MAIN, OUT, SPLITS, TEST, load, path, targets


def read(z, s, key, location=path):
    with np.load(location(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["test"][s].any(0) & z["active"]))
        np.testing.assert_array_equal(f["kills"], z["kills"][i])
        a = f["pred"]
    return i, a[:, :-1].reshape(-1, 10, 231), a[:, -1]


def unpack(z, i, q):
    p = q[:, :, :230].reshape(-1, 10, 5, 2, 23)
    h = z["i"][i]
    return p, p[np.arange(len(i)), :, h % 5]


def breakdown(role):
    # Last two axes are kill window, ending.
    p = role.sum(-2)
    hit = p[..., :20].reshape(*p.shape[:-1], 5, 2, 2)
    dead = hit[..., 1].sum((-2, -1)) + p[..., 22]
    safe = p.sum(-1) - dead
    return dict(
        trade=p.sum(-1),
        late=role[..., 1, :].sum(-1),
        safe=safe,
        exposed=hit.sum((-3, -2, -1)),
        punished=dead,
        clean=p[..., 20],
        early_end=p[..., 21],
        delayed=hit[..., 1, :].sum((-2, -1)),
        escapes=hit[..., 0].sum((-2, -1)),
    )


def truth(t, i):
    answer = t["answer"][i] < 10
    ending = t["state"][i]
    dead = t["death"][i] <= 320
    return dict(
        trade=t["valid"][i],
        late=t["lag"][i] >= 64,
        safe=~dead,
        exposed=answer,
        punished=dead,
        clean=ending == 20,
        early_end=ending == 21,
        delayed=answer & (t["delay"][i] > 64),
        escapes=answer & ~dead,
    )


def rate(z, t, i, q, win):
    p, role = unpack(z, i, q)
    code = t["code"][i]
    valid = t["valid"][i]
    h = z["i"][i]
    focus = valid & (t["mark"][i] == h[:, None])

    def cat(x, y):
        return (x * x).sum(2) + 1 - 2 * np.take_along_axis(x, y[:, :, None], axis=2)[:, :, 0]

    def loss(x, y):
        return cat(np.concatenate([x, 1 - x.sum(2, keepdims=True)], 2), np.where(valid, y, x.shape[2]))

    labels = dict(
        full=cat(q, code),
        time=loss(p.sum((2, 4)), (t["lag"][i] >= 64).astype(int)),
        target=loss(p.sum((3, 4)), t["mark"][i] % 5),
        outcome=loss(p.sum((2, 3)), t["state"][i]),
        win=np.broadcast_to((win - z["frame"].win.to_numpy(float)[i])[:, None] ** 2, focus.shape),
    )
    y = truth(t, i)
    for key, a in breakdown(p.sum(2)).items():
        labels["any_" + key] = (a - (valid & y[key])) ** 2
    for key, a in breakdown(role).items():
        labels["hero_" + key] = (a - (focus & y[key])) ** 2
    return labels


def uniform(z, i, q):
    a = q[:, :, :230].reshape(-1, 10, 5, 2, 23).copy()
    follow = a[..., :20].reshape(-1, 10, 5, 2, 5, 4)
    person = z["live"][i].reshape(-1, 2, 5)[:, (np.arange(10) < 5).astype(int)]
    legal = person[:, :, None, :] & ~np.eye(5, dtype=bool)
    mix = legal / legal.sum(-1, keepdims=True).clip(1)
    follow[:] = follow.sum(4, keepdims=True) * mix[:, :, :, None, :, None]
    out = np.concatenate([a.reshape(-1, 10, 230), q[:, :, -1:]], 2)
    np.testing.assert_allclose(out.sum(2), q.sum(2), atol=2.0e-6)
    return out


def compare(d, z, t, i, s, pool, tests, rows):
    for scope, mask in masks(z, t, i).items():
        b = np.flatnonzero(mask.any(1))
        if len(b) < 20:
            continue
        stat = bootstrap(d, z["r"][i[b]])
        for key, ref in tests:
            for task, x in pool[key].items():
                if scope in ("ally", "killer", "all") and task.startswith("hero_"):
                    continue
                if scope != "quiet" and task not in (
                    "full",
                    "any_punished",
                    "hero_exposed",
                    "hero_safe",
                    "hero_punished",
                    "win",
                ):
                    continue
                if scope not in ("quiet", "active", "hidden") and ref in TEST:
                    continue
                if task not in pool[ref]:
                    continue
                before = pool[ref][task]
                count = mask.sum(1)[b]
                old = (before * mask).sum(1)[b] / count
                new = (x * mask).sum(1)[b] / count
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        task=task,
                        model=key,
                        ref=ref,
                        n=len(b),
                        actors=count.sum(),
                        base=old.mean(),
                        score=new.mean(),
                        **stat(old - new),
                    )
                )
                if scope == "quiet" and task == "full":
                    print(s, key, ref, old.mean(), new.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        keys = MAIN + (TEST if s == "strict" else ())
        for key in keys:
            i, q, win = read(z, s, key)
            pool[key] = rate(z, t, i, q, win)
            if key == "chase":
                pool["uniform"] = rate(z, t, i, uniform(z, i, q), win)
        compare(d, z, t, i, s, pool, [("chase", k) for k in keys[1:] + ("uniform",)], rows)
    pd.DataFrame(rows).to_csv(OUT / "peonyscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
