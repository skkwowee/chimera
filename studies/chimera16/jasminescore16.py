"""Jasmine. Fatal gun source and survival of the opposing roster.
Strict primary covers the original killer on every active kill clock.
One class for surviving and 32 x 11 for dying by two seconds. The
shooter either scored the kill by +64, during +65..128, or is unknown.
Product removes conditional association at the same marginal estimates.
Other averages over the live nonkiller slots at each pause. Duo fixes
two potential traders by the held Gentian forecast at the kill. A
successful pair trade requires either to kill and both to survive.
Closing the estimated line at the current tick does not imply the
players lack other information. All evaluations are development.
"""

import numpy as np
import pandas as pd
from gentianscore16 import read as contact
from heatherscore16 import OUT, STATES, WEIGHTS, bootstrap, brier, development, first, load
from jasminenet16 import BITS, MAIN, SPLITS, TEST, path, shooter


def read(z, s, key, location=path):
    with np.load(location(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["active"] & z["test"][s].any(0)))
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        p = f["pred"]
    dist = p[:, :1024].astype(float)
    dist /= dist.sum(1, keepdims=True)
    joint = p[:, 1024:4544].reshape(-1, 10, 32, 11)
    table = dist.reshape(-1, 32, 32)
    check = np.concatenate([BITS.T @ table, BITS.T @ table.transpose(0, 2, 1)], 1)
    np.testing.assert_allclose(check, joint.sum(3), atol=2.0e-6)
    return i, dict(dist=dist, joint=joint, win=p[:, 4544])


def truth(z, tag, i):
    dead = (z["lost"][i] <= 128) & z["live"][i]
    code = dead @ WEIGHTS
    side = dead.reshape(-1, 2, 5) @ WEIGHTS[5:]
    fallen = side[:, ::-1].repeat(5, 1)
    src = tag[i]
    name = np.where(src < 10, src % 5, 5)
    hit = np.where(dead, fallen * 11 + src, 352)
    return dict(dead=dead, code=code, fallen=fallen, src=src, hit=hit, name=name)


def duo(z, s, i):
    j, p = contact(z, s, "direct")
    np.testing.assert_array_equal(i, j)
    b = np.arange(len(i))
    hero = z["i"][i]
    slot = (1 - hero // 5)[:, None] * 5 + np.arange(5)
    live = z["live"][i[:, None], slot]
    strength = p["role"].sum(2)
    mine = strength[b, hero]
    theirs = strength[b[:, None], slot, hero[:, None] % 5]
    pair = np.argsort(np.where(live, -mine * theirs, 1), axis=1, kind="stable")[:, :2]
    players = pair + slot[:, :1]
    both = live.sum(1) >= 2
    seen = z["geom"][i[:, None], 1, players, hero[:, None], 3].sum(1)
    pair_mask = (pair[:, :, None] == np.arange(5)).any(1)
    alive = (pair_mask @ BITS.T) == 0
    return dict(first=players[:, 0], second=players[:, 1], valid=both, seen=seen, in_pair=pair_mask, safe=alive)


def separate(q):
    return q.sum(2, keepdims=True) * q.sum(3, keepdims=True) / q.sum((2, 3), keepdims=True).clip(1.0e-20)


def score(q, y):
    x = q.reshape(*y.shape, -1)
    return (
        (x * x).sum(-1)
        + (1 - x.sum(-1)) ** 2
        + 1
        - 2
        * np.where(
            y == x.shape[-1],
            1 - x.sum(-1),
            np.take_along_axis(x, y.clip(max=x.shape[-1] - 1)[..., None], axis=-1)[..., 0],
        )
    )


def pair_pred(q, duo):
    moved = q[:, :, :10].reshape(-1, 32, 2, 5)
    secure = (moved * duo["safe"][:, :, None, None]).sum(1) * duo["in_pair"][:, None, :]
    return secure


def grade(z, i, t, p, u):
    b = np.arange(len(i))
    k = z["i"][i]
    full = p["joint"]
    q = full[b, k]
    y = t["hit"]
    joint = score(full, y)
    live = z["live"][i]
    others = live & (k[:, None] != np.arange(10))
    c = t["src"][b, k]
    d = t["dead"][b, k]
    gone = t["fallen"][b, k]
    src = q.sum(1)
    secure = (q[:, :, :10].reshape(-1, 32, 2, 5) * (1 - BITS)[None, :, None, :]).sum(1)
    yes = (c < 10) & (BITS[gone, c % 5] == 0)
    protected = pair_pred(q, u)
    pair = yes & u["in_pair"][b, c % 5] & u["safe"][b, gone]
    group = np.where(pair, c, 10)
    hit = score(protected, group)
    return dict(
        full=joint[b, k],
        other=(joint * others).sum(1) / others.sum(1),
        sets=brier(p["dist"], t["code"]),
        actor=((p["dist"] @ STATES - t["dead"]) ** 2 * live).sum(1) / live.sum(1),
        risk=(q.sum((1, 2)) - d) ** 2,
        trade=(src[:, :10].sum(1) - (c < 10)) ** 2,
        shooter=score(src, np.where(d, c, 11)),
        known=score(src[:, :10], c),
        survives=score(secure, np.where(yes, c, 10)),
        dies=score(src[:, :10] - secure.reshape(-1, 10), np.where((c < 10) & ~yes, c, 10)),
        safe=(secure.sum((1, 2)) - yes) ** 2,
        late=score(secure[:, 1], np.where(yes & (c >= 5), c % 5, 5)),
        duo=hit,
        duo_any=(protected.sum((1, 2)) - pair) ** 2,
        win=(p["win"] - z["frame"].win.to_numpy(float)[i]) ** 2,
    )


def groups(z, i, u):
    b = np.arange(len(i))
    k = z["i"][i]
    pair = u["valid"]
    live = z["live"][i]
    line = z["geom"][i, 1, :, :, 3]
    opp = (np.arange(10) // 5 != k[:, None] // 5) & live
    sees = ((line[b, :, k] > 0) & opp).sum(1)
    return dict(
        all=b,
        first=b[first(z["r"][i], z["tick"][i], -i)],
        post=b[z["plant"][i]],
        pair=b[pair],
        before=b[pair & (sees < 2)],
        hidden=b[pair & (sees == 0)],
        two=b[pair & (sees >= 2)],
        solo=b[~pair],
    )


def analyze(d, z, i, s, u, pool, tests, rows):
    for label, b in groups(z, i, u).items():
        if len(b) < 25:
            continue
        stat = bootstrap(d, z["r"][i[b]])
        for model, ref in tests:
            for task, x in pool[model].items():
                if task.startswith("duo") and label not in ("pair", "before", "hidden", "two"):
                    continue
                if label != "all" and task not in ("full", "survives", "duo", "duo_any", "late", "shooter"):
                    continue
                if label != "all" and s == "strict" and ref in TEST and label != "before":
                    continue
                old = pool[ref][task][b]
                score = x[b]
                rows.append(
                    dict(
                        split=s,
                        scope=label,
                        task=task,
                        model=model,
                        ref=ref,
                        n=len(b),
                        base=old.mean(),
                        score=score.mean(),
                        **stat(old - score),
                    )
                )
                if task == "full" and label == "all":
                    print(s, model, ref, old.mean(), score.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)


def main():
    z, _ = load()
    d = development()[0]
    tag = shooter(z)
    rows = []
    for s in SPLITS:
        i = np.flatnonzero(z["active"] & z["test"][s].any(0))
        u = duo(z, s, i)
        t = truth(z, tag, i)
        pool = {}
        controls = TEST if s == "strict" else ()
        for key in MAIN + controls:
            _, p = read(z, s, key)
            pool[key] = grade(z, i, t, p, u)
            if key == "credit":
                p["joint"] = separate(p["joint"])
                pool["product"] = grade(z, i, t, p, u)
        tests = [("credit", key) for key in ("parallel", "product") + controls]
        analyze(d, z, i, s, u, pool, tests, rows)
    pd.DataFrame(rows).to_csv(OUT / "jasminescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
