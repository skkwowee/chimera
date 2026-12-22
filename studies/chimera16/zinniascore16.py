"""Zinnia. Evaluate complete player chains and conditional associations.

The full named sequence is 5 killers x 5 teammate slots x 2 directions
plus null. Primary strict bystander Brier includes all impacts, even
those without losses. Conditional scores are descriptive on clocks where
the sequence happened. Shuffle cycles the legal teammate columns for
each victim and leaves killer and direction probabilities unchanged.
Separate preserves the killer and teammate-role marginals, while Mix
preserves the killer-teammate and killer-role marginals. These two
factorizations hold the chance of an exchange fixed. Paired intervals
resample series on frozen predictions. All splits are development.
"""

import numpy as np
import pandas as pd
from willowfinscore16 import BANK, FILE, OUT, bootstrap, development, first, outside
from zinnianet16 import MAIN, SPLITS, TEST, path, truth


def read(t, s, key, where=path):
    with np.load(where(s, key)) as f:
        for k in ("e", "r"):
            np.testing.assert_array_equal(f[k], t[k])
        p = f["pred"]
    a = p[:, 541:].reshape(len(p), 10, 71).astype(float)
    x = p[:, :540].reshape(len(p), 10, 54)
    return dict(
        death=a[..., :21],
        joint=a[..., 21:].reshape(len(p), 10, 5, 5, 2),
        gun=x[..., :21],
        fire=x[..., 42],
        fall=x[..., 53],
        win=p[:, 540],
    )


def shuffled(t):
    j = np.arange(10)
    cand = 5 * (j // 5)[:, None] + np.arange(5)
    valid = t["live"][:, cand] & (j[:, None] != cand)
    order = np.where(valid, np.arange(5), 8).argsort(-1, kind="stable")
    rank = (order.argsort(-1) + 1) % np.maximum(valid.sum(-1, keepdims=True), 1)
    return np.where(valid, np.take_along_axis(order, rank, -1), np.arange(5))


def alter(q, key, rotation):
    a = q["joint"]
    if key == "mix":
        b = a.sum(-1, keepdims=True) * a.sum(-2, keepdims=True) / a.sum((-1, -2), keepdims=True).clip(1.0e-15)
    elif key == "separate":
        b = a.sum(-3, keepdims=True) * a.sum((-1, -2), keepdims=True) / a.sum((-1, -2, -3), keepdims=True).clip(1.0e-15)
    else:
        b = np.take_along_axis(a, rotation[:, :, None, :, None], axis=3)
    np.testing.assert_allclose(b.sum((-1, -2)), a.sum((-1, -2)), atol=1.0e-9)
    return dict(q, joint=b)


def scores(v, q):
    def brier(x, target):
        hot = np.take_along_axis(x, target[..., None], -1).squeeze(-1)
        return 1 + (x * x).sum(-1) - 2 * hot

    def pad(x):
        return np.concatenate([x, 1 - x.sum(-1, keepdims=True)], -1)

    def unit(x):
        return x / x.sum(-1, keepdims=True).clip(1.0e-14)

    mark, role = v["mark"], v["role"]
    name = np.where(role < 10, (mark // 4) * 10 + role, 50)
    j = q["joint"]
    e = j.sum((2, 3))
    r = j.reshape(*mark.shape, 50)
    ally = j.sum(2).reshape(*mark.shape, 10)
    time = q["death"][..., :20].reshape(*mark.shape, 5, 4)
    pair = j.sum((2, 4))
    return dict(
        named=brier(pad(r), name),
        side=brier(pad(e), np.where(role < 10, role % 2, 2)),
        reply=(e.sum(-1) - (role < 10)) ** 2,
        retake=(e[..., 1] - ((role < 10) & (role % 2 == 1))) ** 2,
        repeat=(e[..., 0] - ((role < 10) & (role % 2 == 0))) ** 2,
        helper=brier(pad(pair), role // 2),
        act=brier(pad(ally), role),
        death=brier(q["death"], mark),
        killer=brier(pad(time.sum(-1)), mark // 4),
        late=brier(pad(time[..., 2:].sum(-1)), np.where(mark % 4 >= 2, mark // 4, 5)),
        given=brier(unit(r), name.clip(max=49)),
        who_given=brier(unit(pair), role.clip(max=9) // 2),
        which_given=brier(unit(e), role % 2),
    )


def load():
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        b = dict(f)
    return t, b, truth(t, b)


def main():
    d = development()[0]
    t, b, v = load()
    r = t["r"]
    ix = np.arange(len(r))
    j = first(r, t["clock"], -ix)
    rotation = shuffled(t)
    masks = {}
    for group, mask in dict(outside=outside(t), live=t["live"]).items():
        for scope, ids in (("all", ix), ("first", j)):
            for given in (False, True):
                use = mask & (v["role"] < 10) if given else mask
                k = ids[use[ids].any(1)]
                w = use[k] / use[k].sum(1, keepdims=True)
                masks[group, scope, given] = k, w, bootstrap(d, r[k])
    rows = []
    for s in (*SPLITS, "clean"):
        a = read(t, s, "timed")
        p = scores(v, a)
        extras = ("shuffle", "mix", "separate")
        for key in MAIN[1:] + extras + (TEST if s == "strict" else ()):
            q = scores(v, alter(a, key, rotation) if key in extras else read(t, s, key))
            for (group, scope, given), (k, w, stats) in masks.items():
                for task, loss in p.items():
                    if task.endswith("given") != given:
                        continue
                    if key in extras and task not in ("named", "given", "who_given", "act", "helper"):
                        continue
                    if (group == "live" or scope == "first") and task not in (
                        "named",
                        "reply",
                        "given",
                        "side",
                        "retake",
                        "repeat",
                    ):
                        continue
                    value = (loss[k] * w).sum(1)
                    ref = (q[task][k] * w).sum(1)
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            group=group,
                            task=task,
                            ref=key,
                            n=len(k),
                            actors=int((w > 0).sum()),
                            base=ref.mean(),
                            score=value.mean(),
                            **stats(ref - value),
                        )
                    )
                    if group == "outside" and scope == "all" and task == "named":
                        print(s, key, rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "zinniascore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
