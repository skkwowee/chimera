"""Orchid. Joint Brier for partner, time, direction and outcome of the
first gun damage exchange. Include no exchange and simultaneous ties
as one class. Fixed development predictions, grouped by series.
"""

import numpy as np
import pandas as pd
from heatherscore16 import bootstrap, development, first
from orchidnet16 import MAIN, OUT, SPLITS, TEST, load, path, targets


def read(z, s, key, location=path):
    with np.load(location(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["test"][s].any(0) & z["active"]))
        np.testing.assert_array_equal(f["kills"], z["kills"][i])
        a = f["pred"]
    return i, a[:, :-1].reshape(-1, 10, 181), a[:, -1]


def masks(z, t, i):
    live = z["live"][i]
    k = z["i"][i]
    own = np.arange(10)[None, :] == k[:, None]
    opposing = (np.arange(10)[None, :] // 5 != k[:, None] // 5) & live
    silent = opposing & ~t["prior"][i].any(2)
    sector = z["geom"][i, 1, :, :, 3]
    hidden = sector[np.arange(len(i)), :, k] == 0
    take = np.flatnonzero(silent.any(1))
    a = np.zeros(len(i), bool)
    a[take[first(z["r"][i[take]], z["tick"][i[take]], -take)]] = True
    return dict(
        quiet=silent,
        first=silent & a[:, None],
        post=silent & z["plant"][i, None],
        hidden=silent & hidden,
        visible=silent & ~hidden,
        active=opposing & ~silent,
        multiple=silent & (silent.sum(1) >= 2)[:, None],
        ally=live & ~opposing & ~own,
        killer=own,
        all=live,
    )


def unpack(z, i, q):
    p = q[:, :, :180].reshape(-1, 10, 5, 2, 3, 6)
    h = z["i"][i]
    return p, p[np.arange(len(i)), :, h % 5]


def rate(z, t, i, q, win):
    p, role = unpack(z, i, q)
    code = t["code"][i]
    aim = t["contact"][i]
    status = t["ending"][i]
    tag = (t["opp"][i] == z["i"][i, None]) & aim
    late = t["opening"][i] >= 64
    kind = t["kind"][i]

    def cat(x, y):
        return (x * x).sum(2) + 1 - 2 * np.take_along_axis(x, y[:, :, None], axis=2)[:, :, 0]

    def loss(x, y):
        return cat(np.concatenate([x, 1 - x.sum(2, keepdims=True)], 2), np.where(aim, y, x.shape[2]))

    person = p.sum((3, 4, 5))
    event = role.sum((2, 3, 4))
    labels = dict(
        full=cat(q, code),
        time=loss(p.sum((2, 4, 5)), late.astype(int)),
        target=loss(person, t["opp"][i] % 5),
        outcome=loss(p.sum((2, 3, 4)), status),
        kind=loss(p.sum((2, 3, 5)), kind),
        first_hp=(person.sum(2) - aim) ** 2,
        exposed=(p[:, :, :, :, 1].sum((2, 3, 4)) - (aim & (kind == 1))) ** 2,
        strike=(p[:, :, :, :, 0].sum((2, 3, 4)) - (aim & (kind == 0))) ** 2,
        late=(p[:, :, :, 1].sum((2, 3, 4)) - (aim & late)) ** 2,
        first_safe=(p[..., 0].sum((2, 3, 4)) - (aim & (status == 0))) ** 2,
        win=np.broadcast_to((win - z["frame"].win.to_numpy(float)[i])[:, None] ** 2, tag.shape),
    )
    labels.update(
        challenge=(event - tag) ** 2,
        late_challenge=(role[:, :, 1].sum((2, 3)) - (tag & late)) ** 2,
        trade=(role[..., :2].sum((2, 3, 4)) - (tag & (status < 2))) ** 2,
        safe=(role[..., 0].sum((2, 3)) - (tag & (status == 0))) ** 2,
        late_safe=(role[:, :, 1, :, 0].sum(2) - (tag & (status == 0) & late)) ** 2,
        punish=(role[..., 2].sum((2, 3)) - (tag & (status == 2))) ** 2,
        elsewhere=(person.sum(2) - event - (aim & ~tag)) ** 2,
    )
    return labels


def independent(q):
    a = q[:, :, :180].reshape(-1, 10, 5, 2, 3, 6)
    v = a.sum(5, keepdims=True) * a.sum(4, keepdims=True) / a.sum((4, 5), keepdims=True).clip(1.0e-18)
    for j in (4, 5):
        np.testing.assert_allclose(v.sum(j), a.sum(j), atol=2.0e-6)
    return np.concatenate([v.reshape(-1, 10, 180), q[:, :, -1:]], 2)


def compare(d, z, t, i, s, pool, tests, rows):
    for scope, mask in masks(z, t, i).items():
        b = np.flatnonzero(mask.any(1))
        if len(b) < 20:
            continue
        stat = bootstrap(d, z["r"][i[b]])
        for key, ref in tests:
            for task, x in pool[key].items():
                if scope in ("ally", "killer", "all") and task in (
                    "challenge",
                    "late_challenge",
                    "trade",
                    "safe",
                    "late_safe",
                    "punish",
                    "elsewhere",
                ):
                    continue
                if scope != "quiet" and task not in ("full", "time", "exposed", "late_challenge", "safe", "win"):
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
            if key == "flow":
                pool["product"] = rate(z, t, i, independent(q), win)
        compare(d, z, t, i, s, pool, [("flow", k) for k in keys[1:] + ("product",)], rows)
    pd.DataFrame(rows).to_csv(OUT / "orchidscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
