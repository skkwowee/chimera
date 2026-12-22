"""Xenotime. Which ally hits the leading rival first?
Compare advancing the local clock then selecting who hurts whom
and their fate to a direct score on 141 outcomes. Sum Brier over
five identities and null for the primary. Binary incidence, late
responses, safe finishes, subsequent trades and equal-clock means
across all survivors are secondary. Refit Wavellite Race and Role
as an external baseline. Given and rank condition on a true response
with a choice of helpers. Fixed predictions, series resampling.
"""

import numpy as np
import pandas as pd
from rubyscore16 import bootstrap, development, first
from scipy.special import expit
from wavellitevalue16 import assignment_inputs, choose, design, fit, intercept, predictors, prepare
from wavellitevalue16 import read as dataset
from xenotimenet16 import MAIN, OUT, SPLITS, TEST, load, path, targets


def read(z, s, key, source=path):
    with np.load(source(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["active"] & z["test"][s].any(0)))
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        p = f["pred"]
    return i, p[:, :1410].reshape(-1, 10, 141)[:, :, :140].reshape(-1, 10, 2, 2, 5, 7), p[:, -1]


def focus(z, t):
    a = dataset()
    np.testing.assert_array_equal(a["kills"], z["kills"])
    predictors(a)
    d = prepare(a)
    i = np.flatnonzero(d["eligible"])
    rival = d["b"][i]
    h = z["i"][i]
    code = t["code"][i, rival]
    who = code // 7 % 5 + 5 * (h // 5)
    yes = (code < 140) & (code // 35 % 2 == 1) & (who != h)
    np.testing.assert_array_equal(yes, d["y"][i])
    np.testing.assert_array_equal(who[yes], d["who"][i][yes])
    np.testing.assert_array_equal(t["lag"][i, rival], d["lead"][i])
    np.testing.assert_array_equal(z["reports"][i].reshape(len(i), 10, 4), d["sound"][i])
    print("eligible, helpers", len(i), yes.sum(), flush=True)
    return a, d


def external(z, d, i, s, role):
    p = np.zeros((len(i), 5))
    for tr, te in zip(z["train"][s], z["test"][s], strict=True):
        u = tr & d["eligible"]
        keep = te[i] & d["eligible"][i]
        if not keep.any():
            continue
        v = i[keep]
        assert not np.intersect1d(z["r"][u], z["r"][v]).size
        m = intercept(design(d["designs"]["cover"], u))
        contact = d["state"] > 0
        hit = (d["state"] == 1) | (d["state"] == 2)
        pr = np.ones(len(v))
        for outcome, mask in [(contact, u), (hit, u & contact), (d["y"], u & hit)]:
            pr *= expit(m[v] @ fit(m[mask], outcome[mask].astype(float), 80))
        share = choose(role, d["mates"], u & d["y"], v, d["who"])
        p[keep] = pr[:, None] * share.reshape(-1, 2, 5).sum(1)
    return p


def roles(z, d, i, p):
    q = p[np.arange(len(i)), d["b"][i], :, 1]
    mates = d["mates"][i].reshape(-1, 2, 5).any(1)
    return q * mates[:, None, :, None]


def losses(z, d, t, i, p, w):
    h = t["code"][i]
    y = np.eye(141, dtype="f")[h][..., :140].reshape(p.shape)
    a = roles(z, d, i, p).astype(float)
    b = roles(z, d, i, y).astype(float)
    live = z["live"][i]

    def local(q, r):
        loss = ((q - r) ** 2).sum(2) + ((q - r).sum(2)) ** 2
        return (loss * live).sum(1) / live.sum(1)

    result = dict(
        full=local(p.reshape(len(i), 10, -1), y.reshape(len(i), 10, -1)),
        direction=local(p.sum((2, 4, 5)), y.sum((2, 4, 5))),
        timing=local(p.sum((3, 4, 5)), y.sum((3, 4, 5))),
        safe_all=local(p[..., 4].sum(2).reshape(len(i), 10, -1), y[..., 4].sum(2).reshape(len(i), 10, -1)),
        trade_all=local(p[..., 6].sum(2).reshape(len(i), 10, -1), y[..., 6].sum(2).reshape(len(i), 10, -1)),
        win=(w - z["frame"].win.to_numpy(float)[i]) ** 2,
    )
    for name, get in dict(
        late=lambda x: x[:, 1].sum(2),
        early=lambda x: x[:, 0].sum(2),
        trade=lambda x: x[:, :, :, 6].sum(1),
        safe=lambda x: x[:, :, :, 4].sum(1),
        convert=lambda x: x[:, :, :, 2:].sum((1, 3)),
        survive=lambda x: x[:, :, :, [0, 2, 4]].sum((1, 3)),
    ).items():
        result[name] = cat(get(a), get(b))
    return result, a.sum((1, 3))


def cat(a, b):
    return ((a - b) ** 2).sum(1) + ((a - b).sum(1)) ** 2


def names(p, y, common):
    mass = p.sum(1)
    role = p / mass.clip(1.0e-15)[:, None]
    return dict(
        named=cat(p, y),
        ally=(mass - y.sum(1)) ** 2,
        fixed=cat(role * common[:, None], y),
        given=cat(role, y),
        rank=(role.argmax(1) != y.argmax(1)).astype(float),
    )


def main():
    z, _ = load()
    t = targets(z)
    a, d = focus(z, t)
    role = assignment_inputs(a, d)["role"]
    frame = development()[0]
    rows = []
    for s in SPLITS:
        keys = MAIN + (TEST if s == "strict" else ())
        pool = {}
        probs = {}
        for key in keys:
            i, p, w = read(z, s, key)
            pool[key], probs[key] = losses(z, d, t, i, p, w)
        probs["wavellite"] = external(z, d, i, s, role)
        probs["blend"] = 0.5 * (probs["wavellite"] + probs["react"])
        y = np.eye(5)[d["who"][i] % 5] * d["y"][i, None]
        common = probs["react"].sum(1)
        for k, v in probs.items():
            pool.setdefault(k, {}).update(names(v, y, common))
        use = d["eligible"][i]
        cue = z["reports"][i, d["b"][i], 0]
        multiple = use & d["y"][i] & (d["mates"][i].sum(1) > 1)
        r = np.arange(len(i))
        sel = r[use]
        scopes = dict(
            all=sel,
            every=r,
            multiple=r[multiple],
            first=sel[first(z["r"][i[sel]], z["tick"][i[sel]], -sel)],
            gun=r[use & (cue[:, 0] > 0)],
            step=r[use & (cue[:, 1] > 0)],
            unengaged=r[use & ~d["prior"][i]],
        )
        for scope, g in scopes.items():
            if len(g) < 10:
                continue
            stat = bootstrap(frame, z["r"][i[g]])
            for k, ref in [("react", k) for k in [*keys[1:], "wavellite"]] + [
                ("blend", "react"),
                ("blend", "wavellite"),
            ]:
                for task in sorted(pool[k].keys() & pool[ref].keys()):
                    if task in ("full", "direction", "timing", "safe_all", "trade_all", "win"):
                        if scope != "every":
                            continue
                    elif task in ("given", "rank"):
                        if scope != "multiple":
                            continue
                    elif scope != "all" and (scope in ("multiple", "every") or task not in ("named", "late")):
                        continue
                    v = pool[k][task][g]
                    u = pool[ref][task][g]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            model=k,
                            ref=ref,
                            task=task,
                            n=len(g),
                            base=u.mean(),
                            score=v.mean(),
                            **stat(u - v),
                        )
                    )
        print(s, "named", pool["react"]["named"][sel].mean(), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "xenotimescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='named'").to_string(index=False))


if __name__ == "__main__":
    main()
