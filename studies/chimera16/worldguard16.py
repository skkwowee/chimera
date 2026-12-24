"""C4 exposure at opening, competing defenders and sight lines for escorts. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldduel16 import development
from worldobjective16 import OUT, align, compare, data, design, fit, inputs
from worldresource16 import resource


def prepare():
    meta, g, folds, i, role, y, models, ctx, win, _, lag = inputs()
    _, rev, paths = align(g, i, y, lag)
    ids, bank = design(g, i, rev, paths, models)
    valid, delay, common, _, route, _, near, c, _ = data(ids, ctx)
    assert valid.all() and not c[:, 5:].any()
    s, v, tick, r = ids
    with np.load(OUT / "deltarole-local.npz") as f:
        j = pd.Index(f["r"]).get_indexer(r)
        assert (j >= 0).all()
        x = f["x"][j, -1]
        np.testing.assert_array_equal(f["tick"][j], tick)
    n = len(g)
    live = x[:, :, 5] > 0
    team = live[:, :5]
    a = c[:, :5]

    def mat(edge):
        out = np.zeros((n, 10, 10))
        out[i, s, v] = edge
        return out

    geom = bank["pair"]
    line = mat(models["space"][:, -3])
    aimed = mat(models["aim"][:, -4])
    ready = mat(models["space"][:, 15] * (1 - models["space"][:, 17]))
    projected = mat(geom[:, -4])
    focus = mat(geom[:, -3])

    def channels(a, reverse=False, peer=False):
        z = a[:, None, :]
        active = (team - a)[:, :, None]
        attack = (
            focus
            if not reverse
            else mat(np.maximum(paths[:, 1, :2, :, 1].max((1, 2)), paths[:, 2:, :2, 0, 1].max((1, 2))))
        )
        danger = (
            projected
            if not reverse
            else mat(np.maximum(paths[:, 1, :2, :, 0].max((1, 2)), paths[:, 2:, :2, 0, 0].max((1, 2))))
        )

        def enemy(f):
            return (f[:, 5:, :5] * z).sum(2)

        def best(u):
            return u.max(1)

        watch = enemy(line)
        shot = enemy(line * aimed * ready)
        access = enemy(danger)
        threat = enemy(attack * ready)
        helper = (attack[:, :5, 5:] * ready[:, :5, 5:] * active).max(1)
        if peer:
            helper = helper.copy()
            for k in range(n):
                ix = np.flatnonzero(live[k, 5:])
                helper[k, ix] = helper[k, np.roll(ix, 1)]
        location = near[:, 0, 5:]
        return np.c_[
            best(watch),
            best(shot),
            best(access),
            best(threat),
            best(access * location),
            best(threat * helper),
            best(access * helper),
            best(threat * (1 - helper)),
        ]

    wrong = a.copy()
    for k in range(n):
        ix = np.flatnonzero(team[k])
        wrong[k, ix] = a[k, np.roll(ix, 1)]
    base = route[:, 0]
    carried = (x[:, :5, 16:18] * a[:, :, None]).sum(1)
    state = np.c_[base, carried, (x[:, :5, 5] * a).sum(1) / 100, (x[:, :5, 7] * a).sum(1) / 4500]
    features = channels(a)
    designs = dict(
        route=base,
        state=state,
        line=np.c_[state, features[:, :2]],
        threat=np.c_[state, features[:, :5]],
        cover=np.c_[state, features],
        wrong=np.c_[state, channels(wrong)],
        peer=np.c_[state, channels(a, peer=True)],
        reverse=np.c_[state, channels(a, reverse=True)],
    )
    d = development()[0]
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    death = np.full(n, np.inf)
    times = np.full((n, 10), np.inf)
    for h, id0 in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [id0, id0 + 1])
        _, stamp, _, b, _, kind, _ = log[lo:hi].T
        dt = stamp - tick[h]
        ok = (dt > 0) & (dt < delay[h]) & (kind == 1) & (b >= 0)
        np.minimum.at(times[h], b[ok], dt[ok])
        ok &= c[h, b] > 0
        if ok.any():
            death[h] = dt[ok].min()
    print("carrier, inside, equipped", a.sum(), carried.sum(0), flush=True)
    u, slot, _, _, _, _, wrong, players = resource(ids, i, role, models, bank)
    mark = c[u, slot].astype(bool)
    np.testing.assert_array_equal(u[mark], np.flatnonzero(a.any(1)))
    np.testing.assert_array_equal(times[u, slot][mark], death[a.any(1)])
    pool = {k: np.c_[players[k], mark, common[u, -2]] for k in ["base", "cue", "swing"]}
    pool["wrong"] = np.c_[pool["swing"][:, :7], players["swing"][wrong, 7:], mark, common[u, -2]]
    return meta, g, folds, designs, delay, death, a.any(1), win, (u, slot, mark, times[u, slot], pool)


def main():
    meta, g, folds, models, delay, death, held, win, shared = prepare()
    u, slot, mark, times, pool = shared
    n = len(g)
    rows = []
    counts = []
    tests = [
        ("state", "route"),
        ("line", "state"),
        ("threat", "line"),
        ("cover", "threat"),
        ("cover", "state"),
        ("cover", "wrong"),
        ("cover", "peer"),
        ("cover", "reverse"),
    ]
    for split, (tr, test) in folds.items():
        use = test.any(0)
        fold = test.argmax(0)
        for sec in [2, 5, 10, 15, 30]:
            for name, label, mask in [
                ("plant", delay <= sec * 64, np.ones(n, bool)),
                ("carrier_death", death <= sec * 64, held),
                ("win", win, np.ones(n, bool)),
            ]:
                if (name == "win" and sec != 15) or (sec == 2 and name != "carrier_death"):
                    continue
                scores = {}
                eligible = use & mask
                preds = {}
                contrasts = tests.copy()
                if name == "carrier_death":
                    for key, z in pool.items():
                        w = fit(
                            z,
                            (times <= sec * 64) * 0.998 + 0.001,
                            np.arange(len(u)),
                            tr[:, u].astype(float),
                            True,
                            pen=40,
                        )
                        pred = np.zeros(n)
                        pred[u[mark]] = expit((w[fold[u[mark]]] * z[mark]).sum(1))
                        preds["all_" + key] = pred
                    for key, select in [("carrier_only", mark), ("others_only", ~mark)]:
                        z = np.delete(pool["swing"], -2, axis=1)
                        w = fit(
                            z[select],
                            (times[select] <= sec * 64) * 0.998 + 0.001,
                            np.arange(select.sum()),
                            tr[:, u[select]].astype(float),
                            True,
                            pen=40,
                        )
                        pred = np.zeros(n)
                        pred[u[mark]] = expit((w[fold[u[mark]]] * z[mark]).sum(1))
                        preds[key] = pred
                    contrasts += [
                        ("all_swing", k)
                        for k in [
                            "carrier_only",
                            "others_only",
                            "state",
                            "cover",
                            "threat",
                            "all_base",
                            "all_wrong",
                            "all_cue",
                        ]
                    ]
                for key, x in models.items():
                    w = fit(x, label * 0.998 + 0.001, np.arange(n), (tr & mask).astype(float), True, pen=40)
                    preds[key] = expit((w[fold] * x).sum(1))
                for key, p in preds.items():
                    scores[key] = ((p - label) ** 2)[:, None]
                    top = np.flatnonzero(eligible)[np.argsort(-p[eligible], kind="stable")[:50]]
                    counts.append(
                        dict(
                            split=split,
                            seconds=sec,
                            endpoint=name,
                            model=key,
                            n=eligible.sum(),
                            actual=label[eligible].sum(),
                            expected=p[eligible].sum(),
                            actual50=label[top].sum(),
                            expected50=p[top].sum(),
                        )
                    )
                compare(rows, meta, g, eligible, sec * 64, "opening", split, scores, contrasts, [name])
        print(split, flush=True)
    for key, items in [("scores", rows), ("counts", counts)]:
        pd.DataFrame(items).to_csv(OUT / f"worldguard16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
