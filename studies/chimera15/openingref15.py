"""Separate current movement, past openings and side-specific map geometry."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import update
from quietgate15 import gate
from repeatimpact15 import references
from sklearn.linear_model import LogisticRegression
from stackmark15 import inputs
from swing15 import DEST, partition, round_weights, weights


def distances(pos, active, prior, available):
    diff = pos[None, :, :, :, None] - prior[:, :, :, None, :]
    cost = np.linalg.norm(diff, axis=-1).mean(1)
    keep = active[None, :, :, None] & available[:, :, None, :]
    assert keep.any((2, 3)).all()
    pair = np.stack([(cost * keep).sum((2, 3)) / keep.sum((2, 3)), (cost * keep).max((2, 3))], axis=-1)
    return np.stack([pair[-1], pair.mean(0), pair.min(0)]).ravel()


def anchors(d, h):
    pos = h[:, ::4, :, :3].reshape(-1, 5, 2, 5, 3).astype(float) / 1000
    active = (h[:, -1, :, 5] > 0).reshape(-1, 2, 5)
    rounds = d["round"].to_numpy()
    seconds = d.seconds.to_numpy()
    blocks = {key: np.zeros((len(d), 12)) for key in ("own", "prior", "other", "across", "start")}
    count = np.zeros(len(d), int)
    for indices in d.groupby(["series", "demo"]).indices.values():
        first = np.array(
            [
                ix[np.argmin(seconds[ix])]
                for k in sorted(set(rounds[indices]))
                if k <= 24
                for ix in [indices[rounds[indices] == k]]
            ]
        )
        for i in indices[rounds[indices] <= 24]:
            opening = first[rounds[first] == rounds[i]].item()
            past = first[rounds[first] < rounds[i]]
            side = (rounds[i] - 1) // 12
            same = past[(rounds[past] - 1) // 12 == side]
            other = past[(rounds[past] - 1) // 12 != side]
            assert seconds[opening] <= seconds[i]
            count[i] = len(same)
            if not len(same):
                continue
            for key, ix in (
                ("own", np.array([opening])),
                ("prior", same),
                ("other", other),
                ("across", past),
                ("start", same),
            ):
                if not len(ix):
                    continue
                ref = pos[ix, :1] if key == "start" else pos[ix]
                blocks[key][i] = distances(pos[i], active[i], ref, active[ix])
    return count, blocks


def predict(d, state, blocks, usable, t, n, split, strength=0.25):
    scores = {key: np.zeros(n) for key in ("base", *blocks)}
    seen = np.zeros(n, int)
    for f in range(8):
        tr, te = partition(d, f)
        for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
            same = d["map"].eq(name).to_numpy()
            train = tr[usable[tr] & (t[tr] >= 0) & ~same[tr]]
            test = te[usable[te] & (same[te] if name is not None else True)]
            if not len(test):
                continue
            seen[test] += 1
            wt = round_weights(d.iloc[train])

            def scale(v, train=train, test=test):
                return ((v[np.r_[train, test]] - v[train].mean(0)) / v[train].std(0).clip(min=1e-4)).clip(-6, 6)

            base = scale(state)
            for key in scores:
                design = base if key == "base" else np.c_[base, strength * scale(blocks[key])]
                fit = LogisticRegression(C=0.005, max_iter=400).fit(
                    design[: len(train)], t[train], sample_weight=wt / wt.mean()
                )
                scores[key][test] = fit.decision_function(design[len(train) :])
    np.testing.assert_array_equal(seen, usable[:n])
    return {key: scores[key] - scores["base"] for key in blocks}


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    ref = references(d, h, y, dev, m, x)
    count, blocks = anchors(d, h)
    ix = np.flatnonzero(d["round"].to_numpy() <= 4)[::-1]
    sub, check = anchors(d.iloc[ix], h[ix])
    np.testing.assert_array_equal(sub, count[ix])
    for key in blocks:
        np.testing.assert_allclose(blocks[key][ix], check[key])
    full = (h[:, -1, :, 5] > 0).all(1)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    state = np.c_[x, count, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        for group, mask in (("ten", full), ("reduced", ~full), ("second", full & (d["round"].to_numpy() > 12))):
            usable = mask & (count > 0)
            chosen = ("prior", "other", "own") if group == "second" else ("prior", "across", "own", "start")
            for task, t in (
                ("change", np.where(y < 3, y != 1, -1)),
                ("direction", np.where(np.isin(y, [0, 2]), y == 2, -1)),
                ("win", d.win.to_numpy()),
            ):
                scores = predict(d, state, {k: blocks[k] for k in chosen}, usable, t, n, split)
                models = {"candidate": m["candidate"]["win"][:, 1]} if task == "win" else ref
                truth = t[:n] if task == "win" else np.eye(5)[y[:n]]
                for block, q in models.items():
                    old = ((q - truth) ** 2).reshape(n, -1).sum(1)
                    for key, delta in scores.items():
                        p = update(q, delta, task)
                        np.testing.assert_allclose(p[~usable[:n]], q[~usable[:n]], atol=1e-7)
                        new = ((p - truth) ** 2).reshape(n, -1).sum(1)
                        diff = old - new
                        by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
                        rows.append(
                            dict(
                                split=split,
                                group=group,
                                task=task,
                                block=block,
                                recipe=key,
                                affected=usable[:n].sum(),
                                reference=w @ old,
                                brier=w @ new,
                                quiet=w @ (quiet * diff),
                                maps=(by > 0).sum(),
                                **interval(dev, w, diff),
                            )
                        )
                print(split, group, task, flush=True)
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "openingref.csv", index=False)


if __name__ == "__main__":
    main()
