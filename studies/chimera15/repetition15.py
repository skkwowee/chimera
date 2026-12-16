"""Test how a full-roster trajectory differs from earlier rounds in the same half."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from quietgate15 import gate
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def distances(now, earlier):
    # Current and prior positions have shape (time, team, player, coordinate).
    delta = now[:, :, :, None] - earlier[:, :, None, :]
    paths = np.linalg.norm(delta, axis=-1).mean(0)
    out = []
    for cost in paths:
        rows, cols = linear_sum_assignment(cost)
        matched = cost[rows, cols]
        aligned = cost.diagonal()
        shifted = np.roll(cost, 1, axis=1).diagonal()
        out.append([[v.mean(), v.max()] for v in (matched, aligned, shifted, cost)])
    return np.array(out)


def history(d, h):
    pos = h[:, ::4, :, :3].reshape(-1, 5, 2, 5, 3).astype(float) / 1000
    full = (h[:, -1, :, 5] > 0).all(1)
    rounds = d["round"].to_numpy()
    usable = full & (rounds >= 1) & (rounds <= 24)
    z = np.zeros((len(h), 3, 2, 4, 2))
    count = np.zeros(len(h), int)
    for indices in d.groupby(["series", "demo", "seconds", (d["round"] - 1) // 12]).indices.values():
        ix = indices[usable[indices]]
        ix = ix[np.argsort(rounds[ix])]
        assert (np.diff(rounds[ix]) > 0).all()
        for k, i in enumerate(ix[1:], 1):
            past = ix[:k]
            assert (rounds[past] < rounds[i]).all()
            costs = np.array([distances(pos[i], pos[j]) for j in past])
            count[i] = k
            z[i, 0] = costs[-1]
            z[i, 1] = costs.mean(0)
            z[i, 2] = costs.min(0)
    return count, z


def main():
    from features14 import development, make_blocks

    d, h, r, y = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    count, z = history(d, h)
    full = (h[:, -1, :, 5] > 0).all(1)
    usable = count > 0
    quiet = gate(h, np.load(DEST / "observed_local.npy", mmap_mode="r"))
    assert (full[usable]).all()
    # Reordering rows or dropping later rounds must leave prior summaries unchanged.
    ix = np.flatnonzero(d["round"].to_numpy() <= 6)[::-1]
    earlier, test = history(d.iloc[ix], h[ix])
    np.testing.assert_array_equal(earlier, count[ix])
    np.testing.assert_allclose(test, z[ix])
    b = make_blocks(d, h, r)
    step = np.linalg.norm(h[:, ::4, :, :3] - h[:, -1:, :, :3], axis=-1).reshape(len(d), 5, 2, 5)
    travel = np.stack([step.min(3), step.mean(3), step.max(3)], axis=-1).reshape(len(d), -1)
    state = np.c_[b["phase"], b["economy"], h[:, -1, 0, 13], b["route"], count]
    blocks = {key: z[:, :, :, k, :].reshape(len(d), -1) for k, key in enumerate(("formation", "slot", "shift"))}
    rows = []
    for split in ("teams", "maps"):
        folds = []
        for f in range(8):
            tr, te = partition(d, f)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr if name is None else tr[~same[tr]]
                test = te if name is None else te[same[te]]
                if usable[test].any():
                    folds.append((train[usable[train]], test[usable[test]]))
        for task, t in (
            ("win", d.win.to_numpy()),
            ("change", np.where(y < 3, y != 1, -1)),
            ("direction", np.where(np.isin(y, [0, 2]), y == 2, -1)),
        ):
            preds = {key: np.full(n, np.nan) for key in ("base", *blocks)}
            for tr, test in folds:
                train = tr[t[tr] >= 0]
                wt = round_weights(d.iloc[train])

                def scale(x, train=train, test=test):
                    mu, sd = x[train].mean(0), x[train].std(0).clip(min=1e-4)
                    return ((x[np.r_[train, test]] - mu) / sd).clip(-6, 6)

                base = np.c_[scale(state), 0.25 * scale(travel)]
                for key, p in preds.items():
                    x = base if key == "base" else np.c_[base, 0.25 * scale(blocks[key])]
                    model = LogisticRegression(C=0.005, max_iter=400).fit(
                        x[: len(train)], t[train], sample_weight=wt / wt.mean()
                    )
                    p[test] = model.predict_proba(x[len(train) :])[:, 1]
            assert all(np.array_equal(np.isfinite(p), usable[:n]) for p in preds.values())
            for group, mask in (("eligible", usable), ("quiet", usable & quiet)):
                idx = np.flatnonzero(mask[:n] & (t[:n] >= 0))
                frame = dev.iloc[idx]
                w = weights(frame)
                for ctrl, key in (("base", "formation"), ("base", "slot"), ("shift", "slot"), ("formation", "slot")):
                    ref = (preds[ctrl][idx] - t[idx]) ** 2
                    new = (preds[key][idx] - t[idx]) ** 2
                    by = pd.Series(w * (ref - new)).groupby(frame["map"].to_numpy()).sum()
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            group=group,
                            control=ctrl,
                            recipe=key,
                            n=len(idx),
                            reference=w @ ref,
                            brier=w @ new,
                            maps=(by > 0).sum(),
                            **interval(frame, w, ref - new),
                        )
                    )
            print(split, task, flush=True)
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "repetition.csv", index=False)


if __name__ == "__main__":
    main()
