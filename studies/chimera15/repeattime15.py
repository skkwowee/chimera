"""Does the earlier-round signal require matching the clock and both trajectories?"""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import update
from quietgate15 import gate
from repeatimpact15 import references
from repetition15 import history
from sklearn.linear_model import LogisticRegression
from stackmark15 import inputs
from swing15 import DEST, partition, round_weights, weights


def compare(now, earlier):
    diff = now[None, :, :, :, None] - earlier[:, :, :, None, :]
    cost = np.linalg.norm(diff, axis=-1).mean(1)
    pair = np.stack([cost.mean((2, 3)), cost.max((2, 3))], axis=-1)
    return np.stack([pair[-1], pair.mean(0), pair.min(0)]).ravel()


def controls(d, h, count):
    pos = h[:, ::4, :, :3].reshape(-1, 5, 2, 5, 3).astype(float) / 1000
    full = (h[:, -1, :, 5] > 0).all(1)
    rounds = d["round"].to_numpy()
    keys = ["series", "demo", "round", "seconds"]
    opening = d.groupby(keys[:3])["seconds"].transform("idxmin").to_numpy()
    assert np.array_equal(d.index.to_numpy(), np.arange(len(d)))
    print("Rounds starting after 10s", int((d.iloc[np.unique(opening)].seconds > 10).sum()), flush=True)
    result = {key: np.zeros((len(d), 12)) for key in ("aligned", "opening", "frozen", "reversed", "self")}
    for indices in d.groupby(["series", "demo", "seconds", (d["round"] - 1) // 12]).indices.values():
        ix = indices[full[indices] & (rounds[indices] <= 24)]
        ix = ix[np.argsort(rounds[ix])]
        for k, i in enumerate(ix[1:], 1):
            assert k == count[i]
            past = ix[:k]
            assert (rounds[past] < rounds[i]).all()
            assert (opening[past] >= 0).all()
            now = pos[i]
            for key, earlier in (
                ("aligned", pos[past]),
                ("opening", pos[opening[past]]),
                ("frozen", pos[past, -1:]),
                ("reversed", pos[past, ::-1]),
                ("self", pos[i : i + 1, :1]),
            ):
                result[key][i] = compare(now, earlier)
    return result


def main():
    d, h, y, dev, m, x = inputs()
    ref = references(d, h, y, dev, m, x)
    n = len(dev)
    count, z = history(d, h)
    blocks = controls(d, h, count)
    np.testing.assert_allclose(blocks["aligned"], z[:, :, :, 3, :].reshape(len(d), -1))
    state = np.c_[x, count, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    truth = np.eye(5)[y[:n]]
    t = np.where(y < 3, y != 1, -1)
    w = weights(dev)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    rows = []
    for split in ("teams", "maps"):
        scores = {key: np.zeros(n) for key in ("base", *blocks)}
        seen = np.zeros(n, int)
        for f in range(8):
            tr, te = partition(d, f)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr[(count[tr] > 0) & (t[tr] >= 0) & ~same[tr]]
                test = te[(count[te] > 0) & (same[te] if name is not None else True)]
                if not len(test):
                    continue
                seen[test] += 1
                wt = round_weights(d.iloc[train])

                def scale(v, train=train, test=test):
                    return ((v[np.r_[train, test]] - v[train].mean(0)) / v[train].std(0).clip(min=1e-4)).clip(-6, 6)

                base = scale(state)
                for key in scores:
                    design = base if key == "base" else np.c_[base, 0.25 * scale(blocks[key])]
                    fit = LogisticRegression(C=0.005, max_iter=400).fit(
                        design[: len(train)], t[train], sample_weight=wt / wt.mean()
                    )
                    scores[key][test] = fit.decision_function(design[len(train) :])
        np.testing.assert_array_equal(seen, count[:n] > 0)
        for block, q in ref.items():
            losses = {k: ((update(q, v - scores["base"], "change") - truth) ** 2).sum(1) for k, v in scores.items()}
            for key, old in losses.items():
                if key == "aligned":
                    continue
                new = losses["aligned"]
                diff = old - new
                by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
                rows.append(
                    dict(
                        split=split,
                        block=block,
                        control=key,
                        reference=w @ old,
                        brier=w @ new,
                        quiet=w @ (quiet * diff),
                        maps=(by > 0).sum(),
                        **interval(dev, w, diff),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "repeattime.csv", index=False)


if __name__ == "__main__":
    main()
