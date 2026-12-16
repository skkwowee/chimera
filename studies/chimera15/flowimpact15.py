"""Cross-fit rival approach forecasts within each outer training split before estimating value."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from flowtrees15 import geometry, trees
from markshift15 import update
from quietgate15 import gate
from repeatimpact15 import references
from rivalflow15 import targets
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from stackmark15 import inputs
from swing15 import DEST, partition, round_weights, weights


def main(experiment=None):
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    q = references(d, h, y, dev, m, x)["initial"]
    state = np.c_[x, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    keys = ["series", "demo", "round", "seconds"]
    idx = d.set_index(keys).index.get_indexer(d.assign(seconds=d.seconds + 5).set_index(keys).index)
    lab = targets(h, idx)[:, :, 0]
    w = round_weights(d)
    full = (h[:, -1, :, 5] > 0).all(1)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    control = geometry(h)
    series = d.series.to_numpy()
    slow = (np.linalg.norm(h[:, -1, :, :3] - h[:, -3, :, :3], axis=-1) < 50).reshape(len(d), 2, 5)
    prefix = "flowimpact"
    labels = ("pressure", "still", "peer")
    if experiment is not None:
        prefix = "flowsurprise"
        labels = ("expected", "unexpected", "peer")
        full, counts, history = experiment(d, h, idx, lab)
        assert full[:n].sum() == 3974
    tasks = dict(
        win=d.win.to_numpy(), change=np.where(y < 3, y != 1, -1), direction=np.where(np.isin(y, [0, 2]), y == 2, -1)
    )
    rows = []
    for split in ("teams", "maps"):
        shifts = {key: np.zeros((n, 3)) for key in tasks}
        seen = np.zeros(n, int)
        for f in range(8):
            tr, te = partition(d, f)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr[~same[tr]]
                test = te[same[te] if name else np.ones(len(te), bool)]
                evaluation = test
                test = test[full[test]]
                seen[test] += 1
                pred = np.full((len(d), 10), np.nan)
                checks = np.zeros(len(d), int)

                def fit(a, b, name=name, same=same, pred=pred, checks=checks):
                    assert not set(series[a]) & set(series[b])
                    links = idx[a]
                    assert np.isin(links[links >= 0], a).all()
                    if name:
                        assert not same[a].any()
                    pred[b] = trees(control, lab, a[y[a] < 3], b, w)
                    checks[b] += 1

                for i, j in GroupKFold(3).split(train, groups=series[train]):
                    fit(train[i], train[j])
                fit(train, evaluation)
                assert (checks[np.r_[train, evaluation]] == 1).all()
                p = pred.reshape(-1, 2, 5)
                blocks = [np.c_[p.mean(2), p.max(2)], (p * slow).mean(2), (np.roll(p, 1, 2) * slow).mean(2)]
                base = np.c_[state, slow.mean(2)]
                if experiment is not None:
                    active = np.r_[train[full[train]], test]
                    blocks = history(p, active)
                    base = np.c_[state, counts]
                for key, t in tasks.items():
                    a = train[full[train] & (t[train] >= 0)]
                    wt = round_weights(d.iloc[a])

                    def scale(z, a=a, test=test):
                        return ((z[np.r_[a, test]] - z[a].mean(0)) / z[a].std(0).clip(min=1e-4)).clip(-6, 6)

                    b = scale(base)
                    z, u, v = [0.25 * scale(block) for block in blocks]
                    scores = []
                    for design in [b, np.c_[b, z], np.c_[b, z, u], np.c_[b, z, v]]:
                        fitmodel = LogisticRegression(C=0.005, max_iter=400).fit(
                            design[: len(a)], t[a], sample_weight=wt / wt.mean()
                        )
                        scores.append(fitmodel.decision_function(design[len(a) :]))
                    shifts[key][test] = np.stack(scores[1:], 1) - scores[0][:, None]
                print(split, f, name, flush=True)
        np.testing.assert_array_equal(seen, full[:n])
        wt = weights(dev)
        for key, delta in shifts.items():
            base = m["candidate"]["win"][:, 1] if key == "win" else q
            truth = tasks[key][:n] if key == "win" else np.eye(5)[y[:n]]
            loss = {"base": ((base - truth) ** 2).reshape(n, -1).sum(1)}
            for j, label in enumerate(labels):
                loss[label] = ((update(base, delta[:, j], key) - truth) ** 2).reshape(n, -1).sum(1)
            first, second, peer = labels
            for ctrl, label in [("base", first), ("base", second), (first, second), (peer, second)]:
                diff = loss[ctrl] - loss[label]
                rows.append(
                    dict(
                        split=split,
                        task=key,
                        control=ctrl,
                        recipe=label,
                        reference=wt @ loss[ctrl],
                        brier=wt @ loss[label],
                        quiet=wt @ (quiet * diff),
                        **interval(dev, wt, diff),
                    )
                )
        table = pd.DataFrame(rows)
        table.to_csv(DEST / f"{prefix}.csv", index=False)
        print(table.tail(12).round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
