"""Choose complementary out-of-fold forecasts by minimizing average residual error."""

import argparse
import json

import numpy as np
import pandas as pd
from blend14 import read
from calibrate14 import combine, fold_loss
from features14 import HERE, OUT
from search14 import TASKS, target


def residuals(d, idx, truth, prob):
    pos = idx[truth[idx] >= 0]
    sub = d.iloc[pos]
    keys = ["series", "demo", "round"]
    size = sub.groupby(keys).seconds.transform("size")
    counts = sub.drop_duplicates(keys).groupby("series").size()
    series = sub.groupby("fold").series.transform("nunique")
    weights = (1 / (size * sub.series.map(counts) * series)).to_numpy()
    classes = prob.shape[2]
    scaled = np.sqrt(weights / (2 if classes == 2 else 1))
    e = (prob[:, pos] - np.eye(classes)[truth[pos]]) * scaled[None, :, None]
    matrices = []
    for fold in range(8):
        take = sub.fold.to_numpy() == fold
        m = e[:, take].reshape(len(e), -1)
        matrices.append(m @ m.T)
    return np.stack(matrices)


def greedy(matrix, k):
    # Sum of inner products of the running residual with each candidate.
    cross = np.zeros(len(matrix))
    chosen = []
    for _ in range(k):
        best = int(np.argmin(matrix.diagonal() + 2 * cross))
        cross += matrix[best]
        chosen.append(best)
    return chosen


def specification(selected, names, power):
    picked = [names[i] for i in selected]
    trees = [k for k in picked if k.startswith("tree-")]
    neural = [k for k in picked if not k.startswith("tree-")]
    return dict(neural=neural, trees=trees, share=len(neural) / len(picked), power=power)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=10)
    stage = parser.parse_args().round
    ranks = pd.read_csv(HERE / f"development/round{stage}.csv")
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    y = np.load(OUT / "labels.npy")
    rows = []
    specs = {}
    for task in TASKS:
        truth = target(d, y, task)
        sub = ranks[(ranks.task == task) & (ranks.name != "reference")].sort_values("name")
        names = sub.name.tolist()
        assert sub.name.is_unique and sub.name.str.contains(r"^tree-|-n3$").all()
        prob = np.stack([read(d, idx, k, task).astype(float) for k in names])
        gram = residuals(d, idx, truth, prob)
        np.testing.assert_allclose(gram.mean(0).diagonal(), sub.brier, atol=1e-8)
        measure = fold_loss(d, truth, idx)
        for omit in range(-1, 8):
            keep = np.arange(8) != omit
            sequence = greedy(gram[keep].mean(0), 8)
            for n in [4, 8]:
                chosen = sequence[:n]
                avg = prob[chosen].mean(0)
                options = []
                for power in [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]:
                    p = avg**power
                    score = measure(p / p.sum(1, keepdims=True))
                    options.append((score[keep].mean(), power, score))
                train, power, score = min(options, key=lambda z: z[0])
                spec = specification(chosen, names, power)
                if omit < 0:
                    if spec["trees"] and spec["neural"]:
                        cache = {names[i]: prob[i] for i in chosen}
                        np.testing.assert_allclose(measure(combine(cache, **spec)), score)
                    specs.setdefault(n, {})[task] = dict(**spec, brier=train)
                rows.append(
                    dict(
                        task=task,
                        size=n,
                        omit=omit,
                        selection=train,
                        evaluation=score[omit] if omit >= 0 else score.mean(),
                        power=power,
                        components=" ".join(names[i] for i in chosen),
                    )
                )
        del prob, gram
        print(task, flush=True)
    table = pd.DataFrame(rows)
    print(table[table.omit >= 0].groupby(["task", "size"]).evaluation.mean())
    table.to_csv(OUT / f"diverse{stage}.csv", index=False)
    for n, settings in specs.items():
        (OUT / f"diverse{stage}_{n}.json").write_text(json.dumps(settings, indent=2) + "\n")
        print(n, [(task, s["brier"]) for task, s in settings.items()])


if __name__ == "__main__":
    main()
