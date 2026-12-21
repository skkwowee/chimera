"""Development-only ablations within the frozen exclusive opener model.

Static angular cluster includes a visibility interaction. Environment
features concern only pairs excluding both hypothetical endpoints. Lag
changes their aim to half a second earlier with fixed position, sight and
readiness. Forward/reverse move the cluster only, ignoring walls. Full
also includes a readiness times proximity times enemy health interaction.
Conditional scores assume the opener identity. Prospective scores integrate
over all candidate openers with gapopener16 first. Equal snapshot weights.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gapreplychain16 import (
    OUT,
    LogisticRegression,
    StandardScaler,
    development,
    features,
    folds,
    labels,
    load_forecasts,
    surroundings,
    transfer,
)


def design(d, h, row, a, b):
    values, p = features(d, h, row, a, b)
    env, _ = surroundings(h, row, a, b)
    frozen = h[:, -2:].copy()
    frozen[:, -1, :, 3:5] = frozen[:, 0, :, 3:5]
    lag, _ = surroundings(frozen, row, a, b)
    np.testing.assert_array_equal(lag[:, [0, 1, 2, 4, 7, 9, 12]], env[:, [0, 1, 2, 4, 7, 9, 12]])
    cluster = values[:, p : p + 4]
    near = env[:, :3]
    aim = env[:, [3, 5, 8, 10]]
    sight = env[:, [4, 9]]
    both = np.c_[near, aim, sight]
    plain = np.c_[cluster, both]
    extras = dict(
        cluster=cluster,
        near=near,
        aim=np.c_[near, aim],
        sight=np.c_[near, sight],
        both=both,
        plain=plain,
        armed=np.c_[plain, env[:, [6, 11]]],
        env=env,
        lag=np.c_[cluster, lag],
        forward=np.c_[values[:, p + 4 : p + 8], env],
        backward=np.c_[values[:, p + 8 : p + 12], env],
    )
    return values[:, :p], extras


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    live = h[:, -1, :, 5] > 0
    r, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    j += 5
    row = np.repeat(r, 2)
    a, b = np.c_[i, j].ravel(), np.c_[j, i].ravel()
    killer, victim, reply = labels(h)
    actual = (a == killer[row]) & (b == victim[row])
    label = np.where(killer < 0, 0, 1 + reply + 5 * (killer // 5))
    base, extras = design(d, h, row, a, b)
    more = base[:, 1] > 0
    allied = base[:, 0] > 1
    allowed = np.c_[np.ones(len(row), bool), more, more & allied, more, more & allied]
    rows = []
    for split in ("teams", "maps", "extra"):
        test = (r >= n) == (split == "extra")
        rr = row[test.repeat(2)]
        realized = actual[test.repeat(2)]
        idx, start = np.unique(r[test], return_index=True)
        np.testing.assert_array_equal(rr[realized], idx[killer[idx] >= 0])
        with (
            np.load(OUT / f"gapopener-{split}-local.npz") as first,
            np.load(OUT / f"gapreplychain-{split}-local.npz") as second,
        ):
            for key, v in dict(r=r, i=i, j=j).items():
                for cache in (first, second):
                    np.testing.assert_array_equal(cache[key], v[test])
            opening = first["first"]
            cached = {k: second[k].reshape(-1, 5) for k in ("base", "wrong", "full")}

        def store_scores(v, opening=opening, start=start, realized=realized):
            joint = np.add.reduceat(opening[:, :, None] * v.reshape(-1, 2, 5), start, axis=0)
            seq = np.c_[1 - joint.sum((1, 2)), joint.reshape(len(start), 10)]
            return v[realized], seq

        pred = {k: store_scores(v) for k, v in cached.items()}
        partitions = []
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            train = np.flatnonzero(actual & more & np.isin(row, tr))
            check = np.flatnonzero(np.isin(rr, te) & more[test.repeat(2)])
            partitions.append((train, check))
        glob = np.flatnonzero(test.repeat(2))
        for key, z in extras.items():
            v = np.zeros((len(rr), 5))
            v[~more[glob], 0] = 1
            for tr, te in partitions:
                train = np.c_[base[tr], z[tr]]
                sc = StandardScaler()
                model = LogisticRegression(C=0.03, max_iter=500).fit(sc.fit_transform(train), reply[row[tr]])
                assert model.n_iter_.max() < 500
                u = glob[te]
                probs = model.predict_proba(sc.transform(np.c_[base[u], z[u]])) * allowed[u]
                v[te] = probs / probs.sum(1, keepdims=True)
            np.testing.assert_allclose(v.sum(1), 1)
            pred[key] = store_scores(v)
        np.savez_compressed(OUT / f"gapreplyparts-{split}-local.npz", r=idx, **{k: p[1] for k, p in pred.items()})
        for task, at, target, width, col in [
            ("conditional", rr[realized], reply[rr[realized]], 5, 0),
            ("sequence", idx, label[idx], 11, 1),
        ]:
            truth = np.eye(width)[target]
            diff = setup(d, at)
            loss = {k: ((p[col] - truth) ** 2).sum(1) for k, p in pred.items()}
            log = {k: -np.log(p[col][np.arange(len(at)), target]) for k, p in pred.items()}
            compares = (
                [(k, "base") for k in pred]
                + [("full", k) for k in ("wrong", "plain", "armed", "env", "lag", "forward", "backward")]
                + [
                    ("aim", "near"),
                    ("sight", "near"),
                    ("both", "sight"),
                    ("both", "aim"),
                    ("plain", "both"),
                    ("armed", "plain"),
                    ("forward", "backward"),
                ]
            )
            for key, ref in compares:
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        n=len(at),
                        model=key,
                        ref=ref,
                        brier=loss[key].mean(),
                        **diff(loss[ref] - loss[key]),
                        logloss=log[key].mean(),
                        log_gain=(log[ref] - log[key]).mean(),
                    )
                )
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapreplyparts.csv", index=False)
    print(out.query("split=='extra' and task=='conditional'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
