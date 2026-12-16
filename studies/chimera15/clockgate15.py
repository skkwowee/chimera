"""Learn a late-phase threshold on training rounds and audit endpoint contributions."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checksubstitute15 import interval
from sixscene15 import update
from sklearn.tree import DecisionTreeClassifier
from swing15 import DEST, load_forecasts, partition, weights


def gate(age, y, tr, te):
    assert not np.intersect1d(tr, te).size
    model = DecisionTreeClassifier(max_depth=1, min_samples_leaf=25, random_state=15)
    model.fit(age[tr, None], y[tr] >= 3)
    cut = model.tree_.threshold[0]
    assert cut > 0
    late = tr[age[tr] > cut]
    count = np.bincount(y[late], minlength=5)
    prob = (count + 0.5) / (count.sum() + 2.5)
    return te[age[te] > cut], prob, cut


def main():
    from features14 import development

    d, h, _, y = development()
    dev, labels, m = load_forecasts()
    np.testing.assert_array_equal(labels, y[: len(dev)])
    active = h[:, -1, 0, 13] > 0
    obs = np.load(DEST / "clock_local.npy")
    np.testing.assert_array_equal(active, np.any(obs[:, 1:] != 0, axis=1))
    base = update(construct(m["candidate"])["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    w = weights(dev)
    truth = np.eye(5)[labels]

    def score(p):
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        assert p.min() >= 0
        return ((p - truth) ** 2).sum(1)

    ref = score(base)
    rows = []
    audit = []
    for scheme in ("teams", "maps"):
        for name, age in [("exact", obs[:, 0]), ("coarse", np.floor(obs[:, 0] / 5) * 5)]:
            pred = {k: base.copy() for k in ["mass", "distribution", "half"]}
            marked = np.zeros(len(dev), bool)
            for fold in range(8):
                tr, te = partition(d, fold)
                tr, te = tr[active[tr]], te[active[te]]
                for mapname in sorted(d.iloc[te]["map"].unique()) if scheme == "maps" else [None]:
                    fit = tr if mapname is None else tr[d.iloc[tr]["map"].to_numpy() != mapname]
                    test = te if mapname is None else te[d.iloc[te]["map"].to_numpy() == mapname]
                    ix, p, cut = gate(age, y, fit, test)
                    assert not marked[ix].any()
                    marked[ix] = True
                    pred["distribution"][ix] = p
                    pred["half"][ix] = 0.5 * base[ix] + 0.5 * p
                    for sl in (slice(0, 3), slice(3, 5)):
                        pair = base[ix, sl]
                        pred["mass"][ix, sl] = pair / pair.sum(1, keepdims=True) * p[sl].sum()
                    audit.append(
                        dict(
                            scheme=scheme,
                            clock=name,
                            fold=fold,
                            map=mapname or "all",
                            threshold=cut,
                            train=len(fit),
                            test=len(test),
                            marked=len(ix),
                            ended=(y[ix] >= 3).sum(),
                            predicted_end=p[3:].sum(),
                        )
                    )
            for key, v in pred.items():
                loss = score(v)
                np.testing.assert_array_equal(v[~marked], base[~marked])
                active_rows = marked
                rows.append(
                    dict(
                        scheme=scheme,
                        clock=name,
                        mode=key,
                        marked=marked.sum(),
                        ended=(labels[marked] >= 3).sum(),
                        reference=w @ ref,
                        brier=w @ loss,
                        reference_late=np.average(ref[active_rows], weights=w[active_rows]),
                        late=np.average(loss[active_rows], weights=w[active_rows]),
                        log_gain=w
                        @ np.log(
                            (v[np.arange(len(dev)), labels] + 1e-12) / (base[np.arange(len(dev)), labels] + 1e-12)
                        ),
                        **interval(dev, w, ref - loss),
                    )
                )
                np.save(DEST / f"clockgate-{scheme}-{name}-{key}.npy", v)
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "clockgate.csv", index=False)
    pd.DataFrame(audit).to_csv(DEST / "clockgate_folds.csv", index=False)


if __name__ == "__main__":
    main()
