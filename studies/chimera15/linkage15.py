"""Audit outcome-dependent gaps in the future player labels on development folds."""

import numpy as np
import pandas as pd
from candidate15 import construct
from sixscene15 import change, predictions, update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def main():
    from features14 import development

    dev, labels, models = load_forecasts()
    d, h, r, y = development()
    _, idx = targets(d, h, r)
    linked = idx[: len(dev)] >= 0
    np.testing.assert_array_equal(y[: len(dev)], labels)
    u = construct(models["candidate"])["both"]
    p = update(u, predictions())
    q = np.concatenate([np.load(DEST / f"{prefix}-marginal.npy") for prefix in ("scene", "repeatscene")]).mean(0)
    use = labels < 3
    yes = np.isin(labels, [0, 2])
    rows = []
    for task, mask in [("change", use), ("direction", yes)]:
        w = weights(dev[mask])
        obs = (yes if task == "change" else labels == 2)[mask].astype(float)

        def forecasts(a, task=task, mask=mask):
            return change(a)[mask] if task == "change" else (a[:, 2] / (a[:, 0] + a[:, 2]))[mask]

        lead, scene = forecasts(p), forecasts(q)
        for name, m in [("all", np.ones(len(dev), bool)), ("linked", linked), ("unlinked", ~linked)]:
            take = m[mask]
            mass = w[take].sum()
            wt = w[take] / mass
            for model, prob in [("leading", lead), ("scene", scene)]:
                err = (prob[take] - obs[take]) ** 2
                rows.append(
                    dict(
                        task=task,
                        subset=name,
                        model=model,
                        windows=take.sum(),
                        mass=mass,
                        positive=obs[take].sum(),
                        observed=wt @ obs[take],
                        forecast=wt @ prob[take],
                        brier=wt @ err,
                        contribution=w[take] @ err,
                    )
                )
    table = pd.DataFrame(rows)
    for _, part in table.groupby(["task", "model"]):
        np.testing.assert_allclose(part.iloc[0].brier, part.iloc[1:].contribution.sum())
    table.to_csv(DEST / "linkage.csv", index=False)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
