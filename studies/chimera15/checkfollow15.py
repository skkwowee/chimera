"""Fresh initialization checks on event responses, time controls and patches."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkhundred15 import blend
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    d, y, m = load_forecasts()
    _, h, _, lab = development()
    np.testing.assert_array_equal(y, lab[: len(y)])
    ten = (h[: len(y), -1, :, 5] > 0).all(1)
    b = update(construct(m["candidate"])["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    pred = {"selected": np.stack([b] * 4)}
    for key in ("base", "response", "shift", "health", "patch", "phasepatch"):
        pred[key] = np.stack(
            [
                blend(b, np.load(DEST / f"hundred-{seed}-{key}-residual-direction.npy").astype(float), "direction")
                for seed in (51015, 61015, 71015, 81015)
            ]
        )
    rows = []
    for group, use in [("all", np.ones(len(y), bool)), ("ten", ten), ("reduced", ~ten)]:
        w = weights(d[use])
        for metric in ("endpoint", "direction"):
            mask = use if metric == "endpoint" else use & np.isin(y, [0, 2])
            w = weights(d[mask])

            def error(p, mask=mask, metric=metric):
                if metric == "endpoint":
                    return ((p[:, mask] - np.eye(5)[y[mask]]) ** 2).sum(2)
                return (p[:, mask, 2] / (p[:, mask, 0] + p[:, mask, 2]) - (y[mask] == 2)) ** 2

            scores = {k: error(a.mean(0, keepdims=True))[0] for k, a in pred.items()}
            seed = {k: error(a) @ w for k, a in pred.items()}
            for ctrl, key in [("selected", k) for k in pred if k != "selected"] + [
                ("base", "response"),
                ("shift", "response"),
                ("health", "response"),
                ("patch", "phasepatch"),
            ]:
                by = pd.Series(w * (scores[ctrl] - scores[key])).groupby(d.series.to_numpy()[mask]).sum().to_numpy()
                assert len(by) == 16
                lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        group=group,
                        metric=metric,
                        control=ctrl,
                        recipe=key,
                        windows=mask.sum(),
                        reference=w @ scores[ctrl],
                        brier=w @ scores[key],
                        gain=by.sum(),
                        lower=lo,
                        upper=hi,
                        improved=(by > 0).sum(),
                        seed_wins=(seed[key] < seed[ctrl]).sum(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.query("group=='all' and metric=='endpoint'").round(6).to_string(index=False))
    table.to_csv(DEST / "follow.csv", index=False)


if __name__ == "__main__":
    main()
