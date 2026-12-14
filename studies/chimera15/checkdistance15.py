"""Evaluate auxiliary 3D displacement supervision with matched three-seed controls."""

import numpy as np
import pandas as pd
from candidate15 import construct
from distance15 import MODES
from integrate15 import summary
from roster15 import evaluate
from sixscene15 import update
from sklearn.metrics import average_precision_score
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def main():
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(y, labels[: len(d)])
    states, idx = targets(frame, h, r)
    linked = idx[: len(d)] >= 0
    truth = states[: len(d), :, 1][linked]
    i, j = np.where(truth >= 0)
    t = truth[i, j]
    w = weights(d[linked])[i] / (truth >= 0).sum(1)[i]
    np.testing.assert_allclose(w.sum(), 1)
    old = construct(m["candidate"])["both"]
    players = {}
    rows = []
    endpoints = []
    for k in ("control", *MODES):
        prefix, tag = ("permutationbase", "partial") if k == "control" else ("distance", k)
        prob = np.load(DEST / f"{prefix}-players-{tag}.npy")
        players[k] = prob
        q = prob[linked][i, j]
        p = np.load(DEST / f"{prefix}-{tag}.npy")
        assert p.shape == (3, len(d), 3)
        np.testing.assert_allclose(p.sum(2), 1, atol=1e-5)
        out = update(old, p[:, :, [0, 2]].sum(2))
        error = np.square(q - np.eye(5)[t]).sum(1)
        if k == "control":
            control = out
            reference = error
            np.testing.assert_allclose(p, np.load(DEST / "equal-partial-partial.npy"), atol=1e-6, rtol=0)
        else:
            endpoints.append(summary(d, y, {**m["candidate"], "endpoint": control}, out).assign(recipe=k))
        gain = pd.Series(w * (reference - error)).groupby(d.series.to_numpy()[linked][i]).sum() * 16
        assert len(gain) == 16
        lo, hi = np.quantile(np.random.default_rng(1515).choice(gain.to_numpy(), (20000, 16)).mean(1), [0.025, 0.975])
        rows.append(
            dict(
                recipe=k,
                player=w @ error,
                accuracy=w @ (q.argmax(1) == t),
                residual_recall=w[(t == 4) & (q.argmax(1) == 4)].sum() / w[t == 4].sum(),
                residual_ap=average_precision_score(t == 4, q[:, 4], sample_weight=w),
                gain=gain.mean(),
                lower=lo,
                upper=hi,
                improved=(gain > 0).sum(),
            )
        )
    for name, table in [
        ("player", pd.DataFrame(rows)),
        ("endpoint", pd.concat(endpoints)),
        ("roster", evaluate(players)),
    ]:
        table.to_csv(DEST / f"distance_{name}.csv", index=False)
        if name != "roster":
            print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
