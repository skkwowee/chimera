"""Test individual discrimination and team loss with the same player histories."""

import numpy as np
import pandas as pd
from checkroles15 import contrasts
from compare15 import data
from swing15 import weights
from transitions15 import DEST, MODES, targets


def paired(t, p):
    # Within a team and observation, compare the correct and swapped assignments.
    a, b = np.triu_indices(10, 1)
    keep = a // 5 == b // 5
    a, b = a[keep], b[keep]
    ok = (t[:, a] >= 0) & (t[:, b] >= 0) & (t[:, a] != t[:, b])
    i, k = np.where(ok)
    u, v = a[k], b[k]
    logp = np.log(p.clip(1e-10, 1))
    actual = logp[i, u, t[i, u]] + logp[i, v, t[i, v]]
    swap = logp[i, u, t[i, v]] + logp[i, v, t[i, u]]
    score = (actual > swap).astype(float) + 0.5 * (actual == swap)
    n = np.bincount(i, minlength=len(t))
    return np.bincount(i, weights=score, minlength=len(t)) / n.clip(min=1), n


def main():
    from features14 import development

    frame, y, base, valid = data()
    d, h, r, _ = development()
    labels, idx = targets(d, h, r)
    labels = labels[frame.index]
    assert np.array_equal((labels >= 0).any((1, 2)), idx[frame.index] >= 0)
    grid = pd.read_csv(DEST / "transitions.csv").set_index("recipe")
    assert list(grid.index) == list(MODES)
    models = {}
    rows = []
    for name in MODES:
        with np.load(DEST / f"transitions-{name}.npz") as z:
            a = z["change"]
            assert a.shape == (3, len(valid)) and np.all((a >= 0) & (a <= 1))
            models[name] = (base + a.mean(0)[valid]) / 2
            players = z["players"][valid]
        np.testing.assert_allclose(players.sum(-1), 1, atol=1e-6)
        if name == "control":
            continue
        for k, seconds in enumerate([2, 5]):
            for task in ["active", "movement"]:
                t = labels[:, :, k].copy()
                p = players[:, :, k]
                if task == "active":
                    t = t.clip(max=1)
                    p = np.stack([p[..., 0], p[..., 1:].sum(-1)], -1)
                else:
                    if name == "status":
                        continue
                    t[t == 0] = -1
                value, count = paired(t, p)
                use = count > 0
                f = frame[use]
                w = weights(f)
                score = value[use] @ w
                series = pd.Series(value[use] * w).groupby(f.series.to_numpy()).sum() * f.series.nunique()
                np.testing.assert_allclose(series.mean(), score)
                rows.append(
                    dict(
                        recipe=name,
                        seconds=seconds,
                        task=task,
                        windows=int(use.sum()),
                        pairs=count.sum(),
                        accuracy=score,
                        above_chance=(series > 0.5).sum(),
                        series=len(series),
                    )
                )
    results = []
    for control in ["control", "shuffle", "status"]:
        table = contrasts(frame, y, models, control)
        np.testing.assert_allclose(table.set_index("recipe").loc[grid.index, grid.columns], grid, atol=1e-12)
        results.append(table.assign(control=control))
    report = pd.concat(results, ignore_index=True)
    player = pd.DataFrame(rows)
    report.to_csv(DEST / "transitions_paired.csv", index=False)
    player.to_csv(DEST / "transitions_players.csv", index=False)
    print(
        report.query("control=='control'")[
            ["recipe", "brier", "gain", "lower", "upper", "gain_outside", "improved"]
        ].round(6)
    )
    print(player.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
