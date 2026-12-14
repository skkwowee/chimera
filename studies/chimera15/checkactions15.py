"""Score auxiliary behavior forecasts only where future behavior is observed."""

import numpy as np
import pandas as pd
from actions15 import GRID
from compare15 import data, evaluate
from context15 import compare
from history15 import blend
from swing15 import DEST, OUT, partition, weights


def main():
    from features14 import ROOT

    compare("actions", 6)
    frame, y, base, valid = data()
    models = {name: blend("actions-17-1-1-" + name, valid, base) for name in GRID}
    result = evaluate(frame, y, models.pop("control"), models)
    result.to_csv(DEST / "actions_matched.csv", index=False)
    print(result[["recipe", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))
    d = pd.read_csv(OUT / "rows.csv")
    labels = np.load(OUT / "labels.npy")
    actions = np.concatenate([np.load(p / "behavior.npy") for p in (ROOT, ROOT / "extra")])
    rows = []
    for j, action in enumerate(["move", "turn", "area", "crouch", "walk"]):
        observed = actions[:, :, j] >= 0
        support = (labels < 3) & observed.any(1)
        prior = np.full(len(valid), np.nan)
        for fold in range(8):
            tr, te = partition(d, fold)
            tr = tr[support[tr]]
            freq = np.where(observed[tr], actions[tr, :, j], 0).sum(1) / observed[tr].sum(1)
            prior[te] = weights(d.iloc[tr]) @ freq
        idx = np.flatnonzero(support[: len(valid)])
        w = weights(d.iloc[idx])
        known = observed[idx]
        truth = actions[idx, :, j]

        def error(p, known=known, truth=truth):
            return np.where(known, (p - truth) ** 2, 0).sum(1) / known.sum(1)

        baseline = error(prior[idx, None])
        for name, (scale, start, end) in GRID.items():
            if scale == 0 or not start <= j < end:
                continue
            forecast = np.load(DEST / f"players-{name}.npy")[idx, :, j].astype(float)
            assert np.isfinite(forecast).all() and ((forecast >= 0) & (forecast <= 1)).all()
            candidate = error(forecast)
            paired = pd.Series(w * (baseline - candidate)).groupby(d.iloc[idx].series.to_numpy()).sum()
            assert len(paired) == 16
            rows.append(
                dict(
                    recipe=name,
                    action=action,
                    windows=len(idx),
                    observations=known.sum(),
                    prior=w @ baseline,
                    brier=w @ candidate,
                    gain=paired.sum(),
                    improved=int((paired > 0).sum()),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "players.csv", index=False)
    print(table.query("recipe=='equal'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
