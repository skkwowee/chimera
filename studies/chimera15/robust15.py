"""Development sensitivity to weighting and removal of maps, teams and folds."""

import numpy as np
import pandas as pd
from candidate15 import construct
from swing15 import DEST, load_forecasts, weights


def outcomes(p, y, ref=None):
    continuing = p[:, :3].sum(1)
    swing = p[:, 0] + p[:, 2]
    side = p[:, 2] / swing if ref is None else ref["direction"][:, 1]
    return dict(
        endpoint=np.square(p - np.eye(5)[y]).sum(1),
        change=np.square(swing / continuing - (y != 1)),
        direction=np.square(side - (y == 2)),
    )


def main():
    d, y, m = load_forecasts()
    ref = m["candidate"]
    p = construct(ref)
    models = {k: outcomes(v, y) for k, v in p.items()}
    models["pool18"] = outcomes(ref["endpoint"], y, ref)
    table = omit(d, y, models)
    expected = pd.read_csv(DEST / "candidate.csv").query("recipe=='both'").set_index("reference")
    for name in expected.index:
        np.testing.assert_allclose(
            table.query("task=='endpoint' and reference==@name").series_gain, expected.loc[name, "gain"]
        )
    table.to_csv(DEST / "robust.csv", index=False)
    print(table.query("omit=='team' or minimum<=0").round(6).to_string(index=False))


def omit(d, y, models, candidate="both", references=("pool18", "offsets")):
    rows = []
    for task, valid in [("endpoint", np.ones(len(y), bool)), ("direction", np.isin(y, [0, 2])), ("change", y < 3)]:
        frame = d[valid].copy()
        teams = frame.pair.str.split("|", regex=False)
        subsets = {k: [(frame[k] != v).to_numpy() for v in frame[k].unique()] for k in ["series", "map", "fold"]}
        subsets["team"] = [teams.map(lambda pair, t=t: t not in pair).to_numpy() for t in sorted(set(teams.explode()))]
        for name in references:
            gain = (models[name][task] - models[candidate][task])[valid]
            rounds = frame.assign(gain=gain).groupby(["series", "demo", "round"]).gain.mean()
            series = rounds.groupby(level=0).mean()
            np.testing.assert_allclose(weights(frame) @ gain, series.mean())
            for group, masks in subsets.items():
                values = np.array([weights(frame[mask]) @ gain[mask] for mask in masks])
                rows.append(
                    dict(
                        task=task,
                        reference=name,
                        omit=group,
                        groups=len(values),
                        positive=int((values > 0).sum()),
                        minimum=values.min(),
                        worst_map=frame["map"].unique()[values.argmin()] if group == "map" else "",
                        maximum=values.max(),
                        series_gain=series.mean(),
                        round_gain=rounds.mean(),
                        window_gain=gain.mean(),
                        improved=int((series > 0).sum()),
                    )
                )
    table = pd.DataFrame(rows)
    return table


if __name__ == "__main__":
    main()
