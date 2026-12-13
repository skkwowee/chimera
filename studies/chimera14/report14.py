"""Paired series-level scoring for already fixed probability forecasts."""

import numpy as np
import pandas as pd
from search14 import TASKS, scoring, target


def report(d, y, control, candidate):
    assert d.index.equals(pd.RangeIndex(len(d)))
    assert len(d) == len(y) and np.isin(y, range(5)).all() and d.win.isin([0, 1]).all()
    meta = d[["series", "event", "pair"]].drop_duplicates().set_index("series")
    assert meta.index.is_unique and meta.event.is_unique
    teams = meta.pair.str.split("|", regex=False)
    assert teams.map(len).eq(2).all()
    summaries = []
    detail = []
    sensitivity = []
    for task in TASKS:
        truth = target(d, y, task)
        valid = truth >= 0
        frame = d[valid].copy()
        for name, prob in [("control", control[task]), ("candidate", candidate[task])]:
            assert prob.shape == (len(d), 5 if task == "endpoint" else 2)
            assert (prob >= 0).all() and np.isfinite(prob).all()
            np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
            p = prob[valid]
            frame[name] = ((p - np.eye(p.shape[1])[truth[valid]]) ** 2).sum(1) / (1 if task == "endpoint" else 2)
            frame[name + "_accuracy"] = p.argmax(1) == truth[valid]
            frame[name + "_logloss"] = -np.log(p[np.arange(len(p)), truth[valid]].clip(min=1e-12))
        cols = [
            "control",
            "candidate",
            "control_accuracy",
            "candidate_accuracy",
            "control_logloss",
            "candidate_logloss",
        ]
        rounds = frame.groupby(["series", "demo", "round"])[cols].mean()
        series = rounds.groupby(level=0).mean()
        assert set(series.index) == set(meta.index)
        for name, prob in [("control", control[task]), ("candidate", candidate[task])]:
            expected = scoring(d, truth, np.arange(len(d)), prob).droplevel(0).sort_index()
            np.testing.assert_allclose(series[name], expected)
        gain = series.control - series.candidate
        boot = np.random.default_rng(1414).choice(gain.to_numpy(), size=(20000, len(gain))).mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        omit = (gain.sum() - gain) / (len(gain) - 1)
        for team in sorted(set(teams.explode())):
            keep = teams.map(lambda pair, omit_team=team: omit_team not in pair)
            diff = gain.loc[keep]
            sensitivity.append(dict(task=task, omit_team=team, series=len(diff), gain=diff.mean()))
        summaries.append(
            dict(
                task=task,
                windows=len(frame),
                rounds=len(rounds),
                series=len(series),
                **series.mean().to_dict(),
                gain=gain.mean(),
                relative_gain=gain.mean() / series.control.mean(),
                lower=lo,
                upper=hi,
                improved=int((gain > 0).sum()),
                omit_series_min=omit.min(),
                omit_series_max=omit.max(),
                recommend=bool(lo > 0),
            )
        )
        series["gain"] = gain
        series["windows"] = frame.groupby("series").size()
        series["rounds"] = rounds.groupby(level=0).size()
        series["task"] = task
        detail.append(series.join(meta).reset_index())
    return {
        "summary": pd.DataFrame(summaries),
        "series": pd.concat(detail, ignore_index=True),
        "omit_team": pd.DataFrame(sensitivity),
    }
