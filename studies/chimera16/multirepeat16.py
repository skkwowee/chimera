"""Development-only round summaries of multi-target sight. Never use as inputs.

Five half-second samples per forecast cover the preceding two seconds.
Repeated samples may reflect sustained sight. Distinct forecast windows
are disjoint but omit intervening play. Longer rounds have more exposure
opportunities. Conditional win rates are descriptive, not causal.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    live = h[:, -5:, :, 5] > 0
    side = np.arange(10) // 5
    with np.load(OUT / "pastview-local.npz") as f:
        v = f["possible"][:, -5:] & (side[:, None] != side) & live[..., None] & live[:, :, None, :]
    multi = v.sum(-1) >= 2
    asymmetric = multi & (v & ~v.swapaxes(-1, -2)).any(-1)
    keys = ["series", "demo", "round"]
    assert d.groupby(keys).win.nunique().max() == 1
    assert d.sort_values("seconds").groupby(keys).seconds.diff().dropna().min() > 2
    rows = []
    for split, select in [
        ("scored", np.arange(len(d)) < n),
        ("extra", np.arange(len(d)) >= n),
        ("pooled", np.ones(len(d), bool)),
    ]:
        df = d.loc[select].reset_index(drop=True)
        idx = df.groupby(keys).ngroup().to_numpy()
        table = df.drop_duplicates(keys).sort_values(keys)
        series = table.series.to_numpy()
        win = table.win.to_numpy()
        for name, m in [("multi", multi), ("asymmetric", asymmetric), ("asymmetric_prior", asymmetric[:, :-1])]:
            obs = m[select]

            def total(values, idx=idx, table=table):
                z = np.zeros((len(table), *values.shape[1:]), int)
                np.add.at(z, idx, values)
                return z

            per_player = total(obs.any(1))
            cutoffs = total(obs.any((1, 2)))
            frames = total(obs.any(2).sum(1))
            tw, ct = per_player.reshape(-1, 2, 5).sum(2).T > 0
            exposed = tw | ct
            assert np.array_equal(cutoffs > 0, exposed)
            groups = {
                "all": cutoffs >= 0,
                "none": ~exposed,
                "exposed": exposed,
                "multiple_frames": frames >= 2,
                "multiple_cutoffs": cutoffs >= 2,
                "same_observer_multiple_frames": total(obs.sum(1)).max(1) >= 2,
                "same_observer_multiple_cutoffs": per_player.max(1) >= 2,
                "t_only": tw & ~ct,
                "ct_only": ct & ~tw,
                "both_sides": tw & ct,
                "t_only_repeated": tw & ~ct & (cutoffs >= 2),
                "ct_only_repeated": ct & ~tw & (cutoffs >= 2),
            }
            base = pd.Series(series).value_counts()
            for group, q in groups.items():
                numer = pd.Series(series[q]).value_counts().reindex(base.index, fill_value=0)
                rows.append(
                    dict(
                        split=split,
                        definition=name,
                        group=group,
                        rounds=q.sum(),
                        round_share=q.mean(),
                        share_exposed=(q & exposed).sum() / exposed.sum(),
                        series_present=(numer > 0).sum(),
                        series_total=len(base),
                        series_mean_round_share=(numer / base).mean(),
                        top_series_share=numer.max() / max(q.sum(), 1),
                        t_wins=win[q].sum(),
                        t_win_rate=win[q].mean() if q.any() else np.nan,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multirepeat.csv", index=False, float_format="%.6f")
    print(df[(df.split == "pooled") & (df.definition == "asymmetric")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
