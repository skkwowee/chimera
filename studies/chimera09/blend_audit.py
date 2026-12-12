"""Risk decomposition for an equal mixture on development cohorts only."""

import numpy as np
import pandas as pd
from report import blocks, events, root, rows, score

records = []
for mode in ["event", "strict"]:
    reg = pd.read_csv(root / "linear" / f"{mode}.csv.gz")
    if mode == "event":
        nested = pd.read_csv(root / "ridge/predictions.csv.gz")
        np.testing.assert_allclose(nested.selected, reg.stronger, atol=1e-9)
    for b in range(len(blocks)):
        d = pd.read_csv(root / "motion" / f"{mode}_{b}.csv.gz")
        pd.testing.assert_frame_equal(d[rows.columns], reg[rows.columns])
        d["ridge"] = reg.stronger
        d["motion"] = d.motion_960
        d["half"] = (d.ridge + d.motion) / 2
        for phase, sel in [
            ("all", d.seconds > 0),
            ("early", d.seconds <= 10),
            ("late", d.seconds >= 12),
            ("sparse", d.seconds.isin([4, 14, 24])),
        ]:
            g = d[sel]
            table = score(g, ["ridge", "motion", "half"])
            disagreement = (g.ridge - g.motion).pow(2).groupby([g.event, g.series]).mean().groupby(level=0).mean() / 4
            np.testing.assert_allclose((table.ridge + table.motion) / 2 - table.half, disagreement, atol=1e-10)
            records.append(table.assign(block=b, mode=mode, phase=phase, diversity=disagreement).reset_index())
raw = pd.concat(records, ignore_index=True)
raw.to_csv(root / "ridge/blend_detail.csv", index=False)
summary = []
for (mode, phase), frame in raw.groupby(["mode", "phase"]):
    t = frame.groupby("event")[["ridge", "motion", "half", "diversity"]].mean()
    if mode == "event" and phase == "all":
        saved = pd.read_csv(root / "ridge/scores.csv", index_col=0)
        np.testing.assert_allclose(t["half"], saved.loc[t.index, "blend"], atol=1e-9)
    for cohort in ["archive", "Budapest", "StarSeries"]:
        a = t.loc[events] if cohort == "archive" else t[t.index == cohort]
        if a.empty:
            continue
        gain = a.motion - a.half
        summary.append(
            dict(
                mode=mode,
                phase=phase,
                cohort=cohort,
                **a.mean().to_dict(),
                gain=gain.mean(),
                wins=int((gain > 0).sum()),
                both=int((a.half < a[["ridge", "motion"]].min(axis=1)).sum()),
                events=len(a),
            )
        )
s = pd.DataFrame(summary)
s.to_csv(root / "ridge/blend_summary.csv", index=False)
print(s[(s.phase == "all") | (s.cohort == "archive")].round(7).to_string(index=False))
