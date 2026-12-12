"""Check motion ablations and distinguish known from unobserved maps."""

import numpy as np
import pandas as pd
from report import blocks, events, root, rows, score

out = root / "motion"
cols = [f"{name}_960" for name in ("padded", "motion", "speed", "relative")]
metrics = []
archive = rows[rows.event.isin(events)]
for mode in ["event", "strict"]:
    for b in range(len(blocks)):
        path = out / f"{mode}_{b}.csv.gz"
        if not (out / f"{mode}_{b}_scores.csv").exists():
            break
        d = pd.read_csv(path)
        for field in ["event", "map", "tick", "seconds", "expanded", "side", "freeze_end"]:
            np.testing.assert_array_equal(d[field], rows.loc[d.index, field])
        assert d[cols].ge(0).all().all() and d[cols].le(1).all().all()
        train_events = archive.groupby("map").event.agg(set)
        known = np.array(
            [
                mode == "event" and bool(train_events.get(mp, set()) - {event})
                for event, mp in zip(d.event, d["map"], strict=True)
            ]
        )
        for cohort in ["archive", "Budapest", "StarSeries"]:
            sel = d.event.isin(events) if cohort == "archive" else d.event.eq(cohort)
            for label, mask in [
                ("all", sel),
                ("known", sel & known),
                ("unseen", sel & ~known),
                ("late", sel & (d.seconds >= 12)),
                ("sparse", sel & d.seconds.isin([4, 14, 24])),
            ]:
                sub = d[mask]
                if sub.empty:
                    continue
                table = score(sub, cols)
                table["mode"] = mode
                table["block"] = b
                table["cohort"] = cohort
                table["subset"] = label
                metrics.append(table.reset_index())
f = pd.concat(metrics, ignore_index=True)
f.to_csv(out / "subgroups.csv", index=False)
keys = ["mode", "cohort", "subset"]
res = []
for key, part in f.groupby(keys):
    table = part.groupby("event")[cols].mean()
    delta = table.padded_960 - table.motion_960
    res.append([*key, part.block.nunique(), len(delta), sum(delta > 0), *table.mean(), delta.mean()])
summary = pd.DataFrame(res, columns=[*keys, "blocks", "events", "wins", *cols, "gain"])
summary.to_csv(out / "ablation_summary.csv", index=False)
print(summary.round(6).to_string(index=False))
