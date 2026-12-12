"""Read only completed graph or phase blocks and pair against the exact motion control."""

import numpy as np
import pandas as pd
from report import blocks, events, root, rows, score

archive = rows[rows.event.isin(events)]
by_map = archive.groupby("map").event.agg(set)
for study, models in [
    ("graph", ["global", "local", "endpoints"]),
    ("phase", ["mask", "late", "weight"]),
    ("history", ["context", "snapshot", "one", "two", "noclock"]),
]:
    tables = []
    for mode in ["event", "strict"]:
        for b in range(len(blocks)):
            slug = f"{mode}_{b}"
            if not (root / study / f"{slug}_scores.csv").exists():
                break
            result = pd.read_csv(root / study / f"{slug}.csv.gz")
            ref = pd.read_csv(root / "motion" / f"{slug}.csv.gz")
            pd.testing.assert_frame_equal(result[rows.columns], ref[rows.columns])
            known = np.array(
                [
                    mode == "event" and bool(by_map.get(mp, set()) - {ev})
                    for mp, ev in zip(result["map"], result.event, strict=True)
                ]
            )
            cols = [x + "_960" for x in models]
            result[["motion_960", "padded_960"]] = ref[["motion_960", "padded_960"]]
            cols += ["motion_960", "padded_960"]
            if study == "phase":
                result["hybrid"] = np.where(~known & (result.seconds <= 10), result.padded_960, result.motion_960)
                cols.append("hybrid")
            assert ((result[cols] >= 0) & (result[cols] <= 1)).all().all()
            for cohort in ["archive", "Budapest", "StarSeries"]:
                sel = result.event.isin(events) if cohort == "archive" else result.event.eq(cohort)
                for subset, mask in [
                    ("all", sel),
                    ("opening", sel & (result.seconds <= 10)),
                    ("late", sel & (result.seconds >= 12)),
                    ("known", sel & known),
                    ("unseen", sel & ~known),
                ]:
                    if not mask.any():
                        continue
                    table = score(result[mask], cols)
                    if study == "graph":
                        table["gain"] = table.global_960 - table.local_960
                    elif study == "history":
                        table["gain"] = table.one_960 - table.motion_960
                    else:
                        table["gain"] = table.motion_960 - table.mask_960
                    tables.append(table.assign(block=b, cohort=cohort, mode=mode, subset=subset).reset_index())
    raw = pd.concat(tables, ignore_index=True)
    raw.to_csv(root / study / "paired.csv", index=False)
    summaries = []
    for key, part in raw.groupby(["mode", "cohort", "subset"]):
        scores = part.groupby("event")[cols + ["gain"]].mean()
        val = scores.mean().to_dict()
        val.update(
            mode=key[0],
            cohort=key[1],
            subset=key[2],
            blocks=part.block.nunique(),
            wins=int((scores.gain > 0).sum()),
            events=len(scores),
        )
        summaries.append(val)
    s = pd.DataFrame(summaries)
    s.to_csv(root / study / "summary.csv", index=False)
    print(s[(s.subset == "all") | ((s["mode"] == "strict") & (s.subset == "opening"))].round(6).to_string(index=False))
