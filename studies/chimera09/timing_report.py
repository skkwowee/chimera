"""Evaluate full clock interaction versus identically sized zero padding."""

import pandas as pd
from report import blocks, events, root, rows, score

out = root / "timing"
tables = []
cols = ["padded_960", "discrete_960", "interact_960", "motion_960"]
for mode in ["event", "strict"]:
    for b in range(len(blocks)):
        tag = f"{mode}_{b}"
        if not (out / f"{tag}_scores.csv").exists():
            break
        d = pd.read_csv(out / f"{tag}.csv.gz")
        m = pd.read_csv(root / "motion" / f"{tag}.csv.gz")
        pd.testing.assert_frame_equal(m[rows.columns], d[rows.columns])
        d["motion_960"] = m.motion_960
        assert d[cols].ge(0).all().all() and d[cols].le(1).all().all()
        for label, sub in [
            ("all", d),
            ("opening", d[d.seconds <= 10]),
            ("late", d[d.seconds >= 12]),
            ("sparse", d[d.seconds.isin([4, 14, 24])]),
        ]:
            t = score(sub, cols).reset_index()
            t["cohort"] = t.event.where(~t.event.isin(events), "archive")
            t["gain"] = t.padded_960 - t.interact_960
            tables.append(t.assign(block=b, mode=mode, subset=label))
detail = pd.concat(tables, ignore_index=True)
detail.to_csv(out / "paired.csv", index=False)
res = []
for key, part in detail.groupby(["mode", "cohort", "subset"]):
    s = part.groupby("event")[cols + ["gain"]].mean()
    res.append([*key, part.block.nunique(), len(s), sum(s.gain > 0), *s.mean()])
summary = pd.DataFrame(res, columns=["mode", "cohort", "subset", "blocks", "events", "wins", *cols, "gain"])
summary.to_csv(out / "summary.csv", index=False)
print(summary[(summary.subset == "all") | (summary.cohort == "archive")].round(6).to_string(index=False))
