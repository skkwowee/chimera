"""Sensitivity checks on frozen predictions only. Never select a model from this file."""

import json

import numpy as np
import pandas as pd
from report import root

out = root / "replication"
d = pd.read_csv(out / "windows.csv")
p = pd.read_csv(out / "predictions.csv.gz")
names = ["padded", "motion"]
assert len(p) == 5 * len(d)
assert not d.duplicated(["series", "tick", "side"]).any()
en = []
for _b, g in p.groupby("block"):
    for col in ["series", "tick", "side", "expanded"]:
        np.testing.assert_array_equal(g[col], d[col])
    en.append(g[names].values)
en = np.stack(en)
err = pd.DataFrame(((en - d.expanded.values[None, :, None]) ** 2).mean(0), columns=names)
members = {
    int(r["match"]): r["stem"].rsplit("-", 2)[0].split("-vs-") for r in json.loads((out / "cohort.json").read_text())
}
assert all(len(pair) == 2 for pair in members.values())
teams = sorted({team for pair in members.values() for team in pair})
records = []


def summarize(label, group, mask):
    scores = err[mask].groupby(d.series[mask]).mean()
    gain = scores.padded - scores.motion
    records.append([label, group, len(gain), int(mask.sum()), int((gain > 0).sum()), *scores.mean(), gain.mean()])
    return gain


base = summarize("overall", "all", d.seconds > 0)
for team in teams:
    omit = [k for k, pair in members.items() if team in pair]
    summarize("leave_team_out", team, ~d.series.isin(omit))
for name in sorted(d["map"].unique()):
    summarize("leave_map_out", name, d["map"] != name)
for n in range(4, 14, 2):
    summarize("stride_10", str(n), d.seconds.mod(10) == n % 10)
for side in [0, 1]:
    summarize("side", str(side), d.side == side)
for i in range(5):
    block = pd.DataFrame((en[i] - d.expanded.values[:, None]) ** 2, columns=names)
    scores = block.groupby(d.series).mean()
    gain = scores.padded - scores.motion
    records.append(["seed_block", str(i), len(gain), len(d), int((gain > 0).sum()), *scores.mean(), gain.mean()])
result = pd.DataFrame(records, columns=["check", "group", "series", "windows", "wins", "padded", "motion", "gain"])
result.to_csv(out / "sensitivity.csv", index=False)
print(result.groupby("check").gain.agg(["count", "min", "max"]).round(7))
print(result[result.check == "stride_10"].round(7).to_string(index=False))
print("series mean gain", base.mean(), "unweighted windows gain", (err.padded - err.motion).mean())
# A single derived predictor averages probabilities across all 15 networks.
deployed = pd.DataFrame((en.mean(0) - d.expanded.values[:, None]) ** 2, columns=names).groupby(d.series).mean()
print("15-seed results", deployed.mean().to_dict(), sum(deployed.motion < deployed.padded))
deployed.to_csv(out / "deployed.csv")
