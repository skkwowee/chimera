"""Sensitivity of held-out endpoint scores to evaluation composition, without retraining."""

import json
from itertools import combinations

import numpy as np
import pandas as pd
from expand import pair
from score import summarize
from terminal import DEST, KINDS, ROOT


def disjoint(rosters):
    keys = sorted(rosters)
    for size in range(len(set().union(*rosters.values())) // 2, 0, -1):
        valid = [
            group for group in combinations(keys, size) if len(set().union(*(rosters[k] for k in group))) == 2 * size
        ]
        if valid:
            return valid
    raise ValueError("No disjoint combinations")


def gains(scores):
    return [float((scores[k] - scores.relational).mean()) for k in ("state", "static_rel")]


def main():
    d = pd.read_csv(ROOT / "rows.csv")
    with np.load(DEST / "held.npz") as z:
        np.testing.assert_array_equal(z["idx"], d.index)
        d[KINDS] = ((z["p"] - np.eye(5)[z["y"], None, :]) ** 2).sum(axis=2)
    d["pair"] = d.demo.map(pair)
    assert d.groupby("series").pair.nunique().eq(1).all()
    rosters = {int(k): set(v.split("|")) for k, v in d.groupby("series").pair.first().items()}
    assert all(len(r) == 2 for r in rosters.values())
    full = summarize(d, KINDS)
    ref = json.loads((DEST / "results.json").read_text())
    np.testing.assert_allclose(
        gains(full), [ref["five_class"]["contrasts"][k]["gain"] for k in KINDS[:-1]], rtol=0, atol=1e-12
    )
    groups = disjoint(rosters)
    dis = np.array([gains(full[full.index.get_level_values("series").isin(group)]) for group in groups])
    report = dict(disjoint_series=len(groups[0]), combinations=len(groups))
    for i, k in enumerate(["state", "static_rel"]):
        report[k] = dict(min=float(dis[:, i].min()), max=float(dis[:, i].max()), positive=int((dis[:, i] > 0).sum()))
    rows = []
    for category in ["team", "map", "fold", "series"]:
        keys = sorted(set().union(*rosters.values())) if category == "team" else sorted(d[category].unique())
        for key in keys:
            omit = (
                d.series.isin([s for s, teams in rosters.items() if key in teams])
                if category == "team"
                else d[category] == key
            )
            kept = d[~omit]
            t = summarize(kept, KINDS)
            state, static = gains(t)
            rows.append(
                dict(
                    omit=category,
                    value=key,
                    series=len(t),
                    windows=len(kept),
                    gain_over_state=state,
                    gain_over_snapshot=static,
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "stability.csv", index=False, float_format="%.10f")
    (DEST / "disjoint.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    print(table.groupby("omit")[["gain_over_state", "gain_over_snapshot"]].agg(["min", "max"]))
    print(table[table.gain_over_snapshot <= 0].to_string(index=False))


if __name__ == "__main__":
    main()
