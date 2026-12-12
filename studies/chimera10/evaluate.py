"""Locked tournament-level evaluation. Run after extract.py."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from acquire import lock, root

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chimera09"))
from challenger import compare
from portable import MAPS


def report(d):
    events = d.groupby(["event", "series"])[["incumbent", "candidate"]].mean().groupby(level=0).mean()
    return dict(
        events=len(events),
        windows=len(d),
        **events.mean().to_dict(),
        gain=float((events.incumbent - events.candidate).mean()),
    )


def summarize(d):
    result = report(d)
    by_event = {name: report(g) for name, g in d.groupby("event")}
    effects = np.array([r["gain"] for r in by_event.values()])
    draws = np.random.default_rng(913).choice(effects, (20000, len(effects))).mean(1)
    result.update(
        interval=np.quantile(draws, [0.025, 0.975]).tolist(), wins=int((effects > 0).sum()), by_event=by_event
    )
    cuts = dict(
        early=d.seconds <= 16,
        late=d.seconds >= 18,
        sparse=d.seconds.isin([4, 14, 24]),
        familiar=d["map"].isin(MAPS),
        shared=~d["map"].isin(MAPS),
        five=d.alive == 5,
        full=d.full,
        truncated=~d.full,
    )
    result["diagnostics"] = {k: report(d[v]) for k, v in cuts.items() if v.any()}
    teams = {r["series"]: Path(r["maps"][0]["path"]).stem.split("-m1-")[0].split("-vs-") for r in lock["cohort"]}
    result["omit_team"] = {
        t: report(d[~d.series.isin([k for k, v in teams.items() if t in v])])
        for t in sorted({t for v in teams.values() for t in v})
        if sum(t in v for v in teams.values()) > 1
    }
    return result


def main():
    d = pd.read_csv(root / "windows.csv")
    h = np.load(root / "history.npy")
    assert set(zip(d.series, d.demo, strict=True)) == {
        (r["series"], Path(f["path"]).stem) for r in lock["cohort"] for f in r["maps"]
    }
    assert len(h) == len(d) and (h[:, -1, :, 2].sum(1) == d.alive).all()
    n, c = compare(h, d.side.to_numpy(), d.seconds.to_numpy(), d["map"].to_numpy())
    for p in (n, c):
        assert ((p >= 0) & (p <= 1)).all()
    d["neural"] = n
    d["blend"] = c
    d["incumbent"] = (n - d.expanded) ** 2
    d["candidate"] = (c - d.expanded) ** 2
    result = summarize(d)
    d.to_csv(root / "predictions.csv", index=False, float_format="%.17g")
    (root / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(report(d), result["interval"], result["wins"])


if __name__ == "__main__":
    main()
