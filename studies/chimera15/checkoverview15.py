"""Verify the quiet-scene overview against the published development aggregates only."""

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(study):
    with (ROOT / "development" / f"{study}.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows
    for row in rows:
        old, new = ("pool18", "chimera15") if study == "scorecard" else ("reference", "brier")
        values = [float(row[k]) for k in (old, new, "gain", "lower", "upper")]
        assert all(math.isfinite(v) for v in values)
        a, b, gain, lo, hi = values
        assert math.isclose(a - b, gain, abs_tol=1e-9) and lo <= hi
        assert 0 <= int(row["improved"]) <= 16
    return rows


def select(rows, **keys):
    result = [row for row in rows if all(row[k] == str(v) for k, v in keys.items())]
    assert len(result) == 1, keys
    return result[0]


def main():
    text = (ROOT / "README.md").read_text(encoding="utf-8").split("## What the ten-player experiments established")[0]
    score = select(read("scorecard"), task="win")
    assert score["windows"] == "12396" and score["pool18"] == score["chimera15"]
    assert f"{float(score['chimera15']):.6f}" in text
    checks = dict(
        pace=dict(control="direct", task="event"),
        exitcurve=dict(control="pooled", task="player", horizon=30),
        widest=dict(control="static", horizon=10),
        leadfactor=dict(control="clock", horizon=30),
        gapvalue=dict(control="peer", task="win"),
    )
    for name, keys in checks.items():
        row = select(read(name), split="maps", sample="first", **keys)
        assert row["windows"] == "571"
        (line,) = [s for s in text.splitlines() if f"(development/{name}.csv)" in s]
        expected = [f"{float(row[k]):.5f}" for k in ("reference", "brier")]
        assert [s.strip() for s in line.split("|")[2:4]] == expected, name
        print(name, *expected)
    for split in ("teams", "maps"):
        data = read("landmark")
        for sample in ["balanced", "first", *range(15, 61, 5)]:
            row = select(data, split=split, task="prior", sample=sample)
            assert (float(row["gain"]) > 0) == (sample == "balanced")
        for sample in ("first", "window"):
            for horizon in (5, 10):
                for control in ("static", "peer"):
                    keys = dict(split=split, sample=sample, horizon=horizon, control=control)
                    ref = select(read("widest"), **keys)
                    parts = [select(read("wideswitch"), group=g, **keys) for g in ("same", "switch", "missing")]
                    assert sum(int(p["teams"]) for p in parts) == 2 * int(ref["windows"])
                    for col in ("reference", "brier", "gain"):
                        assert math.isclose(sum(float(p[col]) for p in parts), float(ref[col]), abs_tol=1e-9)
    print("Verified the overview, clock comparisons and separation contributions")


if __name__ == "__main__":
    main()
