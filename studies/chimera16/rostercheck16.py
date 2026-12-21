"""Strict subset allocation controls using identical training folds.

Place keeps individual resources and location. View adds angle, smoke,
flash and projection cues. Single adds player-specific motion and
recent demo signals, without interactions between the victims. Lag
uses pair interactions with earlier motion and cue features, while
the recent sight and projection features stay fixed.
"""

import pandas as pd
from history16 import OUT
from rosterpick16 import run


def main():
    rows = []
    for kind in ("place", "view", "single", "lag"):
        run(kind)
        rows.append(pd.read_csv(OUT / f"roster{kind}.csv"))
    report = pd.concat(rows, ignore_index=True)
    report.to_csv(OUT / "rostercheck.csv", index=False)
    print(report.query("scope=='all'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
