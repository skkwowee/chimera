"""Development comparisons with controls for matching the threat."""

from stolzitepair16 import FILE
from stolzitescore16 import report

if __name__ == "__main__":
    report(
        FILE,
        "stolziteline",
        [(k, "full") for k in ("base", "aim", "ally", "quiet", "wrong", "delay")] + [("base", "aim"), ("aim", "ally")],
    )
