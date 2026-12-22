"""Adamite. Score the matched width state additions."""

from adamiteextra16 import FILE
from adamitescore16 import evaluate

if __name__ == "__main__":
    evaluate(
        FILE,
        "adamitecontrol.csv",
        [
            ("blind", "full"),
            ("wrong", "full"),
            ("blind", "timing"),
            ("blind", "recoil"),
            ("timing", "full"),
            ("recoil", "full"),
        ],
    )
