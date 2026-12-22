"""Adamite. Reprice the exact-tick refits."""

from adamitenow16 import FILE
from adamitescore16 import evaluate

if __name__ == "__main__":
    evaluate(
        FILE,
        "adamiteprice.csv",
        [
            ("old", "now"),
            ("old", "timer"),
            ("old", "stock"),
            ("timer", "now"),
            ("actor", "now"),
            ("others", "now"),
            ("wrong", "now"),
        ],
    )
