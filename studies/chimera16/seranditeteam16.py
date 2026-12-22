"""Serandite. Check projected team pressure at one second."""

from pectolitescore16 import evaluate
from seranditecover16 import FILE

if __name__ == "__main__":
    evaluate(
        FILE,
        [
            ("blind", "pair"),
            ("pair", "joint"),
            ("blind", "joint"),
            ("joint", "before"),
            ("after", "before"),
            ("lines", "joint"),
            ("wrong", "joint"),
        ],
        "seranditeteam.csv",
    )
