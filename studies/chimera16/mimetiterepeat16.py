"""Mimetite. Score independent initializations and four-seed averages."""

from adamitescore16 import evaluate
from mimetiteseed16 import FILE

if __name__ == "__main__":
    evaluate(
        FILE,
        "mimetiterepeat.csv",
        [("basenew", "nonenew"), ("baseold", "noneold"), ("base", "none"), ("baseold", "base"), ("noneold", "none")],
    )
