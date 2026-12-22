"""Mimetite. Score the auxiliary task comparison."""

from adamitescore16 import evaluate
from mimetitenet16 import FILE

if __name__ == "__main__":
    evaluate(
        FILE,
        "mimetitescore.csv",
        [("base", k) for k in ("fire", "burst", "both", "long", "mixed", "reply", "wrong")]
        + [("wrong", "both"), ("both", "long")],
    )
