"""Mimetite. Score auxiliary strength and identity controls."""

from adamitescore16 import evaluate
from mimetiteweight16 import FILE

if __name__ == "__main__":
    evaluate(
        FILE,
        "mimetiteweights.csv",
        [("base", k) for k in ("none", "light", "wrong", "team", "peer", "heavy", "soft")]
        + [("wrong", "none"), ("wrong", "team"), ("team", "peer"), ("both", "team")],
    )
