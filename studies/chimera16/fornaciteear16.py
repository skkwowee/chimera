"""Fornacite. Score engagement history of the alternative target."""

from fornacitefocus16 import FILE
from fornacitescore16 import report

if __name__ == "__main__":
    report(
        FILE,
        "fornaciteear",
        [(k, "full") for k in ("base", "duel", "shots", "nostep", "wrong", "delay")]
        + [("base", "shots"), ("base", "duel")],
    )
