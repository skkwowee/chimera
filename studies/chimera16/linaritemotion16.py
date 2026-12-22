"""Linarite. Compare movement and turning estimates."""

from linaritemove16 import FILE
from linaritescore16 import run

if __name__ == "__main__":
    names = ("blind", "still", "remaining", "wrong", "move", "turn", "narrow", "broad", "reverse")
    run(
        FILE,
        "linaritemotion.csv",
        names,
        [(x, "remaining") for x in names if x != "remaining"]
        + [("blind", "move"), ("still", "move"), ("still", "turn")],
    )
