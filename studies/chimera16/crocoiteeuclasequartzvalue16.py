"""Paired scores for pre-contact teammate features."""

from crocoiteeuclasequartzpathscore16 import evaluate
from crocoiteeuclasequartzteam16 import FILE, MODES

if __name__ == "__main__":
    evaluate(FILE, MODES, ["pad", "react"], "value")
