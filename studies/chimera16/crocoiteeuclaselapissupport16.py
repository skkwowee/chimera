"""Compare matched projected support refits."""

import crocoiteeuclaselapisteam16 as team
from crocoiteeuclaselapisscore16 import evaluate

if __name__ == "__main__":
    evaluate([], team, "team", ["zero", "both", "reference"], "support")
