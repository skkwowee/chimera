"""Score asymmetric training with the same held roster and prices."""

import crocoiteeuclasemicaside16 as path
from crocoiteeuclasemicascore16 import evaluate

if __name__ == "__main__":
    evaluate(path, ["one", "tilt", "opposite"], "tilt")
