"""Score cumulative-margin training with the same held roster and prices."""

import crocoiteeuclasemicapath16 as path
from crocoiteeuclasemicascore16 import evaluate

if __name__ == "__main__":
    evaluate(path, ["one", "plain", "path"], "fit")
