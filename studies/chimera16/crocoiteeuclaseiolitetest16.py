"""Last-moment pulse comparison on the updated candidate set."""

from crocoiteeuclaseiolitepulse16 import FILE, FRESH, MODES
from crocoiteeuclaseiolitescore16 import evaluate

if __name__ == "__main__":
    evaluate(FILE, MODES, "all", "test", FRESH)
