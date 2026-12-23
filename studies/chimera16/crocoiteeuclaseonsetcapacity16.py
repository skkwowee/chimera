"""Compare gun controls at constant width and fold weight."""

from crocoiteeuclaseonsetgun16 import FILE, MODES
from crocoiteeuclaseonsetscore16 import evaluate

if __name__ == "__main__":
    evaluate("capacity", FILE, MODES)
