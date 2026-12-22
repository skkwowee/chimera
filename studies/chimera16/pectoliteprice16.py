"""Score weapon ablations at fixed width and identical forecast clocks."""

from pectolitegun16 import FILE
from pectolitescore16 import evaluate

if __name__ == "__main__":
    evaluate(
        FILE,
        [
            ("blind", "family"),
            ("family", "loaded"),
            ("loaded", "ready"),
            ("family", "ready"),
            ("blind", "ready"),
            ("wrong", "ready"),
        ],
        "pectoliteprice.csv",
    )
