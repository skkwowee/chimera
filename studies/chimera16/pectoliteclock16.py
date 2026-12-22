"""Score opening times at fixed width and identical forecast clocks."""

from pectoliteorder16 import FILE
from pectolitescore16 import evaluate

if __name__ == "__main__":
    evaluate(FILE, [("short", "ready"), ("mean", "ready"), ("shuffle", "ready")], "pectoliteclock.csv")
