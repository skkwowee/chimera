"""Reprice two-second deaths after adding equipment controls."""

from crocoitearckit16 import FILE
from crocoitearcscore16 import FILE as REF
from crocoitearcscore16 import score

if __name__ == "__main__":
    score(FILE, "crocoitearckitscore.csv", REF)
