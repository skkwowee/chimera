"""Repeat fine-grained stable labels with the second matched seed block."""

from equal15 import run
from repeatscene15 import SEEDS

if __name__ == "__main__":
    run("repeatequal", SEEDS, 3)
