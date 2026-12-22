"""Topaz. Evaluate the direct and staged joint heads with identical clocks."""

from topazfull16 import MAIN
from topazfull16 import path as complete
from topazscore16 import evaluate, path

if __name__ == "__main__":
    evaluate(("link", "separate") + MAIN, (), lambda key: complete if key in MAIN else path, "topazstage.csv")
