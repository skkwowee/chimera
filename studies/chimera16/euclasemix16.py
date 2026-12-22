"""Euclase. Do coherent first hits improve the direct damage head?

Primary strict hit comparison against Ready. The same three seeds
feed the same timing, trade and survival scorecard on development
only. Each comparison holds the split and training duration fixed.
"""

from euclasechain16 import TEST, path
from euclasenet16 import path as older
from euclasescore16 import study

if __name__ == "__main__":
    study("euclasemix", path, "chain", TEST, "ready", older)
