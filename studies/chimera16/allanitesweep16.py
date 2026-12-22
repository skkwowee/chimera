"""Allanite. Compare constrained exposure offsets with the joint baseline.

Same target scores and held price tables as allanitescore16. Run
allaniteledger16 first. The alternative training duration really
doubles minibatch updates. Development-only spectator data.
"""

from allaniteforce16 import MAIN, TEST, path
from allaniteledger16 import cached
from allanitescore16 import study

if __name__ == "__main__":
    study("allanitesweep", MAIN, TEST, path, cached)
