"""Reprice the same round outcome model with the entropy matching probabilities.

The 'joint' model is the entropy law. The 'prior' reference uses the
older pair pseudolikelihood with the same orientation and win mapping.
"""

from latticebalance16 import dest
from prismpay16 import main

if __name__ == "__main__":
    main(dest, "entropy", "prior", "latticepay")
