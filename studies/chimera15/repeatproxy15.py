"""Second block of matched primary and auxiliary examples with independent random seeds."""

from proxy15 import SEEDS, main

FRESH = (8315, 8415, 8515, 8615, 8715, 8815)

if __name__ == "__main__":
    assert set(FRESH).isdisjoint(SEEDS)
    main("repeatproxy", FRESH)
