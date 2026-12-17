"""Five-second opening damage competition, including utility assignment controls."""

import sys

from firstrike16 import main
from perception16 import builder


def recipes(h):
    assert "--utility" in sys.argv
    valid, features = builder(h)
    return valid, {k: features[k] for k in ("both", "peer", "smoke", "flash")}


if __name__ == "__main__":
    main(recipes, "longhit", horizon=320)
