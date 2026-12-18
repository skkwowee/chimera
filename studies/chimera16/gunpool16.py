"""Match the hidden-target features while pooling damage types."""

import numpy as np
from firehit16 import builder
from firstrike16 import main
from gunrace16 import features


def recipes(h):
    valid, models = builder(h, True)
    hidden, peer = features(h)
    return valid, dict(hidden=np.dstack([models["joint"], hidden]), peer=np.dstack([models["joint"], peer]))


if __name__ == "__main__":
    main(recipes, "gunpool", 320)
