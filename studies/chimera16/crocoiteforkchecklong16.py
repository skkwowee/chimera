"""Four-second path evaluation on the same initial decisions."""

import numpy as np
from crocoiteforklong16 import FILE
from crocoiteforkscore16 import OUT, development, evaluate, sample

if __name__ == "__main__":
    with np.load(FILE) as f:
        evaluate(dict(f), sample(), development()[0]).to_csv(
            OUT / "crocoiteforkchecklong.csv", index=False, float_format="%.10f"
        )
