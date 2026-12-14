"""Score directed pair histories against both fixed attention controls."""

import pandas as pd
from checkroles15 import contrasts
from compare15 import data
from geometry15 import paired
from history15 import blend
from swing15 import DEST
from trajectory15 import MODES


def main():
    paired("trajectory", "zero", len(MODES))
    frame, y, base, valid = data()
    models = {k: blend(f"trajectory-17-1-1-{k}", valid, base) for k in MODES}
    models["ordinary"] = blend("rep-17-1-1", valid, base)
    result = pd.concat(
        [contrasts(frame, y, models, k).assign(control=k) for k in ("ordinary", "zero", "now")], ignore_index=True
    )
    result.to_csv(DEST / "trajectory_detail.csv", index=False)
    print(
        result.query("control=='zero'")[
            ["recipe", "brier", "gain", "lower", "upper", "gain_outside", "improved"]
        ].round(7)
    )


if __name__ == "__main__":
    main()
