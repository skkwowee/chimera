"""Strict refits for the radial motion study.

Hold present geometry, eligibility, scalar speed and density fixed.
Speed drops direction terms. Swap cycles the two half-second velocity
vectors among living teammates. Lag moves both vectors one second
back. All controls refit both count models on the same folds. Run after
tandempace. Each variant also retains its own local predictions.
"""

import pandas as pd
from history16 import OUT
from tandempace16 import main as fit


def main():
    frames = []
    for kind in ("speed", "lag", "swap"):
        fit(kind)
        frame = pd.read_csv(OUT / f"tandem{kind}.csv")
        frame.insert(0, "variant", kind)
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "tandemcontrol.csv", index=False)
    print(df.query("model=='pace'").iloc[:, :9].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
