"""Trade classification versus sequence likelihood on the same link scorer."""

import numpy as np
import pandas as pd
from crocoiteeuclasenacrerank16 import BEND, CAL, CHAIN, OUT, REACT, SPLITS, labels, load, losses, score


def main():
    rows = []
    b, z, d, _ = load()
    trade, _, times, plan, tie = labels(b, z)
    with np.load(CAL) as c, np.load(CHAIN) as a, np.load(BEND) as f, np.load(REACT) as e:
        for split in SPLITS:
            k = split + "_"
            bank = dict(
                shared=a[k + "shared"],
                direct=a[k + "direct"],
                joint=a[k + "joint"],
                both=a[k + "both"],
                gate=c[k + "gate"],
                constant=e[k + "constant"],
                cue=e[k + "cue"],
                round=f[k + "round"],
            )
            for v in ["shared", "constant", "cue"]:
                bank[v + "_blend"] = (bank[v] + bank["gate"]) / 2
            values = {name: losses(trade.astype(float), p) for name, p in bank.items()}
            for ref in ["direct", "gate", "shared", "round"]:
                score(rows, d, {"all": plan["all"]}, split, "paired", values, ["trade", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenacrepair.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
