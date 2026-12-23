"""First moving actor with current or projected access per opening.
This is an observational comparison. Movement can change access itself."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import SIDE
from crocoiteeuclaseonsetready16 import KIT, labels
from crocoiteeuclasepeelcontrast16 import contrasts
from crocoiteeuclasestridescore16 import FILE, GRID, OUT, development, kinematics, sample


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(KIT) as kit:
        q, j, u, t = b["q"], b["j"], b["u"], b["t"]
        series = d.series.to_numpy()[z["r"][b["s"][q]]]
        x = b["x"]
        view = x[:, :, 18].any(1)
        seen = x[:, :, 59].any(1)
        later = x[:, :, [24, 30, 36, 65, 71, 77]].any((1, 2))
        feat = kinematics(z, b)["full"][0]
        speed, old = feat[np.arange(len(t)), b["live"].argmax(1), :2].T / 2
        stop = speed < 0.25
        k = labels(b, kit)
        ready = k["loaded"] & (k["wait"] <= 8)
        close = x[:, :, 21].max(1) >= np.exp(-15 / 12)
        target = x[:, :, 62].max(1) >= np.exp(-15 / 12)
        tag = k["speed"] < 0.95
        winner = np.where(u < 5, a["win"][t], 1 - a["win"][t])
        gain = -(a["actual"] @ SIDE)[t] * SIDE[u]
        y = b["y"]
        data = np.c_[k["lag"] <= 16, y[:, [0, 1, 5, 6]], gain, winner, old, ready, tag]
        names = ["fire", "kill", "dead", "secure", "trade", "swing", "winner", "previous_speed", "ready", "slowed"]
        strata = view.astype(int) + 2 * seen + 4 * ready + 8 * close + 16 * target + 32 * tag + 64 * (old > 0.75)
        for name, flag in dict(active=view | seen | later, visible=view | seen, entry=later & ~(view | seen)).items():
            eligible = (old > 0.4) & (stop | (speed > 0.5)) & flag
            idx = np.lexsort((u, j, q))
            idx = idx[eligible[idx]]
            first = idx[np.unique(q[idx], return_index=True)[1]]
            selected = np.zeros(len(q), bool)
            selected[first] = True
            for label, match in (("raw", q * 0), ("matched", strata)):
                contrasts(rows, series, name + "_" + label, selected, stop, match, data, names)
    pd.DataFrame(rows).rename(columns={"covered": "stop", "control": "moving"}).to_csv(
        OUT / "crocoiteeuclasestridestop.csv", index=False, float_format="%.10f"
    )


if __name__ == "__main__":
    main()
