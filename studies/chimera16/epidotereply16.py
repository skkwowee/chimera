"""Epidote. Reachable lanes and trade timing conditioned on purchase.

Primary strict joint summed Brier of Reach versus Fan at Dolomite
loss clocks. Both enumerate 3 opposing buy hypotheses. Reach adds
lateral and projected access, recent aim change and shared lanes.
Fan keeps Dolomite's anchor and its matched sectors. Shuffle permutes
only the additions among living allies. Reverse flips recent velocity
only in the new probes. Static omits those velocity probes. Individual
also removes the shared ownership measures including the last three
trajectory terms. Motion drops reports. Wrong cycles the original reports and the entire
agreement feature block between teammates. Prior and Team change Beryl
reports and drop agreement. Earlier inputs are controls only.
"""

import numpy as np
from dolomitenet16 import dense
from dolomitenet16 import features as common
from epidotenet16 import OUT, run
from epidotereach16 import load

MAIN = ("reach", "fan", "blind", "ledger", "motion", "reverse", "static", "winner")
TEST = ("direct", "parallel", "solo", "shuffle", "wrong", "prior", "team", "none", "individual", "frozen", "place")


def path(s, key):
    return OUT / f"epidotereply-{s}-{key}-local.npz"


def features(z, key):
    a = z["anchor"] * (key not in ("ledger", "none"))
    b = z["front"] * (key not in ("ledger", "none", "place"))
    c = z["front_match"] * (key not in ("motion", "prior", "team", "ledger", "none", "place"))
    if key == "wrong":
        c = c[z["peer"]]
    trajectory = z["retreating" if key == "reverse" else "advancing"].copy()
    if key == "static":
        trajectory[:] = 0
    if key == "individual":
        trajectory[:, -3:] = 0
    plus = np.c_[z["strafe"], z["shared"] * (key != "individual"), trajectory]
    if key == "shuffle":
        plus = plus[z["peer"]]
    plus *= key not in ("ledger", "fan", "none", "place")
    return np.concatenate([common(z, key), dense(z, np.c_[a, b, c, plus])], 2)


if __name__ == "__main__":
    run(True, MAIN, TEST, features, path, load)
