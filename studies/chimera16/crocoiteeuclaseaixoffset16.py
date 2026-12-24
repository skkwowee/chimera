"""Fixed return calibration and within-shooter controls for prospective spacing."""

import numpy as np
from crocoiteeuclaseaixtriangle16 import main


def control(a, net, k, rate):
    i, u = a["i"], a["u"]
    key = i * 10 + u
    assert (np.diff(key) >= 0).all()
    start = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    alt = np.arange(len(i)) + 1
    alt[np.r_[start[1:] - 1, len(i) - 1]] = start
    assert (key[alt] == key).all()
    n = np.bincount(key)[key]
    shifts = {tag: net[k + "sight" + tag] - net[k + "sightstate"] for tag in ("space", "helper", "duel")}
    change = shifts["space"]
    avg = np.bincount(key, change)[key] / n
    team = i * 2 + u // 5
    common = np.bincount(team, change)[team] / np.bincount(team)[team]
    shifts.update(team=common, shooter=avg - common)
    shifts.update(rotate=change[alt], average=avg, center=change - avg, reverse=-change)
    for tag, scale in (("up", 0.1), ("down", -0.1)):
        shifts[tag] = scale * (n > 1)
        shifts[tag + "count"] = scale * (n - 1)
    models = dict(base=rate)
    for tag, shift in shifts.items():
        assert np.allclose(shift[n == 1], 0)
        f = np.exp(shift.clip(-2, 2))
        models[tag] = rate * f / (1 - rate + rate * f)
    plans = [(tag, "base") for tag in shifts] + [("space", tag) for tag in shifts if tag != "space"]
    return models, plans


if __name__ == "__main__":
    main(control)
