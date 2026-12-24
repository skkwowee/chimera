"""Value of the most recent velocity sample in joint casualty forecasts."""

import numpy as np
from crocoiteeuclasecanthistory16 import data, flint, read, store
from crocoiteeuclaseflintteam16 import designs, folds, law, losses, relay, summary
from crocoiteeuclaselumenfield16 import rotate


def main():
    b, d, src, n, f, a, count, route = data()
    p = read("probe", flint)
    m = read("probe", store)
    r = read("ray", relay)
    x = dict(designs(read("pair", relay), n, f))["cue"]
    obs = losses(f, 128)
    out = {}
    i, j, h = p["i"], p["j"], p["h"]
    history = read("history", store)["cue"]
    recent = history[:, -9:, :, 0].any(1)
    alt = rotate(f["live"])
    focus = np.exp(-r["angle0"][i, j, h] / 15)
    threat = (1 - r["flash0"][i, j] / 2).clip(0, 1) * focus * (~p["smoke"])
    opening = m["one"][:, :3].any(1) | r["wall0"][i, j, h]

    def exposure(mask):
        tmp = np.zeros((len(n["r"]), 10))
        np.maximum.at(tmp, (i, h), mask * threat * opening)
        team = tmp.reshape(-1, 2, 5)
        return np.c_[team.max(2), team.sum(2)]

    for tag in ["one", "four", "trend", "recent", "fake"]:
        p["both"] = m["one"] if tag in ("recent", "fake") else m[tag]
        z = next(block for name, block in summary(p, r, n) if name == "both")
        if tag in ("recent", "fake"):
            shooter = j if tag == "recent" else alt[i, j]
            target = h if tag == "recent" else alt[i, h]
            z = np.c_[z, exposure(recent[i, shooter]), exposure(recent[i, target])]
        for k, tr, te in folds(b, src):
            out[k + tag] = law(np.c_[x, z], count, obs, tr, te)
        print(tag)
    np.savez(store("team"), **out)


if __name__ == "__main__":
    main()
