"""Test the information lost when geometry is gated by estimated current sightlines."""

import numpy as np
from crocoiteeuclasearcdata16 import G, V, load, prior
from crocoiteeuclasezenithnet16 import features, hazards, path
from crocoiteeuclasezenithnet16 import store as zen
from crocoiteeuclasezenithray16 import ray
from crocoiteeuclasezephyrscore16 import OUT


def store(tag):
    return OUT / ("crocoiteeuclasebow" + tag + "-local.npz")


def main():
    b, z, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        d = dict(f)
    with np.load(zen("ray")) as f:
        r = dict(f)

    x = z["x"][b["s"], np.where(z["off"] == 32)[0].item()]

    v = ray(x, x, x[:, :, 3:5])
    current = np.concatenate([v[:, G, V], v[:, V, G]], 2)
    loose = current[:, :, [2, 5]]
    flash = d["32_slots"][:, :, [24, 11]]
    clear = d["32_range"][:, :, 2:4]
    smoke = d["32_range"][:, :, 4:6]
    context = [loose * smoke, loose * clear, loose * flash, loose * d["32_range"][:, :, :1]]
    out = {}
    for name in ("none", "plain", "shuffle", "stale", "step", "shot", "damage", "enemy"):
        mode = {"none": "help", "shuffle": "shuffle", "stale": "stale"}.get(name, "cue")
        core = np.dstack([features(d, 32, mode), r["32_speed"], r["32_now"], r["32_forward"], current, *context])
        if name not in ("none", "plain"):
            cues = d["32_" + mode]
            idx = {"step": [0], "shot": [4], "damage": [8, 12]}.get(name, [0, 4, 8, 12])
            core = np.dstack([core] + [loose * cues[:, :, [j + 1, j] if name == "enemy" else [j, j + 1]] for j in idx])
        hazards(b, a, d, core, 32, (64,), out, name)
    np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
