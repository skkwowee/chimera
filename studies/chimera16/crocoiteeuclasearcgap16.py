"""Test the information lost when geometry is gated by estimated current sightlines."""

import numpy as np
from crocoiteeuclasearcdata16 import G, V, load, prior, store
from crocoiteeuclasezenithnet16 import features, hazards, path
from crocoiteeuclasezenithnet16 import store as zen
from crocoiteeuclasezenithray16 import ray


def main():
    b, z, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        d = dict(f)
    with np.load(zen("ray")) as f:
        r = dict(f)
    with np.load(store("data")) as f:
        cross = f["32_cross"]
    x = z["x"][b["s"], np.where(z["off"] == 32)[0].item()]
    mid = z["x"][b["s"], np.where(z["off"] == 24)[0].item()]
    from crocoiteeuclasearcdata16 import crossing

    shift = x[:, :, :3] - mid[:, :, :3]
    heading = x[:, :, 3:5]

    def expand(v):
        return np.concatenate([v[:, G, V], v[:, V, G]], 2)

    arc = expand(crossing(x, heading, shift))
    reverse = expand(crossing(x, heading, -shift))
    core = np.dstack(
        [
            np.delete(d["32_slots"], [7, 8, 20, 21], axis=2),
            d["32_range"],
            d["32_cue"][:, :, [0, 1, 4, 5, 8, 9, 12, 13]],
            r["32_speed"],
            cross,
        ]
    )
    out = {}
    for tag, v in (("raw", arc), ("back", reverse)):
        hazards(b, a, d, np.dstack([core, v]), 32, (64,), out, tag)
    core = np.dstack([features(d, 32, "cue"), r["32_speed"], r["32_now"], r["32_forward"]])
    hazards(b, a, d, np.dstack([core, arc]), 32, (64,), out, "add")
    current = expand(ray(x, x, heading))
    flash = d["32_slots"][:, :, [24, 11]]
    clear = d["32_range"][:, :, 2:4]
    smoke = d["32_range"][:, :, 4:6]
    loose = current[:, :, [2, 5]]
    context = [loose * smoke, loose * clear, loose * flash, loose * d["32_range"][:, :, :1]]
    for j in (0, 4, 8, 12):
        context.append(loose * d["32_cue"][:, :, j : j + 2])
    hazards(b, a, d, np.dstack([core, current, *context]), 32, (64,), out, "context")
    np.savez(store("gap"), **out)


if __name__ == "__main__":
    main()
