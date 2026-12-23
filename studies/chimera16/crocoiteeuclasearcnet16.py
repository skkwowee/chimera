"""Separate crossing controls without explicit baseline aim from incremental tests with aim."""

import numpy as np
from crocoiteeuclasearcdata16 import store
from crocoiteeuclasezenithnet16 import features, hazards, load, path, prior
from crocoiteeuclasezenithnet16 import store as zen


def design(d, r, f, t):
    k = str(t) + "_"
    core = np.dstack(
        [
            np.delete(d[k + "slots"], [7, 8, 20, 21], axis=2),
            d[k + "range"],
            d[k + "cue"][:, :, [0, 1, 4, 5, 8, 9, 12, 13]],
            r[k + "speed"],
        ]
    )
    yield "basic", core
    for key in ("cross", "reverse", "frozen", "wrong", "relative"):
        yield key, np.dstack([core, f[k + key]])
    yield "current", np.dstack([core, r[k + "now"]])
    yield "team", np.dstack([core, f[k + "cross"], f[k + "team"]])
    base = np.dstack([features(d, t, "cue"), r[k + "speed"], r[k + "now"], r[k + "forward"]])
    yield "plus", np.dstack([base, f[k + "cross"]])
    yield "full", np.dstack([base, f[k + "cross"], f[k + "team"]])


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        d = dict(f)
    with np.load(zen("ray")) as f:
        r = dict(f)
    with np.load(store("data")) as f:
        arc = dict(f)
    out = {}
    for name, x in design(d, r, arc, 32):
        hazards(b, a, d, x, 32, (64,), out, name)
    np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
