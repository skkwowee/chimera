"""Separate footsteps, shots and damage and compare timing in winner forecasts."""

import numpy as np
from crocoiteeuclasedriftclock16 import DELAYS
from crocoiteeuclasedriftlogit16 import SPLITS, load, models, solve, store

TAGS = ("hp", "flags", "damage", "sound", "step", "shot", "stale", "nostep", "noshot", "recent")


def main():
    b, _, _, _ = load()
    with np.load(store("data")) as f:
        f = dict(f)
    with np.load(store("clock")) as c:
        c = dict(c)
    with np.load(store("stream")) as d:
        d = dict(d)
    out = {}
    with np.load(store("logit")) as old:
        for delay in DELAYS:
            k = str(delay) + "_"
            designs = {name: extra for name, s, extra in models(f, c, d, delay)}
            s = next(models(f, c, d, delay))[1]
            designs.update(
                nostep=np.c_[designs["shot"], designs["damage"]],
                noshot=np.c_[designs["step"], designs["damage"]],
                recent=d[k + "recent"],
            )
            for name in TAGS:
                x = s if designs[name] is None else np.c_[s, designs[name]]
                for split in SPLITS:
                    key = k + split + "_" + name
                    out[key] = solve(b, split, x, c[k + "live"], s.shape[1])
                    if key in old:
                        np.testing.assert_allclose(out[key], old[key], atol=1e-9)
            print(delay)
    np.savez(store("ablate"), **out)


if __name__ == "__main__":
    main()
