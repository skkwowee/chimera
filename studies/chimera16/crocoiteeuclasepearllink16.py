"""Keep the joint pair probabilities for relative second-event tests."""

import numpy as np
from crocoiteeuclasepearllaw16 import SPLITS, first_mass, load, old, path, run
from crocoiteeuclasepearlpair16 import aggregate


def main():
    b, _, _, _ = load()
    out = {}
    with np.load(path("data")) as f:
        a = dict(f)

    with np.load(path("net")) as net, np.load(path("law")) as check, np.load(old("gradient")) as g:
        for split in SPLITS:
            k = split + "_"
            quiet, mass = first_mass(g[split].astype(float) * 1.025, a, 8)
            for mode in ("base", "project", "now", "move", "prior", "wrong", "reverse", "timed", "cue", "peer", "old"):
                _, _, joint = run(b, a, split, mode, net[k + mode], 8, quiet, mass)
                np.testing.assert_allclose(aggregate(a, joint, quiet), check[k + mode], atol=1e-9)
                out[k + mode] = joint.astype("f")
            print(split)
    np.savez(path("link"), **out)


if __name__ == "__main__":
    main()
