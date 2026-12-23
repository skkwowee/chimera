"""Cross opponent support and movement with contact history masked.
Match initialization and width in every contrast."""

import numpy as np
from crocoitelapisnet16 import ROOT, build, development, fit, g, sample, torch

FILE = ROOT / "crocoitelapisfactor-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out, make = build(z)
    s = out["s"][out["q"]]
    full = make("full")
    mute = make("mute")
    assert np.any(full[:, -48:-12] != mute[:, -48:-12])
    np.testing.assert_array_equal(full[:, :-48], mute[:, :-48])
    np.testing.assert_array_equal(full[:, -12:], mute[:, -12:])
    assert not mute[:, -48:-12].any()
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "mute", "solo", "wrong", "base", "reverse"):
            x = make(mode)
            if mode != "full":
                x[:, -48:-12] = 0
            out[split + "_" + mode] = fit(x, out["y"], tr[:, s], te[:, s], 635, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
