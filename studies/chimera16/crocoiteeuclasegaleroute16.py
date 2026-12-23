"""Anonymous route access and history at the gun landmark, kept local."""

import numpy as np
from crocoiteeuclasejaderole16 import OUT, load
from seleniteview16 import approach

FILE = OUT / "crocoiteeuclasegaleroute-local.npz"


def main():
    b, z, d, plan = load()
    s = b["s"]
    live = b["alive"]
    out = {}
    for h in (1, 4):
        x = z["x"][s, h]
        assert ((x[:, :, 5] > 0) | ~live).all()
        out[str(h)] = approach(d, dict(x=x[:, None].repeat(2, axis=1), r=z["r"][s], live=live))
    lane = out["4"][:, :, :, 0]
    np.testing.assert_allclose(lane[:, :5].max(1), b["state"][:, 22:24])
    np.testing.assert_allclose(lane[:, 5:].max(1), b["state"][:, 28:30])
    np.savez(FILE, now=out["4"], old=out["1"])


if __name__ == "__main__":
    main()
