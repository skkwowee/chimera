"""Read 8 Hz route transitions for retrospective lead and flicker checks."""

import numpy as np
from crocoitebuysite16 import approach
from crocoiteeuclasejointnet16 import CUT, ROOT, ROUTE, development, sample
from crocoitephenakiteroll16 import RAW

FILE = ROOT / "crocoiteeuclasejointclock-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(ROUTE) as a, np.load(RAW) as f:
        q, j, s = a["q"], a["j"], a["s"]
        x = f["x"][q[:, None], 4 * j[:, None] + np.arange(9)]
        pose = x.reshape(-1, 10, 15)
        route = approach(
            d, dict(x=np.stack([pose, pose], axis=1), live=pose[:, :, 5] > 0, r=np.repeat(z["r"][s[q]], 9))
        )
        access = route[:, :, :, 0].reshape(len(q), 9, 10, 2) >= CUT
        np.testing.assert_array_equal(access[:, [0, 8]], a["route"][..., 0][:, [2, 4]] >= CUT)
        count = access.reshape(len(q), 9, 2, 5, 2).sum(3)
        lead = (count > count[:, :, ::-1]).transpose(0, 2, 3, 1).reshape(-1, 9)
        active = x[:, :, :, 5] > 0
        np.savez(FILE, q=q, j=j, s=s, lead=lead, count=count, active=active, access=access)


if __name__ == "__main__":
    main()
