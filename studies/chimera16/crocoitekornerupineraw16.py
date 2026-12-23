"""Local development only. Read exact 64 Hz poses after the opening.
Use the sampled ticks from −16 through the +32 read only."""

import crocoitefeedraw16 as raw
import numpy as np
from crocoiteazuriteray16 import GRID, ROOT, sample

FILE = ROOT / "crocoitekornerupineraw-local.npz"
OFF = np.arange(-16, 33)


def main():
    z = sample()
    with np.load(GRID) as g:
        s = g["s"]
    cache = ROOT / "kornerupine-poses"
    cache.mkdir(exist_ok=True)
    poses = np.zeros((len(s), len(OFF), 10, 15), "f")
    count = np.zeros(len(s), int)
    old = raw.OFF
    try:
        raw.OFF = OFF
        for j, (path, _, records) in enumerate(raw.tasks()):
            ix = np.flatnonzero(np.isin(z["r"][s], records["r"]))
            if not len(ix):
                continue
            assert not count[ix].any()
            item = {k: z[k][s[ix]] for k in ("r", "t", "remaining", "start")}
            file = cache / f"demo-{j}.npz"
            if not file.exists():
                x = raw.extract(path, item)
                np.testing.assert_allclose(x[:, -1], z["x"][s[ix], 8])
                tmp = file.with_suffix(".tmp.npz")
                np.savez(tmp, x=x, off=OFF, **item)
                tmp.replace(file)
            with np.load(file) as f:
                for k, v in item.items():
                    np.testing.assert_array_equal(v, f[k])
                np.testing.assert_array_equal(OFF, f["off"])
                poses[ix] = f["x"]
            count[ix] += 1
            print(j, len(ix), flush=True)
    finally:
        raw.OFF = old
    assert (count == 1).all()
    np.testing.assert_allclose(poses[:, -1], z["x"][s, 8])
    np.savez(FILE, x=poses, s=s, off=OFF)


if __name__ == "__main__":
    main()
