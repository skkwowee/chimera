"""Check whether reciprocal aim must belong to the same two players."""

import numpy as np
from crocoiteeuclasewakedata16 import follow, load, local, rotate, store


def main():
    b, z, _, _ = load()
    s = b["s"]
    row = np.arange(len(s))[:, None]
    rot = rotate(b["alive"])
    out = {}
    with np.load(store("data")) as g, np.load(local("data")) as bank:
        for tick in (0, 32):
            k = str(tick) + "_"
            before, x = [z["x"][s, np.searchsorted(z["off"], t)] for t in (tick - 16, tick)]
            dist = np.linalg.norm(before[:, :, None, :3] - before[:, None, :, :3], axis=3)
            near = np.exp(-dist / 850) * g[k + "active"]
            scale = 1 - (bank[k + "remain"] / 2).clip(0, 1)
            now = follow(x, x, x[:, :, 3:5]) * scale[:, :, None]
            old = follow(x, x, before[:, :, 3:5]) * scale[:, :, None]
            ahead = x.copy()
            ahead[:, :, :3] += x[:, :, :3] - before[:, :, :3]
            lead = follow(x, ahead, x[:, :, 3:5]) * scale[:, :, None]
            wrong = follow(x, x, x[row, rot, 3:5]) * scale[:, :, None]

            def rev(y):
                return y.transpose(0, 2, 1)

            def pair(y, near=near):
                return np.stack([(near * y).max(2), (near * y).max(1)], 2)

            sym = now * rev(now)
            np.testing.assert_allclose(pair(sym), g[k + "both"], atol=1e-6)
            out[k + "isolated"] = pair(now**2)
            out[k + "mixed"] = np.repeat(
                ((np.sqrt(near) * now).max(2) * (np.sqrt(near) * now).max(1))[:, :, None], 2, axis=2
            )
            out[k + "stale"] = pair(now * rev(old))
            out[k + "wrong"] = pair(now * rev(wrong))
            out[k + "leadboth"] = pair(lead * rev(lead))
            out[k + "weak"] = pair(np.minimum(now, rev(now)))
            out[k + "max"] = pair(np.maximum(now, rev(now)))
            out[k + "oneway"] = pair(now * (1 - rev(now)))
            out[k + "rise"] = pair((sym - old * rev(old)).clip(0))
            out[k + "crossfire"] = np.sort(near * now, axis=1)[:, -2, :][:, :, None]
    np.savez(store("link"), **out)


if __name__ == "__main__":
    main()
