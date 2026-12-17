"""Compare target-relative lateral backtracking with speed and alignment controls."""

import numpy as np
from firstrike16 import I, J, angles, main
from renew16 import features
from social16 import peer_index


def retrace(h):
    valid, recipes = features(h)
    x = recipes["both"]
    v = np.diff(h[:, -3:, :, :2], axis=1) / 120
    xy = h[:, -1, :, :2]
    peer = peer_index(h[:, -1, :, 5] > 0)
    aim = np.minimum.reduce([angles(h[:, t])[1] for t in (-3, -2, -1)])
    row = np.arange(len(h))[:, None]
    controls = [x]
    actual = []
    rotated = []
    for i, j in ((I, J), (J, I)):
        sustained = aim[:, i, j]
        for target, out in ((j, actual), (peer[:, j], rotated)):
            offset = xy[row, target] - xy[:, i]
            lateral = offset[..., ::-1] * np.array([-1, 1], dtype=np.float32)
            lateral /= np.linalg.norm(lateral, axis=2, keepdims=True).clip(min=1)
            a, b = (v[:, :, i] * lateral[:, None]).sum(-1).transpose(1, 0, 2)
            back = (abs(a) + abs(b) - abs(a + b)) / 2
            if out is actual:
                controls.extend([abs(a), abs(b), sustained])
            out.extend([back, back * sustained])
    base = np.dstack(controls)
    return valid, dict(base=base, retrace=np.dstack([base, *actual]), rotated=np.dstack([base, *rotated]))


if __name__ == "__main__":
    main(retrace, "retrace")
