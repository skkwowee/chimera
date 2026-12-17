"""Hold the triggering event fixed while changing which response interval is observed."""

import sys

import numpy as np
import torch
from habit16 import Network as Habit
from response16 import response
from social16 import main
from timing16 import pack as timing

PROFILE = "onset"
MODES = ("person", "peer", "static", "previous", "event", "winner")


def pack(h, r):
    cur = timing(h, r)[:, :, :140]
    variants = [response(h, phase) for phase in ("after", "static", "previous")]
    for x in variants[1:]:
        np.testing.assert_array_equal(
            x[:, :, :, [0, 1, 2, 3, 7, 8, 9, 10, 14]], variants[0][:, :, :, [0, 1, 2, 3, 7, 8, 9, 10, 14]]
        )
    return np.concatenate([cur] + [x.reshape(len(h), 10, 150) for x in variants], 2)


class Network(Habit):
    def forward(self, c, z, a, idx, peer):
        n = len(c)
        cur, v = a[idx[:, -1]].split([140, 450], 2)
        v = v.reshape(n, 10, 3, 10, 15)[:, :, {"static": 1, "previous": 2}.get(self.mode, 0)]
        if self.mode == "peer":
            v = v.gather(1, peer[:, :, None, None].expand_as(v))
        if self.mode == "event":
            v = v.clone()
            v[:, :, :, [4, 5, 6, 11, 12, 13]] = 0
        return self.encode(c, z, torch.cat([cur.reshape(n, 10, 10, 14), v], 3))


def check():
    h = np.zeros((1, 17, 10, 14))
    h[:, :, :, 5] = 100
    h[:, :, 1, 0] = 100
    h[:, 6:, 1, 5] = 30
    h[:, 5, 0, 0] = 20
    h[:, 7, 0, 0] = 40
    for phase, step in [("previous", -0.2), ("static", 0), ("after", 0.4)]:
        np.testing.assert_allclose(response(h, phase)[0, 0, 0, 5], step)
    v = response(h, "static")
    h[:, 7:, 0, :5] = 50
    np.testing.assert_array_equal(v[:, :, 0], response(h, "static")[:, :, 0])
    print("Verified fixed event, interval orientation and static geometry")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
