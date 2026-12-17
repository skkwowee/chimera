"""At each observed time, recall what the same slot did next in strictly earlier rounds."""

import sys

import numpy as np
import torch
from habit16 import Network as Habit
from social16 import main
from support16 import rotate
from timing16 import pack

PROFILE = "continuation"
MODES = ("person", "peer", "recent", "current", "mass", "winner")


def pack_rounds(d, h, r):
    data = pack(h, r)[:, :, :140]
    live = h[:, -1, :, 5] > 0
    eq = (h[:, -1, :, 7] * live).reshape(len(d), 2, 5).sum(2) / 10000
    rounds = d["round"].to_numpy()
    prev = np.zeros_like(data)
    follow = np.zeros_like(data)
    confidence = np.zeros((*live.shape, 1), dtype=np.float32)
    keys = ["series", "demo", "round", "seconds"]
    nex = d.set_index(keys).index.get_indexer(d.assign(seconds=d.seconds + 5).set_index(keys).index)
    for _, ix in d.groupby(["series", "demo", "seconds", (rounds - 1) // 12]).indices.items():
        ix = ix[rounds[ix] <= 24]
        src = ix[nex[ix] >= 0]
        if not len(src):
            continue
        assert np.array_equal(rounds[src], rounds[nex[src]])
        similar = np.exp(-np.abs(eq[ix, None] - eq[src][None]).sum(2))
        w = (rounds[ix, None] > rounds[src][None])[:, :, None] * live[src][None] * similar[:, :, None]
        i, j = np.nonzero(w.sum(2) > 0)
        assert np.all(rounds[nex[src[j]]] < rounds[ix[i]])
        mass = w.sum(1)
        confidence[ix, :, 0] = mass / (1 + mass)
        for features, ref in [(prev, src), (follow, nex[src])]:
            features[ix] = np.einsum("ijk,jkf->ikf", w.astype(np.float32), data[ref]) / (1 + mass[:, :, None])
    assert (confidence[(rounds == 1) | (rounds == 13) | (rounds > 24)] == 0).all()
    return np.concatenate([data, prev, follow, confidence], 2)


class Network(Habit):
    def forward(self, c, z, a, idx, peer):
        n = len(c)
        cur, prev, follow, mass = a[idx[:, -1]].split([140, 140, 140, 1], 2)
        ref = follow
        if self.mode == "peer":
            order = rotate((mass[:, :, 0] > 0) & (z[:, :, -1] > 0))
            ref = (follow / mass.clamp_min(1e-8)).gather(1, order[:, :, None].expand_as(follow)) * mass
        if self.mode == "recent":
            ref = prev
        if self.mode == "mass":
            ref = ref * 0
        if self.mode == "current":
            ref, mass = ref * 0, mass * 0
        x = torch.cat(
            [
                cur.reshape(n, 10, 10, 14),
                (mass * cur - ref).reshape(n, 10, 10, 14),
                mass.unsqueeze(2).expand(-1, -1, 10, -1),
            ],
            3,
        )
        return self.encode(c, z, x)


def check():
    from history16 import development

    d, h, r, _ = development()
    x = pack_rounds(d, h, r)
    altered = h.copy()
    cut = (d["round"].to_numpy() - 1) % 12 >= 5
    altered[cut, :, :, 5:9] = 0
    changed = pack_rounds(d, altered, r)
    np.testing.assert_array_equal(x[~cut], changed[~cut])
    assert np.isfinite(x).all()
    print("Verified strictly earlier rounds and perturbation invariance")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
