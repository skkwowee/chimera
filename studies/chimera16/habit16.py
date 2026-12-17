"""Match anonymous slot behavior to previous rounds at the same clock using both sides' economy."""

import sys

import numpy as np
import torch
from relative16 import Network as Relative
from social16 import main
from timing16 import pack

PROFILE = "habit"
MODES = ("person", "peer", "uniform", "current", "team", "winner")


def pack_rounds(d, h, r):
    data = pack(h, r)[:, :, :140]
    live = h[:, -1, :, 5] > 0
    eq = (h[:, -1, :, 7] * live).reshape(len(d), 2, 5).sum(2) / 10000
    rounds = d["round"].to_numpy()
    prior = np.zeros_like(data)
    same = np.zeros_like(data)
    confidence = np.zeros((*live.shape, 2), dtype=np.float32)
    for _, ix in d.groupby(["series", "demo", "seconds", (rounds - 1) // 12]).indices.items():
        ix = ix[rounds[ix] <= 24]
        if len(ix) < 2:
            continue
        assert len(np.unique(rounds[ix])) == len(ix)
        eligible = rounds[ix, None] > rounds[ix][None, :]
        assert not (eligible & eligible.T).any()
        # Each player is compared only to previously active observations at this clock.
        w = eligible[:, :, None] * live[ix][None]
        similarity = np.exp(-np.abs(eq[ix, None] - eq[ix][None]).sum(2))
        for j, weights in enumerate([w, w * similarity[:, :, None]]):
            mass = weights.sum(1)
            confidence[ix, :, j] = mass / (mass + 1)
            avg = np.einsum("ijk,jkf->ikf", weights.astype(np.float32), data[ix]) / (1 + mass[:, :, None])
            if j == 0:
                prior[ix] = avg
            else:
                same[ix] = avg
    assert (confidence[(rounds == 1) | (rounds == 13) | (rounds > 24)] == 0).all()
    assert np.isfinite(same).all() and np.isfinite(prior).all()
    return np.concatenate([data, prior, same, confidence], 2)


class Network(Relative):
    def __init__(self, n, width, mode):
        super().__init__(n, width, mode)
        self.encoder = torch.nn.GRU(29, 24, batch_first=True)

    def forward(self, c, z, a, idx, peer):
        n = len(c)
        row = a[idx[:, -1]]
        cur, prior, same, weight = row.split([140, 140, 140, 2], 2)
        ref = same
        mass = weight[:, :, 1:]
        if self.mode == "uniform":
            ref = prior
            mass = weight[:, :, :1]
        if self.mode == "peer":
            ref = ref.gather(1, peer[:, :, None].expand_as(ref))
            mass = mass.gather(1, peer[:, :, None])
        if self.mode == "team":

            def pool(v):
                return v.reshape(n, 2, 5, -1).mean(2).repeat_interleave(5, 1)

            ref, mass = pool(ref), pool(mass)
        if self.mode == "current":
            ref, mass = ref * 0, mass * 0
        diff = mass * cur - ref
        x = torch.cat(
            [cur.reshape(n, 10, 10, 14), diff.reshape(n, 10, 10, 14), mass.unsqueeze(2).expand(-1, -1, 10, -1)], 3
        )
        return self.encode(c, z, x)

    def encode(self, c, z, x):
        from relative16 import rank

        n = len(c)
        mem = self.encoder(x.reshape(n * 10, 10, self.encoder.input_size))[1][0].reshape(n, 10, 24)
        scene = self.context(c)
        side = torch.arange(10, device=z.device).ge(5).float().view(1, 10, 1).expand(n, 10, 1)
        role = self.role(torch.cat([z, rank(z), side, scene[:, None].expand(-1, 10, -1)], 2))
        aux = self.aux(torch.cat([role, mem], 2))
        live = z[:, :, -1:].reshape(n, 2, 5, 1)

        def center(t):
            v = t.reshape(n, 2, 5, 24)
            return (v - (v * live).sum(2, keepdim=True) / live.sum(2, keepdim=True).clamp_min(1)) * live

        terms = (center(mem) * center(role)).sum((1, 2, 3)) / 24**0.5
        return self.base(scene).flatten() + terms, aux


def verify_prefix():
    from history16 import development

    d, h, r, _ = development()
    original = pack_rounds(d, h, r)
    altered = h.copy()
    after = (d["round"].to_numpy() - 1) % 12 >= 6
    altered[after, :, :, 7] = 0
    altered[after, :, :, 0:3] = 0
    altered[after, :, :, 5] = 0
    modified = pack_rounds(d, altered, r)
    np.testing.assert_array_equal(original[~after], modified[~after])
    assert not np.array_equal(original[after], modified[after])
    print("Verified later half-rounds cannot alter earlier inputs")


if __name__ == "__main__":
    if "--test" in sys.argv:
        verify_prefix()
    main("--test" in sys.argv, "--maps" in sys.argv, audit="--audit" in sys.argv, variant=sys.modules[__name__])
