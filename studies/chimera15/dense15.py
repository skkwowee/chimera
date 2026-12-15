"""Change the clock phase of training examples using overlapping replay histories."""

import numpy as np
import torch
from fineplayer15 import objective
from scene15 import main, partition, targets

MODES = {"half": (0, 1, 0, 2), "thirds": (0, 1, 2), "shifted": (1, 2)}


def direction(states):
    lost = (states == 0).reshape(-1, 2, 5).sum(2)
    return 1 + np.sign(lost[:, 1] - lost[:, 0])


def pack(d, h, r, idx, inputs, t, states):
    from coordinate14 import no_map

    device = t.device
    i = np.flatnonzero(idx >= 0)
    j = idx[i]
    for x in (h, r):
        np.testing.assert_array_equal(x[i, 10:], x[j, :7])
    np.testing.assert_array_equal(direction(states.cpu().numpy()[i]), t.cpu().numpy()[i])
    eligible = idx[j] >= 0
    src = i[eligible]
    for fold in range(8):
        train, _ = partition(d, fold)
        use = src[np.isin(src, train)]
        assert np.isin(idx[use], train).all() and np.isin(idx[idx[use]], train).all()
    views = [(*inputs, t, states)]
    offsets = [np.arange(len(d))]
    for seconds in (1, 4):
        steps = 2 * seconds

        def stitch(x, steps=steps):
            return np.concatenate((x[i, steps:], x[j, 7 : 7 + steps]), axis=1)

        shifted = d.iloc[i].reset_index(drop=True).copy()
        shifted["seconds"] += seconds
        a, b = stitch(h), stitch(r)
        labels, nxt = targets(shifted, a, b)
        np.testing.assert_array_equal(nxt >= 0, eligible)
        np.testing.assert_array_equal(i[nxt[eligible]], j[eligible])
        np.testing.assert_array_equal(a[nxt[eligible], -1], h[idx[j[eligible]], 6 + steps])
        sy = direction(labels[:, :, 1])
        xs = no_map(shifted, a, b, device)
        lookup = np.arange(len(d))
        lookup[src] = sum(len(v[-1]) for v in views) + np.flatnonzero(eligible)
        offsets.append(lookup)
        views.append((*xs, torch.as_tensor(sy, device=device), torch.as_tensor(labels[:, :, 1], device=device)))
        print(seconds, len(src), np.bincount(sy[eligible]), flush=True)
    packed = [torch.cat(parts) for parts in zip(*views, strict=True)]
    phase = np.random.default_rng(1515).integers(0, 12, len(d))
    return packed, torch.as_tensor(np.stack(offsets), device=device), torch.as_tensor(phase, device=device)


class Views:
    data = None

    def __call__(self, d, h, r, idx, inputs, t, states, mode):
        if self.data is None:
            self.data = pack(d, h, r, idx, inputs, t, states)
        packed, lookup, phase = self.data
        cycle = torch.tensor(MODES[mode], device=t.device)
        assert 12 % len(cycle) == 0

        def pick(batch, epoch):
            slot = cycle[(phase[batch] + epoch) % len(cycle)]
            return lookup[slot, batch]

        return packed[:-2], packed[-2], packed[-1], pick


if __name__ == "__main__":
    main("dense", MODES, extra=objective, training_views=Views(), save_players=True)
