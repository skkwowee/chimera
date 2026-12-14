"""Train a second time origin inside the observed history using no later context."""

import numpy as np
import torch
from scene15 import loss, main
from transitions15 import shuffled

MODES = ("duplicate", "light", "equal", "permuted")


def prefix(inputs):
    c, x, _ = inputs
    earlier = x[:, :7]
    return torch.zeros_like(c), earlier, earlier[:, -1, :, 14].bool()


def extra(inputs, h, r, mode):
    earlier = prefix(inputs)
    active = h[:, 6, :, 5] > 0
    present = h[:, -1, :, 5] > 0
    assert not (present & ~active).any()
    np.testing.assert_array_equal(earlier[-1].cpu().numpy(), active)
    dist = np.linalg.norm(h[:, -1, :, :3] - h[:, 6, :, :3], axis=-1)
    gap = (r[:, -1, :, 2] - r[:, 6, :, 2]) * 1500
    state = np.select([~present, dist < 100, gap < -100, gap > 100], [0, 1, 2, 3], default=4)
    state = np.where(active, state, -1)
    counts = (state == 0).reshape(-1, 2, 5).sum(2)
    target = 1 + np.sign(counts[:, 1] - counts[:, 0])
    if mode == "permuted":
        state = shuffled(np.repeat(state[..., None], 2, axis=-1))[:, :, 0]
    device = inputs[0].device
    state = torch.tensor(state, device=device, dtype=torch.long)
    target = torch.tensor(target, device=device, dtype=torch.long)

    def compute(model, batch, original, t, states, outputs):
        if mode == "duplicate":
            out = model(*(a[batch] for a in inputs))
            aux = loss(out, t[batch], states[batch], "marginal")
        else:
            out = model(*(a[batch] for a in earlier))
            aux = loss(out, target[batch], state[batch], "marginal")
        scale = 0.25 if mode == "light" else 1.0
        return (original + scale * aux) / (1 + scale)

    return compute


def check():
    from scene15 import Scene

    torch.manual_seed(15)
    c = torch.randn(3, 55)
    x = torch.randn(3, 17, 10, 76)
    x[..., 14] = 1
    v = torch.ones(3, 10, dtype=torch.bool)
    model = Scene("marginal").eval()
    a = model(*prefix((c, x, v)))
    x[:, 7:] = torch.randn_like(x[:, 7:])
    b = model(*prefix((c + 50, x, ~v)))
    torch.testing.assert_close(a, b)
    print("Prefix invariance passed", flush=True)


if __name__ == "__main__":
    check()
    main("prefix", MODES, extra=extra)
