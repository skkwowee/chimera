"""Check nested masks and isolation from excluded features."""

import torch
from dimensions14 import CHANNELS, mask_inputs


def main():
    torch.manual_seed(14)
    c = torch.randn(4, 55)
    x = torch.randn(4, 17, 10, 76)
    previous = set()
    for mode, count in zip(CHANNELS, [4, 5, 11, 15, 76], strict=True):
        context, z = mask_inputs(c.clone(), x.clone(), mode)
        active = set(z[0, 0, 0].nonzero().flatten().tolist())
        assert previous < active and len(active) == count
        if mode == "xy":
            assert active == {0, 1, 13, 14}
        if mode == "body":
            assert active.isdisjoint(range(6, 10))
        torch.testing.assert_close(context[:, :-4], c[:, :-4])
        assert not context[:, -4:].count_nonzero()
        torch.testing.assert_close(z[..., list(active)], x[..., list(active)])
        changed = x.clone()
        changed[..., list(set(range(76)) - active)] += 100
        torch.testing.assert_close(mask_inputs(c.clone(), changed, mode)[1], z)
        previous = active
    print("Five nested player feature masks passed")


if __name__ == "__main__":
    main()
