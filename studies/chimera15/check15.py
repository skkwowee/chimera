"""Check player ordering, unavailable slots, and frame bounds."""

import torch
from sequence15 import Change


def main():
    torch.manual_seed(15)
    c = torch.randn(4, 55)
    x = torch.randn(4, 17, 10, 76)
    alive = torch.ones(4, 10, dtype=torch.bool)
    alive[:, 3] = False
    alive[0, 5:] = False
    order = [3, 4, 2, 0, 1, 7, 5, 8, 9, 6]
    with torch.no_grad():
        for exchange in [False, True]:
            model = Change(76, 55, 5, exchange).eval()
            out = model(c, x, alive)
            assert torch.isfinite(out).all()
            torch.testing.assert_close(out, model(c, x[:, :, order], alive[:, order]))
            masked = x.clone()
            masked[:, :-5] = 100
            masked[:, :, 3] = -100
            torch.testing.assert_close(out, model(c, masked, alive))
    print("Ordering, masking and temporal bounds passed")


if __name__ == "__main__":
    main()
