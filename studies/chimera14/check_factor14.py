"""Check endpoint identities and stability of the factorized heads."""

import torch
from joint14 import factor_logits


def main():
    torch.manual_seed(14)
    for scale in [1.0, 1000.0]:
        x = (torch.randn(500, 5, dtype=torch.float64) * scale).requires_grad_()
        w, end, t, swing, up = x.sigmoid().unbind(1)
        for coherent in [False, True]:
            z = factor_logits(x, coherent)
            assert torch.isfinite(z).all()
            p = z[:, 1:].exp()
            torch.testing.assert_close(p.sum(1), torch.ones_like(w))
            torch.testing.assert_close(p[:, 3:].sum(1), end)
            torch.testing.assert_close(p[:, 2], (1 - end) * swing * up)
            torch.testing.assert_close((z[:, 3] - z[:, 1]).sigmoid(), up)
            torch.testing.assert_close(z[:, 0].sigmoid(), end * t + (1 - end) * w if coherent else w)
            z.sum().backward()
            assert torch.isfinite(x.grad).all()
    print("Endpoint, conditional direction, coherent win and gradient checks passed")


if __name__ == "__main__":
    main()
