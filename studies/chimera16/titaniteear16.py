"""Titanite. Shared T reports with no opposing coordinates or identity.

Use an anonymous estimate of steps, shots and screen exposure, friendly
telemetry, public numbers and a shared estimate of the C4 marker from
the last release. Exclude CT features before scaling. The friendly ray
is a static estimate of marker visibility at the initiating kill. Demo
cues cannot establish hearing or recognition. Primary strict first
named recovery versus muted sound. All labels from development only.
"""

from perovskiteear16 import Ear
from perovskiteear16 import design as reports
from titanitefire16 import OFF, geom, run, tensor, torch

MAIN = ("listen", "mute", "direct")
TEST = ("wrong", "step", "gun", "none", "noeye", "static", "shuffle", "blank", "alone", "plain", "solo")


def design(z, b, o, k):
    x, e = reports(z, b, k)
    h = tensor(o["h"])
    x, e = x[h], e[h]
    g = tensor(geom(o, k))
    if k == "solo":
        x[..., :-1] = 0
        e *= 0
    x = torch.cat([x[..., :-1], g, x[..., -1:]], -1)
    x[:, 1] = 0
    e[:, 1] = 0
    return x, e


class Team(Ear):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.head = torch.nn.Parameter(torch.randn(n, 32, 39, device="cuda") * (0.4 / 32**0.5))
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 39, device="cuda"))
        self.offset = torch.tensor(OFF, device="cuda")

    def forward(self, x, e):
        n, b = x.shape[:2]
        raw = x.reshape(n, b * 10, -1)
        f = torch.nn.functional
        h = f.silu(raw @ self.node)
        peer = (raw @ self.peer).reshape(n, b, 2, 1, 5, 24)
        pair = (e[..., :-1].reshape(n, b * 50, -1) @ self.pair).reshape(n, b, 2, 5, 5, 24)
        other = (f.silu(peer + pair) * (e[..., -1:] > 0)).sum(4).reshape(n, b * 10, 24)
        both = f.silu(torch.cat([h, other], -1) @ self.join)
        p = f.dropout(both, 0.2, self.training) @ self.head + self.offset + self.bias
        out = p.reshape(n, b, 10, 39).masked_fill(x[..., -1:].reshape(n, b, 10, 1) <= 0, -1.0e4)
        return out[..., :5, :]


if __name__ == "__main__":
    run("ear", Team, design, MAIN, TEST)
