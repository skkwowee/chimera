"""Test incremental player behavior given fixed current location and roster context."""

import torch
from actorside15 import run
from difference15 import Difference

MODES = ("off", "exchange", "state", "aligned", "motion", "posture", "orientation", "pooled")
STATIC = (*range(3), *range(6, 10), 13, 14, *range(19, 35))
GROUPS = {"motion": (15, 16, 17, 18), "posture": (10, 11, 12), "orientation": (3, 4, 5)}


def view(x, live, mode, rotation=0):
    if mode == "off":
        return x
    out = torch.zeros_like(x)
    out[..., list(STATIC)] = x[:, -1:, :, list(STATIC)]
    for group, columns in GROUPS.items():
        if mode not in ("exchange", "aligned", "pooled", group):
            continue
        a = x[..., list(columns)].reshape(len(x), 17, 2, 5, -1)
        if mode == "pooled":
            a = a.mean(3, keepdim=True).expand_as(a)
        elif mode == "exchange" or rotation:
            a = a.roll(rotation or 1, 3)
        out[..., list(columns)] = a.flatten(2, 3)
    return torch.where(live.all(1)[:, None, None, None], out, x)


class Inputs(Difference):
    def __init__(self, *args, kind, records):
        super().__init__(*args, mode="teams")
        self.kind = kind
        self.records = records

    def forward(self, c, x, live):
        def score(kind, k=0):
            return Difference.forward(self, c, view(x, live, kind, k), live)

        actual = score(self.kind)
        if not self.training and self.kind != "off":
            zero = score("state").sigmoid()
            swap = torch.stack([score(self.kind, k).sigmoid() for k in range(1, 5)]).mean(0)
            self.records.append(torch.stack([zero, swap], 1).cpu().numpy())
        return actual


def check():
    torch.manual_seed(26)
    x = torch.randn(3, 17, 10, 76)
    live = torch.ones(3, 10, dtype=torch.bool)
    live[0, 3] = False
    aligned = view(x, live, "aligned")
    swapped = view(x, live, "exchange")
    torch.testing.assert_close(aligned[0], x[0])
    torch.testing.assert_close(aligned[1:, ..., list(STATIC)], swapped[1:, ..., list(STATIC)])
    torch.testing.assert_close(swapped[1:, :, 1, 15:19], x[1:, :, 0, 15:19])
    torch.testing.assert_close(aligned[1:, :, :, 0], x[1:, -1:, :, 0].expand(-1, 17, -1))
    assert not aligned[1:, ..., 35:].any()
    for k in range(1, 5):
        z = view(x, live, "aligned", k)
        torch.testing.assert_close(z.reshape(3, 17, 2, 5, 76).sum(3), aligned.reshape(3, 17, 2, 5, 76).sum(3))
    print("Input reassignment checks passed", flush=True)


if __name__ == "__main__":
    check()
    run("slotinput", Inputs, MODES)
