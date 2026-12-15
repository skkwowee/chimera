"""Check the training schedule and score team and player forecasts on original frames."""

import sys

import checkonset15
import checktiming15
import torch
from dense15 import MODES, Views
from scene15 import check


def schedule():
    views = Views()
    rows = torch.arange(12)
    lookup = torch.stack([rows, rows + 12, rows + 24])
    lookup[:, 0] = 0
    views.data = ([None] * 5, lookup, rows)
    for mode, cycle in MODES.items():
        *_, pick = views(None, None, None, None, None, rows, None, mode)
        ids = torch.stack([pick(rows, e) for e in range(12)])
        assert (ids[:, 0] == 0).all()
        assert (ids % 12 == rows).all()
        for k in range(3):
            assert ((ids[:, 1:] // 12 == k).sum(0) == cycle.count(k) * 12 // len(cycle)).all()


if __name__ == "__main__":
    schedule()
    check()
    if "--test" not in sys.argv:
        checktiming15.main("dense")
        checkonset15.main("dense", MODES)
