"""Rhodonite. Audit which player owns each possible screen observation.

A single visible ray should flag only its observer, independently of
stored team order, and disappear when obscured or the observer flashed.
Compare the vectorized reduction with a direction-by-direction reference
and quantify changes from the historical target-axis error. No outcomes
enter this check. Development only.
"""

import numpy as np
import pandas as pd
from benitoiterays16 import RAYS
from lazulitescore16 import OUT, setup
from petaliteear16 import screen


def unit():
    cases = 0
    for side in (0, 1):
        order = (np.arange(10)[None] + 5 * side) % 10
        for direction in (0, 1):
            for i in range(5):
                for j in range(5):
                    ray = np.zeros((1, 2, 5, 5, 3), "f")
                    ray[0, direction, i, j] = [1, 0, 1]
                    slot = order[0, i if direction == 0 else 5 + j]
                    expected = np.arange(10)[None] == slot
                    np.testing.assert_array_equal(screen(ray, order, np.zeros((1, 10))), expected)
                    assert not screen(ray, order, expected).any()
                    ray[..., 1] = 1
                    assert not screen(ray, order, np.zeros((1, 10))).any()
                    cases += 1
    print("single rays", cases)


def main():
    unit()
    z, b, u, fr, use = setup()
    with np.load(RAYS) as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(f[k][u], z[k][u])
        rays = f["rays"][u, :, :, :, 0].astype("f")
    order = z["order"][u]
    row = np.arange(len(u))[:, None]
    flash = z["pos"][u, 2][row, order, 14]
    fixed = screen(rays, order, flash)
    active = (rays[..., 0] > 0) & (rays[..., 1] == 0) & (rays[..., 2] > 0.09)
    before = active[row, order[:, ::5] // 5].any(3).reshape(len(u), 10) & (flash <= 0)
    expected = np.zeros_like(before)
    r, d, i, j = np.where(active)
    who = order[r, np.where(d == 0, i, j + 5)]
    expected[r, who] = True
    np.testing.assert_array_equal(fixed, expected & (flash <= 0))
    assert not (fixed & ~b["live"]).any()
    rows = []
    for tag, m in [("all", use["all"]), ("first", use["first"])]:
        for k, side in enumerate(("T", "CT")):
            h = b["live"] & m[:, None] & (np.arange(10) // 5 == k)
            assert not ((fixed != before) & h & (order < 5)).any()
            rows.append(
                dict(
                    scope=tag,
                    side=side,
                    players=h.sum(),
                    previous=(before & h).sum(),
                    corrected=(fixed & h).sum(),
                    removed=(before & ~fixed & h).sum(),
                    restored=(~before & fixed & h).sum(),
                    changed_reads=((before != fixed) & h).any(1).sum(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rhodoniteaudit.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
