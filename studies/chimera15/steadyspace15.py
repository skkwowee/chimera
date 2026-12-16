"""Separate current position, recent movement and resources under a shared consistency penalty."""

import sys

import torch
from steady15 import main

MODES = ("moving", "static", "resources", "relative", "plain", "long")


def view(original, mode):
    from relative14 import localize

    c, x, alive = original
    if mode == "relative":
        c, x = localize(c, x)
    elif mode in ("static", "resources"):
        c = c.clone()
        c[:, 51:55] = 0
        x = x[:, -1:].clone()
        # Remove velocity, history summaries and social features which include motion.
        x[..., 15:19] = 0
        x[..., 35:] = 0
        if mode == "resources":
            x[..., :6] = 0
            x[..., 10:13] = 0
            x[..., 19:] = 0
    if mode != "long":
        x = x[:, -1:]
    return c, x, alive


def check():
    from coordinate14 import no_map
    from features14 import development
    from revision15 import windows

    d, h, r, _ = development()
    _, groups = windows(d, h)
    assert groups["stable"].any()
    # Use complete replay rounds so accumulated features remain defined.
    ix = d.series == d.series.iloc[0]
    data = d[ix].reset_index(drop=True)
    history = h[ix.to_numpy()].copy()
    routes = r[ix.to_numpy()]
    before = no_map(data, history, routes, "cpu")
    history[:, :-1, :, :3] += 500
    after = no_map(data, history, routes, "cpu")
    assert (before[1] != after[1]).any()
    for mode in ("static", "resources"):
        for a, b in zip(view(before, mode), view(after, mode), strict=True):
            torch.testing.assert_close(a, b)
    history[:, -1, :, :5] += 200
    moved = no_map(data, history, routes + 1, "cpu")
    for a, b in zip(view(before, "resources"), view(moved, "resources"), strict=True):
        torch.testing.assert_close(a, b)
    print("Checked excluded histories and current positions")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    main("--maps" in sys.argv, "--test" in sys.argv, view, MODES)
