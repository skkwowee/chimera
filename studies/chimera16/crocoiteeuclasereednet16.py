"""Isolate new evidence at a fixed clock, roster and training risk set."""

import numpy as np
from crocoiteeuclasequilldata16 import OUT, rotate
from crocoiteeuclasequillnet16 import SPLITS, batches, features, gpu, load, pack, path, predict, solve

CLOCKS = (16, 32)


def file(name):
    return OUT / ("crocoiteeuclasereed" + name + "-local.npz")


def variants(a, h):
    name = "cue" if h == 16 else "base"
    first = features(a, 0, name)
    last = features(a, h, name)
    if h == 16:
        first = first.copy()
        last = last.copy()
        first[:, :, 20:23] = 0
        last[:, :, 20:23] = 0
    ix = np.arange(first.shape[-1])
    hp = (ix == 3) | (ix == 4)
    spatial = (ix >= 9) & (ix < 12)
    line = (ix == 16) | (ix == 17)
    aim = (ix >= 12) & (ix < 20) & ~line
    event = ix >= 27
    change = last - first
    wrong = change[np.arange(len(first))[:, None], rotate(a["live"])]
    yield "old", first
    yield "new", last
    yield "wrong", first + wrong
    for tag, use in dict(
        health=hp,
        spacing=spatial,
        sight=line,
        aim=aim,
        geometry=spatial | line | aim,
        nohealth=~hp,
        noaim=~aim,
        physical=hp | spatial | line,
    ).items():
        yield tag, np.where(use, last, first)
    if h == 16:
        yield "events", np.where(event, last, first)
        yield "stale", np.where(event, first, last)
        yield "wrongaim", np.where(aim, first + wrong, last)
        yield "wrongcue", np.where(event, first + wrong, last)


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"])
    y = gpu(a["y"])
    out = {}
    for h in CLOCKS:
        keep = a["ok"] & a[str(h) + "_valid"]
        for tag, state in variants(a, h):
            x = gpu(state)
            for split in SPLITS:
                key = split + "_" + str(h) + "_" + tag
                p = np.zeros_like(a["y"], float)
                for tr, te in batches(b, split):
                    w = solve(x, live, y, tr & keep)
                    pack(p, predict(x, live, w), te)
                p[~keep] = 0
                assert np.isfinite(p).all() and not p[~a["live"]].any()
                out[key] = p
            print(h, tag)
    np.savez(file("net"), **out)


if __name__ == "__main__":
    main()
