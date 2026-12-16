"""Evaluate delayed collective movement after observed cues for eventual round outcome."""

import numpy as np
from contactvalue15 import compare
from cuememory15 import make
from densemarks15 import views
from stackmark15 import inputs
from swing15 import DEST


def main():
    d, h, y, dev, _, x = inputs()
    marks = np.load(DEST / "observed_local.npy", mmap_mode="r")
    cue = views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]
    counts = marks[..., 0].reshape(len(d), 17, 2, 5).sum(3)
    base = np.column_stack([x, cue, counts[:, :-1].reshape(len(d), -1)])
    summaries = []
    for mode in ("response", "peer"):
        chunks = []
        for ix in np.array_split(np.arange(len(h)), 80):
            z = make(h[ix], marks[ix], mode)[..., 4:].reshape(len(ix), 17, 2, 5, 4).sum(3)
            chunks.append(np.stack([z[:, -1], z[:, :-1].mean(1)], 1).reshape(len(ix), -1))
        summaries.append(np.concatenate(chunks))
    n = len(dev)
    stable = ((h[:n, 0, :, 5] > 0) == (h[:n, -1, :, 5] > 0)).all(1)
    compare(d, dev, y, base, *summaries, stable, counts[:n, :-1].any((1, 2)), "cuevalue")


if __name__ == "__main__":
    main()
