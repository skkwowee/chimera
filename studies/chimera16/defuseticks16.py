"""Future-only full-tick defuse label audit restricted to postplant cuts."""

import numpy as np
from defusestart16 import DEST, OUT, development, extract, sources


def main():
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    observed = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -1, 5:, 3] > 0
    post = h[:, -1, 0, 13] > 0
    original = np.load(OUT / "defusestart-local.npy")
    result = np.zeros((len(d), 320, 5), bool)
    done = np.zeros(len(d), bool)
    for path, name in sources():
        ix = np.flatnonzero((names == name) & post)
        if not len(ix):
            continue
        assert not done[ix].any()
        flags = extract(path, d.iloc[ix], h[ix], observed[ix], step=1)
        sub = flags[:, 7::8]
        np.testing.assert_array_equal(np.where(sub.any(1), (sub.argmax(1) + 1) * 8, 0), original[ix])
        result[ix] = flags
        done[ix] = True
        print(done.sum(), post.sum(), flags.any(1).sum(), flush=True)
    np.testing.assert_array_equal(done, post)
    np.save(OUT / "defuseticks-local.npy", result)


if __name__ == "__main__":
    main()
