"""Build collector labels for the first pickup within five seconds of the forecast."""

import numpy as np
import pandas as pd
from forkdrops16 import extract
from history16 import OUT, development, load_forecasts
from objectives15 import sources


def main():
    d, h, _, _ = development()
    z = pd.read_pickle(OUT / "groundclock-local.pkl")
    wait = np.load(OUT / "groundwait-local.npy")
    names = d.series.astype(str) + "/" + d.demo
    cache = OUT / "forkdrops_local"
    target = np.full(len(z), 5)
    eligible = (wait > 0) & (wait <= 320)
    done = np.zeros(len(z), bool)
    for path, name in sources():
        idx = np.flatnonzero(names.to_numpy()[z.row] == name)
        if not len(idx):
            continue
        key = name.replace("/", "_")
        file = cache / (key + ".npy")
        if not file.exists():
            np.save(file, extract(path, key, d[names == name]))
        drops = np.load(file)
        for a in idx[eligible[idx]]:
            event = z.iloc[a]
            row = d.iloc[event.row]
            tick = 64 * (row.seconds - event.age)
            match = drops[(drops[:, 0] == row["round"]) & (drops[:, 1] == tick)]
            assert len(match) == 1
            _, _, _, death, delay, j, _, _ = match[0]
            assert (
                death == event.death and delay == wait[a] + 64 * event.age and 0 <= j < 5 and h[event.row, -1, j, 5] > 0
            )
            target[a] = j
        done[idx] = True
        print(done.sum(), flush=True)
    assert done.all()
    np.testing.assert_array_equal(target < 5, eligible)
    np.save(OUT / "groundwho-local.npy", target)
    print(len(target), eligible.sum(), eligible[z.row < len(load_forecasts()[0])].sum())


if __name__ == "__main__":
    main()
