"""Local inventory, equipped item and unresolved C4 at eligible feeds.
Only the release position is a proxy. Ignore all later labels."""

import numpy as np
from anglesiteevent16 import extract
from crocoitefeedraw16 import tasks
from crocoitepurserisk16 import ROOT, development, labels, sample

FILE = ROOT / "crocoitepursebag-held-local.npz"
CACHE = ROOT / "crocoitepursebag"


def main():
    CACHE.mkdir(exist_ok=True)
    z = sample()
    s = labels(z, 256)["s"]
    frame = development()[0].iloc[z["r"][s]].reset_index(drop=True)
    arg = dict(tick=z["t"][s], time=(z["t"][s] - z["start"][s]) / 64, last=z["remaining"][s], cur=z["x"][s, 4])
    held = np.zeros((len(s), 10, 3), bool)
    drop = np.zeros((len(s), 7))
    groups = frame.groupby(frame.series.astype(str) + "/" + frame.demo).indices
    jobs = {file.stem: path for path, file, _ in tasks()}
    assert len(groups) == len(jobs) == 83
    for n, (name, ix) in enumerate(groups.items()):
        key = name.replace("/", "_")
        file = CACHE / (key + ".npz")
        if not file.exists():
            item, prefix, _ = extract(jobs[key], arg, frame, ix)
            tmp = file.with_suffix(".tmp.npz")
            np.savez(tmp, item=item, prefix=prefix, t=arg["tick"][ix])
            tmp.replace(file)
        with np.load(file) as f:
            np.testing.assert_array_equal(f["t"], arg["tick"][ix])
            held[ix] = f["item"]
            drop[ix] = f["prefix"]
        if n % 5 == 0:
            print(n, flush=True)
    assert np.isfinite(drop).all()
    print(held.sum((0, 1)), drop[:, 0].sum())
    np.savez(FILE, s=s, held=held, drop=drop)


if __name__ == "__main__":
    main()
