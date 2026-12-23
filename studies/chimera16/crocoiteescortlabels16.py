"""Local future C4 labels. Never used for sample selection or model features."""

import numpy as np
from anglesiteevent16 import extract
from crocoitefeedraw16 import tasks
from crocoitepurserisk16 import ROOT, development, labels, sample

FILE = ROOT / "crocoiteescortlabels-held-local.npz"
CACHE = ROOT / "crocoiteescortlabels"


def main():
    CACHE.mkdir(exist_ok=True)
    z = sample()
    s = labels(z, 256)["s"]
    frame = development()[0].iloc[z["r"][s]].reset_index(drop=True)
    arg = dict(tick=z["t"][s], time=(z["t"][s] - z["start"][s]) / 64, last=z["remaining"][s], cur=z["x"][s, 4])
    future = np.zeros((len(s), 11), int)
    held = np.zeros((len(s), 10, 3), bool)
    drop = np.zeros((len(s), 7))
    groups = frame.groupby(frame.series.astype(str) + "/" + frame.demo).indices
    jobs = {file.stem: path for path, file, _ in tasks()}
    assert len(groups) == len(jobs) == 83
    for n, (name, ix) in enumerate(groups.items()):
        key = name.replace("/", "_")
        file = CACHE / (key + ".npz")
        if not file.exists():
            item, prefix, outcome = extract(jobs[key], arg, frame, ix)
            tmp = file.with_suffix(".tmp.npz")
            np.savez(tmp, future=outcome, item=item, prefix=prefix, t=arg["tick"][ix])
            tmp.replace(file)
        with np.load(file) as f:
            np.testing.assert_array_equal(f["t"], arg["tick"][ix])
            future[ix] = f["future"]
            held[ix] = f["item"]
            drop[ix] = f["prefix"]
        if n % 5 == 0:
            print(n, flush=True)
    assert np.isfinite(drop).all()
    print(held.sum((0, 1)), drop[:, 0].sum())
    from crocoitepursebag16 import FILE as OLD

    with np.load(OLD) as f:
        np.testing.assert_array_equal(s, f["s"])
        np.testing.assert_array_equal(held, f["held"])
        np.testing.assert_array_equal(drop, f["drop"])
    np.savez(FILE, s=s, future=future)


if __name__ == "__main__":
    main()
