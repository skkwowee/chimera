"""Reconstruct prefixes from cached development detonations."""

import numpy as np
from crocoiteeuclasesablenet16 import CLOCKS, load, local, path
from rippleflash16 import ROOT, clock


def main():
    b, z, d, _ = load()
    s = b["s"]
    with np.load(path("data")) as f:
        a = dict(f)
    keys = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    assert len(keys) == 83
    archive = np.vstack([np.load(ROOT / (name.replace("/", "_") + ".npy")) for name in keys])
    r = z["r"][s]
    t = z["t"][s]
    out = {}
    for h in (-32, -16, 0, 8, 16, 24, 32):
        k = str(h) + "_"
        duration, age, source, onset = clock(dict(r=r, tick=t + h + 1), archive, 0)
        assert (age >= 0).all()
        report = z["x"][s, np.searchsorted(z["off"], h), :, 14]
        verified = (duration > 0) & np.isclose(duration, report, rtol=1e-5, atol=1e-6)
        remain = np.maximum(duration - age / 64, 0) * verified
        for name, v in dict(
            duration=duration, age=age, source=source, onset=onset, verified=verified, remain=remain, report=report
        ).items():
            out[k + name] = v
        if h in CLOCKS or h == 0:
            live = a["live"] & (a["ok"] & a[k + "valid"])[:, None]
            print(
                h,
                live.sum(),
                (live & (report > 0)).sum(),
                (live & verified).sum(),
                (live & (remain > 0)).sum(),
                (live & (remain > 1)).sum(),
            )
    np.savez(local("data"), **out)


if __name__ == "__main__":
    main()
