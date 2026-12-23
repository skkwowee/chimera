"""Predict timing directly from opposing pair geometry, without choosing the shooter."""

import numpy as np
from crocoiteeuclasexylembranch16 import logitfit
from crocoiteeuclaseyarrownet16 import SPLITS, load, path, prev, store
from scipy.special import expit


def design(b, d, f):
    live = b["alive"].reshape(-1, 2, 5).sum(2)
    mask = d["mask"]

    def highest(x):
        return (x * mask[:, :, None]).max(1)

    def summary(x):
        return np.c_[highest(x), np.sort(x * mask[:, :, None], axis=1)[:, -2]]

    now = d["32_aim"]
    lead = d["32_lead"]
    ray = d["32_range"][:, :, 2]
    near = d["32_range"][:, :, 0]
    hostile = now[:, :, 0] * ray
    projected = lead[:, :, 0] * near
    dual = lead[:, :, 2] * near
    pressure = np.stack([hostile, projected, dual, ray, now[:, :, 2] * near, now[:, :, 0] * near], 2)
    sig = summary(pressure)
    base = np.c_[
        np.ones(len(live)),
        live / 5,
        live.min(1),
        np.abs(live[:, 0] - live[:, 1]) / 5,
        highest(d["32_range"]),
        sig,
        (pressure * mask[:, :, None]).sum(1) / 3,
        highest(d["32_leadhelp"]),
    ]
    choice = (hostile + projected + dual).argmax(1)
    n = np.arange(len(live))
    x = d["32_slots"][n, choice]
    context = np.c_[base, sig**2, x[:, [3, 5, 11, 12, 16, 18, 24, 25]], highest(f["geometry"][:, :, ::2])]

    def withcues(key):
        c = d["32_" + key][:, :, [0, 2, 4, 6, 8, 10, 12, 14]]
        return np.c_[context, highest(c), c[n, choice]]

    yield "base", base
    yield "context", context
    yield "cue", withcues("cue")
    yield "shuffle", withcues("shuffle")


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prev("data")) as f:
        d = dict(f)
    with np.load(store("data")) as f:
        extra = dict(f)
    out = {}
    for tag, x in design(b, d, extra):
        for tick in (64, 96, 128) if tag == "cue" else (128,):
            keep = a["32_valid"] & a["ok"]
            y = (a["lag"] <= tick).astype(float)
            if tick == 128:
                np.testing.assert_array_equal(y[keep], a["y"].any(1)[keep])
            for split in SPLITS:
                q = np.zeros(len(x))
                for train, test in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                    tr = train & keep
                    w = logitfit(x[tr], y[tr], 8)
                    q[test] = expit(x[test] @ w)
                out[f"{split}_{tag}{tick}"] = q
            print(tag, tick, x.shape)
    np.savez(store("hazard"), **out)


if __name__ == "__main__":
    main()
