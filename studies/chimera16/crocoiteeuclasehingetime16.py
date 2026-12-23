"""Does the effect of duel readiness decay before a predicted engagement?"""

import numpy as np
from crocoiteeuclasefoampath16 import store as foam
from crocoiteeuclaseglintrate16 import store as glint
from crocoiteeuclasehingeduel16 import SPLITS, R, T, data, fit, labels, load, store
from crocoiteeuclasehingekit16 import variants
from scipy.special import expit


def schedule(t):
    u = np.arange(6)
    return np.column_stack([(t == 0) - (u == 0).mean(), np.exp(-t / 2) - np.exp(-u / 2).mean()])


def main():
    b, _, _, _ = load()
    f = data()
    r, j, y = labels(f)
    binid = (f["times"][r, 0] - 1) // 32
    with np.load(store("field")) as h:
        x = dict(variants(f, dict(h)))["turn"]
    raw = x[r, j]
    sizes = x.shape[2]
    out = {}
    with np.load(foam("time")) as time, np.load(glint("align")) as a:
        for split in SPLITS:
            key = split + "_"
            p = a[key + "half_first"]
            m = p[:, T] + p[:, R]
            prob = p[:, T] / m.clip(1e-16)
            first = time[key + "response"]
            tau = prob[:, :, None] * first[:, T] + (1 - prob[:, :, None]) * first[:, R]
            flat = time[key + "flat"][:, T]
            blind = (first[:, T] + first[:, R]) * 0.5
            for mode, t in (("time", binid), ("flip", 5 - binid)):
                sched = schedule(t)
                z = np.c_[raw, sched, raw * sched[:, :1], raw * sched[:, 1:]]
                w = fit(z, y, b[key + "tr"][:, r], 120)
                h = w[b[key + "te"].argmax(0)]
                base = h[:, :1] + np.einsum("ijk,ik->ij", x, h[:, 1 : sizes + 1])
                shift = h[:, sizes + 1 : sizes + 3][:, None, :] + np.einsum(
                    "ijk,ihk->ijh", x, h[:, sizes + 3 :].reshape(len(x), 2, -1)
                )
                pred = expit(base[:, :, None] + shift @ schedule(np.arange(6)).T)
                if mode == "flip":
                    out[key + "flip"] = (tau * pred).sum(2)
                    continue
                for name, law in (("time", tau), ("flat", flat), ("reverse", tau[:, :, ::-1]), ("blind", blind)):
                    out[key + name] = (pred * law).sum(2)
                out[key + "given"] = pred[r, j, binid]
            print(split)
    np.savez(store("time"), **out)


if __name__ == "__main__":
    main()
