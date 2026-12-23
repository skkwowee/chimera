"""Does carrier-specific site choice or damage forecasting improve round prediction?"""

import numpy as np
from crocoiteeuclasegalenet16 import gpu, m, tensor
from crocoiteeuclasekitepair16 import FILE as PAIR
from crocoiteeuclasekitepair16 import OUT, SPLITS, features, load, rotate, torch
from seleniteview16 import approach

FILE = OUT / "crocoiteeuclasekitevalue-local.npz"


def inputs(z, sight, d):
    x = z["x"][:, 3]
    live = x[:, :, 5] > 0
    n = len(x)
    i = np.arange(n)
    w = z["w"]
    wrong = rotate(live)[i, w]
    lane = approach(d, dict(x=z["x"][:, [0, 3]], r=z["r"], live=live))[:, :, :, 0]
    age = (z["t"] - z["drop"]) / 64
    time = (z["t"] - z["start"]) / 6400
    cols = [time, time**2, np.exp(-age / 3)]
    for side in (slice(0, 5), slice(5, 10)):
        for v in (live, x[:, :, 5] / 100, x[:, :, 6] / 100, x[:, :, 7] / 4500, x[:, :, 14] > 0):
            cols.append((live * v)[:, side].sum(1))
    state = np.column_stack(cols)
    t, c = lane[:, :5], lane[:, 5:]
    a, b = t.sum(1), c.sum(1)
    pressure = np.c_[a, b, t.max(1), c.max(1), (a - b).max(1), (t.max(1) - c.max(1)).max(1), (a * b).sum(1)]

    def carrier(k):
        access = lane[i, k]
        weight = access**3
        weight /= weight.sum(1, keepdims=True).clip(1e-12)

        def focus(y):
            return (weight * y).sum(1)

        return np.c_[access.max(1), focus(a - access), focus(b), focus(c.max(1)), access.max(1) * time]

    rich = np.c_[pressure, carrier(w)]
    v = features(z, sight)

    def pool(key):
        y = v[key] * live[:, 5:, None]
        return y[:, :, 10:].max(1)

    facing = pool("direct")
    cover = pool("full")
    stale = pool("wrong")
    return state, dict(
        state=rich[:, :0],
        pressure=pressure,
        carrier=rich,
        wrong=np.c_[pressure, carrier(wrong)],
        facing=np.c_[rich, facing],
        cover=np.c_[rich, cover],
        sham=np.c_[rich, stale],
    )


def main():
    z, y, sight, d = load()
    state, design = inputs(z, sight, d)
    plant = z["plant"] - z["t"] <= 768
    assert not y["tie"].any()
    print("plants", plant.sum(), len(plant))
    out = {}
    with np.load(PAIR) as bank:
        for split in SPLITS:
            k = split + "_"
            train = y[k + "tr"]
            test = y[k + "te"]
            for a in range(0, len(train), 12):
                tr = train[a : a + 12]
                te = test[a : a + 12]
                st = tensor(np.stack([m.transform(state, t)[1](state) for t in tr]))
                weights = tensor(tr[:, :, None])
                for name, v in design.items():
                    x = torch.cat([st, tensor(v * 3)[None].expand(len(tr), -1, -1)], 2)
                    for mode in ("win", "plant", "hurt", "death", "branch"):
                        if mode in ("hurt", "death", "branch") and name not in ("carrier", "cover"):
                            continue
                        target = plant if mode == "plant" else y["win"]
                        if mode in ("win", "plant"):
                            mat = x
                        else:
                            label = plant if mode == "branch" else y[mode]
                            mat = torch.cat([x, tensor(4 * label)[None, :, None].expand(len(tr), -1, -1)], 2)
                        beta = gpu(mat, tensor(target)[None, :, None], weights)
                        raw = (x * beta[:, None, : x.shape[2]]).sum(2)
                        prob = raw.sigmoid()
                        if mode not in ("win", "plant"):
                            mass = out[k + name + "_plant"] if mode == "branch" else bank[k + mode + "_direct"].sum(1)
                            prob = prob + tensor(mass)[None] * ((raw + 4 * beta[:, None, -1]).sigmoid() - prob)
                        out.setdefault(k + name + "_" + mode, np.zeros(len(z["r"])))[te.any(0)] = prob.cpu().numpy()[
                            te
                        ][np.argsort(np.where(te)[1])]
            print(split, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
