"""Every tick, blocked pairs. Fit thresholds with early and late competing events."""

import numpy as np
from crocoiteeuclasebatistefit16 import bob, data, folds, predict, read, store
from crocoiteeuclasebatisteline16 import death_time, panel


def edge(o, t, f):
    i, _, _, opts = panel(o, t, f)
    g = read("fine", store)
    fan = read("fan", store)
    m = t["ally"]
    u = t["u"][m]
    ticks = np.arange(1, 65)
    live = g["live"] & (ticks < death_time(o, i, u)[:, None]) & (ticks < t["death"][m, None])
    opened = live & g["actual"]

    def first(hit):
        return np.where(hit.any(1), hit.argmax(1) + 1, 9999)

    dt = first(opened)
    sustain = first(np.lib.stride_tricks.sliding_window_view(opened, 4, axis=1).all(-1))
    reply = t["reply"][m]
    own = t["death"][m]
    labels = dict(
        line=dt <= 32,
        near=dt <= 15,
        late=(dt >= 16) & (dt <= 48),
        sustain=sustain <= 32,
        trade=reply <= 96,
        death=own <= 96,
    )
    base = opts["velocity"]
    shape = np.c_[base, fan["source"], fan["personal"]]
    fields = dict(velocity=base, shape=shape)
    for name in ["personal", "shooter", "both", "old", "wrong", "back"]:
        q = g[name]
        when = first(q)
        extra = np.c_[q[:, :8].mean(1), q[:, 8:24].mean(1), q[:, 24:48].mean(1), np.exp(-when / 10)]
        fields[name] = np.c_[shape, extra]
        if name == "both":
            fields["plain"] = np.c_[base, extra]
    return i, ~g["same"][:, 0], fields, labels, dt, sustain


def main():
    b, *_ = data()
    o, t, f = [read(k, bob) for k in ["data", "task", "field"]]
    i, keep, fields, labels, dt, sustain = edge(o, t, f)
    y = np.column_stack(list(labels.values()))
    out = dict(y=y, names=np.array(list(labels)), dt=dt, sustain=sustain)
    r = o["r"][i]
    print(sum(keep & o["core"][i]), y[keep & o["core"][i]].sum(0), flush=True)
    for tag, x in fields.items():
        for k, tr, te in folds(b, o["src"][i]):
            out[k + tag] = np.column_stack([predict(x, a, r, tr, te, keep, 10) for a in y.T])
        print(tag, flush=True)
    np.savez(store("edge"), **out)


if __name__ == "__main__":
    main()
