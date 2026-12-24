"""Which player is better lined up at a projected opening? Keep as-of view vectors."""

import numpy as np
from crocoiteeuclasebatisteedge16 import edge
from crocoiteeuclasebatistefit16 import bob, data, folds, predict, read, store
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasespooldata16 import store as spool
from crocoiteeuclasespoolfield16 import hits


def main():
    b, *_ = data()
    o, t, f, ray = [read(k, bob) for k in ["data", "task", "field", "ray"]]
    i, keep, fields, labels, _, _ = edge(o, t, f)
    m = t["ally"]
    u, j = [t[k][m] for k in ["u", "j"]]
    sample = read("fine", store)["both"]
    lead = np.where(sample.any(1), sample.argmax(1) + 1, 9999)
    weight = np.exp(-lead / 32)
    so = read("data", spool)
    team = read("field", spool)["now"][so["lag"] == 32]
    np.testing.assert_array_equal(so["tick"][so["lag"] == 32], o["tick"])
    x = o["x"].astype(float)
    swap = rotate(o["live"])

    def projected(p, step):
        z = x[i, 64, p, 2:5].copy()
        move = z - x[i, 56, p, 2:5]
        move[:, 2] = 0
        return z + step[:, None] * move / 8

    def focus(p, q, tag):
        step = lead.clip(max=64) if tag != "static" else np.zeros_like(lead)
        head = projected(p, step)
        head[:, 2] += 64 - 18 * x[i, 64, p, 7]
        body = projected(q, step)
        body[:, 2] += 45 - 14 * x[i, 64, q, 7]
        gaze = axis(x[:, 32 if tag == "old" else 64])[i, swap[i, p] if tag == "swap" else p]
        angle = project(gaze, unit(body - head))
        return np.exp(-angle / 15) * (1 - ray["flash0"][i, p] / 2).clip(0, 1) * (~ray["smoke0"][i, p, q])

    _, taken = hits(o, i, u, j)
    sent = t["duel"][m]
    y = np.c_[
        (sent < taken) & (sent <= 64), (taken < sent) & (taken <= 64), labels["trade"], labels["death"], o["win"][i]
    ]
    out = dict(y=y)
    r = o["r"][i]
    side = np.where(j >= 5, 1, -1)
    for tag in ["base", "clock", "static", "old", "swap", "aim"]:
        own = focus(j, u, tag)
        rival = focus(u, j, tag)
        personal = fields["shape"]
        state = team[i]
        if tag != "base":
            personal = np.c_[personal, weight]
            state = np.c_[state, weight * side]
        if tag not in ["base", "clock"]:
            personal = np.c_[personal, weight * own, weight * rival]
            state = np.c_[state, weight * (own - rival) * side]
        for k, tr, te in folds(b, o["src"][i]):
            out[k + tag] = np.column_stack(
                [predict(state if h == 4 else personal, a, r, tr, te, keep, 10) for h, a in enumerate(y.T)]
            )
        print(tag, flush=True)
    np.savez(store("ready"), **out)


if __name__ == "__main__":
    main()
