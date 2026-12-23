"""Anonymous site pressure. Forecast entry, reinforcement and loss of access."""

import numpy as np
from crocoiteeuclasecovernet16 import ROOT, development, fit, g, inputs, rotate, sample, torch
from crocoiteeuclasecoverroute16 import FILE as ROUTE

FILE = ROOT / "crocoiteeuclasecoversite-local.npz"
NAMES = [
    "advance",
    "withdraw",
    "lead",
    "near",
    "supported",
    "contested",
    "open",
    "lost",
    "access",
    "dead",
    "unanswered",
    "contact",
    "plant12",
]


def site(z, a):
    with np.load(ROUTE) as f:
        k, u = f["k"], f["u"]
        np.testing.assert_array_equal(f["q"][k], a["q"])
        np.testing.assert_array_equal(f["j"][k], a["j"])
        np.testing.assert_array_equal(a["u"], u)
        route = f["route"]
        hp = f["hp"]
    current = route[:, 2, :, :, 0]
    pick = current[k, u].argmax(1)
    slot = np.arange(10)
    other = u[:, None] // 5 != slot // 5
    mate = ~other & (slot != u[:, None])

    def read(t, slot_id=pick, who=u, kind=0):
        x = route[k, t, :, slot_id, kind]
        val = route[k, t, who, slot_id, kind]
        team = x * mate
        enemy = x * other
        return np.c_[val, team.max(1), enemy.max(1), team.sum(1), enemy.sum(1)]

    now = read(2)
    end = read(4)
    delta = end[:, 0] - now[:, 0]
    live = hp[k, 4, u] > 0
    near = live & (end[:, 0] >= 0.35)
    control = near & (end[:, 0] > end[:, 2])
    was = (now[:, 0] >= 0.35) & (now[:, 0] > now[:, 2])
    idx = a["s"][a["q"]]
    stamp = z["t"][idx] + 32 * (a["j"] + 1)
    plant = z["plant"][idx] - stamp
    labels = np.c_[
        live & (delta > 0.035),
        live & (delta < -0.035),
        live & (end[:, 0] > end[:, 1]),
        near,
        near & (end[:, 1] >= 0.25),
        near & (end[:, 2] >= 0.25),
        control,
        was & ~control,
        end[:, 0],
        a["y"][:, [0, 2, 13]],
        (plant > 0) & (plant <= 768),
    ].astype("f")
    perm = rotate(hp[:, 2] > 0)

    def make(mode):
        p = 1 - pick if mode == "far" else pick
        who = perm[k, u] if mode == "wrong" else u
        kind = 1 if mode == "linear" else 0
        x = read(2, p, who, kind)
        blocks = [x]
        for t in (0, 1, 3):
            v = read(t, p, who, kind) - x
            if mode == "still":
                v *= 0
            blocks.append(v)
        r = np.column_stack(blocks)
        if mode == "alone":
            r.reshape(-1, 4, 5)[:, :, 1:] = 0
        if mode == "none":
            r *= 0
        return r

    a.update(pick=pick, current=now, project=read(3))
    return labels, make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = inputs(z)
    y, route = site(z, a)
    a["y"] = y
    i = a["s"][a["q"]]
    base = make("full")
    xx = {k: np.c_[base, route(k)] for k in ("full", "still", "wrong", "none", "linear", "alone", "far")}
    xx["static"] = np.c_[make("static"), route("full")]
    print(y.mean(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("direct", xx["full"])]:
            labels = y.copy()
            if mode == "direct":
                labels[:, :8] = 0
            a[split + "_" + mode] = fit(x, labels, tr[:, i], te[:, i], 1013, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
